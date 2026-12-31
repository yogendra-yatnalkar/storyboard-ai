"""Behavioral & trajectory evals for ``StoryArchitectAgent`` ($0.00 offline).

Verifies:
1. ADK ``EvalSet`` schema validation & offline trajectory execution
   (``story_architect.evalset.json``) through real ADK ``Runner`` + ``CostTrackingPlugin``.
2. Model & thinking tiering: ``gemini-4-neon`` with ``thinking_level="xhigh"``.
3. Local-first privacy: grandfather local photo folder -> inspects local assets,
   emits clarifying question(s), makes ZERO blind web search calls.
4. Native multimodal PDF ingestion: passes ``application/pdf`` inline Part via
   ``NativeDocumentAttachment.to_genai_part()`` directly into ``contents`` (no lossy scraping).
5. Dynamic target language resolution (default English vs Marathi/Hindi from prompt,
   NEVER hardcoded from config).
6. Verbatim/autobiography lock (``script_editable=False`` -> 100.0% exact word fidelity
   even across revisions) and user audio lock (``audio_locked=True``).
7. Real multi-turn HITL revision (``revise_production_plan``) genuinely mutates
   ``ProductionPlan`` JSON, clears answered clarifying questions, updates cost estimate,
   and increments ``revision_number``.
"""

from __future__ import annotations

import asyncio
import json
import wave
from pathlib import Path
from typing import Any, List

import fitz
from PIL import Image

from agents.story_architect import (
    ProductionPlan,
    build_story_architect_plan,
    create_story_architect_agent,
    revise_production_plan,
)
from core.config import load_config
from core.ingestion import AudioBeat, IngestedAudio, IngestionResult, InputModality
from core.run_context import create_run_context, run_context_scope
from tests.evals.eval_harness import (
    ScriptedLlmStep,
    ScriptedMockLlm,
    load_adk_evalset,
    make_fake_genai_response,
    run_adk_agent_eval,
    verify_case_expected_tools,
)
from tools.story_planner_tool import verify_verbatim_fidelity


def _create_sample_image(path: Path, color: tuple[int, int, int] = (200, 50, 50)) -> Path:
    img = Image.new("RGB", (320, 240), color=color)
    img.save(path)
    return path


def _create_sample_pdf(path: Path, text: str = "Mysore Rockets 1780 Historical Brief") -> Path:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _create_sample_wav(path: Path, duration_sec: float = 4.0) -> Path:
    sample_rate = 16000
    n_frames = int(sample_rate * duration_sec)
    wav_writer = wave.Wave_write(str(path))
    try:
        wav_writer.setnchannels(1)
        wav_writer.setsampwidth(2)
        wav_writer.setframerate(sample_rate)
        wav_writer.writeframes(b"\x00\x00" * n_frames)
    finally:
        wav_writer.close()
    return path


class _CapturingFakeGenaiClient:
    """Captures exact model, config, and multimodal contents sent to Gemini."""

    def __init__(self, responses: List[Any]) -> None:
        self._responses = list(responses)
        self.calls: List[dict[str, Any]] = []
        self.models = self

    def generate_content(self, *, model: str, contents: Any, config: Any = None) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self._responses:
            return self._responses.pop(0)
        return make_fake_genai_response("{}")


def test_story_architect_model_and_xhigh_thinking_config() -> None:
    """StoryArchitectAgent must use gemini-4-neon with thinking_level='xhigh'."""
    cfg = load_config()
    agent = create_story_architect_agent(config=cfg)
    assert agent.model == "gemini-4-neon"
    thinking_cfg = getattr(agent.generate_content_config, "thinking_config", None)
    assert thinking_cfg is not None
    level = str(getattr(thinking_cfg, "thinking_level", "")).lower()
    assert "xhigh" in level


def test_evalset_story_architect_local_grandfather_and_marathi_trajectories(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Validate & execute story_architect.evalset.json through real ADK Runner + CostTrackingPlugin."""
    evalset_path = Path(__file__).parent / "story_architect.evalset.json"
    eval_set = load_adk_evalset(evalset_path)
    assert len(eval_set.eval_cases) == 3

    # Seed local grandfather folder
    gf_dir = tmp_path / "grandfather_photos"
    gf_dir.mkdir()
    photo_one = _create_sample_image(gf_dir / "grandpa_1955.png")
    photo_two = _create_sample_image(gf_dir / "village_house.png")

    cfg = load_config()
    run_ctx = create_run_context(
        run_id="eval_sa_gf",
        output_dir=tmp_path / "run_gf",
        config=cfg,
    )
    run_ctx.ensure_dirs()

    gf_plan = ProductionPlan(
        title="My Grandfather's Journey",
        topic=f"Create a storyboard video about my grandfather's life using {gf_dir}",
        target_language="english",
        script_editable=True,
        audio_locked=False,
        clarifying_questions=[
            {
                "id": "local_subject_mapping",
                "question": "Which local photo shows your grandfather in 1955?",
                "default": "grandpa_1955.png",
            }
        ],
        scenes=[
            {
                "part_number": 1,
                "title": "Early Years",
                "synopsis": "Grandfather's youth in the village.",
                "local_asset_refs": [str(photo_one), str(photo_two)],
                "search_queries": ["my grandfather portrait"],  # MUST be stripped by privacy guard!
                "subscenes": [
                    {
                        "subscene_number": i,
                        "narration": f"Family memory beat {i}.",
                        "visual_description": f"Warm whiteboard memory {i}.",
                    }
                    for i in range(1, 7)
                ],
            }
        ],
    )

    mock_llm_gf = ScriptedMockLlm(
        model="gemini-4-neon",
        steps=[
            ScriptedLlmStep(
                tool_name="ingest_inputs",
                tool_args={
                    "user_prompt": f"Create a storyboard video about my grandfather's life using {gf_dir}",
                    "folder_paths_json": json.dumps([str(gf_dir)]),
                },
                thoughts_tokens=510,
            ),
            ScriptedLlmStep(
                tool_name="inspect_local_asset",
                tool_args={"folder_path": str(gf_dir)},
                thoughts_tokens=280,
            ),
            ScriptedLlmStep(
                tool_name="estimate_plan_cost",
                tool_args={"num_scenes": 1, "subscenes_per_scene": 6},
                thoughts_tokens=150,
            ),
            ScriptedLlmStep(
                tool_name="save_production_plan_tool",
                tool_args={"plan_json": gf_plan.model_dump_json()},
                thoughts_tokens=420,
            ),
            ScriptedLlmStep(
                text="Cataloged local grandfather photos without blind web search and emitted clarifying questions.",
                thoughts_tokens=180,
            ),
        ],
    )
    agent_gf = create_story_architect_agent(config=cfg, model=mock_llm_gf)

    case_gf = eval_set.eval_cases[0]
    prompt_gf = case_gf.conversation[0].user_content.parts[0].text
    res_gf = asyncio.run(
        run_adk_agent_eval(
            agent=agent_gf,
            prompt=prompt_gf,
            run_context=run_ctx,
            rubric_fn=lambda traj, state, _txt: [
                ("no_blind_web_search", traj.count("google_search_grounding") == 0, str(traj.tool_names)),
                ("local_inspected_first", traj.first_index("inspect_local_asset") >= 0, str(traj.tool_names)),
                ("clarifying_question_present", len(state.get("clarifying_questions") or []) >= 1, ""),
                ("personal_query_stripped", len(state["storyboard_script"][0]["search_queries"]) == 0, ""),
                (
                    "default_language_english",
                    state.get("target_language") == "english",
                    str(state.get("target_language")),
                ),
                (
                    "upfront_cost_estimated",
                    float((state.get("estimated_cost_report") or {}).get("estimated_total_usd", 0)) > 0,
                    "",
                ),
            ],
        )
    )
    assert res_gf.passed_all, res_gf.rubric_results
    case_checks = verify_case_expected_tools(case_gf, res_gf.trajectory)
    assert all(c.passed for c in case_checks), case_checks
    # Verify CostTrackingPlugin recorded real LLM + thoughts tokens from ADK Runner
    assert res_gf.total_cost_usd > 0.0
    assert res_gf.cost_report is not None
    assert res_gf.cost_report["totals"]["thoughts_tokens"] >= 1500
    assert "StoryArchitectAgent" in res_gf.cost_report["by_agent"]

    # Case 2: Dynamic Marathi language + public grounding + multi-turn HITL revision
    run_ctx_mr = create_run_context(run_id="eval_sa_mr", output_dir=tmp_path / "run_mr", config=cfg)
    run_ctx_mr.ensure_dirs()
    fake_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                "Tipu Sultan deployed iron-cased Mysore rockets in 1780 at Pollilur.",
                grounding_queries=["Mysore rockets 1780"],
            ),
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "म्हैसूर रॉकेट्स १७८० (सुधारित)",
                        "target_language": "marathi",
                        "clarifying_questions": [],
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "पोल्लिलूरची लढाई (Cobalt Blue Edition)",
                                "synopsis": "Revised with cobalt blue highlights.",
                                "selective_colors": ["cobalt blue", "warm gold"],
                                "search_queries": ["Tipu Sultan portrait"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"मराठी निवेदन भाग {i}.",
                                        "visual_description": f"Cobalt blue rocket sketch {i}.",
                                    }
                                    for i in range(1, 7)
                                ],
                            }
                        ],
                    }
                )
            ),
        ]
    )
    monkeypatch.setattr("tools.utils.get_genai_client", lambda **_kw: fake_client)

    mr_initial_plan = ProductionPlan(
        title="Mysore Rockets 1780",
        topic="Create a 2-part whiteboard video in Marathi explaining the historic Mysore Rockets of 1780.",
        target_language="marathi",
        scenes=[
            {
                "part_number": 1,
                "title": "Pollilur 1780",
                "synopsis": "Iron rockets launch.",
                "selective_colors": ["crimson red"],
                "search_queries": ["Tipu Sultan portrait"],
                "subscenes": [
                    {
                        "subscene_number": i,
                        "narration": f"मराठी प्रारंभिक भाग {i}.",
                        "visual_description": f"Rocket launch panel {i}.",
                    }
                    for i in range(1, 7)
                ],
            }
        ],
    )
    mock_llm_mr = ScriptedMockLlm(
        model="gemini-4-neon",
        steps=[
            ScriptedLlmStep(
                tool_name="ingest_inputs",
                tool_args={"user_prompt": eval_set.eval_cases[1].conversation[0].user_content.parts[0].text},
            ),
            ScriptedLlmStep(
                tool_name="google_search_grounding",
                tool_args={"query": "Mysore Rockets 1780"},
            ),
            ScriptedLlmStep(
                tool_name="estimate_plan_cost",
                tool_args={"num_scenes": 1, "subscenes_per_scene": 6},
            ),
            ScriptedLlmStep(
                tool_name="save_production_plan_tool",
                tool_args={"plan_json": mr_initial_plan.model_dump_json()},
            ),
            ScriptedLlmStep(
                tool_name="revise_production_plan_tool",
                tool_args={"feedback": "Switch selective color to cobalt blue and refine Marathi title."},
            ),
            ScriptedLlmStep(text="Plan saved in Marathi and revised on HITL feedback."),
        ],
    )
    agent_mr = create_story_architect_agent(config=cfg, model=mock_llm_mr)
    case_mr = eval_set.eval_cases[1]
    res_mr = asyncio.run(
        run_adk_agent_eval(
            agent=agent_mr,
            prompt=case_mr.conversation[0].user_content.parts[0].text,
            run_context=run_ctx_mr,
            rubric_fn=lambda _traj, state, _txt: [
                (
                    "target_language_marathi",
                    state.get("target_language") == "marathi",
                    str(state.get("target_language")),
                ),
                ("revision_incremented", state["production_plan"]["revision_number"] == 1, ""),
                ("cobalt_blue_applied", "cobalt blue" in state["storyboard_script"][0]["selective_colors"], ""),
            ],
        )
    )
    assert res_mr.passed_all, res_mr.rubric_results
    mr_checks = verify_case_expected_tools(case_mr, res_mr.trajectory)
    assert all(c.passed for c in mr_checks), mr_checks


def test_story_architect_native_pdf_verbatim_audio_locks_and_real_hitl_revision(tmp_path: Path) -> None:
    """Verify native PDF Part passing, verbatim 100% word fidelity, audio_locked, and HITL mutation."""
    cfg = load_config()
    pdf_path = _create_sample_pdf(tmp_path / "brief.pdf")
    wav_path = _create_sample_wav(tmp_path / "narration.wav", duration_sec=6.0)
    run_ctx = create_run_context(run_id="eval_sa_locks", output_dir=tmp_path / "run_locks", config=cfg)
    run_ctx.ensure_dirs()

    # 1. Native PDF attachment passed directly into Gemini multimodal contents via to_genai_part()
    fake_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Mysore Rockets Brief",
                        "clarifying_questions": [],
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "The Iron Tubes",
                                "synopsis": "Engineering breakthrough.",
                                "execution_group": 1,
                                "use_prev_scene_ref": False,
                                "selective_colors": ["crimson red"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Beat {i} from PDF.",
                                        "visual_description": f"Whiteboard diagram {i}.",
                                        "text_callout": {"text": "1780"} if i == 1 else None,
                                    }
                                    for i in range(1, 7)
                                ],
                            }
                        ],
                    }
                ),
                thoughts_tokens=600,
            )
        ]
    )

    with run_context_scope(run_ctx):
        pdf_plan = build_story_architect_plan(
            user_prompt="Turn this PDF into an educational whiteboard video.",
            file_paths=[str(pdf_path)],
            config=cfg,
            client=fake_client,
        )

    assert pdf_plan.target_language == "english"
    assert str(pdf_path.resolve()) in [str(Path(p).resolve()) for p in pdf_plan.native_document_paths]
    assert len(fake_client.calls) == 1
    assert fake_client.calls[0]["model"] == "gemini-4-neon"
    sent_contents = fake_client.calls[0]["contents"]
    has_pdf_part = any(
        getattr(getattr(item, "inline_data", None), "mime_type", None) == "application/pdf"
        for item in sent_contents
    )
    assert has_pdf_part, "Native application/pdf Part must be sent directly to gemini-4-neon"
    # Optional text_callout only on panel 1 (not mandated on every panel!)
    callouts_count = sum(1 for sub in pdf_plan.scenes[0].subscenes if sub.text_callout is not None)
    assert callouts_count == 1

    # 2. Verbatim autobiography lock: 100.0% word fidelity preserved BEFORE & AFTER HITL revision
    verbatim_text = (
        "In 1952 our quiet coastal village heard the brass whistle of its very first steam train. "
        "My grandfather stood beside the stone platform holding a tin lantern while children raced "
        "alongside the iron rails cheering into the monsoon dusk."
    )
    with run_context_scope(run_ctx):
        verb_plan = build_story_architect_plan(
            user_prompt=verbatim_text,
            script_editable=False,
            num_parts=1,
            config=cfg,
            client=None,
        )
        assert verb_plan.script_editable is False
        beats_before = [sub.narration for sc in verb_plan.scenes for sub in sc.subscenes]
        assert verify_verbatim_fidelity(verbatim_text, beats_before) is True

        # Even if LLM revision tries to rewrite narration words, verbatim guard restores 100.0% exact text!
        rogue_rev_client = _CapturingFakeGenaiClient(
            [
                make_fake_genai_response(
                    json.dumps(
                        {
                            "title": "The First Steam Train (1952)",
                            "scenes": [
                                {
                                    "part_number": 1,
                                    "title": "Monsoon Arrival",
                                    "synopsis": "Updated visual cues with emerald green accents.",
                                    "selective_colors": ["emerald green", "warm gold"],
                                    "subscenes": [
                                        {
                                            "subscene_number": i,
                                            "narration": f"PARAPHRASED UNAUTHORIZED TEXT {i}",
                                            "visual_description": f"Updated emerald monsoon sketch {i}",
                                        }
                                        for i in range(1, 7)
                                    ],
                                }
                            ],
                        }
                    )
                )
            ]
        )
        revised_verb = revise_production_plan(
            verb_plan,
            feedback="Use emerald green selective accents and emphasize the monsoon rain visually.",
            config=cfg,
            client=rogue_rev_client,
        )
        assert revised_verb.revision_number == 1
        assert revised_verb.script_editable is False
        assert "emerald green" in revised_verb.scenes[0].selective_colors
        beats_after = [sub.narration for sc in revised_verb.scenes for sub in sc.subscenes]
        assert verify_verbatim_fidelity(verbatim_text, beats_after) is True

    # 3. Audio-locked ingestion plan preserves audio_locked=True and exact beat timestamps
    audio_ing = IngestionResult(
        modality=InputModality.USER_AUDIO,
        target_language="english",
        script_editable=False,
        audio_locked=True,
        user_prompt="Animate my recorded voiceover.",
        audio=IngestedAudio(
            original_path=str(wav_path),
            normalized_path=str(wav_path),
            duration_sec=6.0,
            beats=[
                AudioBeat(index=1, start_sec=0.0, end_sec=3.0, text="First locked spoken beat."),
                AudioBeat(index=2, start_sec=3.0, end_sec=6.0, text="Second locked spoken beat."),
            ],
        ),
    )
    with run_context_scope(run_ctx):
        audio_plan = build_story_architect_plan(
            user_prompt="Animate my recorded voiceover.",
            ingestion_result=audio_ing,
            config=cfg,
            client=None,
        )
    assert audio_plan.audio_locked is True
    assert audio_plan.master_audio_path == str(wav_path)
    assert audio_plan.scenes[0].subscenes[0].audio_start_sec == 0.0
    assert audio_plan.scenes[0].subscenes[1].audio_end_sec == 6.0


def test_story_architect_revision_uses_high_thinking_punchy_beats_and_attributed_grounding(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Regression (#44 fix #2 & RV2):
    - Turn-1 architecture uses `xhigh` thinking, prompts punchy 16-24 word narration beats,
      and dynamically adapts panels_per_scene from cfg.image_gen.grid_layout (2x2=4, 3x2=6, 3x3=9).
    - Incremental HITL `revise_production_plan` uses `high` thinking (not `xhigh`).
    - `google_search_grounding` inside `attribution_scope(agent_name='story_architect')`
      NEVER records `agent_name='unknown'` even if ADK Context reports 'unknown'.
    """
    from types import SimpleNamespace
    from core.cost_engine import attribution_scope
    from tools.adk_tools import google_search_grounding

    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_sa_w3", output_dir=tmp_path / "run_w3", config=cfg)
    run_ctx.ensure_dirs()

    plan_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Invention of Zero",
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "Aryabhata",
                                "synopsis": "Nalanda dot symbol.",
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Concise beat {i}.",
                                        "visual_description": f"Sketch {i}.",
                                    }
                                    for i in range(1, 7)
                                ],
                            }
                        ],
                    }
                )
            ),
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Invention of Zero (Revised)",
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "Aryabhata at Nalanda",
                                "synopsis": "Gold selective color dot symbol.",
                                "selective_colors": ["warm gold"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"Revised beat {i}.",
                                        "visual_description": f"Gold sketch {i}.",
                                    }
                                    for i in range(1, 7)
                                ],
                            }
                        ],
                    }
                )
            ),
        ]
    )

    with run_context_scope(run_ctx):
        plan = build_story_architect_plan(
            user_prompt="How ancient India invented zero.",
            config=cfg,
            client=plan_client,
        )
        revised = revise_production_plan(
            plan,
            feedback="Emphasize gold dot symbol at Nalanda.",
            config=cfg,
            client=plan_client,
        )

    assert revised.revision_number == 1
    assert len(plan_client.calls) == 2
    # Turn 1 initial architecture stays xhigh + RV6 human storytelling & dynamic 2x2 layout (4 panels)
    turn1_thinking = str(plan_client.calls[0]["config"].thinking_config.thinking_level).lower()
    assert "xhigh" in turn1_thinking
    turn1_prompt = str(plan_client.calls[0]["contents"])
    assert "24-34 conversational" in turn1_prompt
    assert "spoken-first" in turn1_prompt.lower()
    assert "contractions" in turn1_prompt.lower()
    assert "cafe friend" in turn1_prompt.lower()
    assert "glued opening hook" in turn1_prompt.lower()
    assert "host" in turn1_prompt.lower() and "cohost" in turn1_prompt.lower()
    assert "music_mood" in turn1_prompt
    assert "4 sub-scenes" in turn1_prompt
    assert "2x2" in turn1_prompt
    # Incremental HITL revision uses high thinking (not xhigh)
    rev_thinking = str(plan_client.calls[1]["config"].thinking_config.thinking_level).lower()
    assert rev_thinking.endswith("high") and "xhigh" not in rev_thinking

    # Dynamic grid_layout overrides (3x2=6, 3x3=9) propagate cleanly into deterministic locked plans
    for layout_name, expected_n in (("2x2", 4), ("3x2", 6), ("3x3", 9)):
        cfg_lay = load_config(overrides={"image_gen.grid_layout": layout_name})
        assert cfg_lay.image_gen.panels_per_scene == expected_n
        with run_context_scope(run_ctx):
            det_plan = build_story_architect_plan(
                user_prompt=" ".join(f"word{k}" for k in range(1, 55)),
                script_editable=False,
                num_parts=1,
                config=cfg_lay,
                client=None,
            )
        assert len(det_plan.scenes[0].subscenes) == expected_n

    # Grounding attribution check: even with ADK Workflow ctx.agent_name == "unknown"
    ground_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                "Aryabhata worked at Nalanda around 499 CE.",
                grounding_queries=["Aryabhata Nalanda 499 CE"],
            )
        ]
    )
    monkeypatch.setattr("tools.utils.get_genai_client", lambda **_kw: ground_client)
    fake_workflow_ctx = SimpleNamespace(agent_name="unknown", state={})
    with run_context_scope(run_ctx):
        with attribution_scope(agent_name="story_architect"):
            google_search_grounding(fake_workflow_ctx, query="Aryabhata Nalanda")

    report = run_ctx.ledger.build_cost_report()
    assert "unknown" not in report.by_agent
    assert "story_architect" in report.by_agent


def test_story_architect_rv3_color_bible_and_marathi_english_language_split(tmp_path: Path) -> None:
    """RV3: Verify explicit 2-hex Color Bible, BGM mood prompt, and Marathi Devanagari / English split."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_sa_rv3", output_dir=tmp_path / "run_rv3", config=cfg)
    run_ctx.ensure_dirs()

    marathi_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "संत तुकाराम आणि पंढरपूरचे विठ्ठल",
                        "color_bible": {
                            "primary_hex": "#E68A00",
                            "primary_name": "Saffron Gold",
                            "secondary_hex": "#C62828",
                            "secondary_name": "Vermilion Crimson",
                        },
                        "bgm_mood_prompt": "Soft serene Indian classical bansuri flute and warm tanpura drone",
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "देहूची भक्ती",
                                "synopsis": "Sant Tukaram composing abhangas on the banks of Indrayani.",
                                "selective_colors": ["Saffron Gold", "Vermilion Crimson"],
                                "search_queries": ["Sant Tukaram Dehu temple"],
                                "subscenes": [
                                    {
                                        "subscene_number": i,
                                        "narration": f"संत तुकाराम महाराजांनी विठ्ठलाची भक्ती गायली भाग {i}.",
                                        "visual_description": f"Whiteboard ink drawing of Dehu ghat {i}",
                                        "text_callout": {"text": "संत तुकाराम"} if i == 1 else None,
                                    }
                                    for i in range(1, 5)
                                ],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            )
        ]
    )

    with run_context_scope(run_ctx):
        plan = build_story_architect_plan(
            user_prompt="Create a devotional whiteboard story in Marathi about Sant Tukaram and Vitthal of Pandharpur.",
            num_parts=1,
            config=cfg,
            client=marathi_client,
        )

    assert plan.target_language == "marathi"
    assert plan.color_bible.primary_hex == "#E68A00"
    assert plan.color_bible.secondary_hex == "#C62828"
    assert "bansuri" in plan.bgm_mood_prompt.lower()
    legacy = plan.to_legacy_screenplay()
    assert legacy[0]["color_bible"]["primary_hex"] == "#E68A00"
    prompt_str = str(marathi_client.calls[0]["contents"])
    assert "color_bible" in prompt_str
    assert "#E68A00" in prompt_str
    assert "CRITICAL LANGUAGE SPLIT RULE (marathi)" in prompt_str
    assert "Devanagari" in prompt_str
    assert "ZERO TEXT IN ARTWORK" in prompt_str
    assert "post-video" in prompt_str


def test_story_architect_rv6_dual_voice_opening_hook_and_music_mood_schema(tmp_path: Path) -> None:
    """RV6: Verify speaker/voice_style/speaking_pace/story_device & music_mood parsing + legacy export."""
    cfg = load_config()
    run_ctx = create_run_context(run_id="eval_sa_rv6", output_dir=tmp_path / "run_rv6", config=cfg)
    run_ctx.ensure_dirs()

    rv6_client = _CapturingFakeGenaiClient(
        [
            make_fake_genai_response(
                json.dumps(
                    {
                        "title": "Why Your Coffee Costs More Abroad",
                        "scenes": [
                            {
                                "part_number": 1,
                                "title": "The Cafe Receipt Mystery",
                                "synopsis": "Playful cafe opener introducing exchange rates with zero jargon.",
                                "music_mood": "playful_anecdote",
                                "subscenes": [
                                    {
                                        "subscene_number": 1,
                                        "speaker": "Host",
                                        "voice_style": "warm, playful, unhurried cafe storyteller",
                                        "speaking_pace": "normal",
                                        "story_device": "hook",
                                        "narration": (
                                            "Picture grabbing a sunny espresso in Rome <short pause> "
                                            "and blinking twice at your phone alert."
                                        ),
                                        "visual_description": (
                                            "Bustling sunlit cafe terrace with gesturing friend "
                                            "and steaming espresso"
                                        ),
                                        "is_motion_candidate": True,
                                        "motion_prompt": "Lively cafe hand gestures as espresso steam swirls upward",
                                    },
                                    {
                                        "subscene_number": 2,
                                        "speaker": "CoHost",
                                        "voice_style": "curious, slightly baffled friend, slower relaxed pace",
                                        "speaking_pace": "slow",
                                        "story_device": "eli5_question",
                                        "narration": (
                                            "Wait a second <chuckle> why did the exact same cup "
                                            "suddenly cost more rupees today?"
                                        ),
                                        "visual_description": (
                                            "Curious friend holding receipt beside glowing coin scale"
                                        ),
                                    },
                                    {
                                        "subscene_number": 3,
                                        "speaker": "Host",
                                        "voice_style": "calm, slow, crystal-clear reassuring teacher",
                                        "speaking_pace": "slow",
                                        "story_device": "explainer",
                                        "narration": (
                                            "Think of money like concert tickets <breath> when "
                                            "everyone wants one ticket, its price climbs."
                                        ),
                                        "visual_description": "Simple concert ticket booth analogy with smiling crowd",
                                    },
                                    {
                                        "subscene_number": 4,
                                        "speaker": "CoHost",
                                        "voice_style": "cheerful, rhythmic, playful poetic rhyme",
                                        "speaking_pace": "normal",
                                        "story_device": "poem",
                                        "narration": (
                                            "More buyers rush in, the price stands tall; "
                                            "fewer folks knock, and the numbers fall!"
                                        ),
                                        "visual_description": "Playful rhyming seesaw bouncing coins smoothly",
                                    },
                                ],
                            }
                        ],
                    }
                )
            )
        ]
    )

    with run_context_scope(run_ctx):
        plan = build_story_architect_plan(
            user_prompt="Explain how exchange rates work like talking to a friend at a cafe.",
            num_parts=1,
            config=cfg,
            client=rv6_client,
        )

    assert plan.scenes[0].music_mood == "playful_anecdote"
    subs = plan.scenes[0].subscenes
    assert [s.speaker for s in subs] == ["Host", "CoHost", "Host", "CoHost"]
    assert subs[0].is_motion_candidate is True
    assert subs[0].story_device == "hook"
    assert subs[1].speaking_pace == "slow"
    assert subs[3].story_device == "poem"
    assert "playful" in subs[0].voice_style.lower()

    legacy = plan.to_legacy_screenplay()
    assert legacy[0]["music_mood"] == "playful_anecdote"
    assert [s["speaker"] for s in legacy[0]["subscenes"]] == ["Host", "CoHost", "Host", "CoHost"]
    assert legacy[0]["subscenes"][3]["story_device"] == "poem"

    # Also verify offline deterministic fallback sets Scene 1 Panel 1 opening hook + Host/CoHost dialogue
    with run_context_scope(run_ctx):
        det = build_story_architect_plan(
            user_prompt="How rainbows form after rain",
            num_parts=1,
            config=cfg,
            client=None,
        )
    assert det.scenes[0].subscenes[0].is_motion_candidate is True
    assert det.scenes[0].subscenes[0].speaker == "Host"
    assert det.scenes[0].subscenes[1].speaker == "CoHost"
    assert det.scenes[0].music_mood == "playful_anecdote"
