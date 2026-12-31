// Storyboard AI Studio v2 - Client Application
(function () {
  'use strict';

  // State
  let currentRunId = null;
  let currentFolderName = null;
  let inspectedCostTarget = null;
  let eventSource = null;
  let currentRunState = null;
  let activeTab = 'final_movie';
  let activeScreenplay = [];
  let activeClarifyingQuestions = [];
  let stagedUploadSessionId = null;
  let stagedUploadedFiles = [];
  let agyHarnessAvailable = false;
  let selectedHarness = 'adk';

  // DOM Elements
  const promptInput = document.getElementById('prompt-input');
  const modeSelect = document.getElementById('mode-select');
  const btnStart = document.getElementById('btn-start-production');
  const systemBadge = document.getElementById('system-badge');
  const systemStatusText = document.getElementById('system-status-text');

  // Dual Asset Input (Primary Upload + Secondary Local Folder)
  const assetTabUpload = document.getElementById('asset-tab-upload');
  const assetTabFolder = document.getElementById('asset-tab-folder');
  const assetPaneUpload = document.getElementById('asset-pane-upload');
  const assetPaneFolder = document.getElementById('asset-pane-folder');
  const uploadCountBadge = document.getElementById('upload-count-badge');
  const folderCountBadge = document.getElementById('folder-count-badge');
  const uploadDropzone = document.getElementById('upload-dropzone');
  const uploadProgressWrap = document.getElementById('upload-progress-wrap');
  const uploadProgressBar = document.getElementById('upload-progress-bar');
  const btnClearUploads = document.getElementById('btn-clear-uploads');

  const assetFileInput = document.getElementById('asset-file-input');
  const btnChooseFiles = document.getElementById('btn-choose-files');
  const uploadStatusText = document.getElementById('upload-status-text');
  const uploadedFilesList = document.getElementById('uploaded-files-list');
  const inputFolderPath = document.getElementById('input-folder-path');
  const btnScanFolder = document.getElementById('btn-scan-folder');
  const folderScanStatus = document.getElementById('folder-scan-status');
  const folderScanPreview = document.getElementById('folder-scan-preview');

  // RV6 Creator Controls
  const sfxLibraryBadge = document.getElementById('sfx-library-badge');
  const overrideVideoScope = document.getElementById('override-video-scope');
  const overrideHeroRes = document.getElementById('override-hero-res');
  const overrideVideoRes = document.getElementById('override-video-res');
  const overrideGridLayout = document.getElementById('override-grid-layout');
  const overrideMaxBudget = document.getElementById('override-max-budget');
  const overrideVideoGen = document.getElementById('override-video-gen');
  const overrideLiveliness = document.getElementById('override-liveliness');
  const overrideDualVoice = document.getElementById('override-dual-voice');
  const overrideProceduralMusic = document.getElementById('override-procedural-music');
  const overrideSfxAmbient = document.getElementById('override-sfx-ambient');
  const overrideIntroOutro = document.getElementById('override-intro-outro');
  const overrideBatchApi = document.getElementById('override-batch-api');
  const overrideSam = document.getElementById('override-sam');
  const overrideBgm = document.getElementById('override-bgm');

  // Auto-Detected AGY Harness Selector (Strictly hidden when AGY unavailable)
  const harnessSelectorRow = document.getElementById('harness-selector-row');
  const agyHarnessBadge = document.getElementById('agy-harness-badge');
  const harnessOptAdk = document.getElementById('harness-opt-adk');
  const harnessOptAgy = document.getElementById('harness-opt-agy');
  const harnessRadioAdk = document.getElementById('harness-radio-adk');
  const harnessRadioAgy = document.getElementById('harness-radio-agy');

  // Metadata Bar
  const metaBar = document.getElementById('run-meta-bar');
  const metaRunId = document.getElementById('meta-run-id');
  const metaFolderName = document.getElementById('meta-folder-name');
  const metaAgyConv = document.getElementById('meta-agy-conv');
  const metaAssetCount = document.getElementById('meta-asset-count');
  const btnMetaCost = document.getElementById('btn-meta-cost');

  // HITL Panel
  const hitlPanel = document.getElementById('hitl-panel');
  const hitlPromptText = document.getElementById('hitl-prompt-text');
  const hitlRevisionBadge = document.getElementById('hitl-revision-badge');
  const clarifyingSection = document.getElementById('clarifying-questions-section');
  const clarifyingList = document.getElementById('clarifying-questions-list');
  const assetPlanSection = document.getElementById('asset-plan-section');
  const assetPlanCounts = document.getElementById('asset-plan-counts');
  const assetPlanLocal = document.getElementById('asset-plan-local');
  const assetPlanWeb = document.getElementById('asset-plan-web');
  const screenplayContainer = document.getElementById('screenplay-container');
  const hitlRevisionInput = document.getElementById('hitl-revision-input');
  const btnRequestRevision = document.getElementById('btn-request-revision');
  const hitlFeedbackInput = document.getElementById('hitl-feedback-input');
  const btnApproveScreenplay = document.getElementById('btn-approve-screenplay');
  const btnCancelRun = document.getElementById('btn-cancel-run');

  // Episodic Parts Section
  const partsSection = document.getElementById('parts-production-section');
  const partsCardsContainer = document.getElementById('parts-cards-container');
  const partsOverallBadge = document.getElementById('parts-overall-badge');

  // Live Working Output Player
  const liveVideoPlayer = document.getElementById('live-video-player');
  const liveVideoSource = document.getElementById('live-video-source');
  const liveImagePlayer = document.getElementById('live-image-player');
  const liveSceneTag = document.getElementById('live-scene-tag');
  const liveSceneCaption = document.getElementById('live-scene-caption');
  const liveOverlayPill = document.getElementById('live-overlay-pill');
  const liveOverlayDot = document.getElementById('live-overlay-dot');
  const liveOverlayText = document.getElementById('live-overlay-text');

  // Terminal & Tabs
  const terminalLogs = document.getElementById('terminal-logs');
  const btnClearLogs = document.getElementById('btn-clear-logs');
  const tabButtons = document.querySelectorAll('.tab-btn');
  const tabPanes = document.querySelectorAll('.tab-pane');

  // Master Showcase & Galleries
  const masterShowcase = document.getElementById('master-showcase');
  const masterEmpty = document.getElementById('master-empty');
  const finalMasterPlayer = document.getElementById('final-master-player');
  const finalMasterSource = document.getElementById('final-master-source');
  const masterMeta = document.getElementById('master-meta');
  const btnDownloadMaster = document.getElementById('btn-download-master');
  const btnTranslateCurrent = document.getElementById('btn-translate-current');

  const partMastersGrid = document.getElementById('part-masters-grid');
  const subscenesGrid = document.getElementById('subscenes-grid');
  const gridsPanelsGrid = document.getElementById('grids-panels-grid');
  const referencesGrid = document.getElementById('references-grid');
  const folderDumpList = document.getElementById('folder-dump-list');

  const badgeMaster = document.getElementById('badge-master');
  const badgeParts = document.getElementById('badge-parts');
  const badgeSubscenes = document.getElementById('badge-subscenes');
  const badgePanels = document.getElementById('badge-panels');
  const badgeRefs = document.getElementById('badge-refs');
  const badgeDump = document.getElementById('badge-dump');

  // Translation Tab
  const translateRunSelect = document.getElementById('translate-run-select');
  const btnRefreshTranslateRuns = document.getElementById('btn-refresh-translate-runs');
  const translateLanguageInput = document.getElementById('translate-language-input');
  const translateVideoPath = document.getElementById('translate-video-path');
  const translateVoiceInput = document.getElementById('translate-voice-input');
  const translateBurnSubtitles = document.getElementById('translate-burn-subtitles');
  const btnStartTranslate = document.getElementById('btn-start-translate');
  const translateStatusMsg = document.getElementById('translate-status-msg');
  const translateResultBox = document.getElementById('translate-result-box');

  // Cost Drawer & Budget Widget
  const btnOpenCostDrawer = document.getElementById('btn-open-cost-drawer');
  const btnWidgetCostDrawer = document.getElementById('btn-widget-cost-drawer');
  const costDrawerOverlay = document.getElementById('cost-drawer-overlay');
  const btnCloseCostDrawer = document.getElementById('btn-close-cost-drawer');
  const btnRefreshCost = document.getElementById('btn-refresh-cost');
  const costDrawerSubtitle = document.getElementById('cost-drawer-subtitle');
  const costDrawerBody = document.getElementById('cost-drawer-body');

  const budgetTokens = document.getElementById('budget-tokens');
  const budgetImages = document.getElementById('budget-images');
  const budgetUsdMin = document.getElementById('budget-usd-min');
  const budgetTotal = document.getElementById('budget-total');

  // Modals
  const historyModal = document.getElementById('history-modal');
  const btnOpenHistory = document.getElementById('btn-open-history');
  const btnCloseHistory = document.getElementById('btn-close-history');
  const historyFoldersList = document.getElementById('history-folders-list');
  const historyDetailPanel = document.getElementById('history-detail-panel');

  const lightboxModal = document.getElementById('lightbox-modal');
  const btnCloseLightbox = document.getElementById('btn-close-lightbox');
  const lightboxBody = document.getElementById('lightbox-body');

  // -------------------------------------------------------------------------
  // Initialization
  // -------------------------------------------------------------------------
  function init() {
    setupPromptChips();
    setupTabSwitching();
    setupAssetSourceTabs();
    setupEventListeners();
    fetchConfig();
    fetchSfxLibrary();
    populateTranslationRunOptions();
  }

  async function fetchConfig() {
    try {
      const res = await fetch('/api/config');
      if (!res.ok) return;
      const data = await res.json();

      if (overrideGridLayout && ['2x2', '3x2', '3x3'].includes(data.grid_layout)) {
        overrideGridLayout.value = data.grid_layout;
      }
      if (overrideVideoScope) {
        const scope = data.video_scope || data.veo_scope || 'agent_selective';
        if (['agent_selective', 'all_panels', 'none'].includes(scope)) {
          overrideVideoScope.value = scope;
        }
      }
      if (overrideHeroRes && ['720p', '360p'].includes(data.hero_resolution)) {
        overrideHeroRes.value = data.hero_resolution;
      }
      if (overrideVideoRes && ['360p', '720p'].includes(data.action_resolution || data.video_resolution)) {
        overrideVideoRes.value = data.action_resolution || data.video_resolution;
      }
      if (overrideVideoGen) {
        const enabled = data.enable_video_gen !== false && (data.video_scope !== 'none');
        overrideVideoGen.checked = enabled;
        syncVideoControlsEnabled(enabled);
      }
      if (overrideLiveliness) overrideLiveliness.checked = data.enable_liveliness !== false;
      if (overrideDualVoice) overrideDualVoice.checked = data.enable_dual_voice !== false;
      if (overrideProceduralMusic) overrideProceduralMusic.checked = data.enable_procedural_music !== false;
      if (overrideSfxAmbient) {
        overrideSfxAmbient.checked = (data.enable_sfx_library !== false) && (data.enable_ambient_bed !== false);
      }
      if (overrideIntroOutro) overrideIntroOutro.checked = data.enable_intro_outro !== false;
      if (overrideBatchApi) overrideBatchApi.checked = Boolean(data.batch_api_mode);
      if (overrideSam) overrideSam.checked = data.enable_sam !== false;
      if (overrideBgm) overrideBgm.checked = Boolean(data.enable_bgm);
      if (overrideMaxBudget && data.max_run_usd !== undefined && data.max_run_usd !== null) {
        overrideMaxBudget.value = Number(data.max_run_usd).toFixed(2);
      }

      applyAgyHarnessStatus(data.agy_harness);
      updateConfigPill(data);
    } catch (e) {
      console.warn('Could not fetch config:', e);
    }
  }

  function applyAgyHarnessStatus(agyStatus) {
    const isAvailable = Boolean(agyStatus && agyStatus.available === true);
    agyHarnessAvailable = isAvailable;
    if (!harnessSelectorRow) return;

    if (isAvailable) {
      harnessSelectorRow.style.display = 'block';
      if (agyHarnessBadge) {
        const ver = agyStatus.plugin_version ? ` v${agyStatus.plugin_version}` : '';
        agyHarnessBadge.textContent = agyStatus.plugin_installed
          ? `Antigravity Ready • storyboard-studio${ver}`
          : 'Antigravity Ready ($0 LLM)';
      }
      syncSelectedHarnessUI(selectedHarness);
    } else {
      harnessSelectorRow.style.display = 'none';
      selectedHarness = 'adk';
      if (harnessRadioAdk) harnessRadioAdk.checked = true;
      if (harnessRadioAgy) harnessRadioAgy.checked = false;
      syncSelectedHarnessUI('adk');
    }
  }

  function syncSelectedHarnessUI(harness) {
    selectedHarness = (harness === 'agy' && agyHarnessAvailable) ? 'agy' : 'adk';
    if (harnessOptAdk) harnessOptAdk.classList.toggle('active', selectedHarness === 'adk');
    if (harnessOptAgy) harnessOptAgy.classList.toggle('active', selectedHarness === 'agy');
    if (harnessRadioAdk) harnessRadioAdk.checked = (selectedHarness === 'adk');
    if (harnessRadioAgy) harnessRadioAgy.checked = (selectedHarness === 'agy');
  }

  async function fetchSfxLibrary() {
    if (!sfxLibraryBadge) return;
    try {
      const res = await fetch('/api/sfx-library');
      if (!res.ok) return;
      const data = await res.json();
      if (data.available && data.count > 0) {
        sfxLibraryBadge.className = 'badge badge-completed';
        sfxLibraryBadge.textContent = `🔊 ${data.count} Studio SFX Ready ($0.00)`;
      } else {
        sfxLibraryBadge.className = 'badge badge-idle';
        sfxLibraryBadge.textContent = '🔊 Procedural SFX Auto-Generated ($0.00)';
      }
    } catch (e) {
      sfxLibraryBadge.textContent = '🔊 Procedural SFX ($0.00)';
    }
  }

  function syncVideoControlsEnabled(enabled) {
    if (overrideHeroRes) overrideHeroRes.disabled = !enabled;
    if (overrideVideoRes) overrideVideoRes.disabled = !enabled;
  }

  function updateConfigPill(data) {
    const pill = document.getElementById('config-pill');
    if (!pill) return;
    const gridLayout = overrideGridLayout ? overrideGridLayout.value : ((data && data.grid_layout) || '2x2');
    const scope = overrideVideoScope ? overrideVideoScope.value : ((data && data.video_scope) || 'agent_selective');
    const vidOn = overrideVideoGen ? overrideVideoGen.checked : (scope !== 'none');
    const heroRes = overrideHeroRes ? overrideHeroRes.value : ((data && data.hero_resolution) || '720p');
    const actRes = overrideVideoRes ? overrideVideoRes.value : ((data && data.action_resolution) || '360p');
    const liveOn = overrideLiveliness ? overrideLiveliness.checked : true;
    const dualVoiceOn = overrideDualVoice ? overrideDualVoice.checked : true;
    const procMusicOn = overrideProceduralMusic ? overrideProceduralMusic.checked : true;
    const sfxOn = overrideSfxAmbient ? overrideSfxAmbient.checked : true;
    const bgmOn = overrideBgm ? overrideBgm.checked : false;
    const batchOn = overrideBatchApi ? overrideBatchApi.checked : false;
    const budgetVal = overrideMaxBudget ? parseFloat(overrideMaxBudget.value) : null;
    const omniPct = Math.round(((data && typeof data.max_omni_ratio === 'number') ? data.max_omni_ratio : 0.12) * 100);

    const motionLabel = !vidOn || scope === 'none'
      ? 'Code Animation Only'
      : (scope === 'all_panels' ? `All Panels (${heroRes}/${actRes})` : `Selective Hook-First (${heroRes}/${actRes}, <=${omniPct}%)`);

    const parts = [
      `${(data && data.output_width) || 1280}x${(data && data.output_height) || 720}`,
      `Grid: ${gridLayout}`,
      motionLabel,
      `Liveliness: ${liveOn ? 'ON' : 'OFF'}`,
      `Dual-Voice: ${dualVoiceOn ? 'ON' : 'OFF'}`,
      `Code Music: ${procMusicOn ? 'ON' : 'OFF'}`,
      `SFX: ${sfxOn ? 'ON' : 'OFF'}`,
    ];
    if (agyHarnessAvailable && selectedHarness === 'agy') {
      parts.unshift('Harness: AGY ($0 LLM)');
    }
    if (bgmOn) parts.push('Lyria BGM: ON');
    if (batchOn) parts.push('Batch: ON');
    if (budgetVal && !Number.isNaN(budgetVal)) parts.push(`Cap: $${budgetVal.toFixed(2)}`);
    pill.textContent = parts.join(' | ');
  }

  function setupAssetSourceTabs() {
    if (!assetTabUpload || !assetTabFolder) return;
    const switchSource = (source) => {
      const isUpload = source === 'upload';
      assetTabUpload.classList.toggle('active', isUpload);
      assetTabUpload.setAttribute('aria-selected', String(isUpload));
      assetTabFolder.classList.toggle('active', !isUpload);
      assetTabFolder.setAttribute('aria-selected', String(!isUpload));
      if (assetPaneUpload) assetPaneUpload.style.display = isUpload ? 'block' : 'none';
      if (assetPaneFolder) assetPaneFolder.style.display = isUpload ? 'none' : 'block';
    };
    assetTabUpload.addEventListener('click', () => switchSource('upload'));
    assetTabFolder.addEventListener('click', () => switchSource('folder'));
  }

  function setupPromptChips() {
    document.querySelectorAll('.chip').forEach(chip => {
      chip.addEventListener('click', () => {
        promptInput.value = chip.getAttribute('data-prompt');
        promptInput.focus();
      });
    });
  }

  function setupTabSwitching() {
    tabButtons.forEach(btn => {
      btn.addEventListener('click', () => {
        const targetTab = btn.getAttribute('data-tab');
        setActiveTab(targetTab);
        if (targetTab === 'translate') {
          populateTranslationRunOptions();
        }
      });
    });
  }

  function setActiveTab(targetTab) {
    activeTab = targetTab;
    tabButtons.forEach(b => b.classList.toggle('active', b.getAttribute('data-tab') === targetTab));
    tabPanes.forEach(p => {
      p.style.display = p.id === `tab-${targetTab}` ? 'block' : 'none';
    });
  }

  function setupEventListeners() {
    btnStart.addEventListener('click', handleStartProduction);
    btnRequestRevision.addEventListener('click', handleRequestRevision);
    btnApproveScreenplay.addEventListener('click', handleApproveScreenplay);
    btnCancelRun.addEventListener('click', handleCancelRun);
    btnClearLogs.addEventListener('click', () => { terminalLogs.innerHTML = ''; });

    // Multi-file upload + Drag & Drop
    btnChooseFiles.addEventListener('click', (e) => {
      e.stopPropagation();
      assetFileInput.click();
    });
    if (uploadDropzone) {
      uploadDropzone.addEventListener('click', () => assetFileInput.click());
      uploadDropzone.addEventListener('keydown', (e) => {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          assetFileInput.click();
        }
      });
      ['dragenter', 'dragover'].forEach(evName => {
        uploadDropzone.addEventListener(evName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          uploadDropzone.classList.add('drag-over');
        });
      });
      ['dragleave', 'drop'].forEach(evName => {
        uploadDropzone.addEventListener(evName, (e) => {
          e.preventDefault();
          e.stopPropagation();
          uploadDropzone.classList.remove('drag-over');
        });
      });
      uploadDropzone.addEventListener('drop', (e) => {
        const dropped = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
        if (dropped.length) uploadFileList(dropped);
      });
    }
    assetFileInput.addEventListener('change', (e) => {
      const picked = Array.from(e.target.files || []);
      if (picked.length) uploadFileList(picked);
    });
    if (btnClearUploads) {
      btnClearUploads.addEventListener('click', () => {
        stagedUploadedFiles = [];
        stagedUploadSessionId = null;
        renderUploadedFileChips();
        uploadStatusText.textContent = 'No files attached';
      });
    }

    // Local folder scan preview (Localhost tab)
    if (btnScanFolder) {
      btnScanFolder.addEventListener('click', handleScanLocalFolder);
    }

    // Auto-detected AGY Harness Selector radios
    [harnessRadioAdk, harnessRadioAgy].forEach(radio => {
      if (radio) {
        radio.addEventListener('change', () => {
          if (radio.checked) {
            syncSelectedHarnessUI(radio.value);
            updateConfigPill();
          }
        });
      }
    });

    // RV4 Config override interactions
    if (overrideVideoScope) {
      overrideVideoScope.addEventListener('change', () => {
        const enabled = overrideVideoScope.value !== 'none';
        if (overrideVideoGen) overrideVideoGen.checked = enabled;
        syncVideoControlsEnabled(enabled);
        updateConfigPill();
      });
    }
    if (overrideVideoGen) {
      overrideVideoGen.addEventListener('change', () => {
        const enabled = overrideVideoGen.checked;
        if (overrideVideoScope) {
          if (!enabled) overrideVideoScope.value = 'none';
          else if (overrideVideoScope.value === 'none') overrideVideoScope.value = 'agent_selective';
        }
        syncVideoControlsEnabled(enabled);
        updateConfigPill();
      });
    }
    [
      overrideGridLayout,
      overrideHeroRes,
      overrideVideoRes,
      overrideLiveliness,
      overrideDualVoice,
      overrideProceduralMusic,
      overrideSfxAmbient,
      overrideIntroOutro,
      overrideBatchApi,
      overrideSam,
      overrideBgm,
      overrideMaxBudget,
    ].forEach(el => {
      if (el) {
        el.addEventListener('change', () => updateConfigPill());
        if (el.tagName === 'INPUT' && el.type === 'number') {
          el.addEventListener('input', () => updateConfigPill());
        }
      }
    });

    // Cost Breakdown Drawer
    btnOpenCostDrawer.addEventListener('click', () => openCostDrawer(currentRunId || inspectedCostTarget));
    btnWidgetCostDrawer.addEventListener('click', () => openCostDrawer(currentRunId || inspectedCostTarget));
    if (btnMetaCost) {
      btnMetaCost.addEventListener('click', () => openCostDrawer(currentRunId));
    }
    btnCloseCostDrawer.addEventListener('click', () => { costDrawerOverlay.style.display = 'none'; });
    btnRefreshCost.addEventListener('click', () => loadCostBreakdown(inspectedCostTarget || currentRunId));

    // Translation Tab
    btnRefreshTranslateRuns.addEventListener('click', populateTranslationRunOptions);
    btnStartTranslate.addEventListener('click', handleTranslateVideo);
    if (btnTranslateCurrent) {
      btnTranslateCurrent.addEventListener('click', () => {
        openTranslateForFolder(currentFolderName || currentRunId);
      });
    }

    // History & Lightbox Modals
    btnOpenHistory.addEventListener('click', openHistoryModal);
    btnCloseHistory.addEventListener('click', () => { historyModal.style.display = 'none'; });
    btnCloseLightbox.addEventListener('click', () => { lightboxModal.style.display = 'none'; });

    window.addEventListener('click', (e) => {
      if (e.target === historyModal) historyModal.style.display = 'none';
      if (e.target === lightboxModal) lightboxModal.style.display = 'none';
      if (e.target === costDrawerOverlay) costDrawerOverlay.style.display = 'none';
    });
  }

  // -------------------------------------------------------------------------
  // Dual Asset Input: Multi-File Upload & Local Folder Scanner
  // -------------------------------------------------------------------------
  function formatBytes(bytes) {
    const val = Number(bytes || 0);
    if (val < 1024) return `${val} B`;
    if (val < 1024 * 1024) return `${(val / 1024).toFixed(1)} KB`;
    return `${(val / (1024 * 1024)).toFixed(2)} MB`;
  }

  async function uploadFileList(files) {
    if (!files || !files.length) return;

    const formData = new FormData();
    files.forEach(f => formData.append('files', f));
    uploadStatusText.textContent = `Uploading ${files.length} file(s)...`;
    if (uploadProgressWrap && uploadProgressBar) {
      uploadProgressWrap.style.display = 'block';
      uploadProgressBar.style.width = '45%';
    }

    try {
      const res = await fetch('/api/uploads', {
        method: 'POST',
        body: formData,
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload failed.');

      if (uploadProgressBar) uploadProgressBar.style.width = '100%';
      stagedUploadSessionId = data.upload_session_id;
      stagedUploadedFiles = stagedUploadedFiles.concat(data.files || []);
      renderUploadedFileChips();
      uploadStatusText.textContent = `${stagedUploadedFiles.length} file(s) ready for ingestion`;
      appendLog(`Uploaded ${data.files.length} asset file(s) for ingestion.`, 'User', 'success');
    } catch (err) {
      uploadStatusText.textContent = `Upload error: ${err.message}`;
      appendLog(`File upload failed: ${err.message}`, 'System', 'error');
    } finally {
      assetFileInput.value = '';
      if (uploadProgressWrap && uploadProgressBar) {
        setTimeout(() => {
          uploadProgressWrap.style.display = 'none';
          uploadProgressBar.style.width = '0%';
        }, 450);
      }
    }
  }

  function renderUploadedFileChips() {
    uploadedFilesList.innerHTML = '';
    if (uploadCountBadge) uploadCountBadge.textContent = String(stagedUploadedFiles.length);
    if (btnClearUploads) btnClearUploads.style.display = stagedUploadedFiles.length ? 'inline' : 'none';

    stagedUploadedFiles.forEach((f, idx) => {
      const chip = document.createElement('span');
      chip.className = 'file-chip';
      const icon = f.modality === 'audio' ? '🎵' : f.modality === 'image' ? '🖼️' : f.modality === 'video' ? '🎬' : '📄';
      const sizeStr = formatBytes(f.size_bytes);
      chip.innerHTML = `${icon} <span>${escapeHtml(f.original_name || f.saved_name)}</span> <span class="file-chip-size">${sizeStr}</span> <button type="button" title="Remove file">&times;</button>`;
      chip.querySelector('button').addEventListener('click', () => {
        stagedUploadedFiles.splice(idx, 1);
        if (!stagedUploadedFiles.length) {
          stagedUploadSessionId = null;
        }
        renderUploadedFileChips();
        uploadStatusText.textContent = stagedUploadedFiles.length
          ? `${stagedUploadedFiles.length} file(s) ready for ingestion`
          : 'No files attached';
      });
      uploadedFilesList.appendChild(chip);
    });
  }

  async function handleScanLocalFolder() {
    const folderVal = inputFolderPath ? inputFolderPath.value.trim() : '';
    if (!folderVal) {
      if (folderScanStatus) folderScanStatus.textContent = 'Enter a local folder path first.';
      if (inputFolderPath) inputFolderPath.focus();
      return;
    }

    if (btnScanFolder) btnScanFolder.disabled = true;
    if (folderScanStatus) folderScanStatus.textContent = 'Scanning folder...';
    if (folderScanPreview) folderScanPreview.style.display = 'none';

    try {
      const res = await fetch('/api/assets/scan-folder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ folder_path: folderVal }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Folder scan failed.');

      const counts = data.counts || {};
      if (folderCountBadge) folderCountBadge.textContent = String(counts.total || 0);
      if (folderScanStatus) {
        folderScanStatus.textContent = `Found ${counts.total || 0} asset(s) in ${data.folder_path}`;
      }
      renderFolderScanPreview(data);
      appendLog(`Scanned local folder '${data.folder_path}': ${counts.total || 0} assets discovered.`, 'User', 'success');
    } catch (err) {
      if (folderCountBadge) folderCountBadge.textContent = '0';
      if (folderScanStatus) folderScanStatus.textContent = `Scan error: ${err.message}`;
      if (folderScanPreview) {
        folderScanPreview.style.display = 'block';
        folderScanPreview.innerHTML = `<div style="color: var(--accent-rose); font-size: 0.78rem;">⚠️ ${escapeHtml(err.message)}</div>`;
      }
    } finally {
      if (btnScanFolder) btnScanFolder.disabled = false;
    }
  }

  function renderFolderScanPreview(data) {
    if (!folderScanPreview) return;
    const c = data.counts || {};
    const combined = []
      .concat((data.images || []).map(x => Object.assign({ icon: '🖼️', cat: 'image' }, x)))
      .concat((data.documents || []).map(x => Object.assign({ icon: '📄', cat: 'doc' }, x)))
      .concat((data.audio_files || []).map(x => Object.assign({ icon: '🎵', cat: 'audio' }, x)))
      .concat((data.video_files || []).map(x => Object.assign({ icon: '🎬', cat: 'video' }, x)));

    const listHtml = combined.slice(0, 30).map(item => `
      <div class="scan-file-item">
        <span>${item.icon} ${escapeHtml(item.filename)}</span>
        <span class="file-chip-size">${formatBytes(item.size_bytes)}</span>
      </div>
    `).join('');

    folderScanPreview.style.display = 'block';
    folderScanPreview.innerHTML = `
      <div class="scan-summary-pills">
        <span class="badge badge-completed">🖼️ ${c.images || 0} Images</span>
        <span class="badge badge-planning">📄 ${c.documents || 0} Docs</span>
        <span class="badge badge-idle">🎵 ${c.audio || 0} Audio</span>
        <span class="badge badge-idle">🎬 ${c.video || 0} Video</span>
      </div>
      <div class="scan-file-list">
        ${listHtml || '<div style="color: var(--text-dim);">No supported media or document files discovered.</div>'}
      </div>
    `;
  }

  // -------------------------------------------------------------------------
  // Stepper & Status UI
  // -------------------------------------------------------------------------
  function updateStepper(stepIndex, state) {
    for (let i = 1; i <= 4; i++) {
      const el = document.getElementById(`step-${i}`);
      if (!el) continue;
      el.className = 'step-item';
      if (i < stepIndex) {
        el.classList.add('done');
      } else if (i === stepIndex) {
        if (state === 'waiting') el.classList.add('waiting');
        else if (state === 'done') el.classList.add('done');
        else el.classList.add('active');
      }
    }
  }

  function setSystemStatus(status, label) {
    systemBadge.className = 'badge';
    let text = label || status;

    switch (status) {
      case 'PLANNING':
        systemBadge.classList.add('badge-planning');
        text = 'Planning & Grounding';
        updateStepper(1, 'active');
        btnStart.disabled = true;
        break;
      case 'REVISING':
        systemBadge.classList.add('badge-planning');
        text = 'Revising Plan';
        updateStepper(2, 'active');
        btnStart.disabled = true;
        btnRequestRevision.disabled = true;
        btnApproveScreenplay.disabled = true;
        break;
      case 'AWAITING_APPROVAL':
        systemBadge.classList.add('badge-hitl');
        text = 'Waiting for Review';
        updateStepper(2, 'waiting');
        btnStart.disabled = true;
        btnRequestRevision.disabled = false;
        btnApproveScreenplay.disabled = false;
        break;
      case 'PRODUCING_VIDEO':
        systemBadge.classList.add('badge-producing');
        text = 'Producing Scenes';
        updateStepper(3, 'active');
        btnStart.disabled = true;
        break;
      case 'COMPLETED':
        systemBadge.classList.add('badge-completed');
        text = 'Completed';
        updateStepper(4, 'done');
        btnStart.disabled = false;
        break;
      case 'FAILED':
        systemBadge.classList.add('badge-failed');
        text = 'Failed';
        btnStart.disabled = false;
        break;
      case 'CANCELLED':
        systemBadge.classList.add('badge-failed');
        text = 'Cancelled';
        btnStart.disabled = false;
        break;
      default:
        systemBadge.classList.add('badge-idle');
        text = 'Ready';
        btnStart.disabled = false;
    }
    systemStatusText.textContent = text;
  }

  // -------------------------------------------------------------------------
  // Run Production, Multi-Turn Revision & Approval Actions
  // -------------------------------------------------------------------------
  function collectConfigOverrides() {
    const scope = (overrideVideoScope && overrideVideoScope.value) || 'agent_selective';
    const videoEnabled = overrideVideoGen ? Boolean(overrideVideoGen.checked) : (scope !== 'none');
    const sfxEnabled = overrideSfxAmbient ? Boolean(overrideSfxAmbient.checked) : true;
    const budgetRaw = overrideMaxBudget ? parseFloat(overrideMaxBudget.value) : NaN;

    const overrides = {
      grid_layout: (overrideGridLayout && overrideGridLayout.value) || '2x2',
      video_scope: videoEnabled ? scope : 'none',
      enable_video_gen: videoEnabled,
      hero_resolution: (overrideHeroRes && overrideHeroRes.value) || '720p',
      action_resolution: (overrideVideoRes && overrideVideoRes.value) || '360p',
      video_resolution: (overrideVideoRes && overrideVideoRes.value) || '360p',
      enable_liveliness: overrideLiveliness ? Boolean(overrideLiveliness.checked) : true,
      enable_dual_voice: overrideDualVoice ? Boolean(overrideDualVoice.checked) : true,
      enable_procedural_music: overrideProceduralMusic ? Boolean(overrideProceduralMusic.checked) : true,
      enable_sfx_library: sfxEnabled,
      enable_ambient_bed: sfxEnabled,
      enable_intro_outro: overrideIntroOutro ? Boolean(overrideIntroOutro.checked) : true,
      batch_api_mode: Boolean(overrideBatchApi && overrideBatchApi.checked),
      enable_sam: overrideSam ? Boolean(overrideSam.checked) : true,
      enable_bgm: Boolean(overrideBgm && overrideBgm.checked),
    };
    if (!Number.isNaN(budgetRaw) && budgetRaw > 0) {
      overrides.max_run_usd = budgetRaw;
    }
    return overrides;
  }

  async function handleStartProduction() {
    const topic = promptInput.value.trim();
    const folderVal = inputFolderPath ? inputFolderPath.value.trim() : '';
    if (!topic && !folderVal && !stagedUploadedFiles.length) {
      alert('Please enter a video topic, attach files, or provide a local asset folder.');
      promptInput.focus();
      return;
    }

    const verbatim = modeSelect.value === 'verbatim';
    btnStart.disabled = true;
    setSystemStatus('PLANNING');
    resetRunUI();

    try {
      const payload = {
        topic: topic,
        verbatim_mode: verbatim,
        requested_parts: null,
        harness: (agyHarnessAvailable && selectedHarness === 'agy') ? 'agy' : 'adk',
        input_folder: folderVal || null,
        uploaded_files: stagedUploadedFiles.length ? stagedUploadedFiles.map(f => f.path) : null,
        upload_session_id: stagedUploadedFiles.length ? stagedUploadSessionId : null,
        config_overrides: collectConfigOverrides(),
      };

      const res = await fetch('/api/runs', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Failed to start run.');
      }

      const data = await res.json();
      currentRunId = data.run_id;
      currentFolderName = data.folder_name;
      inspectedCostTarget = currentRunId;

      metaBar.style.display = 'flex';
      metaRunId.textContent = currentRunId;
      metaFolderName.textContent = data.folder_name;
      if (metaAgyConv) {
        if (data.harness === 'agy') {
          metaAgyConv.style.display = 'inline-flex';
          metaAgyConv.textContent = data.agy_conversation_id
            ? `⚡ AGY: ${data.agy_conversation_id.slice(0, 8)}`
            : '⚡ AGY Session Launching...';
        } else {
          metaAgyConv.style.display = 'none';
        }
      }

      appendLog(`Run initialized: ${currentRunId}`, 'System', 'success');
      appendLog(`Per-run folder: ${data.output_dir}`, 'System', 'info');

      connectEventStream(currentRunId);
    } catch (e) {
      alert('Error starting production: ' + e.message);
      setSystemStatus('FAILED');
      appendLog(e.message, 'System', 'error');
    }
  }

  function collectClarifyingAnswers() {
    const answers = {};
    if (!clarifyingList) return answers;
    clarifyingList.querySelectorAll('input[data-question-id]').forEach(inp => {
      const qId = inp.getAttribute('data-question-id');
      const val = inp.value.trim();
      if (qId && val) {
        answers[qId] = val;
      }
    });
    return answers;
  }

  async function handleRequestRevision() {
    if (!currentRunId) return;

    const feedback = hitlRevisionInput.value.trim();
    const answers = collectClarifyingAnswers();
    const editedScript = collectScreenplayEdits();

    if (!feedback && !Object.keys(answers).length) {
      alert('Please enter revision instructions or answer a clarifying question before requesting a revision.');
      hitlRevisionInput.focus();
      return;
    }

    btnRequestRevision.disabled = true;
    btnApproveScreenplay.disabled = true;
    setSystemStatus('REVISING');

    try {
      const res = await fetch(`/api/runs/${currentRunId}/revise`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          feedback: feedback,
          answers: answers,
          screenplay: editedScript,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Revision request failed.');

      hitlRevisionInput.value = '';
      appendLog(`Sent revision round #${data.revision_round} feedback to Story Architect.`, 'User', 'info');
    } catch (e) {
      alert('Revision error: ' + e.message);
      setSystemStatus('AWAITING_APPROVAL');
    }
  }

  async function handleApproveScreenplay() {
    if (!currentRunId) return;

    btnApproveScreenplay.disabled = true;
    btnRequestRevision.disabled = true;
    const approvalText = hitlFeedbackInput.value.trim() || 'Approved. Proceed with video production and assembly.';
    const editedScript = collectScreenplayEdits();

    try {
      const res = await fetch(`/api/runs/${currentRunId}/approve`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          approval_text: approvalText,
          screenplay: editedScript,
        }),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Approval failed.');
      }

      hitlPanel.style.display = 'none';
      setSystemStatus('PRODUCING_VIDEO');
      appendLog('Screenplay approved by human director. Rendering begins.', 'User', 'success');
    } catch (e) {
      alert('Approval error: ' + e.message);
      btnApproveScreenplay.disabled = false;
      btnRequestRevision.disabled = false;
    }
  }

  function collectScreenplayEdits() {
    if (!activeScreenplay || !activeScreenplay.length) return null;
    const cloned = JSON.parse(JSON.stringify(activeScreenplay));
    cloned.forEach((part, pIdx) => {
      (part.subscenes || []).forEach((sub, sIdx) => {
        const input = document.getElementById(`narr-input-${pIdx}-${sIdx}`);
        if (input) {
          sub.narration = input.value.trim();
        }
      });
    });
    return cloned;
  }

  async function handleCancelRun() {
    if (!currentRunId) return;
    if (!confirm('Are you sure you want to halt this production run?')) return;

    try {
      await fetch(`/api/runs/${currentRunId}/cancel`, { method: 'POST' });
      hitlPanel.style.display = 'none';
      setSystemStatus('CANCELLED');
    } catch (e) {
      console.error(e);
    }
  }

  // -------------------------------------------------------------------------
  // Server-Sent Events (SSE) Stream
  // -------------------------------------------------------------------------
  function connectEventStream(runId) {
    if (eventSource) {
      eventSource.close();
    }

    eventSource = new EventSource(`/api/runs/${runId}/stream`);

    eventSource.addEventListener('init', (e) => {
      const data = JSON.parse(e.data);
      currentRunState = data;
      if (data.status) setSystemStatus(data.status);
      if (data.cost_metrics) updateBudgetDisplay(data.cost_metrics);
      if (data.cost_summary) updateBudgetDisplay(data.cost_summary);
      if (data.parts_status) renderAllPartsStatus(data.parts_status, data.effective_total_parts || data.requested_parts);
    });

    eventSource.addEventListener('log', (e) => {
      const entry = JSON.parse(e.data);
      if (entry.cost_metrics) updateBudgetDisplay(entry.cost_metrics);
      appendLog(entry.text, entry.author, entry.level, entry.time_str);
    });

    eventSource.addEventListener('hitl_gate', (e) => {
      const data = JSON.parse(e.data);
      if (data.cost_metrics) updateBudgetDisplay(data.cost_metrics);
      showHitlReviewGate(data);
    });

    eventSource.addEventListener('new_asset', (e) => {
      const asset = JSON.parse(e.data);
      if (asset.cost_metrics) updateBudgetDisplay(asset.cost_metrics);
      handleNewAsset(asset);
    });

    eventSource.addEventListener('live_scene_update', (e) => {
      const update = JSON.parse(e.data);
      if (update.cost_metrics) updateBudgetDisplay(update.cost_metrics);
      updateLiveSpotlight(update);
    });

    eventSource.addEventListener('agy_conversation_started', (e) => {
      const info = JSON.parse(e.data);
      if (metaAgyConv && info.conversation_id) {
        metaAgyConv.style.display = 'inline-flex';
        metaAgyConv.textContent = `⚡ AGY: ${info.conversation_id.slice(0, 8)}`;
        metaAgyConv.title = info.conversation_link || info.conversation_id;
      }
      appendLog(`Antigravity conversation active: ${info.conversation_id}`, 'AGYBridge', 'success');
    });

    eventSource.addEventListener('agy_state_update', (e) => {
      const info = JSON.parse(e.data);
      if (metaAgyConv && info.conversation_id) {
        metaAgyConv.style.display = 'inline-flex';
        const stateLabel = (info.run_state || '').replace('RUN_STATE_', '') || 'ACTIVE';
        metaAgyConv.textContent = `⚡ AGY (${stateLabel}): ${info.conversation_id.slice(0, 8)}`;
      }
    });

    eventSource.addEventListener('part_completed', (e) => {
      const data = JSON.parse(e.data);
      if (data.cost_metrics) updateBudgetDisplay(data.cost_metrics);
      handlePartCompleted(data.part_number, data.total_parts, data.part_summary);
    });

    eventSource.addEventListener('master_movie_ready', (e) => {
      const asset = JSON.parse(e.data);
      if (asset.cost_metrics) updateBudgetDisplay(asset.cost_metrics);
      showMasterMovieShowcase(asset);
    });

    eventSource.addEventListener('status_change', (e) => {
      const data = JSON.parse(e.data);
      setSystemStatus(data.status);
      if (data.cost_report) updateBudgetDisplay(data.cost_report);
      else if (data.cost_metrics) updateBudgetDisplay(data.cost_metrics);
      if (data.cost_summary) updateBudgetDisplay(data.cost_summary);
    });

    eventSource.onerror = (e) => {
      console.warn('SSE stream notice:', e);
    };
  }

  // -------------------------------------------------------------------------
  // HITL Plan Review Gate UI (Clarifying Questions + Local vs Web + Screenplay)
  // -------------------------------------------------------------------------
  function showHitlReviewGate(data) {
    setSystemStatus('AWAITING_APPROVAL');
    hitlPanel.style.display = 'block';
    btnApproveScreenplay.disabled = false;
    btnRequestRevision.disabled = false;

    const roundNum = data.revision_round || 1;
    if (hitlRevisionBadge) {
      hitlRevisionBadge.textContent = roundNum <= 1 ? 'Draft v1' : `Revision #${roundNum}`;
    }

    if (data.prompt_message) {
      hitlPromptText.textContent = data.prompt_message;
    }

    // 1. Clarifying Questions
    activeClarifyingQuestions = data.clarifying_questions || [];
    if (activeClarifyingQuestions.length > 0) {
      clarifyingSection.style.display = 'block';
      clarifyingList.innerHTML = '';
      activeClarifyingQuestions.forEach((q, idx) => {
        const qId = q.id || `q_${idx + 1}`;
        const item = document.createElement('div');
        item.className = 'question-item';
        item.innerHTML = `
          <div class="question-label">${idx + 1}. ${escapeHtml(q.question)}</div>
          <input type="text" class="text-input" data-question-id="${escapeHtml(qId)}" value="${escapeHtml(q.default || '')}" placeholder="Type your answer...">
        `;
        clarifyingList.appendChild(item);
      });
    } else {
      clarifyingSection.style.display = 'none';
      clarifyingList.innerHTML = '';
    }

    // 2. Local vs Web Asset Plan
    const plan = data.asset_plan || { local_assets: [], web_references: [] };
    const localItems = plan.local_assets || [];
    const webItems = plan.web_references || [];
    if (localItems.length > 0 || webItems.length > 0) {
      assetPlanSection.style.display = 'block';
      assetPlanCounts.textContent = `${localItems.length} Local • ${webItems.length} Web`;
      assetPlanLocal.innerHTML = localItems.length
        ? localItems.map(a => `<span class="plan-pill plan-pill-local">📁 ${escapeHtml(a.name || a.path)} <small>(${escapeHtml(a.modality || 'asset')})</small></span>`).join('')
        : '<span style="font-size: 0.75rem; color: var(--text-dim);">No local assets attached</span>';
      assetPlanWeb.innerHTML = webItems.length
        ? webItems.map(w => `<span class="plan-pill plan-pill-web">🌐 P${w.part_number || '?'}: ${escapeHtml(w.query)}</span>`).join('')
        : '<span style="font-size: 0.75rem; color: var(--text-dim);">No web reference searches planned</span>';
    } else {
      assetPlanSection.style.display = 'none';
    }

    // 3. Structured Screenplay Overview
    screenplayContainer.innerHTML = '';
    activeScreenplay = data.screenplay || [];

    if (!activeScreenplay.length) {
      screenplayContainer.innerHTML = '<div style="color: var(--text-dim); padding: 1rem;">No screenplay parts found in state.</div>';
      return;
    }

    activeScreenplay.forEach((part, pIdx) => {
      const partCard = document.createElement('div');
      partCard.className = 'part-card';

      const queries = (part.search_queries || []).map(q =>
        `<span class="badge badge-idle" style="font-size: 0.7rem; margin-right: 0.3rem;">🌐 ${escapeHtml(q)}</span>`
      ).join('');
      const localRefs = (part.local_asset_refs || []).map(r =>
        `<span class="badge badge-completed" style="font-size: 0.7rem; margin-right: 0.3rem;">📁 ${escapeHtml(r)}</span>`
      ).join('');

      let subscenesHtml = '';
      (part.subscenes || []).forEach((sub, sIdx) => {
        const veoBadge = sub.is_veo_candidate ? '<span class="veo-tag">✨ AI Motion Clip</span>' : '';
        subscenesHtml += `
          <div class="subscene-row">
            <span class="subscene-badge">${part.part_number}.${sub.subscene_number}</span>
            <div style="flex: 1;">
              <input type="text" id="narr-input-${pIdx}-${sIdx}" class="editable-narration" value="${escapeHtml(sub.narration)}" title="Click to tweak narration before approving" />
              <div class="subscene-visual">Visual: ${escapeHtml(sub.visual_description)}</div>
            </div>
            <div>${veoBadge}</div>
          </div>
        `;
      });

      partCard.innerHTML = `
        <div class="part-card-title">Part ${part.part_number}: ${escapeHtml(part.title || '')}</div>
        <div class="part-card-synopsis">${escapeHtml(part.synopsis || '')}</div>
        ${(queries || localRefs) ? `<div style="margin-bottom: 0.6rem;">${localRefs}${queries}</div>` : ''}
        <div class="subscenes-list">${subscenesHtml}</div>
      `;

      screenplayContainer.appendChild(partCard);
    });

    hitlPanel.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }

  // -------------------------------------------------------------------------
  // Episodic Parts & Live Spotlight
  // -------------------------------------------------------------------------
  function renderAllPartsStatus(partsStatusDict, totalParts) {
    if (!partsStatusDict || !Object.keys(partsStatusDict).length) return;
    partsSection.style.display = 'block';

    partsCardsContainer.innerHTML = '';
    const partNums = Object.keys(partsStatusDict).map(Number).sort((a, b) => a - b);
    const denom = totalParts || partNums.length;
    partsOverallBadge.textContent = `${partNums.length} / ${denom} Parts Completed`;
    partsOverallBadge.className = 'badge badge-completed';

    partNums.forEach(pNum => renderPartCard(pNum, denom, partsStatusDict[pNum]));
  }

  function handlePartCompleted(partNum, totalParts, partSummary) {
    partsSection.style.display = 'block';
    const denom = totalParts || partNum;
    partsOverallBadge.textContent = `${partNum} / ${denom} Parts Completed`;
    partsOverallBadge.className = 'badge badge-completed';

    renderPartCard(partNum, denom, partSummary);
    appendLog(`Part #${partNum} Intermediate Outputs verified on disk: ${partSummary.summary}`, 'Director', 'success');
  }

  function renderPartCard(partNum, totalParts, partSummary) {
    let card = document.getElementById(`part-card-${partNum}`);
    if (!card) {
      card = document.createElement('div');
      card.id = `part-card-${partNum}`;
      card.className = 'part-progress-card part-completed';
      partsCardsContainer.appendChild(card);
    }

    let chipsHtml = '';
    if (partSummary.grid_image && partSummary.grid_image.url) {
      chipsHtml += `
        <div class="intermediate-output-chip" onclick="window.openLightboxImage('${partSummary.grid_image.url}')">
          <img src="${partSummary.grid_image.url}" class="intermediate-thumb-preview" alt="Grid">
          <span>🖼️ 3x2 Comic Grid</span>
        </div>
      `;
    }
    if (partSummary.panels_count > 0) {
      chipsHtml += `
        <div class="intermediate-output-chip" onclick="window.switchTab('grids_panels')">
          <span>🧩 ${partSummary.panels_count} Panels Sliced</span>
        </div>
      `;
    }
    if (partSummary.subscenes_count > 0) {
      chipsHtml += `
        <div class="intermediate-output-chip" onclick="window.switchTab('subscenes')">
          <span>🎥 ${partSummary.subscenes_count} Subscenes Done</span>
        </div>
      `;
    }
    if (partSummary.part_master && partSummary.part_master.url) {
      chipsHtml += `
        <div class="intermediate-output-chip" onclick="window.openLightboxVideo('${partSummary.part_master.url}')">
          <span>🎞️ Part Master (${Number(partSummary.part_master.duration || 0).toFixed(1)}s) ▶</span>
        </div>
      `;
    }

    card.innerHTML = `
      <div class="part-progress-header">
        <div class="part-progress-title"><span>Part ${partNum}: ${escapeHtml(partSummary.title || '')}</span></div>
        <span class="badge badge-completed">✅ Part ${partNum} Complete 100%</span>
      </div>
      <div style="font-size: 0.8rem; color: var(--text-muted);">${escapeHtml(partSummary.summary || '')}</div>
      <div class="intermediate-outputs-row">
        <span style="font-size: 0.72rem; color: var(--text-dim); text-transform: uppercase;">Intermediate Outputs:</span>
        ${chipsHtml}
      </div>
    `;
  }

  function updateLiveSpotlight(update) {
    const asset = update.asset;
    if (!asset || !asset.url) return;

    liveOverlayPill.style.display = 'flex';
    const isImage = (update.media_type === 'image') ||
      ['grid', 'panel', 'reference'].includes(asset.category) ||
      /\.(png|jpg|jpeg|webp)$/i.test(asset.filename || '');

    if (isImage) {
      liveVideoPlayer.pause();
      liveVideoPlayer.style.display = 'none';
      liveImagePlayer.style.display = 'block';
      liveImagePlayer.src = asset.url;

      if (liveOverlayDot) liveOverlayDot.style.background = 'var(--accent-cyan)';
      liveOverlayText.textContent = asset.label || 'Live Image';
      liveSceneTag.className = 'badge badge-planning';
      liveSceneTag.textContent = asset.label || 'Working Image';
      liveSceneCaption.innerHTML = `<strong>${escapeHtml(asset.label)}</strong> — Visual asset created on disk (${((asset.size_bytes || 0) / 1024).toFixed(1)} KB).`;
    } else {
      liveImagePlayer.style.display = 'none';
      liveVideoPlayer.style.display = 'block';
      if (liveVideoSource.src !== asset.url) {
        liveVideoSource.src = asset.url;
        liveVideoPlayer.load();
        liveVideoPlayer.play().catch(() => {});
      }

      if (liveOverlayDot) liveOverlayDot.style.background = 'var(--accent-rose)';
      liveOverlayText.textContent = asset.label || 'Live Video';
      liveSceneTag.className = 'badge badge-producing';
      liveSceneTag.textContent = asset.label || 'Working Scene';
      liveSceneCaption.innerHTML = `<strong>${escapeHtml(asset.label)}</strong> — Native 720p H.264 video rendered &amp; verified on disk.`;
    }
  }

  function showMasterMovieShowcase(asset) {
    masterEmpty.style.display = 'none';
    masterShowcase.style.display = 'block';
    finalMasterSource.src = asset.url;
    finalMasterPlayer.load();
    btnDownloadMaster.href = asset.url;
    btnDownloadMaster.setAttribute('download', asset.filename || 'movie_master.mp4');
    masterMeta.textContent = `File: ${asset.filename} | Native 1280x720 H.264`;
    setActiveTab('final_movie');
  }

  // -------------------------------------------------------------------------
  // Translation Tab Workflow
  // -------------------------------------------------------------------------
  async function populateTranslationRunOptions() {
    if (!translateRunSelect) return;
    try {
      const res = await fetch('/api/history');
      if (!res.ok) return;
      const folders = await res.json();
      const prevVal = translateRunSelect.value;

      translateRunSelect.innerHTML = '<option value="">-- Select a run or use video path below --</option>';
      (folders || []).forEach(f => {
        if (!f.has_final_movie && !f.has_clean_master) return;
        const opt = document.createElement('option');
        opt.value = f.folder_name;
        const tags = [];
        if (f.has_clean_master) tags.push('Clean Master');
        if (f.has_transcript) tags.push('0-Retranscribe Ready');
        opt.textContent = `${f.folder_name}${tags.length ? ' [' + tags.join(', ') + ']' : ''}`;
        translateRunSelect.appendChild(opt);
      });
      if (prevVal) translateRunSelect.value = prevVal;
    } catch (e) {
      console.warn('Could not load runs for translation:', e);
    }
  }

  function openTranslateForFolder(folderName) {
    historyModal.style.display = 'none';
    setActiveTab('translate');
    populateTranslationRunOptions().then(() => {
      if (folderName && translateRunSelect) {
        translateRunSelect.value = folderName;
      }
    });
  }

  async function handleTranslateVideo() {
    const selectedFolder = translateRunSelect.value.trim();
    const manualPath = translateVideoPath.value.trim();
    const targetLang = translateLanguageInput.value.trim();
    const voiceName = translateVoiceInput.value.trim();
    const burnSubs = Boolean(translateBurnSubtitles.checked);

    if (!selectedFolder && !manualPath) {
      alert('Select an existing run folder or specify a video path to translate.');
      return;
    }
    if (!targetLang) {
      alert('Please specify a target language (e.g. Hindi, Marathi, Spanish).');
      translateLanguageInput.focus();
      return;
    }

    btnStartTranslate.disabled = true;
    translateStatusMsg.textContent = `Starting translation to ${targetLang}...`;
    translateResultBox.style.display = 'none';

    try {
      const res = await fetch('/api/translate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          folder_name: selectedFolder || null,
          video_path: manualPath || null,
          target_language: targetLang,
          voice_name: voiceName || null,
          burn_subtitles: burnSubs,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Translation failed.');

      const reuseBadge = data.reused_transcript ? ' (Reused transcript.json — 0 re-transcription!)' : '';
      translateStatusMsg.textContent = `Job ${data.job_id} queued${reuseBadge}`;
      appendLog(`Translation started (${data.job_id}) -> ${targetLang}${reuseBadge}`, 'Translator', 'info');

      pollTranslationJob(data.job_id);
    } catch (e) {
      translateStatusMsg.textContent = `Error: ${e.message}`;
      btnStartTranslate.disabled = false;
    }
  }

  async function pollTranslationJob(jobId) {
    for (let attempt = 0; attempt < 180; attempt++) {
      try {
        const res = await fetch(`/api/translate/${jobId}`);
        if (!res.ok) break;
        const job = await res.json();

        if (job.status === 'COMPLETED' || job.status === 'FAILED') {
          renderTranslationResult(job);
          btnStartTranslate.disabled = false;
          return;
        }
        translateStatusMsg.textContent = `Translating to ${job.target_language}... (${job.status})`;
      } catch (e) {
        console.warn('Translation poll error:', e);
      }
      await new Promise(r => setTimeout(r, 1500));
    }
    btnStartTranslate.disabled = false;
  }

  function renderTranslationResult(job) {
    translateResultBox.style.display = 'block';
    if (job.status === 'FAILED') {
      translateStatusMsg.textContent = 'Translation failed.';
      translateResultBox.innerHTML = `
        <div style="color: var(--accent-rose); font-weight: 600;">❌ Translation Failed (${escapeHtml(job.target_language)})</div>
        <div style="font-size: 0.8rem; color: var(--text-muted); margin-top: 0.35rem;">${escapeHtml(job.error || 'Unknown error')}</div>
      `;
      return;
    }

    translateStatusMsg.textContent = `Translation to ${job.target_language} completed!`;
    const videoHtml = job.output_video_url
      ? `<video src="${job.output_video_url}" controls playsinline style="width: 100%; max-height: 360px; border-radius: 6px; margin-top: 0.75rem; background: #000;"></video>`
      : '';
    const dlVideo = job.output_video_url
      ? `<a class="btn-secondary" href="${job.output_video_url}" download>⬇️ Download Video</a>`
      : '';
    const dlSrt = job.subtitles_url
      ? `<a class="btn-secondary" href="${job.subtitles_url}" download>⬇️ Download Subtitles (.srt)</a>`
      : '';

    translateResultBox.innerHTML = `
      <div style="display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 0.5rem;">
        <div>
          <strong style="color: var(--accent-emerald);">✅ Translated to ${escapeHtml(job.target_language)}</strong>
          ${job.reused_transcript ? '<span class="badge badge-completed" style="margin-left: 0.5rem;">0 Re-Transcription Calls</span>' : ''}
        </div>
        <div style="display: flex; gap: 0.5rem;">${dlVideo}${dlSrt}</div>
      </div>
      ${job.notes ? `<div style="font-size: 0.78rem; color: var(--text-muted); margin-top: 0.4rem;">${escapeHtml(job.notes)}</div>` : ''}
      ${videoHtml}
    `;
  }

  // -------------------------------------------------------------------------
  // Itemized Cost Breakdown Drawer
  // -------------------------------------------------------------------------
  function openCostDrawer(targetId) {
    costDrawerOverlay.style.display = 'flex';
    if (targetId) {
      inspectedCostTarget = targetId;
      loadCostBreakdown(targetId);
    } else {
      costDrawerSubtitle.textContent = 'No active run selected';
      costDrawerBody.innerHTML = '<div style="color: var(--text-dim); padding: 1rem;">Start a production run or inspect a past run to view its itemized cost report.</div>';
    }
  }

  async function loadCostBreakdown(targetId) {
    if (!targetId) return;
    costDrawerSubtitle.textContent = `Target: ${targetId}`;
    costDrawerBody.innerHTML = '<div style="color: var(--text-dim); padding: 1rem;">Loading itemized cost breakdown...</div>';

    try {
      const res = await fetch(`/api/runs/${encodeURIComponent(targetId)}/cost`);
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Could not load cost breakdown.');
      renderCostDrawer(data);
      updateBudgetDisplay(data);
    } catch (e) {
      costDrawerBody.innerHTML = `<div style="color: var(--accent-rose); padding: 1rem;">${escapeHtml(e.message)}</div>`;
    }
  }

  function renderCostDrawer(report) {
    const totalUsd = Number(report.total_usd || 0);
    const usdMin = Number(report.usd_per_minute || 0);
    const durSec = Number(report.video_duration_seconds || 0);

    const modalityRows = Object.entries(report.by_modality || {}).map(([mod, val]) => {
      const cost = typeof val === 'object' ? Number(val.cost_usd || val.usd || 0) : Number(val || 0);
      const detail = typeof val === 'object' ? formatModalityDetail(val) : '-';
      return `<tr><td>${escapeHtml(mod)}</td><td>${escapeHtml(detail)}</td><td class="num">$${cost.toFixed(4)}</td></tr>`;
    }).join('');

    const agentRows = Object.entries(report.by_agent || {}).map(([ag, val]) => {
      const cost = typeof val === 'object' ? Number(val.cost_usd || val.usd || 0) : Number(val || 0);
      return `<tr><td>${escapeHtml(ag)}</td><td class="num">$${cost.toFixed(4)}</td></tr>`;
    }).join('');

    const sceneRows = Object.entries(report.by_scene || {}).map(([sc, val]) => {
      const cost = typeof val === 'object' ? Number(val.cost_usd || val.usd || 0) : Number(val || 0);
      return `<tr><td>${escapeHtml(sc)}</td><td class="num">$${cost.toFixed(4)}</td></tr>`;
    }).join('');

    costDrawerBody.innerHTML = `
      <div class="cost-kpi-grid">
        <div class="cost-kpi">
          <div class="cost-kpi-label">Total USD</div>
          <div class="cost-kpi-val">$${totalUsd.toFixed(4)}</div>
        </div>
        <div class="cost-kpi">
          <div class="cost-kpi-label">USD / Min</div>
          <div class="cost-kpi-val" style="color: var(--accent-cyan);">$${usdMin.toFixed(3)}</div>
        </div>
        <div class="cost-kpi">
          <div class="cost-kpi-label">Duration</div>
          <div class="cost-kpi-val" style="color: var(--text-main);">${durSec.toFixed(1)}s</div>
        </div>
      </div>

      <div style="font-size: 0.74rem; color: var(--text-dim);">
        Source: <code>${escapeHtml(report.source || 'live')}</code> &bull; Pricing: <code>${escapeHtml(report.pricing_source || 'snapshot')}</code>
      </div>

      <div>
        <div class="cost-section-title">By Modality</div>
        <table class="cost-table">
          <thead><tr><th>Modality</th><th>Usage</th><th class="num">USD</th></tr></thead>
          <tbody>${modalityRows || '<tr><td colspan="3" style="color: var(--text-dim);">No modality charges recorded yet.</td></tr>'}</tbody>
        </table>
      </div>

      <div>
        <div class="cost-section-title">By Agent</div>
        <table class="cost-table">
          <thead><tr><th>Agent</th><th class="num">USD</th></tr></thead>
          <tbody>${agentRows || '<tr><td colspan="2" style="color: var(--text-dim);">No agent breakdown yet.</td></tr>'}</tbody>
        </table>
      </div>

      <div>
        <div class="cost-section-title">By Scene / Part</div>
        <table class="cost-table">
          <thead><tr><th>Scene</th><th class="num">USD</th></tr></thead>
          <tbody>${sceneRows || '<tr><td colspan="2" style="color: var(--text-dim);">No per-scene breakdown yet.</td></tr>'}</tbody>
        </table>
      </div>
    `;
  }

  function formatModalityDetail(obj) {
    const bits = [];
    const tokens = obj.total_tokens || ((obj.prompt_tokens || 0) + (obj.output_tokens || 0));
    if (tokens) bits.push(`${Number(tokens).toLocaleString()} tok`);
    if (obj.thoughts_tokens) bits.push(`${Number(obj.thoughts_tokens).toLocaleString()} thoughts`);
    if (obj.images || obj.count) bits.push(`${obj.images || obj.count} calls`);
    if (obj.tts_seconds) bits.push(`${obj.tts_seconds}s TTS`);
    if (obj.transcribe_seconds) bits.push(`${obj.transcribe_seconds}s transcribe`);
    if (obj.video_seconds) bits.push(`${obj.video_seconds}s video`);
    if (obj.sam3_gpu_seconds) bits.push(`${obj.sam3_gpu_seconds}s GPU`);
    if (obj.bgm_tracks) bits.push(`${obj.bgm_tracks} tracks`);
    if (obj.seconds) bits.push(`${obj.seconds}s`);
    if (obj.grounding_queries || obj.queries) bits.push(`${obj.grounding_queries || obj.queries} queries`);
    return bits.join(', ') || '-';
  }

  // -------------------------------------------------------------------------
  // Assets & Gallery Manager
  // -------------------------------------------------------------------------
  let assetCounters = {
    reference: 0,
    grid: 0,
    panel: 0,
    subscene: 0,
    part_master: 0,
    master_movie: 0,
    total: 0,
  };

  function handleNewAsset(asset) {
    assetCounters.total++;
    metaAssetCount.textContent = `${assetCounters.total} Assets`;

    const cat = asset.category || 'other';
    if (assetCounters[cat] !== undefined) assetCounters[cat]++;

    badgeMaster.textContent = assetCounters.master_movie;
    badgeParts.textContent = assetCounters.part_master;
    badgeSubscenes.textContent = assetCounters.subscene;
    badgePanels.textContent = assetCounters.panel + assetCounters.grid;
    badgeRefs.textContent = assetCounters.reference;
    badgeDump.textContent = assetCounters.total;

    if (cat === 'master_movie') {
      showMasterMovieShowcase(asset);
    } else if (cat === 'part_master') {
      renderPartMasterCard(asset);
    } else if (cat === 'subscene') {
      renderSubsceneCard(asset);
    } else if (cat === 'grid' || cat === 'panel') {
      renderGridPanelCard(asset);
    } else if (cat === 'reference') {
      renderReferenceCard(asset);
    }

    renderDumpEntry(asset);
  }

  function renderPartMasterCard(asset) {
    if (partMastersGrid.querySelector('.empty-notice') || assetCounters.part_master === 1) {
      partMastersGrid.innerHTML = '';
    }
    const card = document.createElement('div');
    card.className = 'asset-card';
    card.innerHTML = `
      <video class="asset-thumb" src="${asset.url}" controls playsinline preload="metadata"></video>
      <div class="asset-meta">
        <div class="asset-title">${escapeHtml(asset.label || asset.filename)}</div>
        <div class="asset-sub">Part Master &bull; 720p</div>
      </div>
    `;
    partMastersGrid.prepend(card);
  }

  function renderSubsceneCard(asset) {
    if (subscenesGrid.querySelector('.empty-notice') || assetCounters.subscene === 1) {
      subscenesGrid.innerHTML = '';
    }
    const card = document.createElement('div');
    card.className = 'asset-card';
    card.innerHTML = `
      <video class="asset-thumb" src="${asset.url}" controls playsinline preload="metadata"></video>
      <div class="asset-meta">
        <div class="asset-title">${escapeHtml(asset.label || asset.filename)}</div>
        <div class="asset-sub">720p Working Scene</div>
      </div>
    `;
    subscenesGrid.prepend(card);
  }

  function renderGridPanelCard(asset) {
    if (gridsPanelsGrid.querySelector('.empty-notice') || (assetCounters.panel + assetCounters.grid) === 1) {
      gridsPanelsGrid.innerHTML = '';
    }
    const card = document.createElement('div');
    card.className = 'asset-card';
    card.innerHTML = `
      <img class="asset-thumb" src="${asset.url}" alt="${escapeHtml(asset.label)}" loading="lazy">
      <div class="asset-meta">
        <div class="asset-title">${escapeHtml(asset.label)}</div>
        <div class="asset-sub">${escapeHtml(asset.filename)}</div>
      </div>
    `;
    card.querySelector('img').addEventListener('click', () => {
      openLightbox(`<img src="${asset.url}" style="max-width: 100%; border-radius: 8px;">`);
    });
    gridsPanelsGrid.prepend(card);
  }

  function renderReferenceCard(asset) {
    if (referencesGrid.querySelector('.empty-notice') || assetCounters.reference === 1) {
      referencesGrid.innerHTML = '';
    }
    const card = document.createElement('div');
    card.className = 'asset-card';
    card.innerHTML = `
      <img class="asset-thumb" src="${asset.url}" alt="${escapeHtml(asset.label)}" loading="lazy">
      <div class="asset-meta">
        <div class="asset-title">${escapeHtml(asset.label)}</div>
        <div class="asset-sub">Visual Reference</div>
      </div>
    `;
    card.querySelector('img').addEventListener('click', () => {
      openLightbox(`<img src="${asset.url}" style="max-width: 100%; max-height: 80vh; border-radius: 8px;">`);
    });
    referencesGrid.prepend(card);
  }

  function renderDumpEntry(asset) {
    if (folderDumpList.querySelector('.empty-notice') || assetCounters.total === 1) {
      folderDumpList.innerHTML = '';
    }
    const item = document.createElement('div');
    item.style.display = 'flex';
    item.style.justifyContent = 'space-between';
    item.style.padding = '0.35rem 0.6rem';
    item.style.background = 'var(--bg-secondary)';
    item.style.borderRadius = '4px';

    const sizeKb = ((asset.size_bytes || 0) / 1024).toFixed(1);
    item.innerHTML = `
      <div>
        <a href="${asset.url}" target="_blank" style="color: var(--accent-cyan); text-decoration: none;">📄 ${escapeHtml(asset.filename)}</a>
        <span style="color: var(--text-dim); margin-left: 0.5rem;">[${escapeHtml(asset.category)}]</span>
      </div>
      <div style="color: var(--text-dim);">${sizeKb} KB</div>
    `;
    folderDumpList.prepend(item);
  }

  function openLightbox(html) {
    lightboxBody.innerHTML = html;
    lightboxModal.style.display = 'flex';
  }

  window.openLightboxImage = function (url) {
    openLightbox(`<img src="${url}" style="max-width: 100%; max-height: 80vh; border-radius: 8px;">`);
  };

  window.openLightboxVideo = function (url) {
    openLightbox(`<video src="${url}" controls autoplay playsinline style="max-width: 100%; max-height: 80vh; border-radius: 8px;"></video>`);
  };

  window.switchTab = function (tabName) {
    setActiveTab(tabName);
  };

  // -------------------------------------------------------------------------
  // Past Runs / Read-Only History Modal
  // -------------------------------------------------------------------------
  async function openHistoryModal() {
    historyModal.style.display = 'flex';
    historyDetailPanel.style.display = 'none';
    historyFoldersList.innerHTML = '<div style="color: var(--text-dim); padding: 1rem;">Loading past runs...</div>';

    try {
      const res = await fetch('/api/history');
      if (!res.ok) throw new Error('Failed to load past runs.');
      const data = await res.json();

      if (!data || !data.length) {
        historyFoldersList.innerHTML = '<div style="color: var(--text-dim); padding: 1rem;">No past runs found in output/ folder.</div>';
        return;
      }

      historyFoldersList.innerHTML = '';
      data.forEach(item => {
        const card = document.createElement('div');
        card.style.cssText = 'background: var(--bg-tertiary); border: 1px solid var(--border-color); border-radius: 8px; padding: 0.75rem 1rem; display: flex; justify-content: space-between; align-items: center; gap: 0.75rem; flex-wrap: wrap;';

        const costPill = item.total_cost_usd !== null && item.total_cost_usd !== undefined
          ? `<span class="badge badge-idle">$${Number(item.total_cost_usd).toFixed(3)}</span>`
          : '';
        const finalBadge = item.has_final_movie ? '<span class="badge badge-completed">🎬 Ready</span>' : '';
        const playBtn = item.final_movie_url
          ? `<a href="${item.final_movie_url}" target="_blank" class="btn-secondary" style="font-size: 0.75rem;">▶ Watch</a>`
          : '';

        card.innerHTML = `
          <div>
            <div style="font-weight: 600; color: var(--text-main); font-family: var(--font-mono); font-size: 0.82rem;">${escapeHtml(item.folder_name)}</div>
            <div style="font-size: 0.72rem; color: var(--text-dim); margin-top: 0.2rem;">
              ${item.total_files} files &bull; ${item.parts_count} Part Masters &bull; ${item.grid_count} Grids
              ${item.has_transcript ? ' &bull; 📝 Transcript' : ''}
            </div>
          </div>
          <div style="display: flex; gap: 0.45rem; align-items: center; flex-wrap: wrap;">
            ${costPill}
            ${finalBadge}
            <button type="button" class="btn-secondary btn-inspect-hist" style="font-size: 0.75rem;">🔍 Inspect</button>
            <button type="button" class="btn-secondary btn-cost-hist" style="font-size: 0.75rem;">💰 Cost</button>
            <button type="button" class="btn-secondary btn-tr-hist" style="font-size: 0.75rem;">🌐 Translate</button>
            ${playBtn}
          </div>
        `;

        card.querySelector('.btn-inspect-hist').addEventListener('click', () => inspectHistoryFolder(item.folder_name));
        card.querySelector('.btn-cost-hist').addEventListener('click', () => {
          historyModal.style.display = 'none';
          openCostDrawer(item.folder_name);
        });
        card.querySelector('.btn-tr-hist').addEventListener('click', () => openTranslateForFolder(item.folder_name));

        historyFoldersList.appendChild(card);
      });
    } catch (e) {
      historyFoldersList.innerHTML = `<div style="color: var(--accent-rose); padding: 1rem;">${escapeHtml(e.message)}</div>`;
    }
  }

  async function inspectHistoryFolder(folderName) {
    historyDetailPanel.style.display = 'block';
    historyDetailPanel.innerHTML = '<div style="color: var(--text-dim);">Loading folder details (read-only)...</div>';
    try {
      const res = await fetch(`/api/history/${encodeURIComponent(folderName)}`);
      const detail = await res.json();
      if (!res.ok) throw new Error(detail.detail || 'Could not inspect folder.');

      const assetItems = (detail.assets || []).slice(0, 25).map(a =>
        `<div style="display:flex; justify-content:space-between; font-size:0.75rem; padding:0.25rem 0; border-bottom:1px solid var(--border-color);">
          <a href="${a.url}" target="_blank" style="color:var(--accent-cyan); text-decoration:none;">${escapeHtml(a.filename)}</a>
          <span style="color:var(--text-dim);">${escapeHtml(a.category)} &bull; ${((a.size_bytes || 0) / 1024).toFixed(1)} KB</span>
        </div>`
      ).join('');

      historyDetailPanel.innerHTML = `
        <h3 style="font-size: 0.95rem; margin-bottom: 0.5rem;">📁 ${escapeHtml(detail.folder_name)} (${detail.total_files} files)</h3>
        <div style="font-size: 0.78rem; color: var(--text-muted); margin-bottom: 0.6rem;">
          Clean Master: <strong>${detail.has_clean_master ? 'Yes' : 'No'}</strong> &bull;
          Transcript: <strong>${detail.has_transcript ? 'Yes' : 'No'}</strong> &bull;
          Languages: <strong>${(detail.languages_available || []).join(', ') || 'default'}</strong>
        </div>
        <div>${assetItems || '<div style="color:var(--text-dim);">No files.</div>'}</div>
      `;
    } catch (e) {
      historyDetailPanel.innerHTML = `<div style="color: var(--accent-rose);">${escapeHtml(e.message)}</div>`;
    }
  }

  // -------------------------------------------------------------------------
  // Terminal Logs & Budget Helpers
  // -------------------------------------------------------------------------
  function appendLog(text, author = 'Director', level = 'info', timeStr = null) {
    const time = timeStr || (new Date()).toLocaleTimeString();
    const div = document.createElement('div');
    div.className = `log-line log-level-${level}`;
    div.innerHTML = `
      <span class="log-time">[${time}]</span>
      <span class="log-author">[${escapeHtml(author)}]</span>
      <span class="log-text">${escapeHtml(text)}</span>
    `;
    terminalLogs.appendChild(div);
    terminalLogs.scrollTop = terminalLogs.scrollHeight;
  }

  function updateBudgetDisplay(data) {
    if (!data) return;
    if (typeof data === 'object') {
      const llm = data.by_modality && (data.by_modality.llm || data.by_modality.llm_tokens);
      const imgs = data.by_modality && (data.by_modality.image || data.by_modality.images);
      const totals = data.totals || {};

      if (data.total_tokens !== undefined) {
        budgetTokens.textContent = `${Number(data.total_tokens).toLocaleString()} tokens`;
      } else if (totals.total_tokens !== undefined) {
        budgetTokens.textContent = `${Number(totals.total_tokens).toLocaleString()} tokens`;
      } else if (llm && (llm.total_tokens || llm.prompt_tokens)) {
        const tokSum = llm.total_tokens || ((llm.prompt_tokens || 0) + (llm.output_tokens || 0));
        budgetTokens.textContent = `${Number(tokSum).toLocaleString()} tokens`;
      }

      if (data.images_generated !== undefined) {
        budgetImages.textContent = `${data.images_generated} calls`;
      } else if (totals.images_generated !== undefined) {
        budgetImages.textContent = `${totals.images_generated} calls`;
      } else if (imgs && (imgs.images !== undefined || imgs.count !== undefined)) {
        const imgCount = imgs.images !== undefined ? imgs.images : imgs.count;
        budgetImages.textContent = `${imgCount} calls ($${Number(imgs.cost_usd || 0).toFixed(2)})`;
      }

      if (data.usd_per_minute !== undefined && budgetUsdMin) {
        budgetUsdMin.textContent = `$${Number(data.usd_per_minute).toFixed(3)}/min`;
      }

      const totalVal = data.total_usd !== undefined ? data.total_usd : data.estimated_cost_usd;
      if (totalVal !== undefined) {
        budgetTotal.textContent = `$${parseFloat(totalVal).toFixed(4)}`;
      }
      return;
    }

    const matchTokens = data.match(/Total Tokens:\s*([0-9,]+)/i);
    if (matchTokens) budgetTokens.textContent = `${matchTokens[1]} tokens`;

    const matchImages = data.match(/Images Generated:\s*(\d+)/i);
    if (matchImages) budgetImages.textContent = `${matchImages[1]} calls`;

    const matchTotal = data.match(/(?:ESTIMATED TOTAL COST|Total Estimated Cost):\s*\$([0-9.]+)/i);
    if (matchTotal) {
      budgetTotal.textContent = `$${parseFloat(matchTotal[1]).toFixed(4)}`;
    }
  }

  function resetRunUI() {
    assetCounters = { reference: 0, grid: 0, panel: 0, subscene: 0, part_master: 0, master_movie: 0, total: 0 };
    badgeMaster.textContent = '0';
    badgeParts.textContent = '0';
    badgeSubscenes.textContent = '0';
    badgePanels.textContent = '0';
    badgeRefs.textContent = '0';
    badgeDump.textContent = '0';

    partMastersGrid.innerHTML = '<div class="empty-notice" style="grid-column: 1/-1; text-align: center; padding: 2rem; color: var(--text-dim);">No Part masters assembled yet.</div>';
    subscenesGrid.innerHTML = '<div class="empty-notice" style="grid-column: 1/-1; text-align: center; padding: 2rem; color: var(--text-dim);">No working scenes rendered yet.</div>';
    gridsPanelsGrid.innerHTML = '<div class="empty-notice" style="grid-column: 1/-1; text-align: center; padding: 2rem; color: var(--text-dim);">No 3x2 comic grids or panel slices generated yet.</div>';
    referencesGrid.innerHTML = '<div class="empty-notice" style="grid-column: 1/-1; text-align: center; padding: 2rem; color: var(--text-dim);">No portrait references acquired yet.</div>';
    folderDumpList.innerHTML = '<div class="empty-notice" style="color: var(--text-dim); padding: 1rem;">No files in output directory yet.</div>';

    partsCardsContainer.innerHTML = '';
    partsSection.style.display = 'none';
    masterShowcase.style.display = 'none';
    masterEmpty.style.display = 'block';
    hitlPanel.style.display = 'none';
    clarifyingSection.style.display = 'none';
    assetPlanSection.style.display = 'none';

    liveImagePlayer.style.display = 'none';
    liveVideoPlayer.style.display = 'block';
    liveVideoSource.src = '';
  }

  function escapeHtml(str) {
    if (!str) return '';
    return String(str)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#039;');
  }

  document.addEventListener('DOMContentLoaded', init);
})();
