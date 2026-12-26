"""Whiteboard Hand-Drawing Animation Engine for Storyboard AI v2.

Preserves the SAM 3 Disjoint-Set-Union (DSU) mask-merging and hand-overlay
drawing engine while fixing legacy concurrency/CWD bugs:
- Writes ALL temporary and final MP4 files strictly inside the active
  ``RunContext.work_dir`` (or explicit ``output_dir``) with collision-free
  ``uuid8`` filenames — NEVER into the current working directory!
- Supports ``target_duration_sec`` retiming to smoothly adjust drawing speed
  (``object_skip_rate``, ``bg_object_skip_rate``, and ``end_duration_sec``) when
  script or narration audio is locked (``script_editable=False``).
- Executes clean native single-pass drawing whenever SAM 3 segmentation is
  ``None``, disabled, or unavailable — with ZERO brittle OpenCV contour hacks.
"""

from __future__ import annotations

import base64
import json
import logging
import math
import os
import shutil
import subprocess
import tempfile
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from core.run_context import RunContext, get_current_run_context
from . import utils

logger = logging.getLogger(__name__)


@dataclass
class DrawAnimationResult:
    """Structured result returned by ``animate_panel_drawing``."""

    video_path: Optional[str]
    mode: str  # "sam_segmented" | "single_pass" | "error"
    frame_rate: int
    frame_count: int
    duration_sec: float
    draw_style: str = "ink_stroke"
    merged_group_count: int = 0
    effective_object_skip_rate: int = 12
    effective_bg_skip_rate: int = 20
    effective_end_duration_sec: float = 2.0
    error: Optional[str] = None


DEFAULT_DRAW_FPS = 24
DEFAULT_DRAW_STYLE = "ink_stroke"


def euc_dist(arr1: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Calculates Euclidean distance between a set of 2D grid points and ``point``."""
    square_sub = (arr1 - point) ** 2
    return np.sqrt(np.sum(square_sub, axis=1))


def preprocess_image(
    img_path: str,
    resize_wd: int,
    resize_ht: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[int], Optional[int], Optional[np.ndarray]]:
    """Reads an image, resizes it, and builds a binary adaptive threshold ink mask."""
    img = cv2.imread(img_path)
    if img is None:
        return None, None, None, None, None
    img_ht, img_wd = img.shape[0], img.shape[1]
    img = cv2.resize(img, (resize_wd, resize_ht))
    img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img_thresh = cv2.adaptiveThreshold(
        img_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
    )
    return img, img_thresh, img_ht, img_wd, img_gray


def preprocess_hand_image(
    hand_path: str,
    hand_mask_path: str,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], Optional[int], Optional[int]]:
    """Crops the drawing-hand asset to its visible mask and prepares blend masks."""
    hand = cv2.imread(hand_path)
    hand_mask = cv2.imread(hand_mask_path, cv2.IMREAD_GRAYSCALE)
    if hand is None or hand_mask is None:
        return None, None, None, None, None

    indices = np.where(hand_mask == 255)
    if len(indices[0]) == 0:
        return None, None, None, None, None

    coords_x, coords_y = indices[1], indices[0]
    top_left = (int(np.min(coords_x)), int(np.min(coords_y)))
    bottom_right = (int(np.max(coords_x)), int(np.max(coords_y)))

    hand = hand[top_left[1] : bottom_right[1], top_left[0] : bottom_right[0]]
    hand_mask = hand_mask[top_left[1] : bottom_right[1], top_left[0] : bottom_right[0]]
    hand_mask_inv = 255.0 - hand_mask

    hand_mask = hand_mask / 255.0
    hand_mask_inv = hand_mask_inv / 255.0

    hand_bg_ind = np.where(hand_mask == 0)
    hand[hand_bg_ind] = [0, 0, 0]

    hand_ht, hand_wd = hand.shape[0], hand.shape[1]
    return hand, hand_mask, hand_mask_inv, hand_ht, hand_wd


def draw_hand_on_img(
    drawing: np.ndarray,
    hand: np.ndarray,
    drawing_coord_x: int,
    drawing_coord_y: int,
    hand_mask_inv: np.ndarray,
    hand_ht: int,
    hand_wd: int,
    img_ht: int,
    img_wd: int,
) -> np.ndarray:
    """Blends the drawing hand onto the current animation frame with edge clipping."""
    remaining_ht = img_ht - drawing_coord_y
    remaining_wd = img_wd - drawing_coord_x
    crop_hand_ht = min(hand_ht, remaining_ht)
    crop_hand_wd = min(hand_wd, remaining_wd)

    if crop_hand_ht <= 0 or crop_hand_wd <= 0:
        return drawing

    hand_cropped = hand[:crop_hand_ht, :crop_hand_wd]
    hand_mask_inv_cropped = hand_mask_inv[:crop_hand_ht, :crop_hand_wd]

    for channel in range(3):
        region = drawing[
            drawing_coord_y : drawing_coord_y + crop_hand_ht,
            drawing_coord_x : drawing_coord_x + crop_hand_wd,
            channel,
        ]
        drawing[
            drawing_coord_y : drawing_coord_y + crop_hand_ht,
            drawing_coord_x : drawing_coord_x + crop_hand_wd,
            channel,
        ] = (region * hand_mask_inv_cropped).astype(np.uint8)

    drawing[
        drawing_coord_y : drawing_coord_y + crop_hand_ht,
        drawing_coord_x : drawing_coord_x + crop_hand_wd,
    ] += hand_cropped
    return drawing


def _count_ink_grid_blocks(
    img_thresh: np.ndarray,
    resize_ht: int,
    resize_wd: int,
    split_len: int,
    object_mask: Optional[np.ndarray] = None,
    black_pixel_threshold: int = 10,
) -> int:
    """Counts the exact number of grid blocks containing ink pixels for retiming."""
    thresh_copy = img_thresh.copy()
    if object_mask is not None:
        thresh_copy[object_mask == 0] = 255

    n_cuts_v = int(math.ceil(resize_ht / split_len))
    n_cuts_h = int(math.ceil(resize_wd / split_len))
    pad_h = n_cuts_v * split_len - resize_ht
    pad_w = n_cuts_h * split_len - resize_wd
    if pad_h > 0 or pad_w > 0:
        thresh_copy = cv2.copyMakeBorder(
            thresh_copy, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255
        )

    blocks = thresh_copy.reshape(n_cuts_v, split_len, n_cuts_h, split_len)
    has_ink = np.any(blocks < black_pixel_threshold, axis=(1, 3))
    return int(np.sum(has_ink))


def compute_retimed_draw_params(
    img_thresh: np.ndarray,
    resize_ht: int,
    resize_wd: int,
    split_len: int,
    frame_rate: int,
    target_duration_sec: float,
    base_object_skip_rate: int = 12,
    base_bg_skip_rate: int = 20,
    base_end_duration_sec: float = 2.0,
    merged_masks: Optional[Sequence[np.ndarray]] = None,
    background_mask: Optional[np.ndarray] = None,
    bg_split_len: int = 20,
) -> Tuple[int, int, float]:
    """Computes retimed ``(object_skip_rate, bg_skip_rate, end_duration_sec)``.

    Gracefully adapts drawing speed and trailing hold when narration/script duration
    is locked (``script_editable=False``), ensuring the output clip closely matches
    ``target_duration_sec`` without speeding up awkwardly or overrunning.
    """
    eff_target = max(0.6, float(target_duration_sec))
    zero_tail = float(base_end_duration_sec) <= 0.0
    if zero_tail:
        initial_hold = 0.0
        draw_budget_sec = eff_target
    else:
        max_hold = min(float(base_end_duration_sec), eff_target * 0.25)
        initial_hold = (
            max(0.25, min(max_hold, 1.5)) if eff_target >= 1.5 else max(0.15, eff_target * 0.2)
        )
        draw_budget_sec = max(0.35, eff_target - initial_hold)
    target_draw_frames = max(1, int(round(draw_budget_sec * frame_rate)))

    if merged_masks:
        obj_blocks = sum(
            _count_ink_grid_blocks(img_thresh, resize_ht, resize_wd, split_len, object_mask=mask)
            for mask in merged_masks
        )
        bg_blocks = (
            _count_ink_grid_blocks(
                img_thresh, resize_ht, resize_wd, bg_split_len, object_mask=background_mask
            )
            if background_mask is not None
            else 0
        )
        # Preserve relative background-to-object speed ratio while meeting total frame budget
        speed_ratio = max(1.0, float(base_bg_skip_rate) / max(1.0, float(base_object_skip_rate)))
        weighted_blocks = obj_blocks + (bg_blocks / speed_ratio)
        eff_obj_skip = max(1, int(round(weighted_blocks / target_draw_frames)))
        eff_bg_skip = max(1, int(round(eff_obj_skip * speed_ratio)))
        est_draw_frames = (obj_blocks // eff_obj_skip) + (bg_blocks // eff_bg_skip)
    else:
        total_blocks = _count_ink_grid_blocks(
            img_thresh, resize_ht, resize_wd, split_len, object_mask=None
        )
        eff_obj_skip = max(1, int(round(total_blocks / target_draw_frames)))
        eff_bg_skip = max(1, int(round(eff_obj_skip * (base_bg_skip_rate / max(1, base_object_skip_rate)))))
        est_draw_frames = total_blocks // eff_obj_skip

    if zero_tail:
        return eff_obj_skip, eff_bg_skip, 0.0
    est_draw_sec = est_draw_frames / float(max(1, frame_rate))
    remaining_hold_sec = max(0.2, eff_target - est_draw_sec)
    return eff_obj_skip, eff_bg_skip, round(remaining_hold_sec, 3)


def draw_masked_object(
    drawn_frame: np.ndarray,
    img_thresh: np.ndarray,
    img_orig: np.ndarray,
    video_object: Any,
    hand: np.ndarray,
    hand_mask_inv: np.ndarray,
    hand_ht: int,
    hand_wd: int,
    resize_ht: int,
    resize_wd: int,
    split_len: int,
    object_mask: Optional[np.ndarray] = None,
    skip_rate: int = 5,
    black_pixel_threshold: int = 10,
) -> int:
    """Animates drawing a masked semantic group (or entire image) in nearest-neighbor order.

    Returns the number of video frames written during this drawing pass.
    """
    eff_skip_rate = max(1, int(skip_rate))
    img_thresh_copy = img_thresh.copy()
    object_ind = None
    if object_mask is not None:
        object_mask_black_ind = np.where(object_mask == 0)
        object_ind = np.where(object_mask == 255)
        img_thresh_copy[object_mask_black_ind] = 255

    n_cuts_vertical = int(math.ceil(resize_ht / split_len))
    n_cuts_horizontal = int(math.ceil(resize_wd / split_len))

    pad_h = n_cuts_vertical * split_len - resize_ht
    pad_w = n_cuts_horizontal * split_len - resize_wd
    if pad_h > 0 or pad_w > 0:
        img_thresh_copy = cv2.copyMakeBorder(
            img_thresh_copy, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=255
        )

    grid_of_cuts = np.array(np.split(img_thresh_copy, n_cuts_horizontal, axis=-1))
    grid_of_cuts = np.array(np.split(grid_of_cuts, n_cuts_vertical, axis=-2))

    cut_having_black = (grid_of_cuts < black_pixel_threshold) * 1
    cut_having_black = np.sum(np.sum(cut_having_black, axis=-1), axis=-1)
    cut_black_indices = np.array(np.where(cut_having_black > 0)).T

    selected_ind = 0
    counter = 0
    frames_written = 0

    while len(cut_black_indices) > 0:
        selected_ind_val = cut_black_indices[selected_ind].copy()
        range_v_start = int(selected_ind_val[0] * split_len)
        range_v_end = range_v_start + split_len
        range_h_start = int(selected_ind_val[1] * split_len)
        range_h_end = range_h_start + split_len

        v_s, v_e = range_v_start, min(range_v_end, resize_ht)
        h_s, h_e = range_h_start, min(range_h_end, resize_wd)

        if v_s < resize_ht and h_s < resize_wd:
            block = grid_of_cuts[selected_ind_val[0]][selected_ind_val[1]][
                : v_e - v_s, : h_e - h_s
            ]
            if object_mask is not None:
                m_slice = object_mask[v_s:v_e, h_s:h_e] == 255
                for channel in range(3):
                    drawn_frame[v_s:v_e, h_s:h_e, channel][m_slice] = block[m_slice]
            else:
                for channel in range(3):
                    drawn_frame[v_s:v_e, h_s:h_e, channel] = block

        hand_coord_x = h_s + int((h_e - h_s) / 2)
        hand_coord_y = v_s + int((v_e - v_s) / 2)

        cut_black_indices = np.delete(cut_black_indices, selected_ind, axis=0)
        if len(cut_black_indices) > 0:
            euc_arr = euc_dist(cut_black_indices, selected_ind_val)
            selected_ind = int(np.argmin(euc_arr))

        counter += 1
        if counter % eff_skip_rate == 0:
            frame_to_write = draw_hand_on_img(
                drawn_frame.copy(),
                hand,
                hand_coord_x,
                hand_coord_y,
                hand_mask_inv,
                hand_ht,
                hand_wd,
                resize_ht,
                resize_wd,
            )
            video_object.write(frame_to_write)
            frames_written += 1

    if object_mask is not None:
        drawn_frame[object_ind] = img_orig[object_ind]
    else:
        drawn_frame[:] = img_orig[:]

    return frames_written


def _separate_ink_and_color_masks(
    img_orig: np.ndarray,
    object_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Separates dark black ink strokes (gray < 175) from selective-color fills."""
    gray = cv2.cvtColor(img_orig, cv2.COLOR_BGR2GRAY)
    max_channel = np.max(img_orig, axis=2).astype(np.int16)
    min_channel = np.min(img_orig, axis=2).astype(np.int16)
    chroma = max_channel - min_channel

    color_fill_mask = ((chroma > 35) & (gray >= 95)).astype(np.uint8) * 255
    ink_mask = ((gray < 175) & (color_fill_mask == 0)).astype(np.uint8) * 255

    if object_mask is not None:
        ink_mask = cv2.bitwise_and(ink_mask, object_mask)
        color_fill_mask = cv2.bitwise_and(color_fill_mask, object_mask)
    return ink_mask, color_fill_mask


def _order_contours_nearest_endpoint(
    raw_contours: Sequence[np.ndarray],
) -> List[np.ndarray]:
    """Orders connected ink contours via fast vectorized greedy nearest-endpoint pathing."""
    strokes: List[np.ndarray] = []
    for cnt in raw_contours:
        pts = cnt.reshape(-1, 2)
        if len(pts) >= 3:
            strokes.append(pts)
    if not strokes:
        for cnt in raw_contours:
            pts = cnt.reshape(-1, 2)
            if len(pts) > 0:
                strokes.append(pts)
    if len(strokes) <= 1:
        return strokes

    # Downsample very dense stroke point chains slightly ONLY when total points are huge
    total_pts = sum(len(s) for s in strokes)
    if total_pts > 45_000:
        step = max(2, total_pts // 30_000)
        strokes = [
            np.ascontiguousarray(s[::step], dtype=np.int32)
            if len(s) > step * 2
            else np.ascontiguousarray(s, dtype=np.int32)
            for s in strokes
        ]
    else:
        strokes = [np.ascontiguousarray(s, dtype=np.int32) for s in strokes]

    num_strokes = len(strokes)
    starts = np.array([s[0] for s in strokes], dtype=np.float32)
    ends = np.array([s[-1] for s in strokes], dtype=np.float32)
    visited = np.zeros(num_strokes, dtype=bool)

    # Start at top-leftmost stroke for natural left-to-right, top-to-bottom whiteboard flow
    start_scores = starts[:, 0] + 0.6 * starts[:, 1]
    cur_idx = int(np.argmin(start_scores))
    visited[cur_idx] = True
    ordered: List[np.ndarray] = [np.ascontiguousarray(strokes[cur_idx], dtype=np.int32)]
    cur_pos = ends[cur_idx]

    for _ in range(num_strokes - 1):
        remaining = np.where(~visited)[0]
        if len(remaining) == 0:
            break
        diff_start = starts[remaining] - cur_pos
        dist_start = diff_start[:, 0] ** 2 + diff_start[:, 1] ** 2
        diff_end = ends[remaining] - cur_pos
        dist_end = diff_end[:, 0] ** 2 + diff_end[:, 1] ** 2

        best_start_pos = int(np.argmin(dist_start))
        best_end_pos = int(np.argmin(dist_end))

        if dist_end[best_end_pos] < dist_start[best_start_pos]:
            nxt_idx = int(remaining[best_end_pos])
            visited[nxt_idx] = True
            ordered.append(np.ascontiguousarray(strokes[nxt_idx][::-1], dtype=np.int32))
            cur_pos = starts[nxt_idx]
        else:
            nxt_idx = int(remaining[best_start_pos])
            visited[nxt_idx] = True
            ordered.append(np.ascontiguousarray(strokes[nxt_idx], dtype=np.int32))
            cur_pos = ends[nxt_idx]

    return ordered


def _extract_region_stroke_plan(
    img_orig: np.ndarray,
    object_mask: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Pre-extracts ordered ink contours + selective-color mask & drawing weight for a region."""
    ink_mask, color_fill_mask = _separate_ink_and_color_masks(img_orig, object_mask=object_mask)
    raw_contours, _ = cv2.findContours(ink_mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    ordered_strokes = _order_contours_nearest_endpoint(raw_contours)

    ink_points = sum(len(s) for s in ordered_strokes)
    color_pixels = int(np.sum(color_fill_mask == 255))
    weight = float(ink_points) + (0.35 * math.sqrt(float(color_pixels)) if color_pixels > 16 else 0.0)
    return {
        "object_mask": object_mask,
        "ink_mask": ink_mask,
        "color_fill_mask": color_fill_mask,
        "strokes": ordered_strokes,
        "ink_points": ink_points,
        "color_pixels": color_pixels,
        "weight": weight,
    }


def draw_ink_stroke_region(
    drawn_frame: np.ndarray,
    img_orig: np.ndarray,
    video_object: Any,
    hand: np.ndarray,
    hand_mask_inv: np.ndarray,
    hand_ht: int,
    hand_wd: int,
    resize_ht: int,
    resize_wd: int,
    region_plan: Dict[str, Any],
    frame_budget: int,
) -> int:
    """Draws continuous connected ink strokes followed by a smooth selective-color marker wash."""
    object_mask = region_plan["object_mask"]
    ink_mask = region_plan["ink_mask"]
    color_fill_mask = region_plan["color_fill_mask"]
    ordered_strokes: List[np.ndarray] = region_plan["strokes"]
    total_ink_pts: int = region_plan["ink_points"]
    color_pixels: int = region_plan["color_pixels"]

    has_ink = total_ink_pts > 0
    has_color = color_pixels > 16
    if not has_ink and not has_color:
        if object_mask is not None:
            drawn_frame[object_mask == 255] = img_orig[object_mask == 255]
        else:
            drawn_frame[:] = img_orig[:]
        return 0

    eff_budget = max(1, int(frame_budget))
    if has_ink and has_color:
        if eff_budget >= 4:
            wash_frames = max(2, int(round(eff_budget * 0.22)))
            ink_frames = max(1, eff_budget - wash_frames)
        elif eff_budget >= 2:
            wash_frames = 1
            ink_frames = eff_budget - 1
        else:
            ink_frames = 1
            wash_frames = 0
    elif has_ink:
        ink_frames = eff_budget
        wash_frames = 0
    else:
        ink_frames = 0
        wash_frames = eff_budget

    frames_written = 0

    # 1. Progressive continuous brush-width ink stroke reveal along ordered contours
    if ink_frames > 0 and ordered_strokes:
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        ink_allowed = cv2.dilate(ink_mask, dilate_kernel, iterations=1)
        ink_allowed[color_fill_mask == 255] = 0
        if object_mask is not None:
            ink_allowed = cv2.bitwise_and(ink_allowed, object_mask)

        reveal_mask = np.zeros((resize_ht, resize_wd), dtype=np.uint8)
        brush_width = max(8, int(round(min(resize_wd, resize_ht) * 0.02)))
        pad_px = brush_width + 2

        stroke_idx = 0
        pt_in_stroke = 0
        global_cursor = 0
        pen_x, pen_y = int(ordered_strokes[0][0, 0]), int(ordered_strokes[0][0, 1])

        for frame_step in range(1, ink_frames + 1):
            target_pt = min(total_ink_pts, int(round((frame_step / float(ink_frames)) * total_ink_pts)))
            if target_pt <= global_cursor and frame_step < ink_frames:
                target_pt = min(total_ink_pts, global_cursor + 1)

            while global_cursor < target_pt and stroke_idx < len(ordered_strokes):
                cur_stroke = ordered_strokes[stroke_idx]
                remaining_in_stroke = len(cur_stroke) - pt_in_stroke
                take = min(target_pt - global_cursor, remaining_in_stroke)

                seg_start = max(0, pt_in_stroke - 1)
                seg_end = pt_in_stroke + take
                seg_pts = cur_stroke[seg_start:seg_end]

                if len(seg_pts) >= 2:
                    poly_pts = np.ascontiguousarray(seg_pts, dtype=np.int32).reshape(-1, 1, 2)
                    cv2.polylines(
                        reveal_mask,
                        [poly_pts],
                        isClosed=False,
                        color=255,
                        thickness=brush_width,
                        lineType=cv2.LINE_AA,
                    )
                elif len(seg_pts) == 1:
                    cv2.circle(
                        reveal_mask,
                        (int(seg_pts[0, 0]), int(seg_pts[0, 1])),
                        max(2, brush_width // 2),
                        255,
                        thickness=-1,
                    )

                if len(seg_pts) > 0:
                    min_x = max(0, int(np.min(seg_pts[:, 0])) - pad_px)
                    max_x = min(resize_wd, int(np.max(seg_pts[:, 0])) + pad_px + 1)
                    min_y = max(0, int(np.min(seg_pts[:, 1])) - pad_px)
                    max_y = min(resize_ht, int(np.max(seg_pts[:, 1])) + pad_px + 1)
                    patch_mask = (reveal_mask[min_y:max_y, min_x:max_x] == 255) & (
                        ink_allowed[min_y:max_y, min_x:max_x] == 255
                    )
                    drawn_frame[min_y:max_y, min_x:max_x][patch_mask] = img_orig[
                        min_y:max_y, min_x:max_x
                    ][patch_mask]
                    pen_x = int(seg_pts[-1, 0])
                    pen_y = int(seg_pts[-1, 1])

                global_cursor += take
                pt_in_stroke += take
                if pt_in_stroke >= len(cur_stroke):
                    stroke_idx += 1
                    pt_in_stroke = 0

            frame_to_write = draw_hand_on_img(
                drawn_frame.copy(),
                hand,
                pen_x,
                pen_y,
                hand_mask_inv,
                hand_ht,
                hand_wd,
                resize_ht,
                resize_wd,
            )
            video_object.write(frame_to_write)
            frames_written += 1

        # Ensure all ink pixels in this object are cleanly revealed before color wash
        drawn_frame[ink_allowed == 255] = img_orig[ink_allowed == 255]

    # 2. Smooth directional selective-color marker wash after object ink completes
    if wash_frames > 0 and has_color:
        color_ys, color_xs = np.where(color_fill_mask == 255)
        diag_coords = color_xs.astype(np.float32) + 0.65 * color_ys.astype(np.float32)
        sort_order = np.argsort(diag_coords)
        sorted_xs = color_xs[sort_order]
        sorted_ys = color_ys[sort_order]
        total_color_pts = len(sort_order)
        prev_idx = 0

        for wash_step in range(1, wash_frames + 1):
            end_idx = min(
                total_color_pts,
                int(round((wash_step / float(wash_frames)) * total_color_pts)),
            )
            if end_idx > prev_idx:
                band_xs = sorted_xs[prev_idx:end_idx]
                band_ys = sorted_ys[prev_idx:end_idx]
                drawn_frame[band_ys, band_xs] = img_orig[band_ys, band_xs]
                # Zigzag marker tip along active color frontier
                anchor = int(len(band_xs) * (0.25 if wash_step % 2 == 1 else 0.75))
                anchor = max(0, min(len(band_xs) - 1, anchor))
                wash_x, wash_y = int(band_xs[anchor]), int(band_ys[anchor])
                prev_idx = end_idx
            else:
                wash_x, wash_y = int(sorted_xs[-1]), int(sorted_ys[-1])

            frame_to_write = draw_hand_on_img(
                drawn_frame.copy(),
                hand,
                wash_x,
                wash_y,
                hand_mask_inv,
                hand_ht,
                hand_wd,
                resize_ht,
                resize_wd,
            )
            video_object.write(frame_to_write)
            frames_written += 1

    # Finalize region with exact original anti-aliased pixels
    if object_mask is not None:
        drawn_frame[object_mask == 255] = img_orig[object_mask == 255]
    else:
        drawn_frame[:] = img_orig[:]

    return frames_written


def _resolve_draw_style(
    draw_style: Optional[str],
    run_context: Optional[RunContext],
) -> str:
    if draw_style:
        cleaned = draw_style.strip().lower()
        if cleaned in ("ink_stroke", "tile_sweep"):
            return cleaned
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        draw_cfg = getattr(ctx.config, "draw", None)
        cfg_style = getattr(draw_cfg, "style", None) if draw_cfg is not None else None
        if isinstance(cfg_style, str) and cfg_style.strip().lower() in ("ink_stroke", "tile_sweep"):
            return cfg_style.strip().lower()
    return DEFAULT_DRAW_STYLE


def merge_overlapping_masks(
    reconstructed_masks: Sequence[np.ndarray],
    resize_ht: int,
    resize_wd: int,
    overlap_threshold: float = 0.3,
) -> List[np.ndarray]:
    """Merges overlapping SAM 3 masks via Disjoint Set Union (DSU)."""
    num_masks = len(reconstructed_masks)
    if num_masks == 0:
        return []

    parent = list(range(num_masks))

    def _find(idx: int) -> int:
        while parent[idx] != idx:
            parent[idx] = parent[parent[idx]]
            idx = parent[idx]
        return idx

    def _union(i: int, j: int) -> None:
        root_i = _find(i)
        root_j = _find(j)
        if root_i != root_j:
            parent[root_i] = root_j

    for i in range(num_masks):
        for j in range(i + 1, num_masks):
            mask1 = reconstructed_masks[i]
            mask2 = reconstructed_masks[j]
            intersect = cv2.bitwise_and(mask1, mask2)
            intersect_area = int(np.sum(intersect == 255))
            if intersect_area > 0:
                area1 = int(np.sum(mask1 == 255))
                area2 = int(np.sum(mask2 == 255))
                min_area = min(area1, area2)
                if min_area > 0 and (intersect_area / float(min_area)) > overlap_threshold:
                    _union(i, j)

    merged_groups: Dict[int, np.ndarray] = {}
    for i in range(num_masks):
        root = _find(i)
        if root not in merged_groups:
            merged_groups[root] = np.zeros((resize_ht, resize_wd), dtype=np.uint8)
        merged_groups[root] = cv2.bitwise_or(merged_groups[root], reconstructed_masks[i])

    return list(merged_groups.values())


def _load_sam_masks(
    segmentation_results_path: Optional[str],
    resize_ht: int,
    resize_wd: int,
) -> List[np.ndarray]:
    """Loads and merges SAM 3 masks from JSON; returns empty list on missing/invalid input."""
    if not segmentation_results_path or not os.path.isfile(segmentation_results_path):
        return []

    try:
        with open(segmentation_results_path, "r", encoding="utf-8") as handle:
            seg_data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Could not parse segmentation JSON '%s' (%s); falling back to single-pass draw.",
            segmentation_results_path,
            exc,
        )
        return []

    reconstructed_masks: List[np.ndarray] = []
    for obj_seg in (seg_data.get("segmentations") or {}).values():
        if not isinstance(obj_seg, dict) or "masks_base64" not in obj_seg:
            continue
        full_obj_mask = np.zeros((resize_ht, resize_wd), dtype=np.uint8)
        has_pixels = False
        for b64_mask in obj_seg.get("masks_base64") or []:
            try:
                mask_bytes = base64.b64decode(b64_mask)
                nparr = np.frombuffer(mask_bytes, np.uint8)
                mask_part = cv2.imdecode(nparr, cv2.IMREAD_GRAYSCALE)
            except Exception:  # pylint: disable=broad-exception-caught
                continue
            if mask_part is not None:
                mask_part = cv2.resize(mask_part, (resize_wd, resize_ht))
                _, binary_part = cv2.threshold(mask_part, 127, 255, cv2.THRESH_BINARY)
                full_obj_mask = cv2.bitwise_or(full_obj_mask, binary_part)
                has_pixels = True
        if has_pixels and np.any(full_obj_mask == 255):
            reconstructed_masks.append(full_obj_mask)

    return merge_overlapping_masks(reconstructed_masks, resize_ht=resize_ht, resize_wd=resize_wd)


def _resolve_draw_output_dir(
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> str:
    """Resolves isolated target directory for temp + output videos (NEVER CWD)."""
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        return os.path.abspath(output_dir)
    ctx = run_context or get_current_run_context()
    if ctx is not None:
        ctx.ensure_dirs()
        return os.path.abspath(str(ctx.work_dir))
    fallback = utils.get_output_dir()
    os.makedirs(fallback, exist_ok=True)
    return os.path.abspath(fallback)


class _FFmpegFrameWriter:
    """Single-pass BGR24 -> H.264 writer preserving exact #FFFFFF white with zero pipe deadlock."""

    def __init__(self, output_path: str, frame_rate: int, width: int, height: int) -> None:
        self.output_path = os.path.abspath(output_path)
        self._stderr_tmp = tempfile.TemporaryFile()  # pylint: disable=consider-using-with
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "warning",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(frame_rate),
            "-i",
            "pipe:0",
            "-vf",
            "scale=flags=accurate_rnd+full_chroma_int",
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(frame_rate),
            "-an",
            self.output_path,
        ]
        self._proc = subprocess.Popen(  # pylint: disable=consider-using-with
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_tmp,
        )
        self._closed = False

    def write(self, frame: np.ndarray) -> None:
        if self._proc.stdin is not None and not self._closed:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())

    def release(self) -> bool:
        if self._closed:
            return os.path.isfile(self.output_path)
        self._closed = True
        ok = False
        try:
            if self._proc.stdin is not None and not self._proc.stdin.closed:
                self._proc.stdin.flush()
                self._proc.stdin.close()
            self._proc.wait(timeout=120.0)
            ok = (
                self._proc.returncode == 0
                and os.path.isfile(self.output_path)
                and os.path.getsize(self.output_path) > 500
            )
            if not ok:
                self._stderr_tmp.seek(0)
                err_txt = self._stderr_tmp.read().decode("utf-8", errors="ignore")[-400:]
                logger.warning("FFmpeg single-pass writer failed (rc=%s): %s", self._proc.returncode, err_txt)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.warning("FFmpeg writer release error: %s", exc)
            try:
                self._proc.kill()
                self._proc.wait(timeout=5.0)
            except Exception:  # pylint: disable=broad-exception-caught
                pass
        finally:
            self._stderr_tmp.close()
        return ok


def _transcode_to_h264(raw_path: str, final_path: str, frame_rate: int) -> str:
    """Fallback transcoder for OpenCV mp4v output when direct FFmpeg pipe wasn't used."""
    norm_cmd = [
        "ffmpeg",
        "-y",
        "-i",
        raw_path,
        "-vf",
        "scale=flags=accurate_rnd+full_chroma_int",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-r",
        str(frame_rate),
        "-an",
        final_path,
    ]
    try:
        subprocess.run(norm_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if os.path.isfile(final_path) and os.path.getsize(final_path) > 500:
            try:
                os.remove(raw_path)
            except OSError:
                pass
            return os.path.abspath(final_path)
    except (subprocess.SubprocessError, OSError) as exc:
        logger.warning("FFmpeg H.264 normalization fallback (%s); keeping raw MP4.", exc)

    # Clean fallback strictly inside the same target directory (never CWD!)
    if os.path.isfile(raw_path):
        try:
            os.replace(raw_path, final_path)
            return os.path.abspath(final_path)
        except OSError:
            return os.path.abspath(raw_path)
    return os.path.abspath(final_path)


def animate_panel_drawing(
    image_path: str,
    segmentation_results_path: Optional[str] = None,
    frame_rate: int = DEFAULT_DRAW_FPS,
    resize_wd: int = 1280,
    resize_ht: int = 720,
    split_len: int = 16,
    object_skip_rate: int = 12,
    bg_object_skip_rate: int = 20,
    end_duration_sec: float = 2.0,
    target_duration_sec: Optional[float] = None,
    draw_style: Optional[str] = None,
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> DrawAnimationResult:
    """Generates a collision-free whiteboard hand-drawing MP4 inside ``work_dir``.

    Supports true continuous ink-stroke drawing (``draw_style="ink_stroke"``, RV3 default)
    with connected ink contours, greedy nearest-endpoint pen ordering, and selective-color
    marker washes, alongside legacy ``draw_style="tile_sweep"`` fallback.
    """
    eff_style = _resolve_draw_style(draw_style=draw_style, run_context=run_context)
    assets_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")
    hand_path = os.path.join(assets_dir, "drawing-hand.png")
    hand_mask_path = os.path.join(assets_dir, "hand-mask.png")

    img, img_thresh, _, _, _ = preprocess_image(image_path, resize_wd, resize_ht)
    if img is None or img_thresh is None:
        return DrawAnimationResult(
            video_path=None,
            mode="error",
            frame_rate=frame_rate,
            frame_count=0,
            duration_sec=0.0,
            draw_style=eff_style,
            error=f"Error: Could not read image at {image_path}",
        )

    hand, _, hand_mask_inv, hand_ht, hand_wd = preprocess_hand_image(hand_path, hand_mask_path)
    if hand is None or hand_mask_inv is None or hand_ht is None or hand_wd is None:
        return DrawAnimationResult(
            video_path=None,
            mode="error",
            frame_rate=frame_rate,
            frame_count=0,
            duration_sec=0.0,
            draw_style=eff_style,
            error="Error: Hand assets not found. Ensure storyboard-agent/assets contains hand images.",
        )

    merged_masks = _load_sam_masks(
        segmentation_results_path=segmentation_results_path,
        resize_ht=resize_ht,
        resize_wd=resize_wd,
    )
    background_mask: Optional[np.ndarray] = None
    if merged_masks:
        background_mask = np.full((resize_ht, resize_wd), 255, dtype=np.uint8)
        for mask in merged_masks:
            background_mask[mask == 255] = 0

    eff_obj_skip = max(1, int(object_skip_rate))
    eff_bg_skip = max(1, int(bg_object_skip_rate))
    zero_tail_requested = float(end_duration_sec) <= 0.0
    eff_end_sec = 0.0 if zero_tail_requested else float(end_duration_sec)

    if eff_style == "tile_sweep" and target_duration_sec is not None and target_duration_sec > 0:
        eff_obj_skip, eff_bg_skip, eff_end_sec = compute_retimed_draw_params(
            img_thresh=img_thresh,
            resize_ht=resize_ht,
            resize_wd=resize_wd,
            split_len=split_len,
            frame_rate=frame_rate,
            target_duration_sec=target_duration_sec,
            base_object_skip_rate=eff_obj_skip,
            base_bg_skip_rate=eff_bg_skip,
            base_end_duration_sec=eff_end_sec,
            merged_masks=merged_masks or None,
            background_mask=background_mask,
        )

    target_dir = _resolve_draw_output_dir(output_dir=output_dir, run_context=run_context)
    run_token = uuid.uuid4().hex[:8]
    raw_video_path = os.path.join(target_dir, f"draw_raw_{run_token}.mp4")
    final_video_path = os.path.join(target_dir, f"draw_anim_{run_token}.mp4")

    use_direct_ffmpeg = bool(shutil.which("ffmpeg"))
    video_object: Any
    if use_direct_ffmpeg:
        video_object = _FFmpegFrameWriter(
            output_path=final_video_path,
            frame_rate=frame_rate,
            width=resize_wd,
            height=resize_ht,
        )
    else:
        video_object = cv2.VideoWriter(
            raw_video_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            frame_rate,
            (resize_wd, resize_ht),
        )

    drawn_frame = np.full((resize_ht, resize_wd, 3), 255, dtype=np.uint8)
    total_frames = 0

    try:
        if eff_style == "ink_stroke":
            # True continuous ink-stroke drawing + selective-color marker wash
            if merged_masks and background_mask is not None:
                mode = "sam_segmented"
                region_masks: List[Optional[np.ndarray]] = list(merged_masks) + [background_mask]
            else:
                mode = "single_pass"
                region_masks = [None]

            region_plans = [
                _extract_region_stroke_plan(img, object_mask=r_mask) for r_mask in region_masks
            ]
            active_plans = [plan for plan in region_plans if plan["weight"] > 0.0]

            if target_duration_sec is not None and target_duration_sec > 0:
                reserved_tail = (
                    (2.0 / float(max(1, frame_rate)))
                    if zero_tail_requested
                    else min(eff_end_sec, max(0.25, target_duration_sec * 0.2))
                )
                draw_budget_sec = max(0.35, float(target_duration_sec) - reserved_tail)
                total_draw_frames = max(1, int(round(draw_budget_sec * frame_rate)))
            else:
                # Natural default pacing scaled to stroke complexity (~3.5s - 6.0s)
                total_weight = sum(plan["weight"] for plan in active_plans)
                est_sec = max(1.8, min(6.0, total_weight / 1800.0)) if total_weight > 0 else 1.5
                total_draw_frames = max(4, int(round(est_sec * frame_rate)))

            if active_plans:
                weight_sum = sum(plan["weight"] for plan in active_plans)
                allocated = 0
                for idx, plan in enumerate(active_plans):
                    if idx == len(active_plans) - 1:
                        region_frames = max(1, total_draw_frames - allocated)
                    else:
                        share = (plan["weight"] / max(1e-6, weight_sum)) * total_draw_frames
                        region_frames = max(1, int(round(share)))
                        allocated += region_frames
                    total_frames += draw_ink_stroke_region(
                        drawn_frame=drawn_frame,
                        img_orig=img,
                        video_object=video_object,
                        hand=hand,
                        hand_mask_inv=hand_mask_inv,
                        hand_ht=hand_ht,
                        hand_wd=hand_wd,
                        resize_ht=resize_ht,
                        resize_wd=resize_wd,
                        region_plan=plan,
                        frame_budget=region_frames,
                    )
        elif merged_masks and background_mask is not None:
            mode = "sam_segmented"
            for merged_mask in merged_masks:
                total_frames += draw_masked_object(
                    drawn_frame,
                    img_thresh,
                    img,
                    video_object,
                    hand,
                    hand_mask_inv,
                    hand_ht,
                    hand_wd,
                    resize_ht,
                    resize_wd,
                    split_len,
                    object_mask=merged_mask,
                    skip_rate=eff_obj_skip,
                )
            total_frames += draw_masked_object(
                drawn_frame,
                img_thresh,
                img,
                video_object,
                hand,
                hand_mask_inv,
                hand_ht,
                hand_wd,
                resize_ht,
                resize_wd,
                split_len=20,
                object_mask=background_mask,
                skip_rate=eff_bg_skip,
            )
        else:
            # Clean native single-pass drawing mode (ZERO brittle OpenCV contour hacks)
            mode = "single_pass"
            total_frames += draw_masked_object(
                drawn_frame,
                img_thresh,
                img,
                video_object,
                hand,
                hand_mask_inv,
                hand_ht,
                hand_wd,
                resize_ht,
                resize_wd,
                split_len,
                object_mask=None,
                skip_rate=eff_obj_skip,
            )

        # Always write 2 clean hand-free full-color closing frames of `img` (0.083s @ 24fps)
        # when end_duration_sec <= 0.0 so the drawing hand cleanly lifts and full selective
        # color resolves pixel-exact onto omni_frame0.png before Omni starts.
        if zero_tail_requested:
            end_frames = 2
            eff_end_sec = round(end_frames / float(max(1, frame_rate)), 3)
        elif target_duration_sec is not None and target_duration_sec > 0:
            target_total_frames = max(total_frames + 2, int(round(target_duration_sec * frame_rate)))
            end_frames = max(2, target_total_frames - total_frames)
            eff_end_sec = round(end_frames / float(max(1, frame_rate)), 3)
        else:
            end_frames = max(2, int(round(frame_rate * eff_end_sec)))

        for _ in range(end_frames):
            video_object.write(img)
            total_frames += 1
    finally:
        video_object.release()

    if use_direct_ffmpeg and os.path.isfile(final_video_path) and os.path.getsize(final_video_path) > 500:
        saved_path = os.path.abspath(final_video_path)
    else:
        saved_path = _transcode_to_h264(
            raw_path=raw_video_path,
            final_path=final_video_path,
            frame_rate=frame_rate,
        )
    duration_sec = round(total_frames / float(max(1, frame_rate)), 3)

    return DrawAnimationResult(
        video_path=saved_path,
        mode=mode,
        frame_rate=frame_rate,
        frame_count=total_frames,
        duration_sec=duration_sec,
        draw_style=eff_style,
        merged_group_count=len(merged_masks),
        effective_object_skip_rate=eff_obj_skip,
        effective_bg_skip_rate=eff_bg_skip,
        effective_end_duration_sec=eff_end_sec,
    )


def draw_animation_tool_fn(
    image_path: str,
    segmentation_results_path: Optional[str] = None,
    frame_rate: int = DEFAULT_DRAW_FPS,
    resize_wd: int = 1280,
    resize_ht: int = 720,
    split_len: int = 16,
    object_skip_rate: int = 12,
    bg_object_skip_rate: int = 20,
    end_duration_sec: float = 2.0,
    target_duration_sec: Optional[float] = None,
    draw_style: Optional[str] = None,
    output_dir: Optional[str] = None,
    run_context: Optional[RunContext] = None,
) -> str:
    """Backward-compatible whiteboard animation entrypoint returning MP4 path or error string."""
    result = animate_panel_drawing(
        image_path=image_path,
        segmentation_results_path=segmentation_results_path,
        frame_rate=frame_rate,
        resize_wd=resize_wd,
        resize_ht=resize_ht,
        split_len=split_len,
        object_skip_rate=object_skip_rate,
        bg_object_skip_rate=bg_object_skip_rate,
        end_duration_sec=end_duration_sec,
        target_duration_sec=target_duration_sec,
        draw_style=draw_style,
        output_dir=output_dir,
        run_context=run_context,
    )
    if result.error:
        return result.error
    return result.video_path or ""


__all__ = [
    "DEFAULT_DRAW_FPS",
    "DEFAULT_DRAW_STYLE",
    "DrawAnimationResult",
    "animate_panel_drawing",
    "compute_retimed_draw_params",
    "draw_animation_tool_fn",
    "draw_hand_on_img",
    "draw_ink_stroke_region",
    "draw_masked_object",
    "euc_dist",
    "merge_overlapping_masks",
    "preprocess_hand_image",
    "preprocess_image",
]
