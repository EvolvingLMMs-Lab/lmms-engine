#!/usr/bin/env python
# -*- coding: utf-8 -*-
# Copyright 2026 The OpenBMB Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import math

import torch


def compute_llm_grid(n_tokens: int, vision_grid_height: int, vision_grid_width: int) -> tuple[int, int]:
    if n_tokens <= 0 or vision_grid_height <= 0 or vision_grid_width <= 0:
        return 0, 0
    vit_total = vision_grid_height * vision_grid_width
    if vit_total == n_tokens:
        return vision_grid_height, vision_grid_width
    if vit_total < n_tokens:
        return 0, 0
    factor = int(round(math.sqrt(vit_total / n_tokens)))
    if factor > 0 and vision_grid_height % factor == 0 and vision_grid_width % factor == 0:
        height, width = vision_grid_height // factor, vision_grid_width // factor
        if height * width == n_tokens:
            return height, width
    ratio = vision_grid_height / vision_grid_width
    width = max(1, int(round(math.sqrt(n_tokens / ratio))))
    height = n_tokens // width
    if height * width == n_tokens and height > 0:
        return height, width
    return 0, 0


def _compute_canvas_single(
    input_ids, position_ids_2d, image_bound, target_sizes, special_token_ids, start_pos: int = 0
):
    seq_len = input_ids.shape[0]
    cu_seqlens = torch.tensor([0, seq_len], device=input_ids.device, dtype=torch.long)
    return _compute_canvas_packed(
        position_ids_2d.unsqueeze(0),
        cu_seqlens,
        image_bound,
        target_sizes,
        input_ids.unsqueeze(0),
        special_token_ids,
        start_pos=start_pos,
    )[:, 0, :]


def _compute_canvas_packed(
    position_ids_2d,
    cu_seqlens,
    image_bound,
    target_sizes,
    input_ids,
    special_token_ids,
    start_pos: int = 0,
):
    if position_ids_2d.ndim == 1:
        position_ids_2d = position_ids_2d.unsqueeze(0)
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)

    has_images = (
        isinstance(image_bound, torch.Tensor)
        and image_bound.numel() > 0
        and isinstance(target_sizes, torch.Tensor)
        and target_sizes.numel() > 0
    )
    if not has_images:
        base_pos = position_ids_2d + start_pos if start_pos else position_ids_2d
        return base_pos.unsqueeze(0).expand(3, -1, -1).contiguous()

    device = position_ids_2d.device
    pos3d = position_ids_2d.unsqueeze(0).expand(3, -1, -1).clone()
    ids_flat = input_ids.view(-1)

    im_start_id = special_token_ids.get("im_start_id")
    im_end_id = special_token_ids.get("im_end_id")
    slice_start_id = special_token_ids.get("slice_start_id")
    slice_end_id = special_token_ids.get("slice_end_id")

    structural_ids = {v for v in (im_start_id, im_end_id, slice_start_id, slice_end_id) if v is not None}

    num_seqs = len(cu_seqlens) - 1
    img_ptr = 0
    num_imgs = len(image_bound)

    for si in range(num_seqs):
        s_start = cu_seqlens[si].item()
        s_end = cu_seqlens[si + 1].item()
        if s_start >= s_end:
            continue

        seq_imgs = []
        while img_ptr < num_imgs:
            bs_ = image_bound[img_ptr, 0].item()
            be_ = image_bound[img_ptr, 1].item()
            if bs_ >= s_start and be_ <= s_end:
                seq_imgs.append((bs_, be_, img_ptr))
                img_ptr += 1
            else:
                break
        if not seq_imgs:
            if start_pos:
                pos3d[:, 0, s_start:s_end] = position_ids_2d[0, s_start:s_end] + start_pos
            continue

        # ---- group images: thumbnail + following slices ----
        # merge consecutive no-slice frames into one video group
        raw_groups = []
        cur_group = None
        for bs_, be_, gi in seq_imgs:
            marker_pos = bs_ - 1
            is_slice = (
                slice_start_id is not None and marker_pos >= s_start and ids_flat[marker_pos].item() == slice_start_id
            )
            if is_slice and cur_group is not None:
                cur_group["slices"].append((bs_, be_, gi))
            else:
                if cur_group is not None:
                    raw_groups.append(cur_group)
                cur_group = {"thumbnail": (bs_, be_, gi), "slices": []}
        if cur_group is not None:
            raw_groups.append(cur_group)

        # merge consecutive tightly-adjacent groups into video groups.
        # Two groups are "tightly adjacent" if the gap between them
        # contains only structural tokens and \n (no real text).
        # This handles both no-slice frames and frames-with-slices.
        newline_id = special_token_ids.get("newline_id")
        gap_ok_ids = structural_ids | ({newline_id} if newline_id is not None else set())

        def _group_end_pos(g):
            """Compute the group_end for a raw_group (same logic as main loop)."""
            if g["slices"]:
                le = g["slices"][-1][1]
            else:
                le = g["thumbnail"][1]
            ge = le
            while ge < s_end and ids_flat[ge].item() in structural_ids:
                ge += 1
            return min(ge, s_end)

        def _is_tight_gap(g_prev, g_next):
            """Check if only structural/nl tokens sit between two groups."""
            ge = _group_end_pos(g_prev)
            ns = g_next["thumbnail"][0] - 1  # im_start of next group
            for p in range(ge, ns):
                if ids_flat[p].item() not in gap_ok_ids:
                    return False
            return True

        groups = []
        i_g = 0
        while i_g < len(raw_groups):
            video_frames = [raw_groups[i_g]]
            j_g = i_g + 1
            while j_g < len(raw_groups) and _is_tight_gap(raw_groups[j_g - 1], raw_groups[j_g]):
                video_frames.append(raw_groups[j_g])
                j_g += 1
            if len(video_frames) == 1:
                groups.append(raw_groups[i_g])
            else:
                groups.append({"video_frames": video_frames})
            i_g = j_g

        # ---- assign 3-D positions ----
        pos = start_pos
        cursor = s_start

        for group in groups:
            is_video_group = "video_frames" in group

            if is_video_group:
                # === Video group: multiple frames merged ===
                # Each frame gets its own base_f so different frames have
                # distinct spatial positions.  Inter-frame gap tokens (\n
                # etc.) are pure 1D text.  After each gap, pos advances
                # by 1 extra so halo_lo of the next frame does not
                # collide with the last gap token.
                frames = group["video_frames"]
                first_frame = frames[0]
                last_frame = frames[-1]

                # group_start = <im_start> of first frame
                group_start = first_frame["thumbnail"][0] - 1
                # group_end = after last structural token of last frame
                if last_frame["slices"]:
                    last_visual_end = last_frame["slices"][-1][1]
                else:
                    last_visual_end = last_frame["thumbnail"][1]
                group_end = last_visual_end
                while group_end < s_end and ids_flat[group_end].item() in structural_ids:
                    group_end += 1
                group_end = min(group_end, s_end)

                # text before video group
                text_len = group_start - cursor
                if text_len > 0:
                    t_pos = torch.arange(text_len, device=device, dtype=torch.long) + pos
                    for d in range(3):
                        pos3d[d, 0, cursor:group_start] = t_pos
                    pos += text_len

                # process each frame with its own per-frame base
                frame_cursor = group_start
                for fi, vf in enumerate(frames):
                    t_bs, t_be, t_gi = vf["thumbnail"]
                    vf_slices = vf["slices"]
                    im_start_pos = t_bs - 1

                    # --- inter-frame gap: pure 1D text T=H=W=pos ---
                    gap_len = im_start_pos - frame_cursor
                    if gap_len > 0:
                        t_pos = torch.arange(gap_len, device=device, dtype=torch.long) + pos
                        for d in range(3):
                            pos3d[d, 0, frame_cursor:im_start_pos] = t_pos
                        pos += gap_len
                        pos += 1  # buffer: prevents halo_lo collision

                    # --- per-frame base ---
                    base_f = pos
                    halo_lo_f = max(base_f - 1, 0)

                    # per-frame canvas dimensions
                    n_thumb = t_be - t_bs
                    llm_th, llm_tw = compute_llm_grid(
                        n_thumb, target_sizes[t_gi, 0].item(), target_sizes[t_gi, 1].item()
                    )

                    if vf_slices:
                        f_cols = len(vf_slices)
                        for kk in range(len(vf_slices) - 1):
                            if vf_slices[kk + 1][0] - vf_slices[kk][1] > 2:
                                f_cols = kk + 1
                                break
                        f_rows = len(vf_slices) // f_cols if f_cols > 0 else 1
                        if f_rows * f_cols != len(vf_slices):
                            f_rows, f_cols = 1, len(vf_slices)
                        s0_bs, s0_be, s0_gi = vf_slices[0]
                        llm_sh, llm_sw = compute_llm_grid(
                            s0_be - s0_bs, target_sizes[s0_gi, 0].item(), target_sizes[s0_gi, 1].item()
                        )
                        canvas_H = f_rows * llm_sh
                        canvas_W = f_cols * llm_sw
                    else:
                        llm_sh, llm_sw = 0, 0
                        f_rows, f_cols = 0, 0
                        canvas_H = max(llm_th, 1)
                        canvas_W = max(llm_tw, 1)

                    # find per-frame end (after structural tokens)
                    if vf_slices:
                        f_vis_end = vf_slices[-1][1]
                    else:
                        f_vis_end = t_be
                    frame_end = f_vis_end
                    while frame_end < group_end and ids_flat[frame_end].item() in structural_ids:
                        frame_end += 1
                    frame_end = min(frame_end, group_end)

                    # base coat for this frame's span
                    pos3d[0, 0, im_start_pos:frame_end] = base_f
                    pos3d[1, 0, im_start_pos:frame_end] = base_f
                    pos3d[2, 0, im_start_pos:frame_end] = base_f

                    # <im_start> → halo
                    pos3d[1, 0, im_start_pos] = halo_lo_f
                    pos3d[2, 0, im_start_pos] = halo_lo_f

                    # <im_end> → halo (right after thumbnail)
                    im_end_pos = t_be
                    if im_end_pos < frame_end:
                        pos3d[1, 0, im_end_pos] = base_f + canvas_H
                        pos3d[2, 0, im_end_pos] = base_f + canvas_W

                    # thumbnail visual tokens
                    if llm_th > 0 and llm_tw > 0 and llm_th * llm_tw == n_thumb:
                        if vf_slices and canvas_H > 0 and canvas_W > 0:
                            h_c = torch.linspace(0, canvas_H - 1, llm_th, device=device).round().long()
                            w_c = torch.linspace(0, canvas_W - 1, llm_tw, device=device).round().long()
                        else:
                            h_c = torch.arange(llm_th, device=device)
                            w_c = torch.arange(llm_tw, device=device)
                        h_idx = h_c.view(-1, 1).expand(-1, llm_tw).reshape(-1)
                        w_idx = w_c.view(1, -1).expand(llm_th, -1).reshape(-1)
                        pos3d[0, 0, t_bs:t_be] = base_f
                        pos3d[1, 0, t_bs:t_be] = h_idx + base_f
                        pos3d[2, 0, t_bs:t_be] = w_idx + base_f
                    else:
                        fallback = torch.arange(n_thumb, device=device, dtype=torch.long) + base_f
                        for d in range(3):
                            pos3d[d, 0, t_bs:t_be] = fallback

                    # slice visual tokens + slice specials (same as image path)
                    for k, (s_bs, s_be, s_gi) in enumerate(vf_slices):
                        n_s = s_be - s_bs
                        sh_k, sw_k = compute_llm_grid(n_s, target_sizes[s_gi, 0].item(), target_sizes[s_gi, 1].item())
                        gr = k // f_cols
                        gc = k % f_cols
                        h_off = gr * llm_sh
                        w_off = gc * llm_sw

                        slice_start_pos = s_bs - 1
                        if slice_start_pos >= im_start_pos:
                            pos3d[1, 0, slice_start_pos] = base_f + h_off
                            pos3d[2, 0, slice_start_pos] = base_f + w_off

                        slice_end_pos = s_be
                        if sh_k > 0 and sw_k > 0:
                            end_h = h_off + sh_k - 1
                            end_w = w_off + sw_k - 1
                        else:
                            end_h = h_off
                            end_w = w_off
                        if slice_end_pos < frame_end:
                            pos3d[1, 0, slice_end_pos] = base_f + end_h
                            pos3d[2, 0, slice_end_pos] = base_f + end_w

                        if sh_k > 0 and sw_k > 0 and sh_k * sw_k == n_s:
                            h_idx = torch.arange(sh_k, device=device).view(-1, 1).expand(-1, sw_k).reshape(-1)
                            w_idx = torch.arange(sw_k, device=device).view(1, -1).expand(sh_k, -1).reshape(-1)
                            pos3d[0, 0, s_bs:s_be] = base_f
                            pos3d[1, 0, s_bs:s_be] = h_idx + h_off + base_f
                            pos3d[2, 0, s_bs:s_be] = w_idx + w_off + base_f
                        else:
                            fallback = torch.arange(n_s, device=device, dtype=torch.long) + base_f
                            for d in range(3):
                                pos3d[d, 0, s_bs:s_be] = fallback

                    # \n between slice rows → W = right edge + 1
                    # H stays within the ended row (does NOT cross to next row).
                    # Geometry: \n sits at the right-outside of the row that just ended,
                    # at H = the last row of that row's slices, W = canvas_W (one column
                    # past the rightmost slice).
                    if vf_slices:
                        for k in range(len(vf_slices) - 1):
                            gap_s = vf_slices[k][1]
                            gap_e = vf_slices[k + 1][0]
                            if gap_e - gap_s <= 2:
                                continue
                            row_ended = k // f_cols
                            boundary_h = (row_ended + 1) * llm_sh - 1
                            right_edge_w = f_cols * llm_sw
                            for nl_p in range(gap_s + 1, gap_e - 1):
                                pos3d[1, 0, nl_p] = base_f + boundary_h
                                pos3d[2, 0, nl_p] = base_f + right_edge_w

                    pos = base_f + max(canvas_H, canvas_W) + 1
                    frame_cursor = frame_end

                # trailing tokens after last frame (if any)
                if frame_cursor < group_end:
                    trail_len = group_end - frame_cursor
                    t_pos = torch.arange(trail_len, device=device, dtype=torch.long) + pos
                    for d in range(3):
                        pos3d[d, 0, frame_cursor:group_end] = t_pos
                    pos += trail_len

                cursor = group_end

            else:
                # === Single image group (thumbnail + optional slices) ===
                t_bs, t_be, t_gi = group["thumbnail"]
                slices = group["slices"]

                group_start = t_bs - 1
                if slices:
                    last_visual_end = slices[-1][1]
                else:
                    last_visual_end = t_be
                group_end = last_visual_end
                while group_end < s_end and ids_flat[group_end].item() in structural_ids:
                    group_end += 1
                group_end = min(group_end, s_end)

                # text before group
                text_len = group_start - cursor
                if text_len > 0:
                    t_pos = torch.arange(text_len, device=device, dtype=torch.long) + pos
                    for d in range(3):
                        pos3d[d, 0, cursor:group_start] = t_pos
                    pos += text_len

                base = pos
                halo_lo = max(base - 1, 0)

                # compute canvas dimensions
                n_thumb = t_be - t_bs
                llm_th, llm_tw = compute_llm_grid(n_thumb, target_sizes[t_gi, 0].item(), target_sizes[t_gi, 1].item())

                if slices:
                    cols = len(slices)
                    for k in range(len(slices) - 1):
                        gap = slices[k + 1][0] - slices[k][1]
                        if gap > 2:
                            cols = k + 1
                            break
                    rows = len(slices) // cols if cols > 0 else 1
                    if rows * cols != len(slices):
                        rows, cols = 1, len(slices)

                    s0_bs, s0_be, s0_gi = slices[0]
                    llm_sh, llm_sw = compute_llm_grid(
                        s0_be - s0_bs, target_sizes[s0_gi, 0].item(), target_sizes[s0_gi, 1].item()
                    )

                    canvas_H = rows * llm_sh
                    canvas_W = cols * llm_sw
                else:
                    llm_sh, llm_sw = 0, 0
                    canvas_H = max(llm_th, 1)
                    canvas_W = max(llm_tw, 1)

                # base coat
                pos3d[0, 0, group_start:group_end] = base
                pos3d[1, 0, group_start:group_end] = base
                pos3d[2, 0, group_start:group_end] = base

                # <im_start> → halo
                pos3d[1, 0, group_start] = halo_lo
                pos3d[2, 0, group_start] = halo_lo

                # <im_end> → halo
                im_end_pos = t_be
                if im_end_pos < group_end:
                    pos3d[1, 0, im_end_pos] = base + canvas_H
                    pos3d[2, 0, im_end_pos] = base + canvas_W

                # thumbnail visual tokens
                if llm_th > 0 and llm_tw > 0 and llm_th * llm_tw == n_thumb:
                    if slices and canvas_H > 0 and canvas_W > 0:
                        h_c = torch.linspace(0, canvas_H - 1, llm_th, device=device).round().long()
                        w_c = torch.linspace(0, canvas_W - 1, llm_tw, device=device).round().long()
                    else:
                        h_c = torch.arange(llm_th, device=device)
                        w_c = torch.arange(llm_tw, device=device)

                    h_idx = h_c.view(-1, 1).expand(-1, llm_tw).reshape(-1)
                    w_idx = w_c.view(1, -1).expand(llm_th, -1).reshape(-1)

                    pos3d[0, 0, t_bs:t_be] = base
                    pos3d[1, 0, t_bs:t_be] = h_idx + base
                    pos3d[2, 0, t_bs:t_be] = w_idx + base
                else:
                    fallback = torch.arange(n_thumb, device=device, dtype=torch.long) + base
                    for d in range(3):
                        pos3d[d, 0, t_bs:t_be] = fallback

                # slice visual tokens + slice specials
                for k, (s_bs, s_be, s_gi) in enumerate(slices):
                    n_s = s_be - s_bs
                    sh_k, sw_k = compute_llm_grid(n_s, target_sizes[s_gi, 0].item(), target_sizes[s_gi, 1].item())

                    gr = k // cols
                    gc = k % cols
                    h_off = gr * llm_sh
                    w_off = gc * llm_sw

                    # <slice_start_k>
                    slice_start_pos = s_bs - 1
                    if slice_start_pos >= group_start:
                        pos3d[1, 0, slice_start_pos] = base + h_off
                        pos3d[2, 0, slice_start_pos] = base + w_off

                    # <slice_end_k>
                    slice_end_pos = s_be
                    if sh_k > 0 and sw_k > 0:
                        end_h = h_off + sh_k - 1
                        end_w = w_off + sw_k - 1
                    else:
                        end_h = h_off
                        end_w = w_off
                    if slice_end_pos < group_end:
                        pos3d[1, 0, slice_end_pos] = base + end_h
                        pos3d[2, 0, slice_end_pos] = base + end_w

                    # visual tokens
                    if sh_k > 0 and sw_k > 0 and sh_k * sw_k == n_s:
                        h_idx = torch.arange(sh_k, device=device).view(-1, 1).expand(-1, sw_k).reshape(-1)
                        w_idx = torch.arange(sw_k, device=device).view(1, -1).expand(sh_k, -1).reshape(-1)

                        pos3d[0, 0, s_bs:s_be] = base
                        pos3d[1, 0, s_bs:s_be] = h_idx + h_off + base
                        pos3d[2, 0, s_bs:s_be] = w_idx + w_off + base
                    else:
                        fallback = torch.arange(n_s, device=device, dtype=torch.long) + base
                        for d in range(3):
                            pos3d[d, 0, s_bs:s_be] = fallback

                # \n between slice rows → W = right edge + 1
                # H stays within the ended row (does NOT cross to next row).
                # Geometry: \n sits at the right-outside of the row that just ended,
                # at H = the last row of that row's slices, W = canvas_W (one column
                # past the rightmost slice).
                if slices:
                    for k in range(len(slices) - 1):
                        gap_s = slices[k][1]
                        gap_e = slices[k + 1][0]
                        if gap_e - gap_s <= 2:
                            continue
                        row_ended = k // cols
                        boundary_h = (row_ended + 1) * llm_sh - 1
                        right_edge_w = cols * llm_sw
                        for nl_pos in range(gap_s + 1, gap_e - 1):
                            pos3d[1, 0, nl_pos] = base + boundary_h
                            pos3d[2, 0, nl_pos] = base + right_edge_w

                pos = base + max(canvas_H, canvas_W) + 1
                cursor = group_end

        # remaining text
        rem = s_end - cursor
        if rem > 0:
            t_pos = torch.arange(rem, device=device, dtype=torch.long) + pos
            for d in range(3):
                pos3d[d, 0, cursor:s_end] = t_pos

    return pos3d


def uses_mrope_canvas(mrope_mode: str | None) -> bool:
    return mrope_mode is not None and mrope_mode.strip().lower() == "canvas"


def expand_1d_position_ids_to_3d(
    input_ids: torch.LongTensor,
    attention_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Expand sequential 1-D positions to ``(3, batch, seq)`` for the Qwen3.5 backbone."""
    if attention_mask is not None:
        return attention_mask.long().cumsum(-1).sub(1).clamp(min=0).unsqueeze(0).expand(3, -1, -1)

    if input_ids.ndim == 1:
        pos = torch.arange(input_ids.shape[0], device=input_ids.device, dtype=torch.long)
        return pos.unsqueeze(0).unsqueeze(0).expand(3, 1, -1)

    batch_size, seq_len = input_ids.shape
    pos = torch.arange(seq_len, device=input_ids.device, dtype=torch.long)
    return pos.view(1, 1, -1).expand(3, batch_size, -1)


def compute_canvas_position_ids(
    input_ids,
    attention_mask,
    image_bounds,
    target_sizes,
    special_token_ids,
    start_pos: int = 0,
):
    if input_ids.ndim == 1:
        input_ids = input_ids.unsqueeze(0)
    if attention_mask is not None and attention_mask.ndim == 1:
        attention_mask = attention_mask.unsqueeze(0)
    bsz, seqlen = input_ids.shape
    out = torch.zeros(3, bsz, seqlen, dtype=torch.long, device=input_ids.device)
    if isinstance(image_bounds, torch.Tensor):
        if image_bounds.ndim == 3:
            image_bounds = [image_bounds[b] for b in range(image_bounds.shape[0])]
        else:
            image_bounds = [image_bounds] * bsz
    if isinstance(target_sizes, torch.Tensor):
        if target_sizes.ndim == 3:
            target_sizes = [target_sizes[b] for b in range(target_sizes.shape[0])]
        elif target_sizes.ndim == 2:
            target_sizes = [target_sizes] * bsz
    for b in range(bsz):
        if attention_mask is not None:
            valid_mask = attention_mask[b].bool()
            valid_len = int(valid_mask.sum().item())
            if valid_len == 0:
                continue
            ids = input_ids[b, valid_mask]
        else:
            valid_mask = slice(None)
            valid_len = seqlen
            ids = input_ids[b]
        pos2d = torch.arange(valid_len, device=input_ids.device, dtype=torch.long)
        bounds = (
            image_bounds[b] if b < len(image_bounds) else torch.zeros(0, 2, dtype=torch.long, device=input_ids.device)
        )
        ts = target_sizes[b] if b < len(target_sizes) else torch.zeros(0, 2, dtype=torch.long, device=input_ids.device)
        if attention_mask is not None and valid_len < seqlen and bounds.numel() > 0:
            valid_cumsum = valid_mask.long().cumsum(0)
            bounds = bounds.to(device=input_ids.device, dtype=torch.long)
            starts = bounds[:, 0]
            ends = bounds[:, 1]
            keep = (starts >= 0) & (ends > starts) & (ends <= seqlen)
            starts = starts[keep]
            ends = ends[keep]
            if starts.numel() > 0:
                mapped_starts = valid_cumsum[starts] - 1
                mapped_ends = valid_cumsum[ends - 1]
                valid_pairs = (mapped_starts >= 0) & (mapped_ends > mapped_starts)
                bounds = torch.stack([mapped_starts[valid_pairs], mapped_ends[valid_pairs]], dim=-1)
                if ts.shape[0] == keep.shape[0]:
                    ts = ts.to(device=input_ids.device)[keep][valid_pairs]
            else:
                bounds = torch.zeros(0, 2, dtype=torch.long, device=input_ids.device)
        if bounds.numel() == 0 or ts.numel() == 0:
            pos_1d = pos2d + start_pos if start_pos else pos2d
            out[:, b, valid_mask] = pos_1d.unsqueeze(0).expand(3, -1)
        else:
            out[:, b, valid_mask] = _compute_canvas_single(
                ids, pos2d, bounds, ts, special_token_ids, start_pos=start_pos
            )
    return out


def compute_canvas_rope_index(
    input_ids,
    attention_mask,
    image_bounds,
    target_sizes,
    special_token_ids,
    start_pos: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build canvas ``(3, batch, seq)`` position ids and decode ``rope_deltas``."""
    position_ids = compute_canvas_position_ids(
        input_ids, attention_mask, image_bounds, target_sizes, special_token_ids, start_pos=start_pos
    )
    if attention_mask is not None:
        seq_lens = attention_mask.sum(-1)
        if seq_lens.ndim == 0:
            seq_lens = seq_lens.unsqueeze(0)
    else:
        seq_lens = torch.full((position_ids.shape[1],), position_ids.shape[2], device=input_ids.device)
    deltas = position_ids.amax(dim=(0, 2)).unsqueeze(1) + 1 - seq_lens.unsqueeze(1)
    return position_ids, deltas.long()


def get_rope_index(
    input_ids,
    attention_mask,
    image_bounds,
    target_sizes,
    special_token_ids,
    *,
    mrope_mode=None,
    start_pos: int = 0,
):
    if not uses_mrope_canvas(mrope_mode):
        position_ids = expand_1d_position_ids_to_3d(input_ids, attention_mask)
        batch_size = input_ids.shape[0] if input_ids.ndim > 1 else 1
        return position_ids, torch.zeros(batch_size, 1, dtype=torch.long, device=input_ids.device)
    return compute_canvas_rope_index(
        input_ids, attention_mask, image_bounds, target_sizes, special_token_ids, start_pos=start_pos
    )


# ---------------------------------------------------------------------------
# Incremental (streaming / duplex) canvas positions
# ---------------------------------------------------------------------------
#
# ``get_rope_index`` reverse-engineers the canvas layout from a complete
# ``input_ids`` sequence. The duplex path never materializes that sequence:
# ``StreamDecoder.feed`` receives one embedding block at a time. ``CanvasStreamPositions``
# emits the same T/H/W forward, one feed at a time, and carries the cursor across feeds.


class CanvasImageSpec:
    """Structural description of one image group in the duplex feed stream.

    Layout::

        <image> thumb*n_thumb </image>
        [ <slice> tok*n_slice </slice> ]*cols  [row_sep]
        ... (rows of slices)

    ``row_sep_len`` is the number of ``\\n`` tokens between slice rows.
    """

    __slots__ = ("thumb_tokens", "thumb_grid", "rows", "cols", "slice_tokens", "slice_grid", "row_sep_len")

    def __init__(
        self,
        thumb_tokens: int,
        thumb_grid: tuple[int, int],
        rows: int = 0,
        cols: int = 0,
        slice_tokens: int = 0,
        slice_grid: tuple[int, int] = (0, 0),
        row_sep_len: int = 1,
    ):
        self.thumb_tokens = int(thumb_tokens)
        self.thumb_grid = (int(thumb_grid[0]), int(thumb_grid[1]))
        self.rows = int(rows)
        self.cols = int(cols)
        self.slice_tokens = int(slice_tokens)
        self.slice_grid = (int(slice_grid[0]), int(slice_grid[1]))
        self.row_sep_len = int(row_sep_len)

    @property
    def num_slices(self) -> int:
        return self.rows * self.cols

    @property
    def num_tokens(self) -> int:
        n = 1 + self.thumb_tokens + 1
        if self.num_slices:
            n += self.num_slices * (1 + self.slice_tokens + 1)
            n += (self.rows - 1) * self.row_sep_len
        return n


class CanvasStreamPositions:
    """Forward-only canvas M-RoPE position emitter for incremental feeds.

    * ``text_pos`` — channel 0, one step per token (including image tokens).
    * ``pos`` — shared T/H/W cursor. Text advances it by one per token; an image
      group consumes only ``max(canvas_H, canvas_W) + 1``.

    Emitters return ``(4, 1, L)`` laid out as ``[text, T, H, W]``.
    """

    def __init__(self, device=None):
        self.device = device
        self.pos = 0
        self.text_pos = 0

    def reset(self) -> None:
        self.pos = 0
        self.text_pos = 0

    def state(self) -> dict:
        return {"pos": self.pos, "text_pos": self.text_pos}

    def load_state(self, state: dict) -> None:
        self.pos = int(state["pos"])
        self.text_pos = int(state["text_pos"])

    def _new_block(self, length: int) -> torch.Tensor:
        return torch.zeros(4, 1, length, dtype=torch.long, device=self.device)

    def _advance_text_channel(self, out: torch.Tensor, length: int) -> None:
        out[0, 0, :] = torch.arange(self.text_pos, self.text_pos + length, device=self.device, dtype=torch.long)
        self.text_pos += length

    def text(self, length: int) -> torch.Tensor:
        if length <= 0:
            return self._new_block(0)
        out = self._new_block(length)
        self._advance_text_channel(out, length)
        span = torch.arange(self.pos, self.pos + length, device=self.device, dtype=torch.long)
        out[1:, 0, :] = span.unsqueeze(0).expand(3, -1)
        self.pos += length
        return out

    def image(self, spec: CanvasImageSpec) -> torch.Tensor:
        total = spec.num_tokens
        out = self._new_block(total)
        self._advance_text_channel(out, total)

        base = self.pos
        halo_lo = max(base - 1, 0)
        llm_th, llm_tw = spec.thumb_grid
        rows, cols = spec.rows, spec.cols
        sh, sw = spec.slice_grid
        has_slices = spec.num_slices > 0

        if has_slices:
            canvas_h = rows * sh
            canvas_w = cols * sw
        else:
            canvas_h = max(llm_th, 1)
            canvas_w = max(llm_tw, 1)

        out[1:, 0, :] = base

        cur = 0
        out[2, 0, cur] = halo_lo
        out[3, 0, cur] = halo_lo
        cur += 1

        n_thumb = spec.thumb_tokens
        if llm_th > 0 and llm_tw > 0 and llm_th * llm_tw == n_thumb:
            if has_slices and canvas_h > 0 and canvas_w > 0:
                h_c = torch.linspace(0, canvas_h - 1, llm_th, device=self.device).round().long()
                w_c = torch.linspace(0, canvas_w - 1, llm_tw, device=self.device).round().long()
            else:
                h_c = torch.arange(llm_th, device=self.device)
                w_c = torch.arange(llm_tw, device=self.device)
            h_idx = h_c.view(-1, 1).expand(-1, llm_tw).reshape(-1)
            w_idx = w_c.view(1, -1).expand(llm_th, -1).reshape(-1)
            out[2, 0, cur : cur + n_thumb] = h_idx + base
            out[3, 0, cur : cur + n_thumb] = w_idx + base
        else:
            fallback = torch.arange(n_thumb, device=self.device, dtype=torch.long) + base
            out[1, 0, cur : cur + n_thumb] = fallback
            out[2, 0, cur : cur + n_thumb] = fallback
            out[3, 0, cur : cur + n_thumb] = fallback
        cur += n_thumb

        out[2, 0, cur] = base + canvas_h
        out[3, 0, cur] = base + canvas_w
        cur += 1

        if has_slices:
            n_s = spec.slice_tokens
            for k in range(spec.num_slices):
                gr, gc = k // cols, k % cols
                h_off, w_off = gr * sh, gc * sw

                out[2, 0, cur] = base + h_off
                out[3, 0, cur] = base + w_off
                cur += 1

                if sh > 0 and sw > 0 and sh * sw == n_s:
                    h_idx = torch.arange(sh, device=self.device).view(-1, 1).expand(-1, sw).reshape(-1)
                    w_idx = torch.arange(sw, device=self.device).view(1, -1).expand(sh, -1).reshape(-1)
                    out[2, 0, cur : cur + n_s] = h_idx + h_off + base
                    out[3, 0, cur : cur + n_s] = w_idx + w_off + base
                else:
                    fallback = torch.arange(n_s, device=self.device, dtype=torch.long) + base
                    out[1, 0, cur : cur + n_s] = fallback
                    out[2, 0, cur : cur + n_s] = fallback
                    out[3, 0, cur : cur + n_s] = fallback
                cur += n_s

                if sh > 0 and sw > 0:
                    out[2, 0, cur] = base + h_off + sh - 1
                    out[3, 0, cur] = base + w_off + sw - 1
                else:
                    out[2, 0, cur] = base + h_off
                    out[3, 0, cur] = base + w_off
                cur += 1

                is_row_end = gc == cols - 1
                if is_row_end and gr < rows - 1 and spec.row_sep_len > 0:
                    boundary_h = (gr + 1) * sh - 1
                    right_edge_w = cols * sw
                    out[2, 0, cur : cur + spec.row_sep_len] = base + boundary_h
                    out[3, 0, cur : cur + spec.row_sep_len] = base + right_edge_w
                    cur += spec.row_sep_len

        if cur != total:
            raise RuntimeError(f"canvas image emitter wrote {cur} of {total} tokens")
        self.pos = base + max(canvas_h, canvas_w) + 1
        return out
