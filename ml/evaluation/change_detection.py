"""Registration-aware historical waste and leachate change detection utilities (Phase 4E)."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw


VALID_TIERS = ("Tier_A", "Tier_B", "Tier_C")


def enforce_registration_tier_policy(tier: str) -> str:
    """Enforce strict registration-tier eligibility before any change calculation."""
    if tier == "Tier_A":
        return "pixel_level_change"
    if tier == "Tier_B":
        return "area_uncertainty_only"
    if tier == "Tier_C":
        return "excluded_diagnostic_only"
    raise ValueError(f"Unknown registration tier: {tier!r}. Expected one of {VALID_TIERS}.")


def compute_pixel_change_analysis(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    common_valid: np.ndarray,
    pixel_area_a_m2: float,
    pixel_area_b_m2: float,
    interval_years: int = 3,
    tier: str = "Tier_A",
) -> dict[str, Any]:
    """Compute exact 7-category pixel-level transitions and geodesic area change for Tier A pairs."""
    policy = enforce_registration_tier_policy(tier)
    if policy != "pixel_level_change":
        raise RuntimeError(
            f"Pixel-level change analysis is forbidden for {tier} ({policy}). Use area-uncertainty estimation or exclude."
        )

    valid = np.asarray(common_valid, dtype=bool)
    pa = np.asarray(pred_a, dtype=np.uint8)
    pb = np.asarray(pred_b, dtype=np.uint8)
    # Exclude explicit ignore_index=255 if present in inputs
    valid = valid & (pa != 255) & (pb != 255)

    valid_px = int(valid.sum())
    invalid_px = int((~valid).sum())
    if valid_px == 0:
        raise ValueError("Common valid pixel mask is empty; cannot compute pixel-level change.")

    # Use earlier grid geodesic pixel area when aligned (equals later grid on exact_grid_aligned); average if slightly different
    px_area_m2 = float(0.5 * (float(pixel_area_a_m2) + float(pixel_area_b_m2)))

    # Per-date pixel counts on common valid region
    ea_bg_px = int(((pa == 0) & valid).sum())
    ea_l_px = int(((pa == 1) & valid).sum())
    ea_w_px = int(((pa == 2) & valid).sum())

    la_bg_px = int(((pb == 0) & valid).sum())
    la_l_px = int(((pb == 1) & valid).sum())
    la_w_px = int(((pb == 2) & valid).sum())

    # 7 required change categories
    a_w = (pa == 2) & valid
    b_w = (pb == 2) & valid
    w_new_px = int((~a_w & b_w).sum())
    w_pers_px = int((a_w & b_w).sum())
    w_rem_px = int((a_w & ~b_w).sum())

    unchanged_bg_px = int(((pa == 0) & (pb == 0) & valid).sum())

    a_l = (pa == 1) & valid
    b_l = (pb == 1) & valid
    l_new_px = int((~a_l & b_l).sum())
    l_pers_px = int((a_l & b_l).sum())
    l_rem_px = int((a_l & ~b_l).sum())

    # Conservation identities
    w_net_px = w_new_px - w_rem_px
    l_net_px = l_new_px - l_rem_px
    conservation_ok = (
        ea_w_px == (w_pers_px + w_rem_px)
        and la_w_px == (w_pers_px + w_new_px)
        and (la_w_px - ea_w_px) == w_net_px
        and ea_l_px == (l_pers_px + l_rem_px)
        and la_l_px == (l_pers_px + l_new_px)
        and (la_l_px - ea_l_px) == l_net_px
    )

    ea_w_m2 = ea_w_px * float(pixel_area_a_m2)
    la_w_m2 = la_w_px * float(pixel_area_b_m2)
    w_gain_m2 = w_new_px * px_area_m2
    w_pers_m2 = w_pers_px * px_area_m2
    w_loss_m2 = w_rem_px * px_area_m2
    w_net_m2 = la_w_m2 - ea_w_m2
    w_pct_change = round(100.0 * w_net_m2 / ea_w_m2, 2) if ea_w_m2 > 0.0 else None

    ea_l_m2 = ea_l_px * float(pixel_area_a_m2)
    la_l_m2 = la_l_px * float(pixel_area_b_m2)
    l_net_m2 = la_l_m2 - ea_l_m2
    l_pct_change = round(100.0 * l_net_m2 / ea_l_m2, 2) if ea_l_m2 > 0.0 else None

    return {
        "common_valid_pixels": valid_px,
        "excluded_invalid_pixels": invalid_px,
        "pixel_area_a_m2": round(float(pixel_area_a_m2), 6),
        "pixel_area_b_m2": round(float(pixel_area_b_m2), 6),
        "common_pixel_area_m2": round(px_area_m2, 6),
        "earlier_counts": {"background_px": ea_bg_px, "leachate_px": ea_l_px, "waste_px": ea_w_px},
        "later_counts": {"background_px": la_bg_px, "leachate_px": la_l_px, "waste_px": la_w_px},
        "change_categories_px": {
            "1_newly_detected_waste_px": w_new_px,
            "2_persistent_waste_px": w_pers_px,
            "3_removed_or_undetected_waste_px": w_rem_px,
            "4_unchanged_background_px": unchanged_bg_px,
            "5_new_leachate_px": l_new_px,
            "6_persistent_leachate_px": l_pers_px,
            "7_removed_or_undetected_leachate_px": l_rem_px,
        },
        "waste_metrics": {
            "earlier_area_m2": round(ea_w_m2, 2),
            "later_area_m2": round(la_w_m2, 2),
            "gain_area_m2": round(w_gain_m2, 2),
            "persistent_area_m2": round(w_pers_m2, 2),
            "loss_area_m2": round(w_loss_m2, 2),
            "net_change_m2": round(w_net_m2, 2),
            "pct_change": w_pct_change,
            "annualized_net_change_m2_yr": round(w_net_m2 / interval_years, 2) if interval_years > 0 else None,
        },
        "leachate_metrics": {
            "earlier_area_m2": round(ea_l_m2, 2),
            "later_area_m2": round(la_l_m2, 2),
            "new_area_m2": round(l_new_px * px_area_m2, 2),
            "persistent_area_m2": round(l_pers_px * px_area_m2, 2),
            "removed_area_m2": round(l_rem_px * px_area_m2, 2),
            "net_change_m2": round(l_net_m2, 2),
            "pct_change": l_pct_change,
        },
        "conservation_ok": bool(conservation_ok),
    }


def compute_tier_b_area_estimate(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    valid_a: np.ndarray,
    valid_b: np.ndarray,
    pixel_area_a_m2: float,
    pixel_area_b_m2: float,
    prob_waste_a: np.ndarray | None = None,
    prob_waste_b: np.ndarray | None = None,
    assumed_shift_radius_px: int = 3,
    footprint_iou: float = 1.0,
) -> dict[str, Any]:
    """Uncertainty-aware area-change summary for Tier B pairs without pixel-level correspondence."""
    va = np.asarray(valid_a, dtype=bool) & (pred_a != 255)
    vb = np.asarray(valid_b, dtype=bool) & (pred_b != 255)
    va_frac = float(va.mean())
    vb_frac = float(vb.mean())

    w_a = (pred_a == 2) & va
    w_b = (pred_b == 2) & vb
    area_a = float(w_a.sum() * pixel_area_a_m2)
    area_b = float(w_b.sum() * pixel_area_b_m2)
    net_m2 = area_b - area_a

    # Missing or unusable geometry / sparse valid coverage => indeterminate rather than fabricated confidence
    if footprint_iou < 0.90 or va_frac < 0.50 or vb_frac < 0.50 or assumed_shift_radius_px < 0:
        return {
            "eligible_for_pixel_change": False,
            "earlier_waste_area_m2": round(area_a, 2),
            "later_waste_area_m2": round(area_b, 2),
            "estimated_net_change_m2": round(net_m2, 2),
            "registration_uncertainty_m2": None,
            "segmentation_uncertainty_m2": None,
            "total_uncertainty_m2": None,
            "confidence_classification": "indeterminate",
            "reason": "insufficient_valid_coverage_or_overlap",
        }

    # Boundary-ring sensitivity for positional jitter (+/- assumed_shift_radius_px)
    k = max(1, int(assumed_shift_radius_px) * 2 + 1)
    kernel = np.ones((k, k), dtype=np.uint8)
    ring_a = cv2.dilate(w_a.astype(np.uint8), kernel) ^ cv2.erode(w_a.astype(np.uint8), kernel)
    ring_b = cv2.dilate(w_b.astype(np.uint8), kernel) ^ cv2.erode(w_b.astype(np.uint8), kernel)
    reg_unc_a = 0.5 * float((ring_a > 0).sum()) * float(pixel_area_a_m2)
    reg_unc_b = 0.5 * float((ring_b > 0).sum()) * float(pixel_area_b_m2)
    reg_unc_m2 = float(math.hypot(reg_unc_a, reg_unc_b))

    # Segmentation probability margin uncertainty around waste decision boundary (p in [0.25, 0.75])
    if prob_waste_a is not None and prob_waste_b is not None:
        amb_a = float(((prob_waste_a >= 0.25) & (prob_waste_a <= 0.75) & va).sum()) * float(pixel_area_a_m2)
        amb_b = float(((prob_waste_b >= 0.25) & (prob_waste_b <= 0.75) & vb).sum()) * float(pixel_area_b_m2)
        seg_unc_m2 = 0.5 * float(math.hypot(amb_a, amb_b))
    else:
        seg_unc_m2 = None

    total_unc_m2 = float(math.hypot(reg_unc_m2, seg_unc_m2)) if seg_unc_m2 is not None else reg_unc_m2
    if area_a == 0.0 and area_b == 0.0:
        conf_cls = "high_confidence_no_waste"
    elif abs(net_m2) > 2.0 * total_unc_m2 and abs(net_m2) > 50.0:
        conf_cls = "high_confidence_change"
    elif abs(net_m2) > total_unc_m2:
        conf_cls = "moderate_confidence_change"
    else:
        conf_cls = "uncertain_within_error_band"

    return {
        "eligible_for_pixel_change": False,
        "earlier_waste_area_m2": round(area_a, 2),
        "later_waste_area_m2": round(area_b, 2),
        "estimated_net_change_m2": round(net_m2, 2),
        "registration_uncertainty_m2": round(reg_unc_m2, 2),
        "segmentation_uncertainty_m2": round(seg_unc_m2, 2) if seg_unc_m2 is not None else None,
        "total_uncertainty_m2": round(total_unc_m2, 2),
        "confidence_classification": conf_cls,
        "reason": None,
    }


@torch.inference_mode()
def infer_single_image(
    model: nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, Any]:
    """Run deterministic inference returning prediction mask and probability/confidence summaries."""
    model.eval()
    x = image_tensor.unsqueeze(0).to(device)
    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.amp.autocast("cuda", enabled=amp_enabled):
        logits = model(x)
    probs = F.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()  # (3, H, W)
    pred = np.argmax(probs, axis=0).astype(np.uint8)
    max_prob = np.max(probs, axis=0)
    fg_sel = pred > 0
    return {
        "pred": pred,
        "probs": probs,
        "mean_max_prob": round(float(max_prob.mean()), 5),
        "mean_fg_confidence": round(float(max_prob[fg_sel].mean()), 5) if fg_sel.any() else None,
        "mean_waste_prob_on_pred_waste": round(float(probs[2][pred == 2].mean()), 5) if (pred == 2).any() else None,
        "mean_leachate_prob_on_pred_leachate": round(float(probs[1][pred == 1].mean()), 5) if (pred == 1).any() else None,
    }


def _colorize_semantic(mask: np.ndarray) -> np.ndarray:
    palette = {0: (25, 25, 25), 1: (0, 140, 255), 2: (255, 65, 54), 255: (140, 140, 140)}
    vis = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
    for k, col in palette.items():
        vis[mask == k] = col
    return vis


def _render_waste_change_tile(pred_a: np.ndarray, pred_b: np.ndarray, common_valid: np.ndarray) -> np.ndarray:
    # Red=New waste, Yellow=Persistent waste, Blue=Removed/no-longer-detected waste, Dark=BG, Black=Invalid
    vis = np.full((pred_a.shape[0], pred_a.shape[1], 3), 40, dtype=np.uint8)
    a_w = pred_a == 2
    b_w = pred_b == 2
    vis[~a_w & b_w & common_valid] = (230, 45, 45)
    vis[a_w & b_w & common_valid] = (250, 210, 40)
    vis[a_w & ~b_w & common_valid] = (50, 130, 240)
    vis[~common_valid] = (0, 0, 0)
    return vis


def _overlay_change_on_rgb(rgb_b: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, common_valid: np.ndarray) -> np.ndarray:
    out = rgb_b.astype(np.float32).copy()
    chg = _render_waste_change_tile(pred_a, pred_b, common_valid).astype(np.float32)
    fg = ((pred_a == 2) | (pred_b == 2)) & common_valid
    if fg.any():
        out[fg] = 0.45 * out[fg] + 0.55 * chg[fg]
    return np.clip(out, 0, 255).astype(np.uint8)


def render_tier_a_pair_gallery(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    gt_a: np.ndarray,
    gt_b: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    common_valid: np.ndarray,
    header_text: str,
    out_path: Path,
) -> None:
    """Save 8-panel (2x4) 512x512 gallery for a Tier A pair."""
    h, w, _ = rgb_a.shape
    gt_a_v = np.where(common_valid, gt_a, np.uint8(255))
    gt_b_v = np.where(common_valid, gt_b, np.uint8(255))
    pa_v = np.where(common_valid, pred_a, np.uint8(255))
    pb_v = np.where(common_valid, pred_b, np.uint8(255))

    tiles = [
        (rgb_a, "1. Earlier RGB"),
        (rgb_b, "2. Later RGB"),
        (_colorize_semantic(gt_a_v), "3. Earlier GT"),
        (_colorize_semantic(gt_b_v), "4. Later GT"),
        (_colorize_semantic(pa_v), "5. Earlier Pred"),
        (_colorize_semantic(pb_v), "6. Later Pred"),
        (_render_waste_change_tile(pred_a, pred_b, common_valid), "7. Waste Change (R=New Y=Pers B=Gone)"),
        (_overlay_change_on_rgb(rgb_b, pred_a, pred_b, common_valid), "8. Change Overlay on Later RGB"),
    ]
    hdr = 42
    row_lbl_h = 22
    canvas = Image.new("RGB", (w * 4, hdr + (h + row_lbl_h) * 2), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 10), header_text, fill=(15, 15, 15))
    for idx, (tile, lbl) in enumerate(tiles):
        r = idx // 4
        c = idx % 4
        y0 = hdr + r * (h + row_lbl_h)
        x0 = c * w
        draw.text((x0 + 8, y0 + 3), lbl, fill=(30, 30, 30))
        canvas.paste(Image.fromarray(tile), (x0, y0 + row_lbl_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


CHANGE_CATEGORY_INCREASE = "Increase in visible waste"
CHANGE_CATEGORY_DECREASE = "Decrease in visible waste"
CHANGE_CATEGORY_NO_CHANGE = "No detectable change within the supported tolerance"
CHANGE_CATEGORY_INDETERMINATE = "Indeterminate"


def compute_preprocessing_hash(
    norm_mean: list[float] | tuple[float, ...],
    norm_std: list[float] | tuple[float, ...],
    input_size: tuple[int, int] = (512, 512),
    decision_rule: str = "argmax_3class_ignore255",
) -> str:
    """Return a deterministic SHA-256 hash identifying preprocessing + prediction rule."""
    spec = {
        "mean": [round(float(v), 6) for v in norm_mean],
        "std": [round(float(v), 6) for v in norm_std],
        "input_size": [int(input_size[0]), int(input_size[1])],
        "decision_rule": decision_rule,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()


def _boundary_ring_area_m2(mask_bool: np.ndarray, valid: np.ndarray, px_area_m2: float, radius_px: int) -> float:
    if not mask_bool.any() or radius_px <= 0:
        return 0.0
    k = int(radius_px) * 2 + 1
    kernel = np.ones((k, k), dtype=np.uint8)
    u8 = mask_bool.astype(np.uint8)
    ring = (cv2.dilate(u8, kernel) ^ cv2.erode(u8, kernel)) > 0
    return 0.5 * float((ring & valid).sum()) * float(px_area_m2)


def compute_common_support_area_and_uncertainty(
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    common_valid: np.ndarray,
    pixel_area_a_m2: float,
    pixel_area_b_m2: float,
    prob_waste_a: np.ndarray | None = None,
    prob_waste_b: np.ndarray | None = None,
    footprint_iou: float = 1.0,
    radii: tuple[int, ...] = (1, 3, 5),
) -> dict[str, Any]:
    """Compute common-support waste & leachate areas and multi-source sensitivity bands (not CIs)."""
    pa = np.asarray(pred_a, dtype=np.uint8)
    pb = np.asarray(pred_b, dtype=np.uint8)
    valid = np.asarray(common_valid, dtype=bool) & (pa != 255) & (pb != 255)
    valid_px = int(valid.sum())
    valid_frac = float(valid.mean()) if valid.size > 0 else 0.0
    common_px_area = float(0.5 * (float(pixel_area_a_m2) + float(pixel_area_b_m2)))
    shared_valid_area_m2 = float(valid_px * common_px_area)

    w_a = (pa == 2) & valid
    w_b = (pb == 2) & valid
    l_a = (pa == 1) & valid
    l_b = (pb == 1) & valid

    w_px_a, w_px_b = int(w_a.sum()), int(w_b.sum())
    l_px_a, l_px_b = int(l_a.sum()), int(l_b.sum())

    w_area_a = float(w_px_a * common_px_area)
    w_area_b = float(w_px_b * common_px_area)
    w_net = w_area_b - w_area_a
    w_abs = abs(w_net)
    w_rel = round(w_net / w_area_a, 4) if w_area_a > 0.0 else None

    l_area_a = float(l_px_a * common_px_area)
    l_area_b = float(l_px_b * common_px_area)
    l_net = l_area_b - l_area_a
    l_abs = abs(l_net)
    l_rel = round(l_net / l_area_a, 4) if l_area_a > 0.0 else None

    fg_prop_a = float(((pa == 1) | (pa == 2))[valid].mean()) if valid_px > 0 else 0.0
    fg_prop_b = float(((pb == 1) | (pb == 2))[valid].mean()) if valid_px > 0 else 0.0

    support_ok = bool(valid_px > 0 and valid_frac >= 0.50 and footprint_iou >= 0.90)
    if not support_ok:
        return {
            "support_ok": False,
            "common_valid_pixels": valid_px,
            "common_valid_fraction": round(valid_frac, 6),
            "shared_valid_area_m2": round(shared_valid_area_m2, 2),
            "waste": {
                "earlier_px": w_px_a,
                "later_px": w_px_b,
                "earlier_area_m2": None,
                "later_area_m2": None,
                "net_change_m2": None,
                "abs_change_m2": None,
                "rel_change": None,
            },
            "leachate": {
                "earlier_px": l_px_a,
                "later_px": l_px_b,
                "earlier_area_m2": None,
                "later_area_m2": None,
                "net_change_m2": None,
                "abs_change_m2": None,
                "rel_change": None,
            },
            "foreground_proportion": {"earlier": round(fg_prop_a, 6), "later": round(fg_prop_b, 6)},
            "uncertainty": {
                "sensitivity_type": "indeterminate_insufficient_support",
                "registration_sensitivity_m2": {},
                "segmentation_uncertainty_m2": None,
                "resolution_discrepancy_m2": None,
                "combined_sensitivity_m2": {},
                "primary_3px_range_m2": None,
            },
        }

    # Source A: Registration boundary-dilation sensitivity at r in {1, 3, 5} px
    reg_sens: dict[str, float] = {}
    for r in radii:
        ra = _boundary_ring_area_m2(w_a, valid, common_px_area, r)
        rb = _boundary_ring_area_m2(w_b, valid, common_px_area, r)
        reg_sens[f"r_{r}px"] = round(float(math.hypot(ra, rb)), 2)

    # Source B: Segmentation decision-margin sensitivity (p_waste in [0.25, 0.75])
    if prob_waste_a is not None and prob_waste_b is not None:
        amb_a = float(((prob_waste_a >= 0.25) & (prob_waste_a <= 0.75) & valid).sum()) * common_px_area
        amb_b = float(((prob_waste_b >= 0.25) & (prob_waste_b <= 0.75) & valid).sum()) * common_px_area
        seg_unc_m2 = round(0.5 * float(math.hypot(amb_a, amb_b)), 2)
    else:
        seg_unc_m2 = None

    # Source C: Pixel-spacing / geodesic resolution difference between dates
    res_unc_m2 = round(abs(float(pixel_area_a_m2) - float(pixel_area_b_m2)) * max(w_px_a, w_px_b), 2)

    combined_sens: dict[str, float] = {}
    for r_key, r_val in reg_sens.items():
        terms = [r_val, res_unc_m2]
        if seg_unc_m2 is not None:
            terms.append(seg_unc_m2)
        combined_sens[r_key] = round(float(math.sqrt(sum(t * t for t in terms))), 2)

    primary_band = combined_sens.get("r_3px")
    range_3px = (
        [round(w_net - primary_band, 2), round(w_net + primary_band, 2)]
        if primary_band is not None
        else None
    )

    return {
        "support_ok": True,
        "common_valid_pixels": valid_px,
        "common_valid_fraction": round(valid_frac, 6),
        "shared_valid_area_m2": round(shared_valid_area_m2, 2),
        "waste": {
            "earlier_px": w_px_a,
            "later_px": w_px_b,
            "earlier_area_m2": round(w_area_a, 2),
            "later_area_m2": round(w_area_b, 2),
            "net_change_m2": round(w_net, 2),
            "abs_change_m2": round(w_abs, 2),
            "rel_change": w_rel,
        },
        "leachate": {
            "earlier_px": l_px_a,
            "later_px": l_px_b,
            "earlier_area_m2": round(l_area_a, 2),
            "later_area_m2": round(l_area_b, 2),
            "net_change_m2": round(l_net, 2),
            "abs_change_m2": round(l_abs, 2),
            "rel_change": l_rel,
        },
        "foreground_proportion": {"earlier": round(fg_prop_a, 6), "later": round(fg_prop_b, 6)},
        "uncertainty": {
            "sensitivity_type": "heuristic_boundary_and_margin_sensitivity_not_calibrated_ci",
            "registration_sensitivity_m2": reg_sens,
            "segmentation_uncertainty_m2": seg_unc_m2,
            "resolution_discrepancy_m2": res_unc_m2,
            "combined_sensitivity_m2": combined_sens,
            "primary_3px_range_m2": range_3px,
        },
    }


def classify_waste_change(
    earlier_waste_px: int,
    later_waste_px: int,
    net_change_m2: float | None,
    combined_uncertainty_3px_m2: float | None,
    segmentation_uncertainty_m2: float | None,
    support_ok: bool,
    tier: str,
) -> dict[str, str]:
    """Apply frozen change-classification policy with abstention when uncertainty spans zero."""
    raw_dir = (
        "unknown"
        if (net_change_m2 is None or not support_ok)
        else ("increase" if net_change_m2 > 0.0 else ("decrease" if net_change_m2 < 0.0 else "stable"))
    )

    if tier == "Tier_C" or not support_ok or net_change_m2 is None or combined_uncertainty_3px_m2 is None:
        return {"raw_direction": raw_dir, "change_classification": CHANGE_CATEGORY_INDETERMINATE}

    low = net_change_m2 - combined_uncertainty_3px_m2
    high = net_change_m2 + combined_uncertainty_3px_m2

    if low > 0.0:
        cls = CHANGE_CATEGORY_INCREASE
    elif high < 0.0:
        cls = CHANGE_CATEGORY_DECREASE
    elif earlier_waste_px == 0 and later_waste_px == 0 and (segmentation_uncertainty_m2 is not None and segmentation_uncertainty_m2 == 0.0):
        # Clean zero-foreground stability criterion with zero ambiguous probability boundary
        cls = CHANGE_CATEGORY_NO_CHANGE
    else:
        # Estimated change range spans zero => classify as Indeterminate
        cls = CHANGE_CATEGORY_INDETERMINATE

    return {"raw_direction": raw_dir, "change_classification": cls}


def render_tier_b_comparison_panel(
    rgb_a: np.ndarray,
    rgb_b: np.ndarray,
    gt_a: np.ndarray,
    gt_b: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    common_valid: np.ndarray,
    header_lines: list[str],
    out_path: Path,
) -> None:
    """Save 8-panel diagnostic comparison for Tier B / Tier C visual inspection."""
    h, w, _ = rgb_a.shape
    gt_a_v = np.where(common_valid, gt_a, np.uint8(255))
    gt_b_v = np.where(common_valid, gt_b, np.uint8(255))
    pa_v = np.where(common_valid, pred_a, np.uint8(255))
    pb_v = np.where(common_valid, pred_b, np.uint8(255))

    def _overlay_sem(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
        out = rgb.astype(np.float32).copy()
        col = _colorize_semantic(mask).astype(np.float32)
        fg = (mask == 1) | (mask == 2)
        if fg.any():
            out[fg] = 0.55 * out[fg] + 0.45 * col[fg]
        return np.clip(out, 0, 255).astype(np.uint8)

    tiles = [
        (rgb_a, "1. Earlier Aerial"),
        (rgb_b, "2. Later Aerial"),
        (_colorize_semantic(gt_a_v), "3. Earlier GT"),
        (_colorize_semantic(gt_b_v), "4. Later GT"),
        (_colorize_semantic(pa_v), "5. Earlier Pred"),
        (_colorize_semantic(pb_v), "6. Later Pred"),
        (_overlay_sem(rgb_a, pa_v), "7. Earlier Overlay (Diagnostic)"),
        (_overlay_sem(rgb_b, pb_v), "8. Later Overlay (Diagnostic)"),
    ]
    hdr = 52
    row_lbl_h = 22
    canvas = Image.new("RGB", (w * 4, hdr + (h + row_lbl_h) * 2), (245, 245, 245))
    draw = ImageDraw.Draw(canvas)
    y_t = 6
    for line in header_lines[:2]:
        draw.text((8, y_t), line, fill=(15, 15, 15))
        y_t += 18
    for idx, (tile, lbl) in enumerate(tiles):
        r = idx // 4
        c = idx % 4
        y0 = hdr + r * (h + row_lbl_h)
        x0 = c * w
        draw.text((x0 + 8, y0 + 3), lbl, fill=(30, 30, 30))
        canvas.paste(Image.fromarray(tile), (x0, y0 + row_lbl_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def build_application_record(
    *,
    pair_id: str,
    site_id: str,
    leakage_group_id: str,
    earlier_year: int,
    later_year: int,
    footprint_bbox_epsg4326: list[float],
    registration_tier: str,
    earlier_waste_area_m2: float | None,
    later_waste_area_m2: float | None,
    net_waste_change_m2: float | None,
    uncertainty_range_m2: list[float] | None,
    change_classification: str,
    model_checkpoint_id: str,
    model_checkpoint_sha256: str,
    earlier_mask_path: str | None,
    later_mask_path: str | None,
    training_exposure_status: str,
    evidence_quality_flags: list[str],
    human_review_required: bool,
) -> dict[str, Any]:
    """Construct a schema-validated historical change record for backend/GeoJSON consumption."""
    return {
        "pair_id": str(pair_id),
        "site_id": str(site_id),
        "leakage_group_id": str(leakage_group_id),
        "earlier_year": int(earlier_year),
        "later_year": int(later_year),
        "observation_interval_years": int(later_year) - int(earlier_year),
        "footprint_bbox_epsg4326": [round(float(v), 7) for v in footprint_bbox_epsg4326],
        "registration_tier": str(registration_tier),
        "earlier_estimated_waste_area_m2": earlier_waste_area_m2,
        "later_estimated_waste_area_m2": later_waste_area_m2,
        "estimated_net_waste_change_m2": net_waste_change_m2,
        "uncertainty_sensitivity_range_m2": uncertainty_range_m2,
        "change_classification": str(change_classification),
        "model_checkpoint_id": str(model_checkpoint_id),
        "model_checkpoint_sha256": str(model_checkpoint_sha256),
        "earlier_prediction_mask_path": earlier_mask_path,
        "later_prediction_mask_path": later_mask_path,
        "training_exposure_status": str(training_exposure_status),
        "evidence_quality_flags": list(evidence_quality_flags),
        "human_review_required": bool(human_review_required),
        "legal_status": "unverified",
    }
