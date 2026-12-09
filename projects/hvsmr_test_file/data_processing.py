"""
data_processing.py
------------------
SAX-focused CMR data loading for motion-correction and super-resolution.

This module now supports two modes:

1. Legacy segmentation-only mode
   Columns:
       Normal_motion, Motion_record, Ds, Processed_HR_data

2. Multi-modal mode
   Expected columns can include:
       sax_lr_image, sax_lr_seg, sax_hr_image, sax_hr_seg
       ed_seg, es_seg, motion_record

For augmentation, the order is fixed exactly as requested, with rotation and
translation disabled for the current experiment:
    add noise -> brightness -> contrast -> sharpness -> normalization

Intensity transforms are applied to both LR and HR images.
"""

from __future__ import annotations

import copy
import os
from typing import Any
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import ndimage
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate

try:
    import nibabel as nib
except ModuleNotFoundError:  # pragma: no cover - optional dependency for local smoke tests
    nib = None


LEGACY_COLUMNS = {
    "lr_image": "Normal_motion",
    "motion": "Motion_record",
    "lr_seg": "Ds",
    "hr_seg": "Processed_HR_data",
}

MULTIMODAL_DEFAULT_COLUMNS = {
    "patient_id": ["Patient_ID", "patient_id", "patient id"],
    "motion": ["motion_record", "Motion_record"],
    "sax_lr_image": ["sax_lr_image", "Normal_motion_img", "Normal_motion", "lr img data path"],
    "sax_lr_seg": ["sax_lr_seg", "Ds", "motion_free_lr_seg", "lr seg data"],
    "sax_hr_image": ["sax_hr_image", "Processed_HR_image", "hr img data path"],
    "sax_hr_seg": ["sax_hr_seg", "Processed_HR_data", "hr_seg", "hr seg data"],
    "lax_2ch_image": ["lax_2ch_image", "two chamber img path"],
    "lax_2ch_seg": ["lax_2ch_seg", "two chamber seg path"],
    "lax_3ch_image": ["lax_3ch_image", "three chamber img path"],
    "lax_3ch_seg": ["lax_3ch_seg", "three chamber seg path"],
    "lax_4ch_image": ["lax_4ch_image", "four chamber img path"],
    "lax_4ch_seg": ["lax_4ch_seg", "four chamber seg path"],
    "ed_seg": ["ed_seg", "ED_seg"],
    "es_seg": ["es_seg", "ES_seg"],
}

# Canonical 4-class label convention used throughout training:
#   0 = background / all irrelevant structures
#   1 = LV cavity
#   2 = MYO
#   3 = RV cavity
#
# The WHS source labels are palette-encoded. Based on direct slice inspection
# of the current dataset, the cardiac classes we want are:
#   244 -> LV
#   205 -> MYO
#   88  -> RV
# Everything else is intentionally collapsed to background.
WHS_LABEL_REMAP = {
    244: 1,
    205: 2,
    88: 3,
}


def _collect_unique_labels_from_series(paths: pd.Series) -> list[int]:
    unique_values: set[int] = set()
    for value in paths.dropna().tolist():
        if not isinstance(value, str) or not value.strip():
            continue
        try:
            arr = _load_nii(value)
        except Exception:
            continue
        for label in np.unique(arr.astype(np.int64, copy=False)).tolist():
            unique_values.add(int(label))
    if not unique_values:
        return [0]
    return sorted(unique_values)


def _canonicalize_seg_labels(seg: np.ndarray | None) -> np.ndarray | None:
    if seg is None:
        return None
    raw = np.rint(np.asarray(seg)).astype(np.int64, copy=False)
    unique_vals = set(np.unique(raw).tolist())
    if unique_vals.issubset({0, 1, 2, 3}):
        return raw.astype(np.int64, copy=False)

    out = np.zeros(raw.shape, dtype=np.int64)
    for src_value, dst_value in WHS_LABEL_REMAP.items():
        out[raw == int(src_value)] = int(dst_value)
    return out


def _remap_seg_with_mapping(seg: np.ndarray | None, label_to_index: dict[int, int]) -> np.ndarray | None:
    if seg is None:
        return None
    raw = np.asarray(seg).astype(np.int64, copy=False)
    out = np.zeros(raw.shape, dtype=np.int64)
    unique_vals = np.unique(raw)
    for value in unique_vals.tolist():
        mapped = label_to_index.get(int(value), 0)
        out[raw == int(value)] = int(mapped)
    return out


def build_whs_dataframe(root_dir: str) -> pd.DataFrame:
    """
    Build a multimodal datalist from the resampled WHS folder structure only.

    Data source is fixed to:
        <root>/3D_MR_resampled_nii_WHS/<patient>/

    Supported naming variants inside each patient folder:
        SAX/... / SAX_SEG/...
        or resample_SAX/... for some special cases
    """
    root = Path(root_dir)
    resampled_root = root / "3D_MR_resampled_nii_WHS"
    if not resampled_root.exists():
        raise FileNotFoundError(f"Resampled WHS root not found: {resampled_root}")

    def pick_file(paths: list[Path]) -> str:
        for path in paths:
            if path.exists():
                return str(path)
        return ""

    patient_dirs = sorted([path for path in resampled_root.iterdir() if path.is_dir()])
    rows = []
    for patient_dir in patient_dirs:
        patient_id = patient_dir.name
        rows.append(
            {
                "Patient_ID": patient_id,
                "sax_lr_image": pick_file(
                    [
                        patient_dir / "SAX" / "SAX_stack_LR" / "resampled_img_SAX_stack_LR.nii.gz",
                        patient_dir / "SAX" / "resampled_img_SAX_stack_LR.nii.gz",
                        patient_dir / "resample_SAX" / "resample_SAX_stack_LR.nii.gz",
                    ]
                ),
                "sax_lr_seg": pick_file(
                    [
                        patient_dir / "SAX_SEG" / "SAX_stack_LR_SEG" / "resampled_img_SAX_stack_LR_SEG.nii.gz",
                        patient_dir / "SAX_SEG" / "resampled_img_SAX_stack_LR_SEG.nii.gz",
                        patient_dir / "resample_SAX" / "SAX_stack_LR_SEG.nii.gz",
                    ]
                ),
                "sax_hr_image": pick_file(
                    [
                        patient_dir / "SAX" / "SAX_stack_HR" / "resampled_img_SAX_stack_HR.nii.gz",
                        patient_dir / "SAX" / "resampled_img_SAX_stack_HR.nii.gz",
                        patient_dir / "resample_SAX" / "resample_SAX_stack_HR.nii.gz",
                    ]
                ),
                "sax_hr_seg": pick_file(
                    [
                        patient_dir / "SAX_SEG" / "SAX_stack_HR_SEG" / "resampled_img_SAX_stack_HR_SEG.nii.gz",
                        patient_dir / "SAX_SEG" / "resampled_img_SAX_stack_HR_SEG.nii.gz",
                        patient_dir / "resample_SAX" / "SAX_stack_HR_SEG.nii.gz",
                    ]
                ),
                "lax_2ch_image": pick_file(
                    list((patient_dir / "LAX").glob("two_chamber_*/*.nii.gz"))
                ),
                "lax_2ch_seg": pick_file(
                    list((patient_dir / "re-slice_LAX_SEG" / "two_chamber").glob("*.nii.gz"))
                ),
                "lax_3ch_image": pick_file(
                    list((patient_dir / "LAX").glob("three_chamber_*/*.nii.gz"))
                ),
                "lax_3ch_seg": pick_file(
                    list((patient_dir / "re-slice_LAX_SEG" / "three_chamber").glob("*.nii.gz"))
                ),
                "lax_4ch_image": pick_file(
                    list((patient_dir / "LAX").glob("four_chamber_*/*.nii.gz"))
                ),
                "lax_4ch_seg": pick_file(
                    list((patient_dir / "re-slice_LAX_SEG" / "four_chamber").glob("*.nii.gz"))
                ),
                "ed_seg": "",
                "es_seg": "",
                "motion_record": "",
            }
        )
    return pd.DataFrame(rows)


def _normalize_patient_column(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for candidate in ("Patient_ID", "patient_id", "patient id"):
        if candidate in out.columns:
            out = out.rename(columns={candidate: "Patient_ID"})
            break
    if "Patient_ID" not in out.columns:
        raise KeyError("Could not find patient id column in datalist.")
    out["Patient_ID"] = out["Patient_ID"].astype(str)
    return out


def load_dual_datalist(
    sax_datalist_path: str | pd.DataFrame,
    lax_datalist_path: str | pd.DataFrame,
) -> pd.DataFrame:
    if isinstance(sax_datalist_path, pd.DataFrame):
        sax_df = sax_datalist_path.copy()
    else:
        sax_df = pd.read_excel(sax_datalist_path)
    if isinstance(lax_datalist_path, pd.DataFrame):
        lax_df = lax_datalist_path.copy()
    else:
        lax_df = pd.read_excel(lax_datalist_path)

    sax_df = _normalize_patient_column(sax_df)
    lax_df = _normalize_patient_column(lax_df)
    merged = pd.merge(sax_df, lax_df, on="Patient_ID", how="left", suffixes=("", "_lax"))
    return merged.reset_index(drop=True)


def load_lv_slice_table(lv_slice_path: str | pd.DataFrame) -> pd.DataFrame:
    if isinstance(lv_slice_path, pd.DataFrame):
        raw = lv_slice_path.copy()
    else:
        raw = pd.read_excel(lv_slice_path, header=None)

    raw = raw.iloc[:, :6].copy()
    raw.columns = ["patient_raw", "resolution_raw", "a_raw", "b_raw", "x_raw", "y_raw"]
    header_row = raw.iloc[0].astype(str).str.lower().tolist()
    if header_row[:6] == ["patient", "resolution", "a", "b", "x", "y"]:
        raw = raw.iloc[1:].reset_index(drop=True)

    raw = raw.rename(
        columns={
            "patient_raw": "Patient_ID",
            "resolution_raw": "resolution",
            "a_raw": "a",
            "b_raw": "b",
            "x_raw": "x",
            "y_raw": "y",
        }
    )
    raw["Patient_ID"] = raw["Patient_ID"].astype(str)
    raw["resolution"] = raw["resolution"].astype(str).str.upper()
    raw = raw[raw["resolution"].isin({"LR", "HR"})].reset_index(drop=True)
    for col in ("a", "b", "x", "y"):
        raw[col] = pd.to_numeric(raw[col], errors="coerce").fillna(0).astype(int)

    lr = raw[raw["resolution"] == "LR"].copy().rename(
        columns={"a": "lv_lr_a", "b": "lv_lr_b", "x": "lv_lr_x", "y": "lv_lr_y"}
    )[["Patient_ID", "lv_lr_a", "lv_lr_b", "lv_lr_x", "lv_lr_y"]]
    hr = raw[raw["resolution"] == "HR"].copy().rename(
        columns={"a": "lv_hr_a", "b": "lv_hr_b", "x": "lv_hr_x", "y": "lv_hr_y"}
    )[["Patient_ID", "lv_hr_a", "lv_hr_b", "lv_hr_x", "lv_hr_y"]]
    merged = pd.merge(lr, hr, on="Patient_ID", how="outer")
    return merged.reset_index(drop=True)


def crop_or_pad(array: np.ndarray, target, value: float) -> np.ndarray:
    margin = np.array(target) - np.array(array.shape)
    padding = [(0, max(int(x), 0)) for x in margin]
    array = np.pad(array, padding, mode="constant", constant_values=value)

    for axis, diff in enumerate(margin):
        array = np.roll(array, shift=int(diff // 2), axis=axis)

    slices = tuple(slice(0, int(t)) for t in target)
    return array[slices]


def rotate_image(image: np.ndarray, degrees, order: int, fill_val: float | None = None) -> np.ndarray:
    if fill_val is None:
        fill_val = float(np.min(image))

    if image.ndim == 2:
        return ndimage.rotate(
            image,
            degrees,
            reshape=False,
            mode="constant",
            cval=fill_val,
            order=order,
        )

    if image.ndim == 3:
        out = np.zeros_like(image)
        for index in range(image.shape[-1]):
            out[..., index] = ndimage.rotate(
                image[..., index],
                degrees,
                reshape=False,
                mode="constant",
                cval=fill_val,
                order=order,
            )
        return out

    raise ValueError("Only 2-D and 3-D arrays are supported.")


def translate_image(image: np.ndarray, shift, order: int, fill_val: float | None = None) -> np.ndarray:
    if fill_val is None:
        fill_val = float(np.min(image))
    return ndimage.shift(
        image,
        shift=shift,
        order=order,
        mode="constant",
        cval=fill_val,
    ).astype(image.dtype, copy=False)


def _resample_xy_with_affine(
    volume: np.ndarray,
    affine: np.ndarray,
    zooms: tuple[float, ...],
    target_spacing_xy: tuple[float, float],
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    squeeze_depth = False
    if volume.ndim == 2:
        volume = volume[..., np.newaxis]
        squeeze_depth = True

    old_spacing = np.asarray(zooms[:3], dtype=np.float32)
    new_spacing = old_spacing.copy()
    new_spacing[0] = float(target_spacing_xy[0])
    new_spacing[1] = float(target_spacing_xy[1])

    zoom_factors = np.array(
        [
            old_spacing[0] / max(new_spacing[0], 1e-6),
            old_spacing[1] / max(new_spacing[1], 1e-6),
            1.0,
        ],
        dtype=np.float32,
    )
    new_shape = np.maximum(np.round(np.asarray(volume.shape[:3]) * zoom_factors).astype(int), 1)
    actual_zoom = new_shape / np.asarray(volume.shape[:3], dtype=np.float32)
    resampled = ndimage.zoom(volume, zoom=tuple(actual_zoom.tolist()), order=order)

    resampled_affine = np.asarray(affine, dtype=np.float32).copy()
    for axis in range(2):
        resampled_affine[:3, axis] = affine[:3, axis] / max(old_spacing[axis], 1e-6) * new_spacing[axis]
    out = resampled.astype(volume.dtype if order == 0 else np.float32, copy=False)
    if squeeze_depth:
        out = out[:, :, 0]
    return out, resampled_affine, new_spacing


def _resize_xy_to_target_with_affine(
    volume: np.ndarray,
    affine: np.ndarray,
    target_hw: tuple[int, int],
    order: int,
) -> tuple[np.ndarray, np.ndarray]:
    squeeze_depth = False
    if volume.ndim == 2:
        volume = volume[..., np.newaxis]
        squeeze_depth = True

    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    src_h, src_w, depth = volume.shape[:3]
    adjusted_affine = np.asarray(affine, dtype=np.float32).copy()
    zoom_hw = (
        target_h / max(src_h, 1),
        target_w / max(src_w, 1),
        1.0,
    )
    resized = ndimage.zoom(volume, zoom=zoom_hw, order=order)

    adjusted_affine[:3, 0] = adjusted_affine[:3, 0] * (src_h / max(target_h, 1))
    adjusted_affine[:3, 1] = adjusted_affine[:3, 1] * (src_w / max(target_w, 1))
    out = resized.astype(volume.dtype if order == 0 else np.float32, copy=False)
    if squeeze_depth:
        out = out[:, :, 0]
    return out, adjusted_affine


def _compute_seg_roi_bounds(
    seg_volume: np.ndarray | None,
    margin_ratio: float = 0.25,
    min_margin_px: int = 8,
) -> tuple[int, int, int, int] | None:
    if seg_volume is None:
        return None
    mask = seg_volume > 0
    if not np.any(mask):
        return None

    if mask.ndim == 2:
        ys, xs = np.where(mask)
    else:
        ys, xs, _ = np.where(mask)
    y0 = int(ys.min())
    y1 = int(ys.max()) + 1
    x0 = int(xs.min())
    x1 = int(xs.max()) + 1

    box_h = max(y1 - y0, 1)
    box_w = max(x1 - x0, 1)
    margin_y = max(int(round(box_h * margin_ratio)), int(min_margin_px))
    margin_x = max(int(round(box_w * margin_ratio)), int(min_margin_px))

    y0 = max(y0 - margin_y, 0)
    x0 = max(x0 - margin_x, 0)
    y1 = min(y1 + margin_y, seg_volume.shape[0])
    x1 = min(x1 + margin_x, seg_volume.shape[1])
    return y0, y1, x0, x1


def _crop_xy_volume_with_meta(
    volume: np.ndarray | None,
    meta: dict[str, Any] | None,
    bounds: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    if volume is None or bounds is None:
        return volume, meta

    y0, y1, x0, x1 = [int(v) for v in bounds]
    cropped = volume[y0:y1, x0:x1, ...]

    if meta is None:
        return cropped, meta

    new_meta = dict(meta)
    affine = np.asarray(meta["affine"], dtype=np.float32).copy()
    affine[:3, 3] = (
        affine[:3, 3]
        + affine[:3, 0] * float(y0)
        + affine[:3, 1] * float(x0)
    )
    new_meta["affine"] = affine
    new_meta["processed_shape"] = np.asarray(cropped.shape, dtype=np.int64)
    return cropped, new_meta


def _crop_pair_to_seg_roi(
    image_volume: np.ndarray | None,
    image_meta: dict[str, Any] | None,
    seg_volume: np.ndarray | None,
    seg_meta: dict[str, Any] | None,
    margin_ratio: float = 0.25,
    min_margin_px: int = 8,
) -> tuple[np.ndarray | None, dict[str, Any] | None, np.ndarray | None, dict[str, Any] | None]:
    bounds = _compute_seg_roi_bounds(seg_volume, margin_ratio=margin_ratio, min_margin_px=min_margin_px)
    image_volume, image_meta = _crop_xy_volume_with_meta(image_volume, image_meta, bounds)
    seg_volume, seg_meta = _crop_xy_volume_with_meta(seg_volume, seg_meta, bounds)
    return image_volume, image_meta, seg_volume, seg_meta


def _repair_lax_pair_from_raw_paths_for_no_myo(
    image_path: Any,
    seg_path: Any,
    target_hw: tuple[int, int] | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fallback for very large 2-D LAX images whose foreground was lost upstream.

    HVSMR LAX masks are extremely large single-slice images. The generic SAX
    geometry path can occasionally shrink/crop the LAX mask to all-background.
    This fallback crops directly around the raw segmentation foreground and then
    resizes to the training LAX plane size, preserving raw WHS-style labels
    (0/1/3). The no-MYO remap later converts 3 -> 2.
    """
    if target_hw is None or not _safe_exists(image_path) or not _safe_exists(seg_path):
        return None, None
    image_resolved = _resolve_nii_path(str(image_path))
    seg_resolved = _resolve_nii_path(str(seg_path))
    if image_resolved is None or seg_resolved is None:
        return None, None

    image = _load_nii(image_resolved)
    seg = _canonicalize_seg_labels(_load_nii(seg_resolved))
    if image is None or seg is None or not np.any(seg > 0):
        return None, None

    if image.ndim == 2:
        image = image[..., np.newaxis]
    if seg.ndim == 2:
        seg = seg[..., np.newaxis]
    if image.shape[:2] != seg.shape[:2]:
        return None, None

    bounds = _compute_seg_roi_bounds(seg, margin_ratio=0.35, min_margin_px=24)
    image, _ = _crop_xy_volume_with_meta(image, None, bounds)
    seg, _ = _crop_xy_volume_with_meta(seg, None, bounds)
    if image is None or seg is None or not np.any(seg > 0):
        return None, None

    target_h, target_w = int(target_hw[0]), int(target_hw[1])
    zoom_hw = (
        target_h / max(int(seg.shape[0]), 1),
        target_w / max(int(seg.shape[1]), 1),
        1.0,
    )
    image = ndimage.zoom(image, zoom=zoom_hw, order=1)
    seg = ndimage.zoom(seg, zoom=zoom_hw, order=0)
    image = _normalize_image(image)
    seg = np.rint(seg).astype(np.int64, copy=False)
    return image.astype(np.float32, copy=False), seg


def _prepare_volume_geometry(
    volume: np.ndarray,
    affine: np.ndarray,
    zooms: tuple[float, ...],
    target_hw: tuple[int, int] | None,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    current_volume = volume
    current_affine = np.asarray(affine, dtype=np.float32).copy()
    current_zooms = np.asarray(zooms[:3], dtype=np.float32).copy()

    if target_hw is not None:
        current_volume, current_affine, current_zooms = _resample_xy_with_affine(
            current_volume,
            current_affine,
            tuple(float(v) for v in current_zooms),
            target_spacing_xy=(1.0, 1.0),
            order=order,
        )
        current_volume, current_affine = _resize_xy_to_target_with_affine(
            current_volume,
            current_affine,
            target_hw=target_hw,
            order=order,
        )
        current_zooms[0] = float(np.linalg.norm(current_affine[:3, 0]))
        current_zooms[1] = float(np.linalg.norm(current_affine[:3, 1]))

    return current_volume, current_affine, current_zooms


def _apply_geometry_to_volume_and_meta(
    volume: np.ndarray | None,
    meta: dict[str, Any] | None,
    target_hw: tuple[int, int] | None,
    order: int,
    normalize: bool | None,
    nb_class: int,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    if volume is None or meta is None:
        return volume, meta

    current_affine = np.asarray(meta["affine"], dtype=np.float32)
    current_zooms = tuple(float(v) for v in np.asarray(meta["zooms"], dtype=np.float32))
    original_shape = tuple(int(dim) for dim in np.asarray(meta["original_shape"], dtype=np.int64))
    volume, affine, zooms_arr = _prepare_volume_geometry(
        volume,
        current_affine,
        current_zooms,
        target_hw=target_hw,
        order=order,
    )
    if normalize is True:
        volume = _normalize_image(volume)

    updated_meta = {
        "path": meta["path"],
        "affine": np.asarray(affine, dtype=np.float32),
        "zooms": np.asarray(zooms_arr, dtype=np.float32),
        "original_shape": np.asarray(original_shape, dtype=np.int64),
        "processed_shape": np.asarray(volume.shape, dtype=np.int64),
    }
    return volume, updated_meta


def _load_nii(path: str) -> np.ndarray:
    if nib is None:
        raise ModuleNotFoundError("nibabel is required to load NIfTI files.")
    resolved = _resolve_nii_path(path)
    if resolved is None:
        raise FileNotFoundError(f"Could not resolve NIfTI path from: {path}")
    nii = nib.load(resolved)
    data = nii.get_fdata().astype(np.float32)
    if data.size == 0 and len(nii.shape) > 0:
        return np.zeros(tuple(int(dim) for dim in nii.shape), dtype=np.float32)
    return data


def _load_nii_with_meta(path: str) -> tuple[np.ndarray, np.ndarray, tuple[float, ...]]:
    if nib is None:
        raise ModuleNotFoundError("nibabel is required to load NIfTI files.")
    resolved = _resolve_nii_path(path)
    if resolved is None:
        raise FileNotFoundError(f"Could not resolve NIfTI path from: {path}")
    nii = nib.load(resolved)
    data = nii.get_fdata().astype(np.float32)
    if data.size == 0 and len(nii.shape) > 0:
        data = np.zeros(tuple(int(dim) for dim in nii.shape), dtype=np.float32)
    return (
        data,
        np.asarray(nii.affine, dtype=np.float32),
        tuple(float(v) for v in nii.header.get_zooms()),
    )


def _safe_exists(path: Any) -> bool:
    return isinstance(path, str) and path.strip() and os.path.exists(path)


def _is_preprocessed_hr_target(path: Any) -> bool:
    """Detect HR targets already exported in the model training space.

    Atlas/template-registered HR targets are written after LV-slice selection,
    depth normalization, ROI handling, and 128x128x60 geometry preparation. If
    they are sent through the raw WHS preprocessing path again, the target is
    sliced/cropped twice and becomes geometrically invalid.
    """
    if not isinstance(path, str) or not path.strip():
        return False
    normalized = path.replace("\\", "/").lower()
    return "hr_target_atlas_smooth" in normalized or "/hr_gt/" in normalized


def _resolve_nii_path(path: str | None) -> str | None:
    if not _safe_exists(path):
        return None
    resolved = Path(path)
    if resolved.is_file():
        return str(resolved)
    if resolved.is_dir():
        for pattern in ("*.nii.gz", "*.nii"):
            matches = sorted(resolved.glob(pattern))
            if matches:
                return str(matches[0])
    return None


def _resolve_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in df.columns:
            return name
    return None


def _load_npy(path: str, n_slices: int = 12) -> np.ndarray:
    try:
        data = np.load(path, allow_pickle=True)
    except Exception:
        return np.zeros((n_slices, 2), dtype=np.float32)

    if data.dtype != object:
        arr = data.astype(np.float32)
        if arr.ndim == 1:
            arr = arr[:, np.newaxis]
        if arr.shape[-1] == 1:
            arr = np.repeat(arr, 2, axis=-1)
        return arr[:, :2]

    if data.ndim == 2 and data.shape[1] >= 4:
        motions = np.zeros((data.shape[0], 2), dtype=np.float32)
        for idx in range(data.shape[0]):
            vals = list(np.array(data[idx, 2]).flat)
            motions[idx, 0] = float(vals[0])
            motions[idx, 1] = float(vals[1]) if len(vals) > 1 else float(vals[0])
        return motions

    rows = []
    for elem in data.flat:
        vals = np.array(elem).astype(np.float32).flatten()
        if vals.size == 0:
            vals = np.zeros(2, dtype=np.float32)
        if vals.size == 1:
            vals = np.repeat(vals, 2)
        rows.append(vals[:2])
    return np.asarray(rows, dtype=np.float32)


def _normalize_image(image: np.ndarray) -> np.ndarray:
    image = image.astype(np.float32, copy=False)
    p1 = np.percentile(image, 1)
    p99 = np.percentile(image, 99)
    if p99 > p1:
        image = np.clip(image, p1, p99)
        image = (image - p1) / (p99 - p1)
    else:
        max_val = float(np.max(image))
        image = image / max(max_val, 1.0)
    return image.astype(np.float32)


def _quantize_interpolated_seg(seg: np.ndarray, nb_class: int) -> np.ndarray:
    seg = np.asarray(seg, dtype=np.float32)
    out = np.zeros(seg.shape, dtype=np.int64)
    nonzero = seg[seg > 0]
    if nonzero.size == 0:
        return out

    n_fg = max(int(nb_class) - 1, 1)
    values, counts = np.unique(nonzero, return_counts=True)
    if values.size <= n_fg:
        mapping = {float(v): idx + 1 for idx, v in enumerate(np.sort(values))}
        for value, label in mapping.items():
            out[seg == value] = label
        return out

    percentiles = np.linspace(0, 100, n_fg + 2, dtype=np.float32)[1:-1]
    centers = np.percentile(nonzero, percentiles).astype(np.float32)

    for _ in range(25):
        distances = np.abs(values[:, None] - centers[None, :])
        assignments = np.argmin(distances, axis=1)
        new_centers = centers.copy()
        for idx in range(n_fg):
            mask = assignments == idx
            if np.any(mask):
                new_centers[idx] = np.average(values[mask], weights=counts[mask])
        if np.allclose(new_centers, centers, atol=1e-3):
            centers = new_centers
            break
        centers = new_centers

    order = np.argsort(centers)
    sorted_centers = centers[order]
    full_dist = np.abs(seg[..., None] - sorted_centers[None, None, None, :])
    labels = np.argmin(full_dist, axis=-1) + 1
    out[seg > 0] = labels[seg > 0]
    return _clean_quantized_seg(out.astype(np.int64, copy=False), nb_class)


def _clean_quantized_seg(seg: np.ndarray, nb_class: int) -> np.ndarray:
    seg = np.asarray(seg, dtype=np.int64)
    cleaned = np.zeros_like(seg, dtype=np.int64)

    if seg.ndim == 2:
        seg = seg[..., np.newaxis]
        cleaned = cleaned[..., np.newaxis]

    structure = np.ones((3, 3), dtype=np.int32)

    for z in range(seg.shape[2]):
        slice_seg = seg[:, :, z]
        slice_out = np.zeros_like(slice_seg, dtype=np.int64)

        for cls in range(1, nb_class):
            mask = slice_seg == cls
            if not np.any(mask):
                continue

            labeled, n_comp = ndimage.label(mask, structure=structure)
            if n_comp <= 1:
                slice_out[mask] = cls
                continue

            counts = np.bincount(labeled.ravel())
            counts[0] = 0
            largest = int(np.argmax(counts))
            largest_count = int(counts[largest])

            # Preserve the main connected component for every foreground class.
            # This keeps class 1/2/3 present when they are real but small, while
            # still removing tiny disconnected noise fragments.
            keep_labels = [largest]
            for comp_idx in range(1, n_comp + 1):
                comp_count = int(counts[comp_idx])
                if comp_idx == largest or comp_count == 0:
                    continue
                if comp_count >= max(8, int(round(largest_count * 0.35))):
                    keep_labels.append(comp_idx)

            keep_mask = np.isin(labeled, np.asarray(keep_labels, dtype=np.int32))

            slice_out[keep_mask] = cls

        # Do not fill foreground holes here. The basal/valve side can be
        # anatomically open, so hole filling can create artificial MYO/LV mass.

        cleaned[:, :, z] = slice_out

    if cleaned.shape[2] == 1:
        return cleaned[:, :, 0]
    return cleaned


def _finalize_seg_labels(seg: np.ndarray | None, nb_class: int) -> np.ndarray | None:
    """
    Final cleanup on already-discrete labels before they are converted to
    tensors / visualized.

    We preserve classes 1/2/3 themselves, but remove tiny disconnected
    fragments inside each class.
    """
    if seg is None:
        return None
    seg = np.clip(np.rint(seg), 0, nb_class - 1).astype(np.int64, copy=False)
    return _clean_quantized_seg(seg, nb_class)


def _normalize_seg(seg: np.ndarray, nb_class: int) -> np.ndarray:
    seg = np.asarray(seg)
    max_value = float(np.max(seg)) if seg.size > 0 else 0.0
    # 如果输入本来就是标准标签图（0,1,2,3），沿用最简单的离散化。
    if max_value <= float(nb_class - 1):
        return np.clip(np.rint(seg), 0, nb_class - 1).astype(np.int64)
    # 否则把被插值成灰度的 segmentation 重新量化回离散类别。
    return _quantize_interpolated_seg(seg, nb_class)


def _gaussian_noise(image: np.ndarray, rng: np.random.Generator, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return image
    return image + rng.normal(0.0, sigma, size=image.shape).astype(np.float32)


def _brightness(image: np.ndarray, delta: float) -> np.ndarray:
    return image + np.float32(delta)


def _contrast(image: np.ndarray, factor: float) -> np.ndarray:
    mean = np.mean(image, dtype=np.float32)
    return (image - mean) * np.float32(factor) + mean


def _sharpness(image: np.ndarray, factor: float) -> np.ndarray:
    if factor == 0:
        return image
    blurred = ndimage.gaussian_filter(image, sigma=0.75)
    enhanced = image + np.float32(factor) * (image - blurred)
    return enhanced.astype(np.float32)


def _resize_depth(volume: np.ndarray, target_depth: int, order: int) -> np.ndarray:
    if volume.shape[-1] == target_depth:
        return volume
    scale = target_depth / float(volume.shape[-1])
    return ndimage.zoom(volume, zoom=(1.0, 1.0, scale), order=order).astype(volume.dtype, copy=False)


def preprocess_legacy(
    lr: np.ndarray,
    mc: np.ndarray,
    hr: np.ndarray,
    mot: np.ndarray,
    target_hw: tuple[int, int] = (128, 128),
    n_slices: int = 12,
    nb_class: int = 4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    height, width = target_hw
    hr_depth = hr.shape[-1]

    lr = crop_or_pad(lr, [height, width, n_slices], value=0)
    mc = crop_or_pad(mc, [height, width, n_slices], value=0)
    hr = crop_or_pad(hr, [height, width, hr_depth], value=0)

    if mot.shape[0] < n_slices:
        pad = np.zeros((n_slices - mot.shape[0], mot.shape[1]), dtype=mot.dtype)
        mot = np.concatenate([mot, pad], axis=0)

    lr = lr.astype(np.float32, copy=False)
    mc = mc.astype(np.int64, copy=False)
    hr = hr.astype(np.int64, copy=False)
    return lr, mc, hr, mot[:n_slices]


class AugmentConfig:
    def __init__(
        self,
        noise_sigma: float = 0.03,
        brightness_delta: float = 0.08,
        contrast_range: tuple[float, float] = (0.9, 1.1),
        sharpness_range: tuple[float, float] = (0.0, 0.25),
        rotate_deg: float = 8.0,
        translate_px: float = 6.0,
    ):
        self.noise_sigma = noise_sigma
        self.brightness_delta = brightness_delta
        self.contrast_range = contrast_range
        self.sharpness_range = sharpness_range
        self.rotate_deg = rotate_deg
        self.translate_px = translate_px


class SyntheticMotionConfig:
    def __init__(
        self,
        enabled: bool = True,
        max_translation_px: float = 10.0,
        smoothing_sigma: float = 0.75,
        zero_boundary_slices: int = 1,
    ):
        self.enabled = enabled
        self.max_translation_px = max_translation_px
        self.smoothing_sigma = smoothing_sigma
        self.zero_boundary_slices = zero_boundary_slices


def ordered_augment(
    image_dict: dict[str, np.ndarray],
    seg_dict: dict[str, np.ndarray],
    rng: np.random.Generator,
    config: AugmentConfig | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    config = config or AugmentConfig()

    noise_sigma = float(rng.uniform(0.0, config.noise_sigma))
    brightness_delta = float(rng.uniform(-config.brightness_delta, config.brightness_delta))
    contrast_factor = float(rng.uniform(*config.contrast_range))
    sharpness_factor = float(rng.uniform(*config.sharpness_range))
    out_images = {key: value.copy() for key, value in image_dict.items() if value is not None}
    out_segs = {key: value.copy() for key, value in seg_dict.items() if value is not None}

    for key, image in out_images.items():
        image = _gaussian_noise(image, rng, noise_sigma)
        image = _brightness(image, brightness_delta)
        image = _contrast(image, contrast_factor)
        image = _sharpness(image, sharpness_factor)
        image = _normalize_image(image)
        out_images[key] = image.astype(np.float32)

    for key, seg in out_segs.items():
        out_segs[key] = seg

    return out_images, out_segs


def _generate_synthetic_motion(
    depth: int,
    rng: np.random.Generator,
    config: SyntheticMotionConfig | None = None,
) -> np.ndarray:
    config = config or SyntheticMotionConfig()
    if not config.enabled or depth <= 0:
        return np.zeros((depth, 2), dtype=np.float32)

    raw = rng.uniform(
        low=-config.max_translation_px,
        high=config.max_translation_px,
        size=(depth, 2),
    ).astype(np.float32)

    if depth > 1 and config.smoothing_sigma > 0:
        raw[:, 0] = ndimage.gaussian_filter1d(raw[:, 0], sigma=config.smoothing_sigma, mode="nearest")
        raw[:, 1] = ndimage.gaussian_filter1d(raw[:, 1], sigma=config.smoothing_sigma, mode="nearest")

    boundary = int(max(config.zero_boundary_slices, 0))
    if boundary > 0 and depth > 2 * boundary:
        raw[:boundary] = 0.0
        raw[-boundary:] = 0.0

    return np.clip(raw, -config.max_translation_px, config.max_translation_px).astype(np.float32)


def _apply_motion_to_volume(
    volume: np.ndarray | None,
    motion_px: np.ndarray,
    order: int,
    fill_value: float | None = None,
) -> np.ndarray | None:
    if volume is None:
        return None

    output = np.zeros_like(volume)
    default_fill = float(np.min(volume)) if order > 0 else 0.0
    fill = default_fill if fill_value is None else float(fill_value)

    depth = volume.shape[-1]
    for slice_idx in range(depth):
        tx, ty = motion_px[min(slice_idx, motion_px.shape[0] - 1)]
        output[..., slice_idx] = ndimage.shift(
            volume[..., slice_idx],
            shift=(float(ty), float(tx)),
            order=order,
            mode="constant",
            cval=fill,
        )

    if order == 0:
        return output.astype(volume.dtype, copy=False)
    return output.astype(np.float32, copy=False)


def _prepare_sax_volume(
    path: str | None,
    target_hw: tuple[int, int] | None,
    depth: int | None,
    order: int,
    normalize: bool,
    nb_class: int,
) -> np.ndarray | None:
    if not _safe_exists(path):
        return None

    resolved_path = _resolve_nii_path(path)
    if resolved_path is None:
        return None
    volume, affine, zooms = _load_nii_with_meta(resolved_path)
    if not normalize and order == 0:
        volume = _canonicalize_seg_labels(volume)
    volume, _, _ = _prepare_volume_geometry(
        volume,
        affine,
        zooms,
        target_hw=target_hw,
        order=order,
    )
    if depth is not None:
        volume = _resize_depth(volume, depth, order=order)

    if normalize:
        return _normalize_image(volume)
    return volume


def _prepare_sax_volume_with_meta(
    path: str | None,
    target_hw: tuple[int, int] | None,
    depth: int | None,
    order: int,
    normalize: bool,
    nb_class: int,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    if not _safe_exists(path):
        return None, None

    resolved_path = _resolve_nii_path(path)
    if resolved_path is None:
        return None, None

    volume, affine, zooms = _load_nii_with_meta(resolved_path)
    if not normalize and order == 0:
        volume = _canonicalize_seg_labels(volume)
    original_shape = tuple(int(dim) for dim in volume.shape)
    volume, affine, zooms_arr = _prepare_volume_geometry(
        volume,
        affine,
        zooms,
        target_hw=target_hw,
        order=order,
    )
    if depth is not None:
        volume = _resize_depth(volume, depth, order=order)

    if normalize:
        volume = _normalize_image(volume)

    meta = {
        "path": str(resolved_path),
        "affine": affine,
        "zooms": np.asarray(zooms_arr, dtype=np.float32),
        "original_shape": np.asarray(original_shape, dtype=np.int64),
        "processed_shape": np.asarray(volume.shape, dtype=np.int64),
    }
    return volume, meta


def _meta_tensor_dict(meta: dict[str, Any] | None) -> dict[str, Any]:
    if meta is None:
        return {
            "path": "",
            "affine": torch.zeros((4, 4), dtype=torch.float32),
            "zooms": torch.zeros((3,), dtype=torch.float32),
            "original_shape": torch.zeros((3,), dtype=torch.int64),
            "processed_shape": torch.zeros((3,), dtype=torch.int64),
            "available": torch.tensor(0.0, dtype=torch.float32),
        }
    return {
        "path": meta["path"],
        "affine": torch.from_numpy(meta["affine"]),
        "zooms": torch.from_numpy(meta["zooms"]),
        "original_shape": torch.from_numpy(meta["original_shape"]),
        "processed_shape": torch.from_numpy(meta["processed_shape"]),
        "available": torch.tensor(1.0, dtype=torch.float32),
    }


def cmr_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Stable top-level collate function for Windows DataLoader workers.

    It stacks the fixed-size SAX tensors used by seg / MC / HR training and keeps
    variable-size LAX entries out of multi-sample batches. For LAX-supervised
    training, use batch size 1 so the 2CH/3CH/4CH targets and affine metadata can
    be passed through safely.
    """
    out: dict[str, Any] = {
        "patient_id": [item.get("patient_id", "unknown") for item in batch],
        "source_dataset": [item.get("source_dataset", "unknown") for item in batch],
        "phase": [item.get("phase", "unknown") for item in batch],
        "motion": default_collate([item["motion"] for item in batch]),
        "motion_px": default_collate([item["motion_px"] for item in batch]),
        "sax": {},
        "available": {},
        "meta": {},
        "lax": {},
    }

    sax_keys = [
        "lr_image",
        "lr_seg",
        "lr_seg_raw",
        "lr_image_clean",
        "lr_seg_clean",
        "lr_seg_clean_raw",
        "hr_image",
        "hr_seg",
        "hr_seg_raw",
    ]
    for key in sax_keys:
        out["sax"][key] = default_collate([item["sax"][key] for item in batch])

    for key in batch[0].get("available", {}).keys():
        out["available"][key] = default_collate([item["available"][key] for item in batch])

    def _collate_if_shapes_match(values):
        if not values:
            return values
        if torch.is_tensor(values[0]):
            first_shape = tuple(values[0].shape)
            if all(torch.is_tensor(value) and tuple(value.shape) == first_shape for value in values):
                return default_collate(values)
        return values

    meta_keys = [
        "sax_lr_image",
        "sax_lr_seg",
        "sax_hr_image",
        "sax_hr_seg",
        "lax_2ch_image",
        "lax_2ch_seg",
        "lax_3ch_image",
        "lax_3ch_seg",
        "lax_4ch_image",
        "lax_4ch_seg",
        "label_values",
    ]
    for meta_key in meta_keys:
        values = [item.get("meta", {}).get(meta_key) for item in batch]
        if not values or values[0] is None:
            continue
        if isinstance(values[0], dict):
            out["meta"][meta_key] = {}
            for sub_key in values[0].keys():
                sub_values = [value[sub_key] for value in values]
                out["meta"][meta_key][sub_key] = (
                    default_collate(sub_values) if torch.is_tensor(sub_values[0]) else sub_values
                )
        else:
            out["meta"][meta_key] = default_collate(values) if torch.is_tensor(values[0]) else values

    lax_views = ("two_chamber", "three_chamber", "four_chamber")
    lax_keys = ("image", "seg", "seg_raw")
    for view in lax_views:
        view_items = [item.get("lax", {}).get(view, {}) for item in batch]
        if not view_items or not isinstance(view_items[0], dict):
            continue
        out["lax"][view] = {}
        for key in lax_keys:
            values = [view_item.get(key) for view_item in view_items]
            if not values or values[0] is None:
                continue
            out["lax"][view][key] = _collate_if_shapes_match(values)

    return out


def _apply_lv_slice_layout(
    volume: np.ndarray | None,
    meta: dict[str, Any] | None,
    a: int,
    b: int,
    x: int,
    y: int,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    """
    Apply the WHS LV_slice.xlsx depth layout.

    a/b are 1-based inclusive slice endpoints. x/y are the number of blank
    slices padded before/after the selected interval.
    """
    if volume is None:
        return None, meta

    if volume.ndim == 0:
        volume = volume.reshape((1,))

    # Convert the inclusive 1-based spreadsheet interval to Python indexing.
    start = max(int(min(a, b)) - 1, 0)
    end_exclusive = min(int(max(a, b)), volume.shape[-1])
    if end_exclusive <= start:
        cropped = volume[..., :0]
    else:
        cropped = volume[..., start:end_exclusive]

    pad_before = int(max(x, 0))
    pad_after = int(max(y, 0))
    if pad_before > 0 or pad_after > 0:
        fill_value = float(np.min(volume)) if np.issubdtype(volume.dtype, np.floating) else 0
        pad_width = [(0, 0)] * max(cropped.ndim - 1, 0) + [(pad_before, pad_after)]
        cropped = np.pad(
            cropped,
            pad_width=pad_width,
            mode="constant",
            constant_values=fill_value,
        )

    if meta is None:
        return cropped, meta

    new_meta = dict(meta)
    affine = np.asarray(meta["affine"], dtype=np.float32).copy()
    affine[:3, 3] = affine[:3, 3] + affine[:3, 2] * float(start - pad_before)
    new_meta["affine"] = affine
    new_meta["processed_shape"] = np.asarray(cropped.shape, dtype=np.int64)
    return cropped, new_meta


def _ensure_target_depth(
    volume: np.ndarray | None,
    meta: dict[str, Any] | None,
    target_depth: int | None,
) -> tuple[np.ndarray | None, dict[str, Any] | None]:
    if volume is None or target_depth is None or target_depth <= 0:
        return volume, meta
    if volume.shape[-1] == target_depth:
        return volume, meta

    current_depth = int(volume.shape[-1])
    if current_depth > target_depth:
        adjusted = volume[..., :target_depth]
    else:
        pad_after = target_depth - current_depth
        fill_value = float(np.min(volume)) if np.issubdtype(volume.dtype, np.floating) else 0
        pad_width = [(0, 0)] * max(volume.ndim - 1, 0) + [(0, pad_after)]
        adjusted = np.pad(volume, pad_width=pad_width, mode="constant", constant_values=fill_value)

    if meta is None:
        return adjusted, meta

    new_meta = dict(meta)
    new_meta["processed_shape"] = np.asarray(adjusted.shape, dtype=np.int64)
    return adjusted, new_meta


class CMRDataset(Dataset):
    """
    Legacy dataset kept for backward compatibility with the current notebook.
    """

    def __init__(
        self,
        datalist_path: str | pd.DataFrame,
        n_slices: int = 12,
        nb_class: int = 4,
        target_hw: tuple[int, int] = (128, 128),
        augment: bool = False,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.n_slices = n_slices
        self.nb_class = nb_class
        self.target_hw = target_hw
        self.augment = augment
        self.rng = np.random.default_rng(seed)

        if isinstance(datalist_path, pd.DataFrame):
            self.df = datalist_path.reset_index(drop=True).copy()
        else:
            self.df = pd.read_excel(datalist_path)
        self.index_array = np.arange(len(self.df))
        if shuffle:
            self.rng.shuffle(self.index_array)

    def __len__(self) -> int:
        return len(self.index_array)

    def __getitem__(self, index: int):
        row = self.df.iloc[int(self.index_array[index])]
        lr = _load_nii(row[LEGACY_COLUMNS["lr_image"]])
        mc = _load_nii(row[LEGACY_COLUMNS["lr_seg"]])
        hr = _load_nii(row[LEGACY_COLUMNS["hr_seg"]])
        motion = _load_npy(row[LEGACY_COLUMNS["motion"]], n_slices=self.n_slices)

        lr, mc, hr, motion = preprocess_legacy(
            lr,
            mc,
            hr,
            motion,
            target_hw=self.target_hw,
            n_slices=self.n_slices,
            nb_class=self.nb_class,
        )

        if self.augment:
            image_dict, seg_dict = ordered_augment(
                image_dict={"sax_lr_image": lr, "sax_hr_image": _normalize_image(hr.astype(np.float32))},
                seg_dict={"sax_lr_seg": mc, "sax_hr_seg": hr},
                rng=self.rng,
            )
            lr = seg_dict["sax_lr_seg"].astype(np.float32)
            mc = seg_dict["sax_lr_seg"].astype(np.int64)
            hr = seg_dict["sax_hr_seg"].astype(np.int64)

        motion = motion.astype(np.float32)
        motion = motion / (self.target_hw[0] / 2.0)

        return (
            torch.from_numpy(lr[..., np.newaxis].astype(np.float32)),
            torch.from_numpy(mc.astype(np.int64)),
            torch.from_numpy(hr.astype(np.int64)),
            torch.from_numpy(motion.astype(np.float32)),
        )


class MultiModalCMRDataset(Dataset):
    """
    SAX-only dataset for:
        SAX LR image+seg
        SAX HR image+seg
        optional ED/ES seg
        optional motion vectors
    """

    def __init__(
        self,
        datalist_path: str | pd.DataFrame,
        n_slices_lr: int | None = None,
        hr_depth: int | None = None,
        nb_class: int = 4,
        target_hw: tuple[int, int] | None = None,
        augment: bool = False,
        shuffle: bool = True,
        seed: int = 42,
        column_overrides: dict[str, str] | None = None,
        simulate_motion: bool = True,
        synthetic_motion_config: SyntheticMotionConfig | None = None,
        load_lax: bool = True,
    ):
        if isinstance(datalist_path, pd.DataFrame):
            self.df = datalist_path.reset_index(drop=True).copy()
        else:
            self.df = pd.read_excel(datalist_path)
        self.n_slices_lr = n_slices_lr
        self.hr_depth = hr_depth
        self.requested_nb_class = int(nb_class)
        self.no_myo_mode = self.requested_nb_class == 3
        # Keep segmentation geometry/loading in the original 4-class space so
        # label 3 (RV) is not clipped before the no-MYO remap below.
        self.nb_class = 4 if self.no_myo_mode else int(nb_class)
        self.target_hw = target_hw
        self.augment = augment
        self.rng = np.random.default_rng(seed)
        self.seed = seed
        self.simulate_motion = simulate_motion
        self.synthetic_motion_config = synthetic_motion_config or SyntheticMotionConfig(enabled=simulate_motion)
        self.load_lax = bool(load_lax)

        self.columns = {}
        for key, candidates in MULTIMODAL_DEFAULT_COLUMNS.items():
            resolved = _resolve_column(self.df, candidates)
            if resolved is not None:
                self.columns[key] = resolved
        if column_overrides:
            self.columns.update(column_overrides)

        if self.no_myo_mode:
            # No-MYO experiment labels:
            #   0 background, 1 LV, 2 RV.
            # Original MYO (2) is removed, original RV (3) becomes class 2.
            self.raw_label_values = [0, 1, 2]
            self.label_to_index = {0: 0, 1: 1, 2: 0, 3: 2}
            self.index_to_label = {0: 0, 1: 1, 2: 3}
        else:
            self.raw_label_values = [0, 1, 2, 3]
            self.label_to_index = {0: 0, 1: 1, 2: 2, 3: 3}
            self.index_to_label = {0: 0, 1: 1, 2: 2, 3: 3}

        self.index_array = np.arange(len(self.df))
        if shuffle:
            self.rng.shuffle(self.index_array)

    def __len__(self) -> int:
        return len(self.index_array)

    def _maybe_value(self, row: pd.Series, key: str) -> str | None:
        column = self.columns.get(key)
        if column is None:
            return None
        value = row[column]
        return value if isinstance(value, str) and value.strip() else None

    def __getitem__(self, index: int) -> dict[str, Any]:
        dataset_index = int(self.index_array[index])
        row = self.df.iloc[dataset_index]
        sample_rng = np.random.default_rng(self.seed + dataset_index)
        sax_hr_seg_path = self._maybe_value(row, "sax_hr_seg")
        preprocessed_hr_target = _is_preprocessed_hr_target(sax_hr_seg_path)

        sax_lr_image, sax_lr_image_meta = _prepare_sax_volume_with_meta(
            self._maybe_value(row, "sax_lr_image"),
            None,
            None,
            order=1,
            normalize=True,
            nb_class=self.nb_class,
        )
        sax_lr_seg, sax_lr_seg_meta = _prepare_sax_volume_with_meta(
            self._maybe_value(row, "sax_lr_seg"),
            None,
            None,
            order=0,
            normalize=False,
            nb_class=self.nb_class,
        )
        sax_hr_image, sax_hr_image_meta = _prepare_sax_volume_with_meta(
            self._maybe_value(row, "sax_hr_image"),
            None,
            None,
            order=1,
            normalize=True,
            nb_class=self.nb_class,
        )
        sax_hr_seg, sax_hr_seg_meta = _prepare_sax_volume_with_meta(
            sax_hr_seg_path,
            None,
            None,
            order=0,
            normalize=False,
            nb_class=self.nb_class,
        )
        if preprocessed_hr_target:
            # The atlas/template-registered label is already the HR training
            # target. Do not pair-crop it against the raw HR image.
            sax_hr_image = None
            sax_hr_image_meta = None

        lr_layout_columns = ("lv_lr_a", "lv_lr_b", "lv_lr_x", "lv_lr_y")
        if all(name in row.index and pd.notna(row[name]) for name in lr_layout_columns):
            sax_lr_image, sax_lr_image_meta = _apply_lv_slice_layout(
                sax_lr_image,
                sax_lr_image_meta,
                int(row.get("lv_lr_a", 0)),
                int(row.get("lv_lr_b", 0)),
                int(row.get("lv_lr_x", 0)),
                int(row.get("lv_lr_y", 0)),
            )
            sax_lr_seg, sax_lr_seg_meta = _apply_lv_slice_layout(
                sax_lr_seg,
                sax_lr_seg_meta,
                int(row.get("lv_lr_a", 0)),
                int(row.get("lv_lr_b", 0)),
                int(row.get("lv_lr_x", 0)),
                int(row.get("lv_lr_y", 0)),
            )
        hr_layout_columns = ("lv_hr_a", "lv_hr_b", "lv_hr_x", "lv_hr_y")
        if all(name in row.index and pd.notna(row[name]) for name in hr_layout_columns):
            if not preprocessed_hr_target:
                sax_hr_image, sax_hr_image_meta = _apply_lv_slice_layout(
                    sax_hr_image,
                    sax_hr_image_meta,
                    int(row.get("lv_hr_a", 0)),
                    int(row.get("lv_hr_b", 0)),
                    int(row.get("lv_hr_x", 0)),
                    int(row.get("lv_hr_y", 0)),
                )
                sax_hr_seg, sax_hr_seg_meta = _apply_lv_slice_layout(
                    sax_hr_seg,
                    sax_hr_seg_meta,
                    int(row.get("lv_hr_a", 0)),
                    int(row.get("lv_hr_b", 0)),
                    int(row.get("lv_hr_x", 0)),
                    int(row.get("lv_hr_y", 0)),
                )

        sax_lr_image, sax_lr_image_meta = _ensure_target_depth(sax_lr_image, sax_lr_image_meta, self.n_slices_lr)
        sax_lr_seg, sax_lr_seg_meta = _ensure_target_depth(sax_lr_seg, sax_lr_seg_meta, self.n_slices_lr)
        sax_hr_image, sax_hr_image_meta = _ensure_target_depth(sax_hr_image, sax_hr_image_meta, self.hr_depth)
        if not preprocessed_hr_target:
            sax_hr_seg, sax_hr_seg_meta = _ensure_target_depth(sax_hr_seg, sax_hr_seg_meta, self.hr_depth)

        pre_resize_lr_reference = next((arr for arr in [sax_lr_image, sax_lr_seg] if arr is not None), None)
        if preprocessed_hr_target and sax_hr_seg is not None:
            hr_reference = sax_hr_seg
        else:
            hr_reference = next((arr for arr in [sax_hr_image, sax_hr_seg] if arr is not None), None)
        has_real_hr_reference = hr_reference is not None
        if pre_resize_lr_reference is None and hr_reference is not None:
            pre_resize_lr_reference = hr_reference[..., :1]
        if hr_reference is None and pre_resize_lr_reference is not None:
            hr_reference = pre_resize_lr_reference
        if pre_resize_lr_reference is None:
            raise ValueError("At least one SAX LR/HR modality must be present for each sample.")

        pre_resize_lr_shape = tuple(int(dim) for dim in pre_resize_lr_reference.shape)
        if has_real_hr_reference:
            hr_shape = tuple(int(dim) for dim in hr_reference.shape)
        else:
            hr_shape = (
                int(self.target_hw[0] if self.target_hw is not None else pre_resize_lr_shape[0]),
                int(self.target_hw[1] if self.target_hw is not None else pre_resize_lr_shape[1]),
                int(self.hr_depth or pre_resize_lr_shape[-1]),
            )
        lr_depth = pre_resize_lr_shape[-1]

        ed_seg = None
        es_seg = None
        ed_seg_meta = None
        es_seg_meta = None
        if self._maybe_value(row, "ed_seg"):
            ed_seg, ed_seg_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "ed_seg"),
                self.target_hw,
                self.n_slices_lr,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
        if self._maybe_value(row, "es_seg"):
            es_seg, es_seg_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "es_seg"),
                self.target_hw,
                self.n_slices_lr,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )

        hr_depth = hr_shape[-1]

        if self.load_lax:
            lax_2ch_image, lax_2ch_image_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_2ch_image"),
                None,
                None,
                order=1,
                normalize=True,
                nb_class=self.nb_class,
            )
            lax_2ch_seg, lax_2ch_seg_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_2ch_seg"),
                None,
                None,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
            lax_3ch_image, lax_3ch_image_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_3ch_image"),
                None,
                None,
                order=1,
                normalize=True,
                nb_class=self.nb_class,
            )
            lax_3ch_seg, lax_3ch_seg_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_3ch_seg"),
                None,
                None,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
            lax_4ch_image, lax_4ch_image_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_4ch_image"),
                None,
                None,
                order=1,
                normalize=True,
                nb_class=self.nb_class,
            )
            lax_4ch_seg, lax_4ch_seg_meta = _prepare_sax_volume_with_meta(
                self._maybe_value(row, "lax_4ch_seg"),
                None,
                None,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
        else:
            lax_2ch_image = lax_2ch_seg = lax_3ch_image = lax_3ch_seg = lax_4ch_image = lax_4ch_seg = None
            lax_2ch_image_meta = lax_2ch_seg_meta = lax_3ch_image_meta = lax_3ch_seg_meta = lax_4ch_image_meta = lax_4ch_seg_meta = None

        motion_path = self._maybe_value(row, "motion")
        file_motion = _load_npy(motion_path, n_slices=lr_depth) if motion_path else np.zeros((lr_depth, 2), dtype=np.float32)
        file_motion = file_motion[: lr_depth].astype(np.float32)
        if file_motion.shape[0] < lr_depth:
            pad = np.zeros((lr_depth - file_motion.shape[0], 2), dtype=np.float32)
            file_motion = np.concatenate([file_motion, pad], axis=0)

        sax_lr_image, sax_lr_image_meta, sax_lr_seg, sax_lr_seg_meta = _crop_pair_to_seg_roi(
            sax_lr_image,
            sax_lr_image_meta,
            sax_lr_seg,
            sax_lr_seg_meta,
        )
        clean_lr_image = sax_lr_image.copy() if sax_lr_image is not None else None
        clean_lr_seg = sax_lr_seg.copy() if sax_lr_seg is not None else None
        # The clean and working LR arrays undergo the same resize independently.
        # Keep separate metadata copies so the affine is not scaled twice.
        clean_lr_image_meta = copy.deepcopy(sax_lr_image_meta)
        clean_lr_seg_meta = copy.deepcopy(sax_lr_seg_meta)
        if not preprocessed_hr_target:
            sax_hr_image, sax_hr_image_meta, sax_hr_seg, sax_hr_seg_meta = _crop_pair_to_seg_roi(
                sax_hr_image,
                sax_hr_image_meta,
                sax_hr_seg,
                sax_hr_seg_meta,
            )
        if self.load_lax:
            lax_2ch_image, lax_2ch_image_meta, lax_2ch_seg, lax_2ch_seg_meta = _crop_pair_to_seg_roi(
                lax_2ch_image,
                lax_2ch_image_meta,
                lax_2ch_seg,
                lax_2ch_seg_meta,
            )
            lax_3ch_image, lax_3ch_image_meta, lax_3ch_seg, lax_3ch_seg_meta = _crop_pair_to_seg_roi(
                lax_3ch_image,
                lax_3ch_image_meta,
                lax_3ch_seg,
                lax_3ch_seg_meta,
            )
            lax_4ch_image, lax_4ch_image_meta, lax_4ch_seg, lax_4ch_seg_meta = _crop_pair_to_seg_roi(
                lax_4ch_image,
                lax_4ch_image_meta,
                lax_4ch_seg,
                lax_4ch_seg_meta,
            )

        cropped_lr_reference = next((arr for arr in [sax_lr_image, sax_lr_seg] if arr is not None), None)
        if cropped_lr_reference is None:
            raise ValueError("At least one cropped SAX LR modality must be present for each sample.")

        if self.target_hw is not None:
            clean_lr_image, clean_lr_image_meta = _apply_geometry_to_volume_and_meta(
                clean_lr_image,
                clean_lr_image_meta,
                self.target_hw,
                order=1,
                normalize=None,
                nb_class=self.nb_class,
            )
            sax_lr_image, sax_lr_image_meta = _apply_geometry_to_volume_and_meta(
                sax_lr_image,
                sax_lr_image_meta,
                self.target_hw,
                order=1,
                normalize=None,
                nb_class=self.nb_class,
            )
            clean_lr_seg, clean_lr_seg_meta = _apply_geometry_to_volume_and_meta(
                clean_lr_seg,
                clean_lr_seg_meta,
                self.target_hw,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
            sax_lr_seg, sax_lr_seg_meta = _apply_geometry_to_volume_and_meta(
                sax_lr_seg,
                sax_lr_seg_meta,
                self.target_hw,
                order=0,
                normalize=False,
                nb_class=self.nb_class,
            )
            if not preprocessed_hr_target:
                sax_hr_image, sax_hr_image_meta = _apply_geometry_to_volume_and_meta(
                    sax_hr_image,
                    sax_hr_image_meta,
                    self.target_hw,
                    order=1,
                    normalize=None,
                    nb_class=self.nb_class,
                )
                sax_hr_seg, sax_hr_seg_meta = _apply_geometry_to_volume_and_meta(
                    sax_hr_seg,
                    sax_hr_seg_meta,
                    self.target_hw,
                    order=0,
                    normalize=False,
                    nb_class=self.nb_class,
                )
            if self.load_lax:
                lax_2ch_image, lax_2ch_image_meta = _apply_geometry_to_volume_and_meta(
                    lax_2ch_image,
                    lax_2ch_image_meta,
                    self.target_hw,
                    order=1,
                    normalize=None,
                    nb_class=self.nb_class,
                )
                lax_2ch_seg, lax_2ch_seg_meta = _apply_geometry_to_volume_and_meta(
                    lax_2ch_seg,
                    lax_2ch_seg_meta,
                    self.target_hw,
                    order=0,
                    normalize=False,
                    nb_class=self.nb_class,
                )
                lax_3ch_image, lax_3ch_image_meta = _apply_geometry_to_volume_and_meta(
                    lax_3ch_image,
                    lax_3ch_image_meta,
                    self.target_hw,
                    order=1,
                    normalize=None,
                    nb_class=self.nb_class,
                )
                lax_3ch_seg, lax_3ch_seg_meta = _apply_geometry_to_volume_and_meta(
                    lax_3ch_seg,
                    lax_3ch_seg_meta,
                    self.target_hw,
                    order=0,
                    normalize=False,
                    nb_class=self.nb_class,
                )
                lax_4ch_image, lax_4ch_image_meta = _apply_geometry_to_volume_and_meta(
                    lax_4ch_image,
                    lax_4ch_image_meta,
                    self.target_hw,
                    order=1,
                    normalize=None,
                    nb_class=self.nb_class,
                )
                lax_4ch_seg, lax_4ch_seg_meta = _apply_geometry_to_volume_and_meta(
                    lax_4ch_seg,
                    lax_4ch_seg_meta,
                    self.target_hw,
                    order=0,
                    normalize=False,
                    nb_class=self.nb_class,
                )

            if self.no_myo_mode:
                def repair_lax_if_empty(image_arr, image_meta, seg_arr, seg_meta, image_key: str, seg_key: str):
                    if seg_arr is not None and np.any(np.asarray(seg_arr) > 0):
                        return image_arr, image_meta, seg_arr, seg_meta
                    repaired_image, repaired_seg = _repair_lax_pair_from_raw_paths_for_no_myo(
                        self._maybe_value(row, image_key),
                        self._maybe_value(row, seg_key),
                        self.target_hw,
                    )
                    if repaired_seg is None or not np.any(repaired_seg > 0):
                        return image_arr, image_meta, seg_arr, seg_meta
                    return repaired_image, None, repaired_seg, None

                lax_2ch_image, lax_2ch_image_meta, lax_2ch_seg, lax_2ch_seg_meta = repair_lax_if_empty(
                    lax_2ch_image,
                    lax_2ch_image_meta,
                    lax_2ch_seg,
                    lax_2ch_seg_meta,
                    "lax_2ch_image",
                    "lax_2ch_seg",
                )
                lax_3ch_image, lax_3ch_image_meta, lax_3ch_seg, lax_3ch_seg_meta = repair_lax_if_empty(
                    lax_3ch_image,
                    lax_3ch_image_meta,
                    lax_3ch_seg,
                    lax_3ch_seg_meta,
                    "lax_3ch_image",
                    "lax_3ch_seg",
                )
                lax_4ch_image, lax_4ch_image_meta, lax_4ch_seg, lax_4ch_seg_meta = repair_lax_if_empty(
                    lax_4ch_image,
                    lax_4ch_image_meta,
                    lax_4ch_seg,
                    lax_4ch_seg_meta,
                    "lax_4ch_image",
                    "lax_4ch_seg",
                )

        synthetic_motion_px = np.zeros((lr_depth, 2), dtype=np.float32)
        if self.simulate_motion:
            synthetic_motion_px = _generate_synthetic_motion(
                lr_depth,
                sample_rng,
                config=self.synthetic_motion_config,
            )
            sax_lr_image = _apply_motion_to_volume(
                clean_lr_image,
                synthetic_motion_px,
                order=1,
                fill_value=float(np.min(clean_lr_image)) if clean_lr_image is not None else 0.0,
            )
            sax_lr_seg = _apply_motion_to_volume(
                clean_lr_seg,
                synthetic_motion_px,
                order=0,
                fill_value=0.0,
            )
        else:
            synthetic_motion_px = file_motion

        lr_reference = next((arr for arr in [sax_lr_image, sax_lr_seg] if arr is not None), None)
        if lr_reference is None:
            raise ValueError("At least one processed SAX LR modality must be present for each sample.")
        lr_shape = tuple(int(dim) for dim in lr_reference.shape)

        motion = synthetic_motion_px.astype(np.float32, copy=True)
        motion_norm = motion.copy()
        motion_norm[:, 0] = motion_norm[:, 0] / max(lr_shape[1] / 2.0, 1.0)
        motion_norm[:, 1] = motion_norm[:, 1] / max(lr_shape[0] / 2.0, 1.0)

        raw_seg_dict = {
            "sax_lr_seg": None if sax_lr_seg is None else sax_lr_seg.copy(),
            "sax_hr_seg": None if sax_hr_seg is None else sax_hr_seg.copy(),
            "ed_seg": None if ed_seg is None else ed_seg.copy(),
            "es_seg": None if es_seg is None else es_seg.copy(),
            "lax_2ch_seg": None if lax_2ch_seg is None else lax_2ch_seg.copy(),
            "lax_3ch_seg": None if lax_3ch_seg is None else lax_3ch_seg.copy(),
            "lax_4ch_seg": None if lax_4ch_seg is None else lax_4ch_seg.copy(),
        }
        clean_lr_seg_raw = None if clean_lr_seg is None else clean_lr_seg.copy()

        sax_lr_seg = _remap_seg_with_mapping(sax_lr_seg, self.label_to_index)
        sax_hr_seg = _remap_seg_with_mapping(sax_hr_seg, self.label_to_index)
        ed_seg = _remap_seg_with_mapping(ed_seg, self.label_to_index)
        es_seg = _remap_seg_with_mapping(es_seg, self.label_to_index)
        lax_2ch_seg = _remap_seg_with_mapping(lax_2ch_seg, self.label_to_index)
        lax_3ch_seg = _remap_seg_with_mapping(lax_3ch_seg, self.label_to_index)
        lax_4ch_seg = _remap_seg_with_mapping(lax_4ch_seg, self.label_to_index)
        clean_lr_seg = _remap_seg_with_mapping(clean_lr_seg, self.label_to_index)

        image_dict = {
            "sax_lr_image": sax_lr_image,
            "sax_hr_image": sax_hr_image,
        }
        seg_dict = {
            "sax_lr_seg": sax_lr_seg,
            "sax_hr_seg": sax_hr_seg,
        }
        if ed_seg is not None:
            seg_dict["ed_seg"] = ed_seg
        if es_seg is not None:
            seg_dict["es_seg"] = es_seg

        if self.augment:
            image_dict, seg_dict = ordered_augment(image_dict, seg_dict, self.rng)

        def image_tensor(array: np.ndarray | None, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            if array is None:
                return torch.zeros(shape, dtype=torch.float32), torch.tensor(0.0, dtype=torch.float32)
            return torch.from_numpy(array.astype(np.float32)), torch.tensor(1.0, dtype=torch.float32)

        def seg_tensor(array: np.ndarray | None, shape: tuple[int, ...]) -> tuple[torch.Tensor, torch.Tensor]:
            if array is None:
                return torch.zeros(shape, dtype=torch.int64), torch.tensor(0.0, dtype=torch.float32)
            return torch.from_numpy(array.astype(np.int64, copy=False)), torch.tensor(1.0, dtype=torch.float32)

        sax_lr_image_t, sax_lr_image_m = image_tensor(image_dict.get("sax_lr_image"), lr_shape)
        sax_lr_seg_t, sax_lr_seg_m = seg_tensor(seg_dict.get("sax_lr_seg"), lr_shape)
        clean_lr_image_t, _ = image_tensor(clean_lr_image, lr_shape)
        clean_lr_seg_t, _ = seg_tensor(clean_lr_seg, lr_shape)
        sax_hr_image_t, sax_hr_image_m = image_tensor(image_dict.get("sax_hr_image"), hr_shape)
        sax_hr_seg_t, sax_hr_seg_m = seg_tensor(seg_dict.get("sax_hr_seg"), hr_shape)
        ed_seg_t, ed_seg_m = seg_tensor(seg_dict.get("ed_seg"), lr_shape)
        es_seg_t, es_seg_m = seg_tensor(seg_dict.get("es_seg"), lr_shape)

        def lax_image_tensor(array: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
            if array is None:
                return torch.zeros((1, 1, 1), dtype=torch.float32), torch.tensor(0.0, dtype=torch.float32)
            return torch.from_numpy(array.astype(np.float32)), torch.tensor(1.0, dtype=torch.float32)

        def lax_seg_tensor(array: np.ndarray | None) -> tuple[torch.Tensor, torch.Tensor]:
            if array is None:
                return torch.zeros((1, 1, 1), dtype=torch.int64), torch.tensor(0.0, dtype=torch.float32)
            raw = array.astype(np.int64, copy=False)
            if raw.ndim == 2:
                raw = raw[..., None]
            return torch.from_numpy(raw), torch.tensor(1.0, dtype=torch.float32)

        lax_2ch_image_t, lax_2ch_image_m = lax_image_tensor(lax_2ch_image)
        lax_2ch_seg_t, lax_2ch_seg_m = lax_seg_tensor(lax_2ch_seg)
        lax_3ch_image_t, lax_3ch_image_m = lax_image_tensor(lax_3ch_image)
        lax_3ch_seg_t, lax_3ch_seg_m = lax_seg_tensor(lax_3ch_seg)
        lax_4ch_image_t, lax_4ch_image_m = lax_image_tensor(lax_4ch_image)
        lax_4ch_seg_t, lax_4ch_seg_m = lax_seg_tensor(lax_4ch_seg)

        sample = {
            "patient_id": str(row[self.columns["patient_id"]]) if "patient_id" in self.columns else str(index),
            "source_dataset": str(row.get("source_dataset", "unknown")),
            "phase": str(row.get("phase", "unknown")),
            "sax": {
                "lr_image": sax_lr_image_t,
                "lr_seg": sax_lr_seg_t,
                "lr_seg_raw": seg_tensor(raw_seg_dict.get("sax_lr_seg"), lr_shape)[0],
                "lr_image_clean": clean_lr_image_t,
                "lr_seg_clean": clean_lr_seg_t,
                "lr_seg_clean_raw": seg_tensor(clean_lr_seg_raw, lr_shape)[0],
                "hr_image": sax_hr_image_t,
                "hr_seg": sax_hr_seg_t,
                "hr_seg_raw": seg_tensor(raw_seg_dict.get("sax_hr_seg"), hr_shape)[0],
            },
            "lax": {
                "two_chamber": {
                    "image": lax_2ch_image_t,
                    "seg": lax_2ch_seg_t,
                    "seg_raw": lax_seg_tensor(raw_seg_dict.get("lax_2ch_seg"))[0],
                },
                "three_chamber": {
                    "image": lax_3ch_image_t,
                    "seg": lax_3ch_seg_t,
                    "seg_raw": lax_seg_tensor(raw_seg_dict.get("lax_3ch_seg"))[0],
                },
                "four_chamber": {
                    "image": lax_4ch_image_t,
                    "seg": lax_4ch_seg_t,
                    "seg_raw": lax_seg_tensor(raw_seg_dict.get("lax_4ch_seg"))[0],
                },
            },
            "motion": torch.from_numpy(motion_norm.astype(np.float32)),
            "motion_px": torch.from_numpy(motion.astype(np.float32)),
            "ed_seg": ed_seg_t,
            "es_seg": es_seg_t,
            "available": {
                "sax_lr_image": sax_lr_image_m,
                "sax_lr_seg": sax_lr_seg_m,
                "sax_hr_image": sax_hr_image_m,
                "sax_hr_seg": sax_hr_seg_m,
                "ed_seg": ed_seg_m,
                "es_seg": es_seg_m,
                "lax_2ch_image": lax_2ch_image_m,
                "lax_2ch_seg": lax_2ch_seg_m,
                "lax_3ch_image": lax_3ch_image_m,
                "lax_3ch_seg": lax_3ch_seg_m,
                "lax_4ch_image": lax_4ch_image_m,
                "lax_4ch_seg": lax_4ch_seg_m,
            },
            "meta": {
                "sax_lr_image": _meta_tensor_dict(sax_lr_image_meta),
                "sax_lr_seg": _meta_tensor_dict(sax_lr_seg_meta),
                "sax_hr_image": _meta_tensor_dict(sax_hr_image_meta),
                "sax_hr_seg": _meta_tensor_dict(sax_hr_seg_meta),
                "lax_2ch_image": _meta_tensor_dict(lax_2ch_image_meta),
                "lax_2ch_seg": _meta_tensor_dict(lax_2ch_seg_meta),
                "lax_3ch_image": _meta_tensor_dict(lax_3ch_image_meta),
                "lax_3ch_seg": _meta_tensor_dict(lax_3ch_seg_meta),
                "lax_4ch_image": _meta_tensor_dict(lax_4ch_image_meta),
                "lax_4ch_seg": _meta_tensor_dict(lax_4ch_seg_meta),
                "ed_seg": _meta_tensor_dict(ed_seg_meta),
                "es_seg": _meta_tensor_dict(es_seg_meta),
                "label_values": torch.tensor(self.raw_label_values, dtype=torch.int64),
            },
        }

        return sample


def visualize_sample(*args, **kwargs):
    print("visualize_sample is not implemented in the multi-modal refactor stub.")


def visualize_batch(*args, **kwargs):
    print("visualize_batch is not implemented in the multi-modal refactor stub.")


def get_train_val_test_datasets(
    datalist_path: str | pd.DataFrame | dict[str, Any],
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    n_slices: int | None = None,
    nb_class: int = 4,
    target_hw: tuple[int, int] | None = None,
    seed: int = 42,
    dataset_type: str = "legacy",
    hr_depth: int | None = None,
    load_lax: bool = True,
):
    assert train_ratio + val_ratio < 1.0

    if isinstance(datalist_path, dict) and {"sax", "lax"}.issubset(datalist_path.keys()):
        df = load_dual_datalist(datalist_path["sax"], datalist_path["lax"])
        if "lv" in datalist_path:
            lv_df = load_lv_slice_table(datalist_path["lv"])
            lv_df = _normalize_patient_column(lv_df)
            df = pd.merge(df, lv_df, on="Patient_ID", how="left")
    elif isinstance(datalist_path, pd.DataFrame):
        df = datalist_path.copy()
    else:
        df = pd.read_excel(datalist_path)
    df = _normalize_patient_column(df)
    patient_column = "Patient_ID" if "Patient_ID" in df.columns else df.columns[0]
    patients = df[patient_column].astype(str).unique()

    rng = np.random.default_rng(seed)
    if "predefined_split" in df.columns:
        split_values = df["predefined_split"].fillna("").astype(str).str.lower()
        fixed_train_patients = set(
            df.loc[split_values == "train", patient_column].astype(str).unique()
        )
        fixed_val_patients = set(
            df.loc[split_values.isin({"val", "validation"}), patient_column].astype(str).unique()
        )
        fixed_test_patients = set(
            df.loc[split_values == "test", patient_column].astype(str).unique()
        )
        fixed_patients = fixed_train_patients | fixed_val_patients | fixed_test_patients
        random_patients = np.asarray(
            [patient for patient in patients if str(patient) not in fixed_patients],
            dtype=object,
        )
        rng.shuffle(random_patients)
        n_random_train = int(len(random_patients) * train_ratio)
        n_random_val = int(len(random_patients) * val_ratio)
        train_patients = fixed_train_patients | set(random_patients[:n_random_train])
        val_patients = fixed_val_patients | set(
            random_patients[n_random_train : n_random_train + n_random_val]
        )
        test_patients = fixed_test_patients | set(
            random_patients[n_random_train + n_random_val :]
        )
    else:
        rng.shuffle(patients)
        n_train = int(len(patients) * train_ratio)
        n_val = int(len(patients) * val_ratio)
        train_patients = set(patients[:n_train])
        val_patients = set(patients[n_train : n_train + n_val])
        test_patients = set(patients[n_train + n_val :])

    train_df = df[df[patient_column].astype(str).isin(train_patients)].reset_index(drop=True)
    val_df = df[df[patient_column].astype(str).isin(val_patients)].reset_index(drop=True)
    test_df = df[df[patient_column].astype(str).isin(test_patients)].reset_index(drop=True)

    dataset_cls = CMRDataset if dataset_type == "legacy" else MultiModalCMRDataset
    common_kwargs = dict(
        target_hw=target_hw,
        nb_class=nb_class,
        seed=seed,
    )
    if dataset_type == "legacy":
        common_kwargs["n_slices"] = n_slices
    else:
        common_kwargs["n_slices_lr"] = n_slices
        common_kwargs["hr_depth"] = hr_depth
        common_kwargs["load_lax"] = load_lax

    train_ds = dataset_cls(train_df, augment=True, shuffle=True, **common_kwargs)
    val_ds = dataset_cls(val_df, augment=False, shuffle=False, **common_kwargs)
    test_ds = dataset_cls(test_df, augment=False, shuffle=False, **common_kwargs)
    return train_ds, val_ds, test_ds


def get_train_val_datasets(
    datalist_path: str,
    train_ratio: float = 0.8,
    n_slices: int | None = None,
    nb_class: int = 4,
    target_hw: tuple[int, int] | None = None,
    seed: int = 42,
    dataset_type: str = "legacy",
    hr_depth: int | None = None,
):
    train_ds, val_ds, _ = get_train_val_test_datasets(
        datalist_path=datalist_path,
        train_ratio=train_ratio,
        val_ratio=1.0 - train_ratio,
        n_slices=n_slices,
        nb_class=nb_class,
        target_hw=target_hw,
        seed=seed,
        dataset_type=dataset_type,
        hr_depth=hr_depth,
    )
    return train_ds, val_ds


if __name__ == "__main__":
    datalist = {
        "sax": r"D:\projects\WHS\SAX_datalist.xlsx",
        "lax": r"D:\projects\WHS\LAX_datalist.xlsx",
        "lv": r"D:\projects\WHS\LV_slice.xlsx",
    }
    train_ds, val_ds, test_ds = get_train_val_test_datasets(
        datalist_path=datalist,
        dataset_type="multimodal",
        hr_depth=60,
    )
    print(len(train_ds), len(val_ds), len(test_ds))
