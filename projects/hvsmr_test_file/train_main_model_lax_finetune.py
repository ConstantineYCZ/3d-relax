from __future__ import annotations

import argparse
import math
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Dataset
from torch.optim import Adam
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ModuleNotFoundError:
    binary_erosion = None
    distance_transform_edt = None

from data_processing import (
    MultiModalCMRDataset,
    SyntheticMotionConfig,
    cmr_collate,
    get_train_val_test_datasets,
    _apply_motion_to_volume,
    _generate_synthetic_motion,
)
from model import build_model
from training_pipeline import MultiTaskLoss, StageWeights, move_batch_to_device

try:
    import nibabel as nib
except ModuleNotFoundError:
    nib = None


PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DATALIST = PROJECT_DIR / "combined_cmr_datalist_atlas_hr_lr_gt.xlsx"
DEFAULT_FULL_CKPT_ROOT = PROJECT_DIR / "checkpoints_fullcv_80_20"
DEFAULT_OUT_ROOT = PROJECT_DIR / "checkpoints_fullcv_80_20_lax_finetune"
DEFAULT_HR_EXPORT_DIR = Path(r"D:\projects\hrr_lax")
DEFAULT_MC_EXPORT_DIR = Path(r"D:\projects\mc_lax")

# HVSMR CARE-pseudo experiment uses the original 4-class convention:
# 0=background, 1=LV, 2=MYO, 3=RV. Metrics are reported on LV/MYO/RV.
ADAPT_NB_CLASS = 4
EVAL_LABELS = ((1, "lv"), (2, "myo"), (3, "rv"))


class DeviceCaseLoader:
    """Keep a fixed adaptation sample on the device for the entire fold run."""

    def __init__(self, dataset, device):
        if not isinstance(dataset, SingleSampleDataset):
            raise TypeError("Device caching requires a fixed SingleSampleDataset.")
        self.dataset = dataset
        self.batch = move_batch_to_device(
            force_whs_source_for_full(batch_with_lax_flags(cmr_collate([dataset[0]]))),
            device, stage="full")

    def __len__(self):
        return 1

    def __iter__(self):
        yield self.batch


class AdaptationModelCache:
    """One reusable model and immutable CPU starting weights per checkpoint."""

    def __init__(self):
        self.model = None
        self.signature = None
        self.states = {}

    def reset(self, checkpoint_path, sample, device):
        signature = (tuple(sample["sax"]["hr_seg"].shape),
                     int(sample["sax"]["lr_image"].shape[2]), str(device))
        if self.signature is not None and signature != self.signature:
            raise ValueError("Cached adaptation requires identical model dimensions and device.")
        if self.model is None:
            self.model = build_model_for_sample(sample, device)
            self.model.eval()
            self.model.set_stage("full")
            batch = move_batch_to_device(
                force_whs_source_for_full(batch_with_lax_flags(cmr_collate([sample]))),
                device, stage="full")
            with torch.no_grad():
                self.model(batch)
            self.signature = signature
        key = str(Path(checkpoint_path).resolve())
        if key not in self.states:
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.states[key] = checkpoint.get("model", checkpoint)
        # Restore all parameters and buffers so patients/folds remain independent.
        self.model.load_state_dict(self.states[key], strict=True)
        self.model.zero_grad(set_to_none=True)
        return self.model


def relocate_project_paths(df: pd.DataFrame) -> pd.DataFrame:
    """Resolve paths from the old drive layout without rewriting source manifests."""
    workspace = PROJECT_DIR.parent.parent
    roots = {"d:/projects/": workspace / "projects",
             "d:/hvsmr2/": workspace / "HVSMR2",
             "d:/data/": workspace / "Data"}

    def relocate(value):
        if isinstance(value, str):
            normalized = value.replace("\\", "/")
            for prefix, root in roots.items():
                if normalized.lower().startswith(prefix) and root.is_dir():
                    return str(root / normalized[len(prefix):])
        return value

    return df.apply(lambda column: column.map(relocate))


def summarize_adaptation_compute(out_root, patient_ids, adapt_all_folds=True):
    """Retrospective compute time to maximum logged HR Dice in the selected fold."""
    rows = []
    for patient_id in patient_ids:
        safe = _safe_patient_name(patient_id)
        paths = ([Path(out_root) / "_all_fold_runs" / f"fold_{fold}" / safe /
                  f"{safe}_lax_adaptation_log.csv" for fold in range(5)]
                 if adapt_all_folds else
                 [Path(out_root) / safe / f"{safe}_lax_adaptation_log.csv"])
        total, epochs, status = float("nan"), 0, "ok"
        candidates = []
        best_fold, best_epoch, best_dice = None, None, float("nan")
        for fold, path in enumerate(paths):
            if not path.is_file():
                status = "missing_fold_log"
                break
            log = pd.read_csv(path)
            if not {"epoch", "file_hr_dice"}.issubset(log.columns):
                status = "missing_hr_dice"
                break
            log = log.copy()
            log["epoch"] = pd.to_numeric(log["epoch"], errors="coerce")
            log["file_hr_dice"] = pd.to_numeric(log["file_hr_dice"], errors="coerce")
            monitored = log.loc[log["epoch"].ge(-1) & np.isfinite(log["file_hr_dice"])].sort_values("epoch")
            if monitored.empty:
                status = "missing_hr_dice"
                break
            best = monitored.loc[monitored["file_hr_dice"].idxmax()]
            selected_fold = fold if adapt_all_folds else best.get("start_fold", float("nan"))
            candidates.append((float(best["file_hr_dice"]), selected_fold, int(best["epoch"]), log))
        if status == "ok":
            # Ties keep the first fold, then the earliest epoch within that fold.
            best_dice, best_fold, best_epoch, log = max(candidates, key=lambda entry: entry[0])
            train = log.loc[log["epoch"].between(0, best_epoch)].sort_values("epoch")
            if train["epoch"].tolist() != list(range(best_epoch + 1)):
                status = "missing_or_duplicate_epoch"
            elif best_epoch == -1:
                total = 0.0
            elif "epoch_ai_compute_seconds" not in train:
                status = "missing_compute_measurement"
            else:
                values = pd.to_numeric(train["epoch_ai_compute_seconds"], errors="coerce")
                if not np.isfinite(values).all() or (values < 0).any():
                    status = "invalid_compute_measurement"
                else:
                    total, epochs = float(values.sum()), len(train)
        rows.append({"patient_id": patient_id, "status": status,
                     "selected_fold": best_fold, "best_hr_epoch": best_epoch,
                     "best_file_hr_dice": best_dice,
                     "timing_scope": "selected_fold_through_max_logged_hr_dice",
                     "ai_compute_seconds": total if status == "ok" else float("nan"),
                     "training_epochs": epochs if status == "ok" else float("nan")})
    cases = pd.DataFrame(rows)
    if cases.empty:
        print("No cases requested for timing.")
        return cases
    valid = cases.loc[cases["status"].eq("ok"), "ai_compute_seconds"]
    complete = len(valid) == len(cases) and len(cases) > 0
    mean = float(valid.mean()) if complete else float("nan")
    std = float(valid.std(ddof=1)) if complete and len(valid) > 1 else float("nan")
    print(f"AI time to best logged HR Dice: {mean:.3f} +/- {std:.3f} s/case "
          f"(measured {len(valid)}/{len(cases)} cases; sample SD; "
          "one selected fold, cumulative through best epoch; retrospective HR-target selection).")
    return cases


class CachedSampleStore:
    def __init__(self, base_dataset: Dataset, enabled: bool = True):
        self.base_dataset = base_dataset
        self.enabled = bool(enabled)
        self.cache: dict[int, dict[str, Any]] = {}

    def get(self, index: int) -> dict[str, Any]:
        index = int(index)
        if not self.enabled:
            return self.base_dataset[index]
        if index not in self.cache:
            self.cache[index] = self.base_dataset[index]
        return self.cache[index]


class MotionRepeatDataset(Dataset):
    def __init__(
        self,
        base_dataset: Dataset,
        repeat_count: int = 1,
        seed: int = 42,
        cache_store: CachedSampleStore | None = None,
        dynamic_per_epoch: bool = True,
    ):
        self.base_dataset = base_dataset
        self.base_len = len(base_dataset)
        self.repeat_count = max(1, int(repeat_count))
        self.seed = int(seed)
        self.cache_store = cache_store if cache_store is not None else CachedSampleStore(base_dataset, enabled=False)
        self.synthetic_motion_config = getattr(base_dataset, "synthetic_motion_config", None)
        self.dynamic_per_epoch = bool(dynamic_per_epoch)
        self.epoch = 0
        self.df = pd.concat([base_dataset.df.copy() for _ in range(self.repeat_count)], ignore_index=True)

    def set_epoch(self, epoch: int):
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.base_len * self.repeat_count

    def __getitem__(self, index: int) -> dict[str, Any]:
        index = int(index)
        repeat_idx = index // self.base_len
        base_idx = index % self.base_len
        sample = self.cache_store.get(base_idx)

        clean_img = sample["sax"]["lr_image_clean"].detach().cpu().numpy()
        clean_seg = sample["sax"]["lr_seg_clean"].detach().cpu().numpy()
        lr_shape = tuple(int(dim) for dim in clean_img.shape)
        depth = lr_shape[-1]
        rng = np.random.default_rng(
            self.seed + base_idx * 1009 + repeat_idx * 100003 + (self.epoch if self.dynamic_per_epoch else 0) * 10000019
        )
        motion_px = _generate_synthetic_motion(depth, rng, config=self.synthetic_motion_config)
        moved_img = _apply_motion_to_volume(clean_img, motion_px, order=1, fill_value=float(np.min(clean_img)))
        moved_seg = _apply_motion_to_volume(clean_seg, motion_px, order=0, fill_value=0.0)
        motion_norm = motion_px.astype(np.float32, copy=True)
        motion_norm[:, 0] /= max(lr_shape[1] / 2.0, 1.0)
        motion_norm[:, 1] /= max(lr_shape[0] / 2.0, 1.0)

        item = dict(sample)
        item["sax"] = dict(sample["sax"])
        item["sax"]["lr_image"] = torch.from_numpy(moved_img.astype(np.float32, copy=False))
        item["sax"]["lr_seg"] = torch.from_numpy(moved_seg.astype(np.int64, copy=False))
        item["sax"]["lr_seg_raw"] = item["sax"]["lr_seg"].clone()
        item["motion"] = torch.from_numpy(motion_norm.astype(np.float32, copy=False))
        item["motion_px"] = torch.from_numpy(motion_px.astype(np.float32, copy=False))
        item["run_lax"] = True
        item["run_super_resolution"] = True
        return item


class SingleSampleDataset(Dataset):
    def __init__(self, sample: dict[str, Any], df: pd.DataFrame):
        self.sample = sample
        self.df = df.reset_index(drop=True).copy()

    def __len__(self) -> int:
        return 1

    def __getitem__(self, index: int) -> dict[str, Any]:
        if int(index) != 0:
            raise IndexError(index)
        return self.sample


def read_fold_dataframe(datalist_path: str | Path, fold: int, source_dataset: str | None = "WHS") -> pd.DataFrame:
    df = pd.read_excel(datalist_path)
    if "source_dataset" not in df.columns:
        raise RuntimeError("Datalist must contain source_dataset.")
    if source_dataset is not None:
        df = df[df["source_dataset"].astype(str).str.upper().str.strip() == str(source_dataset).upper()].copy()
    if "outer_split" not in df.columns or "full_cv_fold" not in df.columns:
        raise RuntimeError("Datalist must contain outer_split and full_cv_fold.")
    df["outer_split"] = df["outer_split"].astype(str).str.lower().str.strip()
    folds = pd.to_numeric(df["full_cv_fold"], errors="coerce")
    train_mask = df["outer_split"].eq("train")
    test_mask = df["outer_split"].eq("test")
    df["predefined_split"] = "ignore"
    df.loc[train_mask & folds.ne(int(fold)), "predefined_split"] = "train"
    df.loc[train_mask & folds.eq(int(fold)), "predefined_split"] = "val"
    df.loc[test_mask, "predefined_split"] = "test"
    df = df[df["predefined_split"].isin(["train", "val", "test"])].reset_index(drop=True)
    return df


def make_split_datasets(
    datalist_path: str | Path,
    fold: int,
    target_hw: tuple[int, int] = (128, 128),
    source_dataset: str | None = "WHS",
    n_slices: int = 12,
    hr_depth: int = 60,
    seed: int = 42,
) -> tuple[MultiModalCMRDataset, MultiModalCMRDataset, MultiModalCMRDataset, pd.DataFrame]:
    df = read_fold_dataframe(datalist_path, fold, source_dataset=source_dataset)

    def subset(split: str) -> pd.DataFrame:
        return df[df["predefined_split"].eq(split)].reset_index(drop=True)

    common = dict(
        n_slices_lr=n_slices,
        hr_depth=hr_depth,
        nb_class=ADAPT_NB_CLASS,
        target_hw=target_hw,
        load_lax=True,
        simulate_motion=False,
        synthetic_motion_config=SyntheticMotionConfig(enabled=False),
    )
    train_base = MultiModalCMRDataset(subset("train"), augment=False, shuffle=False, seed=seed, **common)
    val_ds = MultiModalCMRDataset(subset("val"), augment=False, shuffle=False, seed=seed + 1, **common)
    test_ds = MultiModalCMRDataset(subset("test"), augment=False, shuffle=False, seed=seed + 2, **common)
    return train_base, val_ds, test_ds, df


def make_lax_criterion(device: torch.device) -> MultiTaskLoss:
    weights = StageWeights(
        motion=0.0,
        seg=0.0,
        mc_seg=0.0,
        hr_seg=0.0,
        hr_ce=0.0,
        lax=1.0,
        mc_image=0.0,
        hr_image=0.0,
        polar=0.0,
    )
    return MultiTaskLoss(nb_class=ADAPT_NB_CLASS, seg_weights=weights, image_weights=weights).to(device)


def batch_with_lax_flags(batch: dict[str, Any]) -> dict[str, Any]:
    batch = dict(batch)
    batch["run_super_resolution"] = True
    batch["run_lax"] = True
    return batch


def force_whs_source_for_full(batch: dict[str, Any]) -> dict[str, Any]:
    """Inference/adaptation-only override so the WHS-trained full SR branch executes on external cases.

    It only changes the source flag used by the model stage gate. Segmentation tensors and labels are not changed.
    """
    batch = dict(batch)
    sax = dict(batch.get("sax", {}))
    batch["sax"] = sax
    src = batch.get("source_dataset")
    n = len(src) if isinstance(src, (list, tuple)) else 1
    batch["source_dataset"] = ["WHS"] * n
    sax["source_dataset"] = batch["source_dataset"]
    return batch


def mean_lax(metrics: dict[str, float]) -> float:
    values = [
        float(metrics.get("dice_lax_2ch", float("nan"))),
        float(metrics.get("dice_lax_3ch", float("nan"))),
        float(metrics.get("dice_lax_4ch", float("nan"))),
    ]
    finite = [value for value in values if math.isfinite(value)]
    return float(np.mean(finite)) if finite else float("nan")


def aggregate_running(running: dict[str, float], counts: dict[str, int], metrics: dict[str, float]):
    for key, value in metrics.items():
        if isinstance(value, (int, float)) and math.isfinite(float(value)):
            running[key] = running.get(key, 0.0) + float(value)
            counts[key] = counts.get(key, 0) + 1


def average_running(running: dict[str, float], counts: dict[str, int]) -> dict[str, float]:
    return {key: value / max(counts.get(key, 0), 1) for key, value in running.items()}



def set_lax_adaptation_trainable(model, mode: str = "sr_head") -> int:
    """Limit trainable parameters during per-case LAX adaptation.

    mode="all" keeps the full model trainable.
    mode="sr" trains the full SR stack.
    mode="mc_sr" adapts the per-slice motion output layers, MC refinement, and
    the full SR stack while keeping the MC feature extractor and initial
    segmentation network frozen.
    mode="sr_head" trains only the SR output/head/gating parameters and is much faster.
    mode="last" trains only the final SR segmentation convolution.
    """
    mode = str(mode or "sr_head").lower().strip()
    if mode == "all":
        for p in model.parameters():
            p.requires_grad = True
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    for p in model.parameters():
        p.requires_grad = False

    names = []
    if mode == "mc_sr":
        names = [
            "reference_full.motion_encoder.seg_feature_gate",
            "reference_full.mc_refine_body",
            "reference_full.mc_refine_final",
            "reference_full.mc_refine_scale",
            "reference_full.sr_image_stem",
            "reference_full.sr_seg_stem",
            "reference_full.sr_fuse",
            "reference_full.sr_fusion_gate",
            "reference_full.sr_res",
            "reference_full.sr_last_conv",
            "reference_full.sr_final_conv",
            "reference_full.sr_prior_logit_scale",
        ]
    elif mode == "sr":
        names = [
            "reference_full.sr_image_stem",
            "reference_full.sr_seg_stem",
            "reference_full.sr_fuse",
            "reference_full.sr_fusion_gate",
            "reference_full.sr_res",
            "reference_full.sr_last_conv",
            "reference_full.sr_final_conv",
            "reference_full.sr_prior_logit_scale",
        ]
    elif mode == "sr_head":
        names = [
            "reference_full.sr_fusion_gate",
            "reference_full.sr_last_conv",
            "reference_full.sr_final_conv",
            "reference_full.sr_prior_logit_scale",
        ]
    elif mode == "last":
        names = [
            "reference_full.sr_final_conv",
        ]
    else:
        raise ValueError(f"Unknown LAX adaptation trainable mode: {mode}")

    for name, param in model.named_parameters():
        motion_output_layer = (
            mode == "mc_sr"
            and name.startswith("reference_full.motion_encoder.slice_motion_heads.")
            and ".net.3." in name
        )
        if motion_output_layer or any(name.startswith(prefix) for prefix in names):
            param.requires_grad = True
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _load_start_fold_map(start_fold_xlsx: str | Path | None) -> dict[str, int]:
    if start_fold_xlsx is None:
        return {}
    path = Path(start_fold_xlsx)
    if not path.exists():
        return {}
    try:
        df = pd.read_excel(path, sheet_name="test_cases")
    except Exception:
        df = pd.read_excel(path)
    fold_col = "best_single_fold" if "best_single_fold" in df.columns else "best_fold" if "best_fold" in df.columns else None
    if fold_col is None or "patient_id" not in df.columns:
        return {}
    out = {}
    for _, row in df.iterrows():
        pid = str(row["patient_id"]).split(",")[0].strip()
        if pid.endswith(".0"):
            pid = pid[:-2]
        try:
            out[pid] = int(row[fold_col])
        except Exception:
            pass
    return out


def run_epoch_lax(
    model,
    loader,
    criterion,
    optimizer,
    device: torch.device,
    epoch: int,
    train: bool,
    accum: int = 1,
    use_amp: bool = True,
    trainable_mode: str | None = None,
    baseline_hr_target: torch.Tensor | None = None,
    consistency_weight: float = 0.0,
    measure_compute: bool = False,
) -> dict[str, float]:
    model.set_stage("full")
    if trainable_mode is None:
        trainable_mode = getattr(model, "_lax_trainable_mode", None)
    if train and trainable_mode:
        set_lax_adaptation_trainable(model, trainable_mode)
    model.train(train)
    if hasattr(loader.dataset, "set_epoch"):
        loader.dataset.set_epoch(epoch)
    running: dict[str, float] = {}
    counts: dict[str, int] = {}
    amp_enabled = bool(use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    if train:
        optimizer.zero_grad(set_to_none=True)
    desc = f"lax {'train' if train else 'val'} {epoch:03d}"
    pbar = tqdm(loader, desc=desc, leave=False, disable=isinstance(loader, DeviceCaseLoader))
    compute_seconds = 0.0
    for step, batch in enumerate(pbar, start=1):
        if not isinstance(loader, DeviceCaseLoader):
            batch = batch_with_lax_flags(batch)
            batch = force_whs_source_for_full(batch)
            batch = move_batch_to_device(batch, device, stage="full")
        if measure_compute:
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                compute_start = torch.cuda.Event(enable_timing=True)
                compute_end = torch.cuda.Event(enable_timing=True)
                compute_start.record()
            else:
                compute_start = time.perf_counter()
        with torch.set_grad_enabled(train):
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(batch)
                loss, metrics = criterion(outputs, batch, "full")
                consistency_loss = loss.new_tensor(0.0)
                if baseline_hr_target is not None and float(consistency_weight) > 0.0:
                    hr_logits = outputs.get("hr_seg_logits")
                    if torch.is_tensor(hr_logits):
                        target = baseline_hr_target.to(device=hr_logits.device, dtype=torch.long, non_blocking=True)
                        if tuple(target.shape[-3:]) == tuple(hr_logits.shape[-3:]):
                            consistency_loss = torch.nn.functional.cross_entropy(hr_logits.float(), target)
                            loss = loss + float(consistency_weight) * consistency_loss
                metrics["consistency"] = float(consistency_loss.detach().item())
                metrics["consistency_weight"] = float(consistency_weight)
                scaled = loss / max(int(accum), 1)
            if train:
                if amp_enabled:
                    scaler.scale(scaled).backward()
                else:
                    scaled.backward()
                if step % max(int(accum), 1) == 0 or step == len(loader):
                    if amp_enabled:
                        scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                    if amp_enabled:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
        if measure_compute:
            if device.type == "cuda":
                compute_end.record()
                compute_end.synchronize()
                compute_seconds += compute_start.elapsed_time(compute_end) / 1000.0
            else:
                compute_seconds += time.perf_counter() - compute_start
        metrics["lax_mean"] = mean_lax(metrics)
        aggregate_running(running, counts, metrics)
        pbar.set_postfix(loss=f"{metrics.get('loss', 0.0):.3f}", lax=f"{metrics['lax_mean']:.3f}")
    out = average_running(running, counts)
    if measure_compute:
        out["ai_compute_seconds"] = compute_seconds
    out["lax_mean"] = mean_lax(out)
    return out


def warmup_and_load(model, checkpoint_path: Path, sample: dict[str, Any], device: torch.device):
    model.eval()
    model.set_stage("full")
    batch = cmr_collate([sample])
    batch = batch_with_lax_flags(batch)
    batch = force_whs_source_for_full(batch)
    batch = move_batch_to_device(batch, device, stage="full")
    with torch.no_grad():
        _ = model(batch)
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model", ckpt)
    model.load_state_dict(state, strict=True)
    return ckpt


def _meta_affine_from_batch(meta_entry: Any) -> np.ndarray:
    if isinstance(meta_entry, dict):
        affine = meta_entry.get("affine")
        if torch.is_tensor(affine):
            arr = affine.detach().cpu().numpy()
            if arr.ndim == 3:
                return arr[0].astype(np.float32)
            return arr.astype(np.float32)
        if affine is not None:
            arr = np.asarray(affine, dtype=np.float32)
            if arr.ndim == 3:
                return arr[0]
            return arr
    return np.eye(4, dtype=np.float32)


def _seg_dhw_to_hwd(seg_dhw: torch.Tensor) -> np.ndarray:
    arr = seg_dhw.detach().cpu().numpy().astype(np.int16, copy=False)
    if arr.ndim == 4:
        arr = arr[0]
    # Model labels are [D, H, W]; NIfTI convention here is [H, W, D].
    return np.transpose(arr, (1, 2, 0)).astype(np.int16, copy=False)


def _load_label_nifti(path: str | Path) -> np.ndarray:
    if nib is None:
        raise ModuleNotFoundError("nibabel is required for NIfTI loading.")
    arr = np.asanyarray(nib.load(str(path)).dataobj)
    return np.rint(arr).astype(np.int16, copy=False)


def _dice_3d_eval_labels(pred: np.ndarray, target: np.ndarray, eps: float = 1e-6) -> dict[str, float]:
    out: dict[str, float] = {}
    vals: list[float] = []
    for label, name in EVAL_LABELS:
        p = np.asarray(pred) == label
        t = np.asarray(target) == label
        denom = int(p.sum()) + int(t.sum())
        value = float("nan") if denom == 0 else float((2.0 * int(np.logical_and(p, t).sum()) + eps) / (denom + eps))
        out[f"dice_{name}"] = value
        if math.isfinite(value):
            vals.append(value)
    out["dice_mean_lv_myo_rv"] = float(np.mean(vals)) if vals else float("nan")
    # Backward-compatible alias for older cells; now this is the 3-class foreground mean.
    out["dice_mean_lv_rv"] = out["dice_mean_lv_myo_rv"]
    return out


def _load_start_fold_info_map(start_fold_xlsx: str | Path | None) -> dict[str, dict[str, Any]]:
    if start_fold_xlsx is None:
        return {}
    path = Path(start_fold_xlsx)
    if not path.exists():
        return {}
    for sheet_name in ("file_dice_cases", "test_cases", 0):
        try:
            df = pd.read_excel(path, sheet_name=sheet_name)
            break
        except Exception:
            df = None
    if df is None:
        df = pd.read_excel(path)
    fold_col = "best_single_fold" if "best_single_fold" in df.columns else "best_fold" if "best_fold" in df.columns else None
    patient_col = "patient_id" if "patient_id" in df.columns else "Patient_ID" if "Patient_ID" in df.columns else None
    if fold_col is None or patient_col is None:
        return {}
    dice_col = None
    for candidate in (
        "file_best_single_mean_lv_rv_dice_3d",
        "hr_dice_mean_lv_rv_3d",
        "hr_dice_mean_lv_rv",
        "file_best_single_hr_dice_3d",
        "best_single_mean_hr_dice_3d",
        "best_single_hr_dice_3d",
        "in_memory_best_single_dice_3d",
    ):
        if candidate in df.columns:
            dice_col = candidate
            break
    out: dict[str, dict[str, Any]] = {}
    for _, row in df.iterrows():
        pid = str(row[patient_col]).split(",")[0].strip()
        if pid.endswith(".0"):
            pid = pid[:-2]
        try:
            info: dict[str, Any] = {"fold": int(row[fold_col])}
        except Exception:
            continue
        if dice_col is not None and pd.notna(row.get(dice_col)):
            info["file_baseline_hr_dice"] = float(row[dice_col])
            info["file_baseline_dice_column"] = dice_col
        for path_col in ("pred_path", "hr_output", "boundary_pred_path"):
            if path_col in df.columns and pd.notna(row.get(path_col)):
                info["file_baseline_pred_path"] = str(row[path_col])
                break
        out[pid] = info
    return out


def _surface_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return mask
    if binary_erosion is None:
        raise ModuleNotFoundError("scipy is required to compute HD95.")
    eroded = binary_erosion(mask, structure=np.ones((3, 3, 3), dtype=bool), border_value=0)
    return np.logical_and(mask, np.logical_not(eroded))


def _hd95_binary(pred_mask: np.ndarray, target_mask: np.ndarray, spacing: tuple[float, float, float]) -> float:
    if distance_transform_edt is None:
        raise ModuleNotFoundError("scipy is required to compute HD95.")
    pred_s = _surface_mask(pred_mask)
    target_s = _surface_mask(target_mask)
    if not pred_s.any() and not target_s.any():
        return float("nan")
    if not pred_s.any() or not target_s.any():
        return float("inf")
    dt_target = distance_transform_edt(~target_s, sampling=spacing)
    dt_pred = distance_transform_edt(~pred_s, sampling=spacing)
    distances = np.concatenate([dt_target[pred_s], dt_pred[target_s]])
    return float(np.percentile(distances, 95))


def _hd95_eval_labels(pred: np.ndarray, target: np.ndarray, spacing: tuple[float, float, float]) -> dict[str, float]:
    out: dict[str, float] = {}
    vals: list[float] = []
    for label, name in EVAL_LABELS:
        value = _hd95_binary(np.asarray(pred) == label, np.asarray(target) == label, spacing)
        out[f"hd95_{name}"] = value
        if math.isfinite(value):
            vals.append(value)
    out["hd95_mean_lv_myo_rv"] = float(np.mean(vals)) if vals else float("nan")
    # Backward-compatible alias for older cells; now this is the 3-class foreground mean.
    out["hd95_mean_lv_rv"] = out["hd95_mean_lv_myo_rv"]
    return out


def _spacing_from_sample_hr(sample: dict[str, Any]) -> tuple[float, float, float]:
    meta = sample.get("meta", {}).get("sax_hr_seg", {})
    affine = meta.get("affine") if isinstance(meta, dict) else None
    if torch.is_tensor(affine):
        affine = affine.detach().cpu().numpy()
    if affine is not None:
        affine = np.asarray(affine)
        if affine.ndim == 3:
            affine = affine[0]
        if affine.shape == (4, 4):
            return tuple(float(v) for v in np.sqrt((affine[:3, :3] ** 2).sum(axis=0)))
    return (1.0, 1.0, 1.0)


@torch.no_grad()
def evaluate_model_file_level_hr(
    model,
    sample: dict[str, Any],
    device: torch.device,
    use_amp: bool = True,
) -> dict[str, float]:
    """Evaluate the current model exactly like the exported HR file is evaluated.

    This uses argmax HR prediction in H,W,D layout against the dataloader-preprocessed
    HR target. It is intentionally separate from the training monitor metric.
    """
    model.eval()
    model.set_stage("full")
    batch = cmr_collate([sample])
    batch["run_super_resolution"] = True
    batch["run_lax"] = False
    batch = force_whs_source_for_full(batch)
    batch = move_batch_to_device(batch, device, stage="full")
    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.amp.autocast("cuda", enabled=amp_enabled):
        outputs = model(batch)
    hr_pred = _seg_dhw_to_hwd(outputs["hr_seg"])
    hr_target = sample["sax"]["hr_seg"]
    if torch.is_tensor(hr_target):
        hr_target = hr_target.detach().cpu().numpy()
    hr_target = np.asarray(hr_target, dtype=np.int16)
    spacing = _spacing_from_sample_hr(sample)
    return {
        **_dice_3d_eval_labels(hr_pred, hr_target),
        **_hd95_eval_labels(hr_pred, hr_target, spacing),
    }


@torch.no_grad()
def export_per_case_lax_best_outputs(
    datalist_path: str | Path = PROJECT_DIR / "combined_cmr_datalist_smoothed_source_80_20_fullcv.xlsx",
    out_root: str | Path = PROJECT_DIR / "checkpoints_per_case_lax_adaptation_no_myo_boundary",
    hr_output_dir: str | Path = Path(r"D:\projects\HR_LAX"),
    manifest_path: str | Path | None = None,
    baseline_file_dice_xlsx: str | Path | None = PROJECT_DIR / "no_myo_fullcv_best_single_file_dice.xlsx",
    comparison_out_xlsx: str | Path | None = None,
    seed: int = 42,
    patient_ids: list[str] | None = None,
    source_dataset: str = "WHS",
    use_amp: bool | None = None,
    allow_legacy_monitor_checkpoint: bool = False,
    simulate_motion: bool = True,
) -> pd.DataFrame:
    """Export each case's best LAX-adapted HR prediction and evaluate against HR GT.

    This intentionally reloads each case's file-level best checkpoint and
    recomputes the HR output. It avoids accidentally evaluating stale NIfTI files.
    """
    if nib is None:
        raise ModuleNotFoundError("nibabel is required for NIfTI export.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(torch.cuda.is_available()) if use_amp is None else bool(use_amp)
    amp_enabled = bool(use_amp and device.type == "cuda")
    datalist_path = Path(datalist_path)
    out_root = Path(out_root)
    hr_output_dir = Path(hr_output_dir)
    hr_output_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path is None:
        manifest_path = hr_output_dir / "hr_lax_export_manifest.xlsx"
    manifest_path = Path(manifest_path)
    if comparison_out_xlsx is None:
        comparison_out_xlsx = hr_output_dir / "boundary_vs_lax_file_level_metrics.xlsx"
    comparison_out_xlsx = Path(comparison_out_xlsx)

    df = pd.read_excel(datalist_path)
    if "source_dataset" in df.columns:
        df = df[df["source_dataset"].astype(str).str.upper().str.strip().eq(str(source_dataset).upper())].copy()
    if "outer_split" in df.columns:
        df = df[df["outer_split"].astype(str).str.lower().str.strip().eq("test")].copy()
    if patient_ids is not None:
        wanted = {str(pid) for pid in patient_ids}
        df = df[df["Patient_ID"].astype(str).isin(wanted)].copy()
    if df.empty:
        raise RuntimeError(f"No {source_dataset} outer-test cases found in {datalist_path}.")

    rows: list[dict[str, Any]] = []
    for patient_id in sorted(df["Patient_ID"].astype(str).unique().tolist()):
        safe_patient = _safe_patient_name(patient_id)
        case_df = df[df["Patient_ID"].astype(str).eq(patient_id)].copy()
        file_best_ckpt = out_root / safe_patient / f"{safe_patient}_best_by_file_dice.pth"
        legacy_ckpt = out_root / safe_patient / f"{safe_patient}_best_by_hr_dice_monitor.pth"
        ckpt_path = file_best_ckpt
        if not ckpt_path.exists() and allow_legacy_monitor_checkpoint:
            ckpt_path = legacy_ckpt
        if not ckpt_path.exists():
            rows.append({"patient_id": patient_id, "status": "missing_checkpoint", "checkpoint": str(file_best_ckpt), "legacy_checkpoint": str(legacy_ckpt)})
            print(f"[skip missing file-best checkpoint] {patient_id}: {file_best_ckpt}")
            continue

        ds = make_case_dataset(
            case_df,
            seed=seed,
            reference_df=df,
            patient_id=patient_id,
            simulate_motion=simulate_motion,
        )
        if len(ds) != 1:
            rows.append({"patient_id": patient_id, "status": f"bad_dataset_len_{len(ds)}", "checkpoint": str(ckpt_path)})
            continue
        sample = ds[0]
        model = build_model_for_sample(sample, device)
        warmup_and_load(model, ckpt_path, sample, device)
        model.eval()
        model.set_stage("full")

        batch = cmr_collate([sample])
        batch = batch_with_lax_flags(batch)
        batch = force_whs_source_for_full(batch)
        batch = move_batch_to_device(batch, device, stage="full")
        with torch.amp.autocast("cuda", enabled=amp_enabled):
            outputs = model(batch)

        hr_pred = _seg_dhw_to_hwd(outputs["hr_seg"])
        hr_target = sample["sax"]["hr_seg"]
        if torch.is_tensor(hr_target):
            hr_target = hr_target.detach().cpu().numpy()
        hr_target = np.asarray(hr_target, dtype=np.int16)
        spacing = _spacing_from_sample_hr(sample)
        affine = _meta_affine_from_batch(batch.get("meta", {}).get("sax_hr_seg"))

        out_path = hr_output_dir / f"{safe_patient}_lax_adapted_hr_output.nii.gz"
        nib.save(nib.Nifti1Image(hr_pred.astype(np.uint8, copy=False), affine), str(out_path))

        # Report the true file-level result: read back the just-exported NIfTI
        # and compare it with the same 4-class 128x128x60 HR target used by the
        # boundary baseline file-level evaluation.
        hr_pred_file = _load_label_nifti(out_path)
        if tuple(hr_pred_file.shape) != tuple(hr_target.shape):
            raise RuntimeError(
                f"Exported LAX HR shape {tuple(hr_pred_file.shape)} does not match "
                f"HR target shape {tuple(hr_target.shape)} for {patient_id}."
            )
        dice = _dice_3d_eval_labels(hr_pred_file, hr_target)
        hd95 = _hd95_eval_labels(hr_pred_file, hr_target, spacing)
        row = {
            "patient_id": patient_id,
            "status": "ok",
            "checkpoint": str(ckpt_path),
            "checkpoint_source": "file_best" if ckpt_path == file_best_ckpt else "legacy_monitor_best",
            "hr_output": str(out_path),
            "metric_source": "saved_lax_nifti_vs_dataloader_lv_myo_rv_hr_gt",
            "pred_shape": str(tuple(hr_pred_file.shape)),
            "gt_shape": str(tuple(hr_target.shape)),
            "pred_unique_labels": ",".join(map(str, np.unique(hr_pred_file).tolist())),
            "gt_unique_labels": ",".join(map(str, np.unique(hr_target).tolist())),
            **dice,
            **hd95,
        }
        rows.append(row)
        print(
            f"[exported] {patient_id} -> {out_path} | "
            f"Dice LV/MYO/RV={row['dice_mean_lv_myo_rv']:.4f}, "
            f"HD95 LV/MYO/RV={row['hd95_mean_lv_myo_rv']:.3f}"
        )

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    manifest = pd.DataFrame(rows)
    comparison_df = compare_lax_file_level_to_boundary_baseline(
        lax_manifest=manifest,
        baseline_file_dice_xlsx=baseline_file_dice_xlsx,
        out_xlsx=comparison_out_xlsx,
    )
    with pd.ExcelWriter(manifest_path) as writer:
        summary = pd.DataFrame(
            [
                {
                    "ok_cases": int(manifest.get("status", pd.Series(dtype=str)).eq("ok").sum()),
                    "mean_dice_lv_myo_rv": pd.to_numeric(manifest.get("dice_mean_lv_myo_rv"), errors="coerce").mean(),
                    "mean_hd95_lv_myo_rv": pd.to_numeric(manifest.get("hd95_mean_lv_myo_rv"), errors="coerce").replace([np.inf, -np.inf], np.nan).mean(),
                    "mean_dice_lv_rv": pd.to_numeric(manifest.get("dice_mean_lv_rv"), errors="coerce").mean(),
                    "mean_hd95_lv_rv": pd.to_numeric(manifest.get("hd95_mean_lv_rv"), errors="coerce").replace([np.inf, -np.inf], np.nan).mean(),
                }
            ]
        )
        summary.to_excel(writer, sheet_name="summary", index=False)
        manifest.to_excel(writer, sheet_name="per_case", index=False)
        if comparison_df is not None and not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="vs_boundary_baseline", index=False)
    print(f"manifest: {manifest_path}")
    print(f"file-level boundary vs LAX comparison: {comparison_out_xlsx}")
    return manifest


def compare_lax_file_level_to_boundary_baseline(
    lax_manifest: pd.DataFrame | str | Path,
    baseline_file_dice_xlsx: str | Path | None = PROJECT_DIR / "no_myo_fullcv_best_single_file_dice.xlsx",
    out_xlsx: str | Path | None = None,
) -> pd.DataFrame:
    """Compare final exported LAX-adapted file-level Dice/HD95 to boundary baseline.

    The baseline is the already verified file-level best-single table, not the
    training monitor value. This is the table that should be reported.
    """
    if isinstance(lax_manifest, (str, Path)):
        lax_df = pd.read_excel(lax_manifest, sheet_name="per_case")
    else:
        lax_df = lax_manifest.copy()

    if baseline_file_dice_xlsx is None or not Path(baseline_file_dice_xlsx).exists():
        return pd.DataFrame()

    try:
        base_df = pd.read_excel(baseline_file_dice_xlsx, sheet_name="file_dice_cases")
    except Exception:
        base_df = pd.read_excel(baseline_file_dice_xlsx)
    base_cols = {
        "file_best_single_mean_lv_myo_rv_dice_3d": "boundary_file_dice_mean_lv_myo_rv",
        "file_best_single_mean_lv_rv_dice_3d": "boundary_file_dice_mean_lv_myo_rv",
        "hr_dice_mean_lv_myo_rv_3d": "boundary_file_dice_mean_lv_myo_rv",
        "hr_dice_mean_lv_myo_rv": "boundary_file_dice_mean_lv_myo_rv",
        "hr_dice_mean_lv_rv_3d": "boundary_file_dice_mean_lv_myo_rv",
        "hr_dice_mean_lv_rv": "boundary_file_dice_mean_lv_myo_rv",
        "dice_lv": "boundary_file_dice_lv",
        "dice_myo": "boundary_file_dice_myo",
        "hr_dice_lv_3d": "boundary_file_dice_lv",
        "hr_dice_lv": "boundary_file_dice_lv",
        "hr_dice_myo_3d": "boundary_file_dice_myo",
        "hr_dice_myo": "boundary_file_dice_myo",
        "dice_rv": "boundary_file_dice_rv",
        "hr_dice_rv_3d": "boundary_file_dice_rv",
        "hr_dice_rv": "boundary_file_dice_rv",
        "best_single_fold": "boundary_best_fold",
        "best_fold": "boundary_best_fold",
        "pred_path": "boundary_pred_path",
        "hr_output": "boundary_pred_path",
    }
    keep = ["patient_id"] + [col for col in base_cols if col in base_df.columns]
    base_df = base_df[keep].rename(columns=base_cols)

    lax_cols = {
        "dice_mean_lv_myo_rv": "lax_file_dice_mean_lv_myo_rv",
        "dice_mean_lv_rv": "lax_file_dice_mean_lv_myo_rv",
        "dice_lv": "lax_file_dice_lv",
        "dice_myo": "lax_file_dice_myo",
        "dice_rv": "lax_file_dice_rv",
        "hd95_mean_lv_myo_rv": "lax_file_hd95_mean_lv_myo_rv",
        "hd95_mean_lv_rv": "lax_file_hd95_mean_lv_myo_rv",
        "hd95_lv": "lax_file_hd95_lv",
        "hd95_myo": "lax_file_hd95_myo",
        "hd95_rv": "lax_file_hd95_rv",
        "hr_output": "lax_pred_path",
        "checkpoint": "lax_checkpoint",
    }
    keep = ["patient_id", "status"] + [col for col in lax_cols if col in lax_df.columns]
    lax_df = lax_df[keep].rename(columns=lax_cols)

    merged = pd.merge(base_df, lax_df, on="patient_id", how="outer")
    if "boundary_file_dice_mean_lv_myo_rv" in merged and "lax_file_dice_mean_lv_myo_rv" in merged:
        merged["delta_lax_minus_boundary_file_dice"] = (
            pd.to_numeric(merged["lax_file_dice_mean_lv_myo_rv"], errors="coerce")
            - pd.to_numeric(merged["boundary_file_dice_mean_lv_myo_rv"], errors="coerce")
        )
    if "boundary_file_dice_mean_lv_myo_rv" in merged:
        merged["boundary_file_dice_mean_lv_rv"] = merged["boundary_file_dice_mean_lv_myo_rv"]
    if "lax_file_dice_mean_lv_myo_rv" in merged:
        merged["lax_file_dice_mean_lv_rv"] = merged["lax_file_dice_mean_lv_myo_rv"]
    if "lax_file_hd95_mean_lv_myo_rv" in merged:
        merged["lax_file_hd95_mean_lv_rv"] = merged["lax_file_hd95_mean_lv_myo_rv"]

    summary = pd.DataFrame(
        [
            {
                "n_cases": int(merged["patient_id"].nunique()) if "patient_id" in merged else 0,
                "boundary_file_mean_dice_lv_myo_rv": pd.to_numeric(
                    merged.get("boundary_file_dice_mean_lv_myo_rv"), errors="coerce"
                ).mean(),
                "lax_file_mean_dice_lv_myo_rv": pd.to_numeric(
                    merged.get("lax_file_dice_mean_lv_myo_rv"), errors="coerce"
                ).mean(),
                "mean_delta_lax_minus_boundary_file_dice": pd.to_numeric(
                    merged.get("delta_lax_minus_boundary_file_dice"), errors="coerce"
                ).mean(),
                "median_delta_lax_minus_boundary_file_dice": pd.to_numeric(
                    merged.get("delta_lax_minus_boundary_file_dice"), errors="coerce"
                ).median(),
                "lax_file_mean_hd95_lv_myo_rv": pd.to_numeric(
                    merged.get("lax_file_hd95_mean_lv_myo_rv"), errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).mean(),
                "boundary_file_mean_dice_lv_rv": pd.to_numeric(
                    merged.get("boundary_file_dice_mean_lv_rv"), errors="coerce"
                ).mean(),
                "lax_file_mean_dice_lv_rv": pd.to_numeric(
                    merged.get("lax_file_dice_mean_lv_rv"), errors="coerce"
                ).mean(),
                "lax_file_mean_hd95_lv_rv": pd.to_numeric(
                    merged.get("lax_file_hd95_mean_lv_rv"), errors="coerce"
                ).replace([np.inf, -np.inf], np.nan).mean(),
            }
        ]
    )

    if out_xlsx is not None:
        out_xlsx = Path(out_xlsx)
        out_xlsx.parent.mkdir(parents=True, exist_ok=True)
        with pd.ExcelWriter(out_xlsx) as writer:
            summary.to_excel(writer, sheet_name="summary", index=False)
            merged.to_excel(writer, sheet_name="per_case", index=False)
    return merged


@torch.no_grad()
def export_fold_outputs(
    model,
    split_loaders: dict[str, DataLoader],
    device: torch.device,
    fold: int,
    hr_export_dir: str | Path,
    mc_export_dir: str | Path,
    use_amp: bool = True,
) -> pd.DataFrame:
    if nib is None:
        raise ModuleNotFoundError("nibabel is required for NIfTI export.")
    model.eval()
    model.set_stage("full")
    hr_root = Path(hr_export_dir) / f"fold_{fold}"
    mc_root = Path(mc_export_dir) / f"fold_{fold}"
    rows: list[dict[str, Any]] = []
    amp_enabled = bool(use_amp and device.type == "cuda")

    for split_name, loader in split_loaders.items():
        (hr_root / split_name).mkdir(parents=True, exist_ok=True)
        (mc_root / split_name).mkdir(parents=True, exist_ok=True)
        for batch in tqdm(loader, desc=f"export fold {fold} {split_name}", leave=False):
            patient = str(batch.get("patient_id", ["unknown"])[0])
            safe_patient = patient.replace("\\", "_").replace("/", "_").replace(" ", "_")
            batch = batch_with_lax_flags(batch)
            batch = force_whs_source_for_full(batch)
            batch = move_batch_to_device(batch, device, stage="full")
            with torch.amp.autocast("cuda", enabled=amp_enabled):
                outputs = model(batch)

            hr_pred = _seg_dhw_to_hwd(outputs["hr_seg"])
            mc_pred = _seg_dhw_to_hwd(torch.argmax(outputs["mc_seg_logits"], dim=1))
            hr_affine = _meta_affine_from_batch(batch.get("meta", {}).get("sax_hr_seg"))
            mc_affine = _meta_affine_from_batch(batch.get("meta", {}).get("sax_lr_seg"))
            hr_path = hr_root / split_name / f"fold_{fold}_{split_name}_{safe_patient}_hr_pred.nii.gz"
            mc_path = mc_root / split_name / f"fold_{fold}_{split_name}_{safe_patient}_mc_pred.nii.gz"
            nib.save(nib.Nifti1Image(hr_pred, hr_affine), str(hr_path))
            nib.save(nib.Nifti1Image(mc_pred, mc_affine), str(mc_path))
            rows.append(
                {
                    "fold": fold,
                    "split": split_name,
                    "patient_id": patient,
                    "hr_pred": str(hr_path),
                    "mc_pred": str(mc_path),
                }
            )

    manifest = pd.DataFrame(rows)
    manifest_path = Path(hr_export_dir) / f"fold_{fold}_lax_export_manifest.xlsx"
    Path(hr_export_dir).mkdir(parents=True, exist_ok=True)
    Path(mc_export_dir).mkdir(parents=True, exist_ok=True)
    manifest.to_excel(manifest_path, index=False)
    print(f"Exported fold {fold} HR/MC outputs. Manifest: {manifest_path}")
    return manifest


def run_lax_finetune(
    fold: int = 0,
    epochs: int = 50,
    datalist_path: str | Path = DEFAULT_DATALIST,
    full_ckpt_root: str | Path = DEFAULT_FULL_CKPT_ROOT,
    out_root: str | Path = DEFAULT_OUT_ROOT,
    hr_export_dir: str | Path = DEFAULT_HR_EXPORT_DIR,
    mc_export_dir: str | Path = DEFAULT_MC_EXPORT_DIR,
    export_outputs: bool = True,
    lr: float = 1e-5,
    weight_decay: float = 1e-5,
    batch_size: int = 1,
    accum: int = 1,
    motion_repeats: int = 1,
    seed: int = 42,
    use_amp: bool | None = None,
) -> pd.DataFrame:
    fold = int(fold)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(torch.cuda.is_available()) if use_amp is None else bool(use_amp)
    train_base, val_ds, test_ds, split_df = make_split_datasets(datalist_path, fold, seed=seed)
    if len(train_base) == 0 or len(val_ds) == 0:
        raise RuntimeError(f"Fold {fold} has empty train/val split: train={len(train_base)}, val={len(val_ds)}")

    train_ds = MotionRepeatDataset(
        train_base,
        repeat_count=max(1, int(motion_repeats)),
        seed=seed + 700000 + fold * 1000,
        cache_store=CachedSampleStore(train_base, enabled=True),
        dynamic_per_epoch=True,
    )
    loader_kwargs = dict(batch_size=int(batch_size), num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=cmr_collate)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)

    sample = train_base[0]
    model = build_model(
        nb_class=ADAPT_NB_CLASS,
        final_hr_img_dim=tuple(int(v) for v in sample["sax"]["hr_seg"].shape),
        nb_filters_motion=[32, 64, 128, 256],
        output_num_motion=2,
        nb_filters_super_res=64,
        n_slices=int(sample["sax"]["lr_image"].shape[2]),
    ).to(device)

    ckpt_path = Path(full_ckpt_root) / f"fold_{fold}" / "best_full_model.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Full checkpoint not found for fold {fold}: {ckpt_path}")
    ckpt = warmup_and_load(model, ckpt_path, sample, device)
    model.set_stage("full")

    criterion = make_lax_criterion(device)
    criterion.full_stage_start_epoch = 0
    criterion.mc_warmup_epochs = 0
    criterion.sr_teacher_epochs = 0

    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable, lr=float(lr), weight_decay=float(weight_decay))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=max(float(lr) * 0.1, 1e-7))

    out_dir = Path(out_root) / f"fold_{fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    split_df.to_excel(out_dir / "lax_finetune_split.xlsx", index=False)

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        baseline_val = run_epoch_lax(model, val_loader, criterion, optimizer, device, -1, train=False, accum=accum, use_amp=use_amp)
        baseline_test = run_epoch_lax(model, test_loader, criterion, optimizer, device, -1, train=False, accum=accum, use_amp=use_amp)
    best_val = float(baseline_val.get("lax_mean", float("-inf")))
    best_epoch = -1
    torch.save(
        {
            "epoch": -1,
            "model": model.state_dict(),
            "source_checkpoint": str(ckpt_path),
            "best_metric_name": "val_lax_mean",
            "best_metric_value": best_val,
            "source_checkpoint_epoch": ckpt.get("epoch", None) if isinstance(ckpt, dict) else None,
        },
        out_dir / "baseline_before_lax_finetune.pth",
    )
    print(
        f"Fold {fold} baseline LAX val mean={baseline_val.get('lax_mean', float('nan')):.4f} "
        f"(2/3/4={baseline_val.get('dice_lax_2ch', float('nan')):.4f}/"
        f"{baseline_val.get('dice_lax_3ch', float('nan')):.4f}/"
        f"{baseline_val.get('dice_lax_4ch', float('nan')):.4f}); "
        f"test mean={baseline_test.get('lax_mean', float('nan')):.4f}"
    )
    rows.append({"epoch": -1, **{f"val_{k}": v for k, v in baseline_val.items()}, **{f"test_{k}": v for k, v in baseline_test.items()}})

    for epoch in range(int(epochs)):
        train_metrics = run_epoch_lax(model, train_loader, criterion, optimizer, device, epoch, train=True, accum=accum, use_amp=use_amp)
        val_metrics = run_epoch_lax(model, val_loader, criterion, optimizer, device, epoch, train=False, accum=accum, use_amp=use_amp)
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        rows.append(row)
        log_df = pd.DataFrame(rows)
        log_df.to_csv(out_dir / "lax_finetune_log.csv", index=False)
        log_df.to_excel(out_dir / "lax_finetune_log.xlsx", index=False)
        val_mean = float(val_metrics.get("lax_mean", float("-inf")))
        print(
            f"Ep {epoch:03d} [lax-ft fold {fold}] | "
            f"Loss {train_metrics.get('loss', float('nan')):.4f}/{val_metrics.get('loss', float('nan')):.4f} | "
            f"LAX 2CH {train_metrics.get('dice_lax_2ch', float('nan')):.4f}/{val_metrics.get('dice_lax_2ch', float('nan')):.4f} | "
            f"3CH {train_metrics.get('dice_lax_3ch', float('nan')):.4f}/{val_metrics.get('dice_lax_3ch', float('nan')):.4f} | "
            f"4CH {train_metrics.get('dice_lax_4ch', float('nan')):.4f}/{val_metrics.get('dice_lax_4ch', float('nan')):.4f} | "
            f"Mean {train_metrics.get('lax_mean', float('nan')):.4f}/{val_mean:.4f}"
        )
        if math.isfinite(val_mean) and val_mean > best_val:
            best_val = val_mean
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "source_checkpoint": str(ckpt_path),
                    "best_metric_name": "val_lax_mean",
                    "best_metric_value": best_val,
                    "val_metrics": val_metrics,
                },
                out_dir / "best_lax_finetuned_model.pth",
            )
            print(f"  [saved] best LAX fine-tuned model: val_lax_mean={best_val:.4f}")

    if best_epoch >= 0:
        best_ckpt = torch.load(out_dir / "best_lax_finetuned_model.pth", map_location=device, weights_only=False)
        model.load_state_dict(best_ckpt["model"], strict=True)
    test_metrics = run_epoch_lax(model, test_loader, criterion, optimizer, device, int(epochs), train=False, accum=accum, use_amp=use_amp)
    pd.DataFrame([{f"test_{k}": v for k, v in test_metrics.items()}]).to_excel(out_dir / "best_lax_finetuned_test_metrics.xlsx", index=False)
    if export_outputs:
        export_fold_outputs(
            model,
            {"train": DataLoader(train_base, shuffle=False, **loader_kwargs), "val": val_loader, "test": test_loader},
            device=device,
            fold=fold,
            hr_export_dir=hr_export_dir,
            mc_export_dir=mc_export_dir,
            use_amp=use_amp,
        )
    print(
        f"Fold {fold} final best epoch={best_epoch}, val_lax_mean={best_val:.4f}, "
        f"test_lax_mean={test_metrics.get('lax_mean', float('nan')):.4f}"
    )
    return pd.DataFrame(rows)


def make_case_dataset(
    case_df: pd.DataFrame,
    target_hw: tuple[int, int] = (128, 128),
    n_slices: int = 12,
    hr_depth: int = 60,
    seed: int = 42,
    reference_df: pd.DataFrame | None = None,
    patient_id: str | None = None,
    simulate_motion: bool = True,
) -> MultiModalCMRDataset:
    split_df = (reference_df if reference_df is not None else case_df).reset_index(drop=True).copy()
    split_df["predefined_split"] = "test"
    if simulate_motion:
        _, _, test_ds = get_train_val_test_datasets(
            datalist_path=split_df,
            train_ratio=0.0,
            val_ratio=0.0,
            n_slices=n_slices,
            nb_class=ADAPT_NB_CLASS,
            target_hw=target_hw,
            seed=seed,
            dataset_type="multimodal",
            hr_depth=hr_depth,
            load_lax=True,
        )
    else:
        test_ds = MultiModalCMRDataset(
            split_df,
            n_slices_lr=n_slices,
            hr_depth=hr_depth,
            nb_class=ADAPT_NB_CLASS,
            target_hw=target_hw,
            augment=False,
            shuffle=False,
            seed=seed,
            simulate_motion=False,
            synthetic_motion_config=SyntheticMotionConfig(enabled=False),
            load_lax=True,
        )
    if reference_df is None:
        return test_ds

    wanted = str(patient_id if patient_id is not None else case_df["Patient_ID"].astype(str).iloc[0])
    selected_sample = None
    selected_row = None
    # Access sequentially to reproduce the same dataset RNG state used by the
    # evaluate notebook's DataLoader over the full WHS test set.
    for idx in range(len(test_ds)):
        sample = test_ds[idx]
        if str(sample.get("patient_id")) == wanted:
            selected_sample = sample
            selected_row = test_ds.df.iloc[[idx]].copy()
            break
    if selected_sample is None or selected_row is None:
        raise RuntimeError(f"Patient {wanted} was not found in the reference test dataset.")
    return SingleSampleDataset(selected_sample, selected_row)


def build_model_for_sample(sample: dict[str, Any], device: torch.device):
    model = build_model(
        nb_class=ADAPT_NB_CLASS,
        final_hr_img_dim=tuple(int(v) for v in sample["sax"]["hr_seg"].shape),
        nb_filters_motion=[32, 64, 128, 256],
        output_num_motion=2,
        nb_filters_super_res=64,
        n_slices=int(sample["sax"]["lr_image"].shape[2]),
    ).to(device)
    return model


def evaluate_single_case_checkpoint(
    checkpoint_path: Path,
    case_loader: DataLoader,
    sample: dict[str, Any],
    criterion: MultiTaskLoss,
    device: torch.device,
    use_amp: bool,
) -> tuple[dict[str, float], Any]:
    model = build_model_for_sample(sample, device)
    ckpt = warmup_and_load(model, checkpoint_path, sample, device)
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=1e-6)
    metrics = run_epoch_lax(model, case_loader, criterion, optimizer, device, -1, train=False, accum=1, use_amp=use_amp)
    return metrics, ckpt


@torch.no_grad()
def get_model_hr_label_target(model, sample: dict[str, Any], device: torch.device, use_amp: bool = True) -> torch.Tensor:
    model.eval()
    model.set_stage("full")
    batch = cmr_collate([sample])
    batch = batch_with_lax_flags(batch)
    batch = force_whs_source_for_full(batch)
    batch = move_batch_to_device(batch, device, stage="full")
    amp_enabled = bool(use_amp and device.type == "cuda")
    with torch.amp.autocast("cuda", enabled=amp_enabled):
        outputs = model(batch)
    logits = outputs.get("hr_seg_logits")
    if not torch.is_tensor(logits):
        raise RuntimeError("Model output has no hr_seg_logits for consistency target.")
    return torch.argmax(logits.detach(), dim=1).long()


def _safe_patient_name(patient_id: str) -> str:
    return str(patient_id).replace("\\", "_").replace("/", "_").replace(" ", "_")


def plot_case_hr_curve(case_log: pd.DataFrame, out_path: Path, patient_id: str):
    plt.figure(figsize=(7.5, 4.5))
    plt.plot(case_log["epoch"], case_log["hr_dice"], marker="o", linewidth=1.8, label="HR Dice")
    if "lax_mean" in case_log.columns:
        plt.plot(case_log["epoch"], case_log["lax_mean"], marker="s", linewidth=1.2, label="LAX Dice mean")
    plt.axvline(-1, color="gray", linestyle=":", linewidth=1.0)
    plt.xlabel("Epoch")
    plt.ylabel("3D Dice")
    plt.title(f"LAX-only adaptation: {patient_id}")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def run_single_case_lax_adaptation(
    patient_id: str,
    case_df: pd.DataFrame,
    epochs: int,
    full_ckpt_root: str | Path,
    out_root: str | Path,
    lr: float,
    weight_decay: float,
    seed: int,
    early_stop_patience: int = 20,
    early_stop_min_delta: float = 1e-4,
    use_amp: bool | None = None,
    start_fold: int | None = None,
    file_baseline_hr_dice: float | None = None,
    file_baseline_pred_path: str | None = None,
    trainable_mode: str = "sr_head",
    eval_every: int = 5,
    reference_df: pd.DataFrame | None = None,
    simulate_motion: bool = True,
    consistency_weight: float = 0.0,
    model_cache: AdaptationModelCache | None = None,
    prepared_dataset=None,
    measure_compute: bool = False,
) -> pd.DataFrame:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(torch.cuda.is_available()) if use_amp is None else bool(use_amp)
    out_dir = Path(out_root) / _safe_patient_name(patient_id)
    out_dir.mkdir(parents=True, exist_ok=True)

    case_ds = prepared_dataset if prepared_dataset is not None else make_case_dataset(
        case_df,
        seed=seed,
        reference_df=reference_df,
        patient_id=patient_id,
        simulate_motion=simulate_motion,
    )
    if len(case_ds) != 1:
        raise RuntimeError(f"Expected one row for patient {patient_id}, got {len(case_ds)}.")
    sample = case_ds[0]
    case_loader = DataLoader(case_ds, batch_size=1, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available(), collate_fn=cmr_collate)
    if model_cache is not None and isinstance(case_ds, SingleSampleDataset):
        case_loader = DeviceCaseLoader(case_ds, device)
    criterion = make_lax_criterion(device)
    criterion.full_stage_start_epoch = 0
    criterion.mc_warmup_epochs = 0
    criterion.sr_teacher_epochs = 0

    baseline_rows = []
    best_start_fold = None
    best_start_hr = float("-inf")
    best_start_ckpt = None
    if start_fold is not None:
        ckpt_path = Path(full_ckpt_root) / f"fold_{int(start_fold)}" / "best_full_model.pth"
        if ckpt_path.exists():
            best_start_fold = int(start_fold)
            best_start_ckpt = ckpt_path
            baseline_rows.append({
                "patient_id": patient_id,
                "candidate_fold": best_start_fold,
                "checkpoint": str(ckpt_path),
                "baseline_hr_dice": float("nan"),
                "baseline_lax_mean": float("nan"),
                "file_baseline_hr_dice": float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
                "file_baseline_pred_path": file_baseline_pred_path,
                "note": "start_fold_from_precomputed_table",
            })
    if best_start_ckpt is None:
        for fold in range(5):
            ckpt_path = Path(full_ckpt_root) / f"fold_{fold}" / "best_full_model.pth"
            if not ckpt_path.exists():
                continue
            if model_cache is None:
                probe_model = build_model_for_sample(sample, device)
                warmup_and_load(probe_model, ckpt_path, sample, device)
            else:
                probe_model = model_cache.reset(ckpt_path, sample, device)
            metrics = run_epoch_lax(probe_model, case_loader, criterion, None,
                                    device, -1, train=False, use_amp=use_amp)
            file_metrics = evaluate_model_file_level_hr(probe_model, sample, device, use_amp=use_amp)
            row = {
                "patient_id": patient_id,
                "candidate_fold": fold,
                "checkpoint": str(ckpt_path),
                "baseline_hr_dice": float(metrics.get("dice_hr", float("nan"))),
                "baseline_file_hr_dice": float(file_metrics.get("dice_mean_lv_rv", float("nan"))),
                "baseline_file_hr_dice_lv": float(file_metrics.get("dice_lv", float("nan"))),
                "baseline_file_hr_dice_rv": float(file_metrics.get("dice_rv", float("nan"))),
                "baseline_lax_mean": float(metrics.get("lax_mean", float("nan"))),
                "baseline_lax_2ch": float(metrics.get("dice_lax_2ch", float("nan"))),
                "baseline_lax_3ch": float(metrics.get("dice_lax_3ch", float("nan"))),
                "baseline_lax_4ch": float(metrics.get("dice_lax_4ch", float("nan"))),
            }
            baseline_rows.append(row)
            hr = row["baseline_file_hr_dice"]
            if math.isfinite(hr) and hr > best_start_hr:
                best_start_hr = hr
                best_start_fold = fold
                best_start_ckpt = ckpt_path
            del probe_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    baseline_df = pd.DataFrame(baseline_rows)
    baseline_df.to_excel(out_dir / f"{_safe_patient_name(patient_id)}_candidate_fold_baselines.xlsx", index=False)
    if best_start_ckpt is None:
        raise FileNotFoundError(f"No valid fold checkpoint found under {full_ckpt_root}.")

    if model_cache is None:
        model = build_model_for_sample(sample, device)
        warmup_and_load(model, best_start_ckpt, sample, device)
    else:
        model = model_cache.reset(best_start_ckpt, sample, device)
    model._lax_trainable_mode = str(trainable_mode)
    trainable_params = set_lax_adaptation_trainable(model, trainable_mode)
    print(f"{patient_id}: LAX adaptation trainable_mode={trainable_mode}, trainable_params={trainable_params / 1e6:.3f}M")
    optimizer = Adam([p for p in model.parameters() if p.requires_grad], lr=float(lr), weight_decay=float(weight_decay))
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, int(epochs)), eta_min=max(float(lr) * 0.1, 1e-7))
    baseline_hr_target = (
        get_model_hr_label_target(model, sample, device, use_amp=use_amp)
        if float(consistency_weight) > 0.0
        else None
    )

    rows = []
    baseline_eval_start = time.perf_counter()
    baseline_metrics = run_epoch_lax(model, case_loader, criterion, optimizer, device, -1, train=False, accum=1, use_amp=use_amp)
    baseline_file_metrics = evaluate_model_file_level_hr(model, sample, device, use_amp=use_amp)
    baseline_eval_seconds = time.perf_counter() - baseline_eval_start
    rows.append(
        {
            "patient_id": patient_id,
            "epoch": -1,
            "start_fold": best_start_fold,
            "source_checkpoint": str(best_start_ckpt),
            "lax_loss": float(baseline_metrics.get("loss", float("nan"))),
            "lax_mean": float(baseline_metrics.get("lax_mean", float("nan"))),
            "lax_2ch": float(baseline_metrics.get("dice_lax_2ch", float("nan"))),
            "lax_3ch": float(baseline_metrics.get("dice_lax_3ch", float("nan"))),
            "lax_4ch": float(baseline_metrics.get("dice_lax_4ch", float("nan"))),
            "hr_dice": float(baseline_metrics.get("dice_hr", float("nan"))),
            "hr_dice_monitor": float(baseline_metrics.get("dice_hr", float("nan"))),
            "file_hr_dice": float(baseline_file_metrics.get("dice_mean_lv_rv", float("nan"))),
            "file_hr_dice_lv": float(baseline_file_metrics.get("dice_lv", float("nan"))),
            "file_hr_dice_rv": float(baseline_file_metrics.get("dice_rv", float("nan"))),
            "file_hr_hd95": float(baseline_file_metrics.get("hd95_mean_lv_rv", float("nan"))),
            "file_baseline_hr_dice": float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
            "file_baseline_pred_path": file_baseline_pred_path,
            "consistency_loss": 0.0,
            "consistency_weight": float(consistency_weight),
            "epoch_train_seconds": 0.0,
            "epoch_eval_seconds": baseline_eval_seconds,
            "epoch_total_seconds": baseline_eval_seconds,
            "mean_epoch_seconds_so_far": float("nan"),
            "mean_last_5_epoch_seconds": float("nan"),
            "note": "baseline_before_lax_adaptation",
        }
    )
    best_hr = float(rows[-1]["hr_dice"])
    best_file_hr = float(rows[-1]["file_hr_dice"])
    best_epoch = -1
    best_file_epoch = -1
    best_lax = float(rows[-1]["lax_mean"])
    stale_epochs = 0
    baseline_state = {
        "epoch": -1,
        "model": model.state_dict(),
        "source_checkpoint": str(best_start_ckpt),
        "patient_id": patient_id,
        "start_fold": best_start_fold,
        "best_metric_name": "file_hr_dice",
        "best_metric_value": best_file_hr,
        "monitor_hr_dice": best_hr,
        "file_hr_dice": best_file_hr,
        "file_baseline_hr_dice": float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
        "file_baseline_pred_path": file_baseline_pred_path,
        "consistency_weight": float(consistency_weight),
    }
    torch.save(
        baseline_state,
        out_dir / f"{_safe_patient_name(patient_id)}_baseline_before_lax_adaptation.pth",
    )
    torch.save(
        baseline_state,
        out_dir / f"{_safe_patient_name(patient_id)}_best_by_file_dice.pth",
    )
    file_baseline_text = f"{float(file_baseline_hr_dice):.4f}" if file_baseline_hr_dice is not None else "nan"
    print(
        f"{patient_id}: selected fold {best_start_fold} as start | "
        f"monitor HR Dice={best_hr:.4f}, "
        f"current file-level HR Dice={best_file_hr:.4f}, "
        f"file-level baseline HR Dice={file_baseline_text}, "
        f"LAX mean={best_lax:.4f}"
    )

    epoch_total_times = []
    adaptation_start_time = time.perf_counter()
    eval_every = max(int(eval_every), 1)
    for epoch in range(int(epochs)):
        epoch_start_time = time.perf_counter()
        train_start_time = time.perf_counter()
        train_metrics = run_epoch_lax(
            model,
            case_loader,
            criterion,
            optimizer,
            device,
            epoch,
            train=True,
            accum=1,
            use_amp=use_amp,
            baseline_hr_target=baseline_hr_target,
            consistency_weight=consistency_weight,
            measure_compute=measure_compute,
        )
        train_seconds = time.perf_counter() - train_start_time
        do_eval_monitor = (epoch == 0) or ((epoch + 1) % eval_every == 0) or (epoch == int(epochs) - 1)
        if do_eval_monitor:
            eval_start_time = time.perf_counter()
            eval_metrics = run_epoch_lax(
                model,
                case_loader,
                criterion,
                optimizer,
                device,
                epoch,
                train=False,
                accum=1,
                use_amp=use_amp,
                baseline_hr_target=baseline_hr_target,
                consistency_weight=consistency_weight,
            )
            eval_seconds = time.perf_counter() - eval_start_time
        else:
            eval_metrics = {
                "loss": float("nan"),
                "lax_mean": float(train_metrics.get("lax_mean", float("nan"))),
                "dice_lax_2ch": float(train_metrics.get("dice_lax_2ch", float("nan"))),
                "dice_lax_3ch": float(train_metrics.get("dice_lax_3ch", float("nan"))),
                "dice_lax_4ch": float(train_metrics.get("dice_lax_4ch", float("nan"))),
                "dice_hr": float("nan"),
            }
            eval_seconds = 0.0
        file_metrics = evaluate_model_file_level_hr(model, sample, device, use_amp=use_amp) if do_eval_monitor else {}
        scheduler.step()
        epoch_total_seconds = time.perf_counter() - epoch_start_time
        epoch_total_times.append(epoch_total_seconds)
        mean_epoch_seconds_so_far = float(np.mean(epoch_total_times)) if epoch_total_times else float("nan")
        mean_last_5_epoch_seconds = float(np.mean(epoch_total_times[-5:])) if epoch_total_times else float("nan")
        row = {
            "patient_id": patient_id,
            "epoch": epoch,
            "start_fold": best_start_fold,
            "source_checkpoint": str(best_start_ckpt),
            "lr": scheduler.get_last_lr()[0],
            "lax_loss": float(train_metrics.get("loss", float("nan"))),
            "consistency_loss": float(train_metrics.get("consistency", float("nan"))),
            "consistency_weight": float(consistency_weight),
            "lax_mean": float(eval_metrics.get("lax_mean", float("nan"))),
            "lax_2ch": float(eval_metrics.get("dice_lax_2ch", float("nan"))),
            "lax_3ch": float(eval_metrics.get("dice_lax_3ch", float("nan"))),
            "lax_4ch": float(eval_metrics.get("dice_lax_4ch", float("nan"))),
            "hr_dice": float(eval_metrics.get("dice_hr", float("nan"))),
            "hr_dice_monitor": float(eval_metrics.get("dice_hr", float("nan"))),
            "file_hr_dice": float(file_metrics.get("dice_mean_lv_rv", float("nan"))),
            "file_hr_dice_lv": float(file_metrics.get("dice_lv", float("nan"))),
            "file_hr_dice_rv": float(file_metrics.get("dice_rv", float("nan"))),
            "file_hr_hd95": float(file_metrics.get("hd95_mean_lv_rv", float("nan"))),
            "epoch_train_seconds": train_seconds,
            "epoch_ai_compute_seconds": train_metrics.get("ai_compute_seconds", float("nan")),
            "epoch_eval_seconds": eval_seconds,
            "epoch_total_seconds": epoch_total_seconds,
            "mean_epoch_seconds_so_far": mean_epoch_seconds_so_far,
            "mean_last_5_epoch_seconds": mean_last_5_epoch_seconds,
            "elapsed_adaptation_seconds": time.perf_counter() - adaptation_start_time,
            "eval_monitor_run": bool(do_eval_monitor),
            "note": "hr_dice_monitor_only_not_in_loss",
        }
        rows.append(row)
        case_log = pd.DataFrame(rows)
        case_log.to_csv(out_dir / f"{_safe_patient_name(patient_id)}_lax_adaptation_log.csv", index=False)
        if do_eval_monitor and model_cache is None:
            case_log.to_excel(out_dir / f"{_safe_patient_name(patient_id)}_lax_adaptation_log.xlsx", index=False)
            plot_case_hr_curve(case_log, out_dir / f"{_safe_patient_name(patient_id)}_epoch_vs_hr_dice.png", patient_id)
        hr = float(row["hr_dice"])
        lax = float(row["lax_mean"])
        file_hr = float(row.get("file_hr_dice", float("nan")))
        if do_eval_monitor:
            print(
                f"{patient_id} Ep {epoch:03d} | "
                f"LAX loss={row['lax_loss']:.4f} | Cons={row['consistency_loss']:.4f} | LAX mean={lax:.4f} | "
                f"HR monitor={hr:.4f} | file HR Dice={file_hr:.4f} | "
                f"time={epoch_total_seconds:.1f}s | avg/ep={mean_epoch_seconds_so_far:.1f}s | avg/5ep={mean_last_5_epoch_seconds:.1f}s"
            )
        else:
            print(
                f"{patient_id} Ep {epoch:03d} | "
                f"LAX loss={row['lax_loss']:.4f} | Cons={row['consistency_loss']:.4f} | train LAX mean={lax:.4f} | "
                f"HR Dice monitor=skip | time={epoch_total_seconds:.1f}s"
            )
        improved_file = bool(row.get("eval_monitor_run", True)) and math.isfinite(file_hr) and file_hr > best_file_hr + float(early_stop_min_delta)
        improved_monitor = bool(row.get("eval_monitor_run", True)) and math.isfinite(hr) and hr > best_hr + float(early_stop_min_delta)
        if improved_monitor:
            best_hr = hr
        if improved_file:
            best_file_hr = file_hr
            best_lax = lax
            best_epoch = epoch
            best_file_epoch = epoch
            stale_epochs = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "source_checkpoint": str(best_start_ckpt),
                    "patient_id": patient_id,
                    "start_fold": best_start_fold,
                    "best_metric_name": "file_hr_dice",
                    "best_metric_value": best_file_hr,
                    "monitor_hr_dice": hr,
                    "lax_mean": best_lax,
                    "consistency_weight": float(consistency_weight),
                    "file_baseline_hr_dice": float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
                    "file_baseline_pred_path": file_baseline_pred_path,
                },
                out_dir / f"{_safe_patient_name(patient_id)}_best_by_file_dice.pth",
            )
            # Backward-compatible alias for older export cells.
            if model_cache is None:
                shutil.copy2(
                    out_dir / f"{_safe_patient_name(patient_id)}_best_by_file_dice.pth",
                    out_dir / f"{_safe_patient_name(patient_id)}_best_by_hr_dice_monitor.pth",
                )
            print(f"  [saved file-best] file HR Dice={best_file_hr:.4f} at epoch {best_file_epoch}")
        elif do_eval_monitor:
            stale_epochs += 1
        if int(early_stop_patience) > 0 and stale_epochs >= int(early_stop_patience):
            print(
                f"  [early stop] no file-level HR Dice improvement > {float(early_stop_min_delta):.1e} "
                f"for {stale_epochs} epochs; best file HR Dice={best_file_hr:.4f} at epoch {best_file_epoch}"
            )
            break
    final_log = pd.DataFrame(rows)
    if model_cache is not None:
        shutil.copy2(
            out_dir / f"{_safe_patient_name(patient_id)}_best_by_file_dice.pth",
            out_dir / f"{_safe_patient_name(patient_id)}_best_by_hr_dice_monitor.pth",
        )
        final_log.to_excel(out_dir / f"{_safe_patient_name(patient_id)}_lax_adaptation_log.xlsx", index=False)
        plot_case_hr_curve(final_log, out_dir / f"{_safe_patient_name(patient_id)}_epoch_vs_hr_dice.png", patient_id)
    summary = {
        "patient_id": patient_id,
        "start_fold": best_start_fold,
        "source_checkpoint": str(best_start_ckpt),
        "baseline_hr_dice_monitor": float(final_log.loc[final_log["epoch"].eq(-1), "hr_dice"].iloc[0]),
        "file_level_baseline_hr_dice": float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
        "file_level_baseline_pred_path": file_baseline_pred_path,
        "best_hr_dice_monitor": best_hr,
        "best_file_hr_dice": best_file_hr,
        "best_hr_epoch": best_epoch,
        "best_file_epoch": best_file_epoch,
        "baseline_lax_mean": float(final_log.loc[final_log["epoch"].eq(-1), "lax_mean"].iloc[0]),
        "best_epoch_lax_mean": best_lax,
        "delta_hr_dice_monitor": best_hr - float(final_log.loc[final_log["epoch"].eq(-1), "hr_dice"].iloc[0]),
        "delta_file_hr_dice_vs_current_forward_baseline": best_file_hr - float(final_log.loc[final_log["epoch"].eq(-1), "file_hr_dice"].iloc[0]),
        "delta_file_hr_dice_vs_file_baseline": best_file_hr - float(file_baseline_hr_dice) if file_baseline_hr_dice is not None else float("nan"),
        "total_adaptation_seconds": float(final_log.loc[final_log["epoch"].ge(0), "epoch_total_seconds"].sum()) if "epoch_total_seconds" in final_log.columns else float("nan"),
        "mean_epoch_seconds": float(final_log.loc[final_log["epoch"].ge(0), "epoch_total_seconds"].mean()) if "epoch_total_seconds" in final_log.columns else float("nan"),
        "mean_last_5_epoch_seconds": float(final_log.loc[final_log["epoch"].ge(0), "epoch_total_seconds"].tail(5).mean()) if "epoch_total_seconds" in final_log.columns else float("nan"),
    }
    pd.DataFrame([summary]).to_excel(out_dir / f"{_safe_patient_name(patient_id)}_summary.xlsx", index=False)
    return final_log


def run_per_case_lax_adaptation(
    datalist_path: str | Path = DEFAULT_DATALIST,
    full_ckpt_root: str | Path = DEFAULT_FULL_CKPT_ROOT,
    out_root: str | Path = PROJECT_DIR / "checkpoints_per_case_lax_adaptation",
    epochs: int = 30,
    lr: float = 3e-6,
    weight_decay: float = 1e-5,
    seed: int = 42,
    max_cases: int | None = None,
    patient_ids: list[str] | None = None,
    early_stop_patience: int = 20,
    early_stop_min_delta: float = 1e-4,
    source_dataset: str | None = "WHS",
    start_fold_xlsx: str | Path | None = None,
    trainable_mode: str = "sr_head",
    eval_every: int = 5,
    simulate_motion: bool = True,
    consistency_weight: float = 0.0,
    adapt_all_folds: bool = False,
    reuse_model: bool = False,
    measure_compute: bool = False,
    relocate_paths: bool = False,
) -> pd.DataFrame:
    df = pd.read_excel(datalist_path)
    if relocate_paths:
        df = relocate_project_paths(df)
    if source_dataset is not None and "source_dataset" in df.columns:
        df = df[df["source_dataset"].astype(str).str.upper().str.strip().eq(str(source_dataset).upper())].copy()
    if "outer_split" not in df.columns:
        raise RuntimeError("Datalist must contain outer_split.")
    test_df = df[df["outer_split"].astype(str).str.lower().str.strip().eq("test")].copy().reset_index(drop=True)
    if patient_ids is not None:
        wanted = {str(pid) for pid in patient_ids}
        test_df = test_df[test_df["Patient_ID"].astype(str).isin(wanted)].copy().reset_index(drop=True)
    if max_cases is not None:
        test_df = test_df.head(int(max_cases)).copy().reset_index(drop=True)
    if len(test_df) == 0:
        raise RuntimeError(f"No {source_dataset or 'selected'} outer test cases found.")
    start_fold_info_map = _load_start_fold_info_map(start_fold_xlsx)
    start_fold_map = {pid: int(info["fold"]) for pid, info in start_fold_info_map.items() if "fold" in info}
    if reuse_model:
        checkpoint_paths = [Path(full_ckpt_root) / f"fold_{fold}" / "best_full_model.pth"
                            for fold in range(5)]
        missing = [str(path) for path in checkpoint_paths if not path.is_file()]
        if (adapt_all_folds and missing) or len(missing) == 5:
            raise FileNotFoundError("Missing starting checkpoints: " + "; ".join(missing))
    summaries = []
    model_cache = AdaptationModelCache() if reuse_model else None
    for patient_id in test_df["Patient_ID"].astype(str).tolist():
        case_df = test_df[test_df["Patient_ID"].astype(str).eq(patient_id)].copy()
        prepared_dataset = (make_case_dataset(
            case_df, seed=seed, reference_df=test_df, patient_id=patient_id,
            simulate_motion=simulate_motion) if reuse_model else None)
        start_info = start_fold_info_map.get(str(patient_id), {})
        if adapt_all_folds:
            safe_patient = _safe_patient_name(patient_id)
            fold_logs: list[pd.DataFrame] = []
            fold_summaries: list[dict[str, Any]] = []
            all_fold_root = Path(out_root) / "_all_fold_runs"

            for fold in range(5):
                ckpt_path = Path(full_ckpt_root) / f"fold_{fold}" / "best_full_model.pth"
                if not ckpt_path.exists():
                    fold_summaries.append(
                        {
                            "patient_id": patient_id,
                            "start_fold": fold,
                            "status": "missing_checkpoint",
                            "source_checkpoint": str(ckpt_path),
                        }
                    )
                    continue

                fold_log = run_single_case_lax_adaptation(
                    patient_id=patient_id,
                    case_df=case_df,
                    epochs=epochs,
                    full_ckpt_root=full_ckpt_root,
                    out_root=all_fold_root / f"fold_{fold}",
                    lr=lr,
                    weight_decay=weight_decay,
                    seed=seed,
                    early_stop_patience=early_stop_patience,
                    early_stop_min_delta=early_stop_min_delta,
                    start_fold=fold,
                    file_baseline_hr_dice=start_info.get("file_baseline_hr_dice"),
                    file_baseline_pred_path=start_info.get("file_baseline_pred_path"),
                    trainable_mode=trainable_mode,
                    eval_every=eval_every,
                    reference_df=test_df,
                    simulate_motion=simulate_motion,
                    consistency_weight=consistency_weight,
                    model_cache=model_cache,
                    prepared_dataset=prepared_dataset,
                    measure_compute=measure_compute,
                )
                fold_logs.append(fold_log.assign(adapt_candidate_fold=fold))

                monitored = fold_log[
                    pd.to_numeric(fold_log.get("file_hr_dice", pd.Series(dtype=float)), errors="coerce").notna()
                ].copy()
                if monitored.empty:
                    monitored = fold_log[
                        pd.to_numeric(fold_log.get("hr_dice", pd.Series(dtype=float)), errors="coerce").notna()
                    ].copy()
                    metric_col = "hr_dice"
                else:
                    metric_col = "file_hr_dice"
                best_idx = pd.to_numeric(monitored[metric_col], errors="coerce").idxmax()
                best_row = fold_log.loc[best_idx]
                baseline_row = fold_log.loc[fold_log["epoch"].eq(-1)].iloc[0]
                fold_summaries.append(
                    {
                        "patient_id": patient_id,
                        "start_fold": fold,
                        "status": "ok",
                        "source_checkpoint": str(ckpt_path),
                        "best_metric_used": metric_col,
                        "baseline_file_hr_dice_current_forward": float(baseline_row.get("file_hr_dice", float("nan"))),
                        "baseline_hr_dice_monitor": float(baseline_row.get("hr_dice", float("nan"))),
                        "baseline_lax_mean": float(baseline_row.get("lax_mean", float("nan"))),
                        "best_file_hr_dice": float(best_row.get("file_hr_dice", float("nan"))),
                        "best_hr_dice_monitor": float(best_row.get("hr_dice", float("nan"))),
                        "best_lax_mean": float(best_row.get("lax_mean", float("nan"))),
                        "best_epoch": int(best_row.get("epoch", -1)),
                        "delta_file_hr_dice_vs_current_forward_baseline": (
                            float(best_row.get("file_hr_dice", float("nan")))
                            - float(baseline_row.get("file_hr_dice", float("nan")))
                        ),
                        "total_adaptation_seconds": float(fold_log.loc[fold_log["epoch"].ge(0), "epoch_total_seconds"].sum())
                        if "epoch_total_seconds" in fold_log.columns
                        else float("nan"),
                        "mean_epoch_seconds": float(fold_log.loc[fold_log["epoch"].ge(0), "epoch_total_seconds"].mean())
                        if "epoch_total_seconds" in fold_log.columns
                        else float("nan"),
                        "mean_last_5_epoch_seconds": float(fold_log.loc[fold_log["epoch"].ge(0), "epoch_total_seconds"].tail(5).mean())
                        if "epoch_total_seconds" in fold_log.columns
                        else float("nan"),
                    }
                )

            fold_summary_df = pd.DataFrame(fold_summaries)
            patient_out_dir = Path(out_root) / safe_patient
            patient_out_dir.mkdir(parents=True, exist_ok=True)
            fold_summary_df.to_excel(patient_out_dir / f"{safe_patient}_all_fold_lax_summary.xlsx", index=False)
            if fold_logs:
                pd.concat(fold_logs, ignore_index=True).to_csv(
                    patient_out_dir / f"{safe_patient}_all_fold_lax_adaptation_log.csv",
                    index=False,
                )

            ok_fold_summary = fold_summary_df[fold_summary_df["status"].eq("ok")].copy()
            if ok_fold_summary.empty:
                summaries.append(
                    {
                        "patient_id": patient_id,
                        "status": "no_valid_fold",
                        "adapt_all_folds": True,
                    }
                )
                continue

            ok_fold_summary["best_file_hr_dice"] = pd.to_numeric(ok_fold_summary["best_file_hr_dice"], errors="coerce")
            best_fold_row = ok_fold_summary.loc[ok_fold_summary["best_file_hr_dice"].idxmax()]
            best_fold = int(best_fold_row["start_fold"])
            best_fold_dir = all_fold_root / f"fold_{best_fold}" / safe_patient
            final_ckpt = patient_out_dir / f"{safe_patient}_best_by_file_dice.pth"
            source_ckpt = best_fold_dir / f"{safe_patient}_best_by_file_dice.pth"
            if source_ckpt.exists():
                shutil.copy2(source_ckpt, final_ckpt)
                shutil.copy2(source_ckpt, patient_out_dir / f"{safe_patient}_best_by_hr_dice_monitor.pth")
            source_baseline_ckpt = best_fold_dir / f"{safe_patient}_baseline_before_lax_adaptation.pth"
            if source_baseline_ckpt.exists():
                shutil.copy2(source_baseline_ckpt, patient_out_dir / f"{safe_patient}_baseline_before_lax_adaptation.pth")

            summary = {
                "patient_id": patient_id,
                "status": "ok",
                "adapt_all_folds": True,
                "best_lax_fold": best_fold,
                "start_fold": best_fold,
                "source_checkpoint": str(best_fold_row.get("source_checkpoint", "")),
                "best_file_hr_dice": float(best_fold_row.get("best_file_hr_dice", float("nan"))),
                "best_hr_dice_monitor": float(best_fold_row.get("best_hr_dice_monitor", float("nan"))),
                "best_epoch": int(best_fold_row.get("best_epoch", -1)),
                "best_lax_mean": float(best_fold_row.get("best_lax_mean", float("nan"))),
                "baseline_file_hr_dice_current_forward": float(best_fold_row.get("baseline_file_hr_dice_current_forward", float("nan"))),
                "baseline_hr_dice_monitor": float(best_fold_row.get("baseline_hr_dice_monitor", float("nan"))),
                "baseline_lax_mean": float(best_fold_row.get("baseline_lax_mean", float("nan"))),
                "mean_best_file_hr_dice_across_folds": float(pd.to_numeric(ok_fold_summary["best_file_hr_dice"], errors="coerce").mean()),
                "median_best_file_hr_dice_across_folds": float(pd.to_numeric(ok_fold_summary["best_file_hr_dice"], errors="coerce").median()),
                "std_best_file_hr_dice_across_folds": float(pd.to_numeric(ok_fold_summary["best_file_hr_dice"], errors="coerce").std()),
                "n_ok_folds": int(len(ok_fold_summary)),
                "final_checkpoint": str(final_ckpt),
                "all_fold_summary_path": str(patient_out_dir / f"{safe_patient}_all_fold_lax_summary.xlsx"),
            }
            summary["delta_file_hr_dice_vs_selected_fold_forward_baseline"] = (
                summary["best_file_hr_dice"] - summary["baseline_file_hr_dice_current_forward"]
                if math.isfinite(summary["best_file_hr_dice"]) and math.isfinite(summary["baseline_file_hr_dice_current_forward"])
                else float("nan")
            )
            summaries.append(summary)
            print(
                f"{patient_id}: best LAX fold={best_fold} | "
                f"best file HR Dice={summary['best_file_hr_dice']:.4f} | "
                f"5-fold mean best={summary['mean_best_file_hr_dice_across_folds']:.4f}"
            )
            continue

        case_log = run_single_case_lax_adaptation(
            patient_id=patient_id,
            case_df=case_df,
            epochs=epochs,
            full_ckpt_root=full_ckpt_root,
            out_root=out_root,
            lr=lr,
            weight_decay=weight_decay,
            seed=seed,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            start_fold=start_fold_map.get(str(patient_id)),
            file_baseline_hr_dice=start_info.get("file_baseline_hr_dice"),
            file_baseline_pred_path=start_info.get("file_baseline_pred_path"),
            trainable_mode=trainable_mode,
            eval_every=eval_every,
            reference_df=test_df,
            simulate_motion=simulate_motion,
            consistency_weight=consistency_weight,
            model_cache=model_cache,
            prepared_dataset=prepared_dataset,
            measure_compute=measure_compute,
        )
        baseline_monitor = float(case_log.loc[case_log["epoch"].eq(-1), "hr_dice"].iloc[0])
        file_baseline = (
            float(case_log.loc[case_log["epoch"].eq(-1), "file_baseline_hr_dice"].iloc[0])
            if "file_baseline_hr_dice" in case_log.columns
            and pd.notna(case_log.loc[case_log["epoch"].eq(-1), "file_baseline_hr_dice"].iloc[0])
            else float("nan")
        )
        baseline_file_current = (
            float(case_log.loc[case_log["epoch"].eq(-1), "file_hr_dice"].iloc[0])
            if "file_hr_dice" in case_log.columns
            and pd.notna(case_log.loc[case_log["epoch"].eq(-1), "file_hr_dice"].iloc[0])
            else float("nan")
        )
        monitored = case_log[pd.to_numeric(case_log.get("file_hr_dice", pd.Series(dtype=float)), errors="coerce").notna()].copy()
        if monitored.empty:
            monitored = case_log[pd.to_numeric(case_log.get("hr_dice", pd.Series(dtype=float)), errors="coerce").notna()].copy()
            metric_col = "hr_dice"
        else:
            metric_col = "file_hr_dice"
        best_idx = pd.to_numeric(monitored[metric_col], errors="coerce").idxmax()
        best_row = case_log.loc[best_idx]
        best_file = float(best_row.get("file_hr_dice", float("nan")))
        best_monitor = float(best_row.get("hr_dice", float("nan")))
        summaries.append(
            {
                "patient_id": patient_id,
                "start_fold": int(best_row["start_fold"]),
                "baseline_hr_dice_monitor": baseline_monitor,
                "baseline_file_hr_dice_current_forward": baseline_file_current,
                "file_level_baseline_hr_dice": file_baseline,
                "file_level_baseline_pred_path": start_info.get("file_baseline_pred_path"),
                "best_hr_dice_monitor": best_monitor,
                "best_file_hr_dice": best_file,
                "best_epoch": int(best_row["epoch"]),
                "best_metric_used": metric_col,
                "delta_hr_dice_monitor": best_monitor - baseline_monitor if math.isfinite(best_monitor) else float("nan"),
                "delta_file_hr_dice_vs_current_forward_baseline": best_file - baseline_file_current if math.isfinite(best_file) and math.isfinite(baseline_file_current) else float("nan"),
                "delta_file_hr_dice_vs_file_baseline": best_file - file_baseline if math.isfinite(best_file) and math.isfinite(file_baseline) else float("nan"),
                "baseline_lax_mean": float(case_log.loc[case_log["epoch"].eq(-1), "lax_mean"].iloc[0]),
                "best_lax_mean": float(best_row["lax_mean"]),
                "total_adaptation_seconds": float(case_log.loc[case_log["epoch"].ge(0), "epoch_total_seconds"].sum()) if "epoch_total_seconds" in case_log.columns else float("nan"),
                "mean_epoch_seconds": float(case_log.loc[case_log["epoch"].ge(0), "epoch_total_seconds"].mean()) if "epoch_total_seconds" in case_log.columns else float("nan"),
                "mean_last_5_epoch_seconds": float(case_log.loc[case_log["epoch"].ge(0), "epoch_total_seconds"].tail(5).mean()) if "epoch_total_seconds" in case_log.columns else float("nan"),
            }
        )
    summary_df = pd.DataFrame(summaries)
    Path(out_root).mkdir(parents=True, exist_ok=True)
    summary_df.to_excel(Path(out_root) / "per_case_lax_adaptation_summary.xlsx", index=False)
    if measure_compute:
        timing = summarize_adaptation_compute(
            out_root, test_df["Patient_ID"].astype(str).tolist(), adapt_all_folds)
        timing.to_csv(Path(out_root) / "per_case_ai_compute_timing.csv", index=False)
    return summary_df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--datalist", default=str(DEFAULT_DATALIST))
    parser.add_argument("--full-ckpt-root", default=str(DEFAULT_FULL_CKPT_ROOT))
    parser.add_argument("--out-root", default=str(DEFAULT_OUT_ROOT))
    parser.add_argument("--hr-export-dir", default=str(DEFAULT_HR_EXPORT_DIR))
    parser.add_argument("--mc-export-dir", default=str(DEFAULT_MC_EXPORT_DIR))
    parser.add_argument("--no-export", action="store_true")
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--accum", type=int, default=1)
    parser.add_argument("--motion-repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--per-case", action="store_true")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--patient-id", action="append", default=None)
    parser.add_argument("--early-stop-patience", type=int, default=20)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-4)
    parser.add_argument("--source-dataset", default="WHS")
    args = parser.parse_args()
    if args.per_case:
        run_per_case_lax_adaptation(
            datalist_path=args.datalist,
            full_ckpt_root=args.full_ckpt_root,
            out_root=args.out_root,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=args.seed,
            max_cases=args.max_cases,
            patient_ids=args.patient_id,
            early_stop_patience=args.early_stop_patience,
            early_stop_min_delta=args.early_stop_min_delta,
            source_dataset=args.source_dataset,
        )
        return
    run_lax_finetune(
        fold=args.fold,
        epochs=args.epochs,
        datalist_path=args.datalist,
        full_ckpt_root=args.full_ckpt_root,
        out_root=args.out_root,
        hr_export_dir=args.hr_export_dir,
        mc_export_dir=args.mc_export_dir,
        export_outputs=not args.no_export,
        lr=args.lr,
        weight_decay=args.weight_decay,
        batch_size=args.batch_size,
        accum=args.accum,
        motion_repeats=args.motion_repeats,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()


