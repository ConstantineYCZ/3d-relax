from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm


def _ensure_5d_mask(mask: torch.Tensor) -> torch.Tensor:
    if mask.dim() == 4:
        return mask.unsqueeze(1)
    return mask


def _seg_valid_mask_from_image(image: torch.Tensor) -> torch.Tensor:
    # Compare only on areas that still exist after reslicing.
    mask = (image > 0).float()
    if mask.dim() == 4:
        mask = mask.permute(0, 3, 1, 2).unsqueeze(1)
    elif mask.dim() == 5:
        mask = mask
    return mask


def _masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = _ensure_5d_mask(mask).to(dtype=pred.dtype, device=pred.device)
    diff = torch.abs(pred - target) * mask
    denom = mask.sum().clamp_min(1.0)
    return diff.sum() / denom


def _zero_like_reference(reference: torch.Tensor) -> torch.Tensor:
    return reference.new_tensor(0.0)


class SoftDiceLoss(nn.Module):
    def __init__(self, nb_class: int, smooth: float = 1e-6, ignore_bg: bool = True):
        super().__init__()
        self.nb_class = nb_class
        self.smooth = smooth
        self.ignore_bg = ignore_bg

    def forward(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        probs = torch.softmax(logits, dim=1)
        target = target.clamp(0, self.nb_class - 1).long()
        target_oh = F.one_hot(target, self.nb_class).permute(0, 4, 1, 2, 3).float()

        if mask is None:
            mask = torch.ones_like(probs[:, :1])
        else:
            mask = _ensure_5d_mask(mask).to(dtype=probs.dtype, device=probs.device)

        start = 1 if self.ignore_bg else 0
        dices = []
        for cls in range(start, self.nb_class):
            pred_cls = (probs[:, cls : cls + 1] * mask).reshape(probs.size(0), -1)
            tgt_cls = (target_oh[:, cls : cls + 1] * mask).reshape(target_oh.size(0), -1)
            inter = (pred_cls * tgt_cls).sum(dim=1)
            denom = pred_cls.sum(dim=1) + tgt_cls.sum(dim=1)
            dices.append((2.0 * inter + self.smooth) / (denom + self.smooth))
        return 1.0 - torch.stack(dices, dim=0).mean()


def _soft_boundary_map_3d(volume: torch.Tensor) -> torch.Tensor:
    """Differentiable 3D class boundary map from adjacent voxel transitions."""
    dz = F.pad(torch.abs(volume[:, :, 1:, :, :] - volume[:, :, :-1, :, :]), (0, 0, 0, 0, 0, 1))
    dy = F.pad(torch.abs(volume[:, :, :, 1:, :] - volume[:, :, :, :-1, :]), (0, 0, 0, 1, 0, 0))
    dx = F.pad(torch.abs(volume[:, :, :, :, 1:] - volume[:, :, :, :, :-1]), (0, 1, 0, 0, 0, 0))
    return torch.clamp(dx + dy + dz, 0.0, 1.0)


def multiclass_boundary_dice_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    nb_class: int,
    ignore_bg: bool = True,
    smooth: float = 1e-6,
) -> torch.Tensor:
    """Surface/boundary Dice loss for every class interface in a multi-class segmentation."""
    probs = torch.softmax(logits, dim=1)
    target = target.clamp(0, nb_class - 1).long()
    target_oh = F.one_hot(target, nb_class).permute(0, 4, 1, 2, 3).to(dtype=probs.dtype, device=probs.device)
    pred_boundary = _soft_boundary_map_3d(probs)
    target_boundary = _soft_boundary_map_3d(target_oh)
    start = 1 if ignore_bg else 0
    losses = []
    for cls in range(start, nb_class):
        pred_cls = pred_boundary[:, cls].reshape(pred_boundary.size(0), -1)
        target_cls = target_boundary[:, cls].reshape(target_boundary.size(0), -1)
        inter = (pred_cls * target_cls).sum(dim=1)
        denom = pred_cls.sum(dim=1) + target_cls.sum(dim=1)
        losses.append(1.0 - ((2.0 * inter + smooth) / (denom + smooth)))
    if not losses:
        return logits.new_tensor(0.0)
    return torch.stack(losses, dim=0).mean()


def _hard_boundary_coords(mask: torch.Tensor, max_points: int = 2048) -> torch.Tensor:
    mask = mask.bool()
    if mask.numel() == 0 or not mask.any():
        return mask.new_zeros((0, 3), dtype=torch.float32)
    m = mask.float()[None, None]
    boundary = _soft_boundary_map_3d(m)[0, 0] > 0
    coords = boundary.nonzero(as_tuple=False).float()
    if coords.size(0) > max_points:
        idx = torch.linspace(0, coords.size(0) - 1, max_points, device=coords.device).long()
        coords = coords.index_select(0, idx)
    return coords


def hausdorff95_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    nb_class: int,
    ignore_bg: bool = True,
    max_points: int = 2048,
) -> float:
    """Approximate foreground mean HD95 in voxel units, used only as a validation metric."""
    pred = torch.argmax(logits.detach(), dim=1).cpu()
    target = target.detach().cpu().long()
    start = 1 if ignore_bg else 0
    values: list[float] = []
    for batch_idx in range(pred.size(0)):
        for cls in range(start, nb_class):
            pred_coords = _hard_boundary_coords(pred[batch_idx].eq(cls), max_points=max_points)
            target_coords = _hard_boundary_coords(target[batch_idx].eq(cls), max_points=max_points)
            if pred_coords.numel() == 0 and target_coords.numel() == 0:
                continue
            if pred_coords.numel() == 0 or target_coords.numel() == 0:
                values.append(float("inf"))
                continue
            distances = torch.cdist(pred_coords, target_coords)
            pred_to_target = distances.min(dim=1).values
            target_to_pred = distances.min(dim=0).values
            sym = torch.cat([pred_to_target, target_to_pred], dim=0)
            values.append(float(torch.quantile(sym, 0.95).item()))
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return float("nan")
    return float(sum(finite) / len(finite))


class ApexAwareSegLoss(nn.Module):
    """Dice-first seg loss used to provide stable context for MC."""

    def __init__(
        self,
        nb_class: int,
        endpoint_weight: float = 1.0,
        adjacent_weight: float = 1.0,
        lv_class: int = 1,
        myo_class: int = 2,
        myo_dice_weight: float = 1.0,
        apical_myo_weight: float = 1.0,
        ce_weight: float = 0.1,
        apical_myo_dice_weight: float = 0.0,
        lv_dice_weight: float = 0.0,
        lv_to_myo_weight: float = 0.0,
        myo_to_lv_weight: float = 0.0,
        myo_ring_weight: float = 0.0,
        thin_myo_weight: float = 0.0,
        myo_area_weight: float = 0.0,
        image_boundary_weight: float = 0.0,
        smooth: float = 1e-6,
    ):
        super().__init__()
        self.nb_class = nb_class
        self.endpoint_weight = endpoint_weight
        self.adjacent_weight = adjacent_weight
        self.lv_class = lv_class
        self.myo_class = myo_class
        self.myo_dice_weight = myo_dice_weight
        self.apical_myo_weight = apical_myo_weight
        self.ce_weight = ce_weight
        self.apical_myo_dice_weight = apical_myo_dice_weight
        self.lv_dice_weight = lv_dice_weight
        self.lv_to_myo_weight = lv_to_myo_weight
        self.myo_to_lv_weight = myo_to_lv_weight
        self.myo_ring_weight = myo_ring_weight
        self.thin_myo_weight = thin_myo_weight
        self.myo_area_weight = myo_area_weight
        self.image_boundary_weight = image_boundary_weight
        self.smooth = smooth

    def _terminal_slice_mask(self, target: torch.Tensor, class_id: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, depth, _, _ = target.shape
        weights = torch.ones((batch_size, depth), device=target.device, dtype=torch.float32)
        terminal_mask = torch.zeros((batch_size, depth), device=target.device, dtype=torch.float32)
        if class_id is None:
            foreground = (target > 0).any(dim=(-1, -2))
        else:
            foreground = (target == class_id).any(dim=(-1, -2))
        for batch_idx in range(batch_size):
            indices = torch.where(foreground[batch_idx])[0]
            if indices.numel() == 0:
                continue
            first = int(indices[0])
            last = int(indices[-1])
            weights[batch_idx, first] = self.endpoint_weight
            weights[batch_idx, last] = self.endpoint_weight
            terminal_mask[batch_idx, first] = 1.0
            terminal_mask[batch_idx, last] = 1.0
            if first + 1 <= last:
                weights[batch_idx, first + 1] = torch.maximum(
                    weights[batch_idx, first + 1],
                    weights.new_tensor(self.adjacent_weight),
                )
            if last - 1 >= first:
                weights[batch_idx, last - 1] = torch.maximum(
                    weights[batch_idx, last - 1],
                    weights.new_tensor(self.adjacent_weight),
                )
        return weights[:, None, :, None, None], terminal_mask[:, None, :, None, None]

    @staticmethod
    def _dilate_2d(mask: torch.Tensor, kernel_size: int = 5) -> torch.Tensor:
        batch_size, _, depth, height, width = mask.shape
        flat = mask.permute(0, 2, 1, 3, 4).reshape(batch_size * depth, 1, height, width)
        dilated = F.max_pool2d(flat, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        return dilated.reshape(batch_size, depth, 1, height, width).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _erode_2d(mask: torch.Tensor, kernel_size: int = 3) -> torch.Tensor:
        batch_size, _, depth, height, width = mask.shape
        flat = mask.permute(0, 2, 1, 3, 4).reshape(batch_size * depth, 1, height, width)
        eroded = -F.max_pool2d(-flat, kernel_size=kernel_size, stride=1, padding=kernel_size // 2)
        return eroded.reshape(batch_size, depth, 1, height, width).permute(0, 2, 1, 3, 4)

    @staticmethod
    def _image_gradient(image: torch.Tensor) -> torch.Tensor:
        if image.dim() == 4:
            image = image.permute(0, 3, 1, 2).unsqueeze(1)
        image = image.float()
        mean = image.mean(dim=(2, 3, 4), keepdim=True)
        std = image.std(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
        image = (image - mean) / std
        dx = F.pad(torch.abs(image[..., 1:] - image[..., :-1]), (0, 1, 0, 0, 0, 0))
        dy = F.pad(torch.abs(image[..., 1:, :] - image[..., :-1, :]), (0, 0, 0, 1, 0, 0))
        grad = dx + dy
        return grad / grad.mean(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)

    def forward(
        self,
        logits: torch.Tensor,
        target: torch.Tensor,
        mask: torch.Tensor | None = None,
        image: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, ...]:
        target = target.clamp(0, self.nb_class - 1).long()
        probs = torch.softmax(logits, dim=1)
        target_oh = F.one_hot(target, self.nb_class).permute(0, 4, 1, 2, 3).float()
        foreground_slice_weights, _ = self._terminal_slice_mask(target, class_id=None)
        myo_slice_weights, myo_terminal_mask = self._terminal_slice_mask(target, class_id=self.myo_class)
        weights = torch.maximum(foreground_slice_weights, myo_slice_weights).to(dtype=probs.dtype)
        valid_mask = None
        if mask is not None:
            valid_mask = _ensure_5d_mask(mask).to(dtype=probs.dtype, device=probs.device)
            weights = weights * valid_mask

        dices = []
        dice_weights = []
        for cls in range(1, self.nb_class):
            pred_cls = probs[:, cls : cls + 1]
            target_cls = target_oh[:, cls : cls + 1]
            cls_weights = weights
            if cls == self.myo_class:
                cls_weights = cls_weights * self.myo_dice_weight
                myo_terminal_voxels = target_cls * myo_terminal_mask.to(dtype=probs.dtype, device=probs.device)
                cls_weights = cls_weights + myo_terminal_voxels * (self.apical_myo_weight - 1.0)
            inter = (pred_cls * target_cls * cls_weights).sum(dim=(1, 2, 3, 4))
            denom = ((pred_cls + target_cls) * cls_weights).sum(dim=(1, 2, 3, 4))
            dices.append((2.0 * inter + self.smooth) / (denom + self.smooth))
            dice_weights.append(self.myo_dice_weight if cls == self.myo_class else 1.0)
        dice_tensor = torch.stack(dices, dim=0)
        dice_weight_tensor = dice_tensor.new_tensor(dice_weights).view(-1, 1)
        dice_loss = 1.0 - (dice_tensor * dice_weight_tensor).sum() / dice_weight_tensor.sum().clamp_min(1.0) / dice_tensor.size(1)

        ce_map = F.cross_entropy(logits, target, reduction="none").unsqueeze(1)
        ce_weights = weights.expand_as(ce_map).clone()
        myo_voxels = (target == self.myo_class).unsqueeze(1)
        terminal_myo_voxels = myo_voxels & (myo_terminal_mask.to(device=target.device).bool())
        ce_weights = torch.where(myo_voxels, ce_weights * self.myo_dice_weight, ce_weights)
        ce_weights = torch.where(terminal_myo_voxels, ce_weights * self.apical_myo_weight, ce_weights)
        ce_loss = (ce_map * ce_weights).sum() / ce_weights.sum().clamp_min(1.0)

        apical_myo_loss = logits.new_tensor(0.0)
        if self.myo_class < self.nb_class:
            myo_pred = probs[:, self.myo_class : self.myo_class + 1]
            myo_target = target_oh[:, self.myo_class : self.myo_class + 1]
            apical_mask = myo_terminal_mask.to(dtype=probs.dtype, device=probs.device)
            if mask is not None:
                apical_mask = apical_mask * valid_mask
            if (myo_target * apical_mask).sum() > 0:
                inter = (myo_pred * myo_target * apical_mask).sum(dim=(1, 2, 3, 4))
                denom = ((myo_pred + myo_target) * apical_mask).sum(dim=(1, 2, 3, 4))
                apical_myo_loss = 1.0 - ((2.0 * inter + self.smooth) / (denom + self.smooth)).mean()

        lv_prob = probs[:, self.lv_class : self.lv_class + 1]
        myo_prob = probs[:, self.myo_class : self.myo_class + 1]
        lv_target = target_oh[:, self.lv_class : self.lv_class + 1]
        myo_target = target_oh[:, self.myo_class : self.myo_class + 1]
        topology_mask = valid_mask if valid_mask is not None else torch.ones_like(lv_target)

        lv_inter = (lv_prob * lv_target * topology_mask).sum(dim=(1, 2, 3, 4))
        lv_denom = ((lv_prob + lv_target) * topology_mask).sum(dim=(1, 2, 3, 4))
        lv_dice_loss = 1.0 - ((2.0 * lv_inter + self.smooth) / (lv_denom + self.smooth)).mean()

        lv_voxels = lv_target * topology_mask
        myo_voxels = myo_target * topology_mask
        if lv_voxels.sum() > 0:
            lv_terminal_weight = 1.0 + 2.0 * myo_terminal_mask.to(dtype=probs.dtype, device=probs.device)
            lv_to_myo_loss = (myo_prob * lv_voxels * lv_terminal_weight).sum() / (lv_voxels * lv_terminal_weight).sum().clamp_min(1.0)
        else:
            lv_to_myo_loss = logits.new_tensor(0.0)
        if myo_voxels.sum() > 0:
            myo_to_lv_loss = (lv_prob * myo_voxels).sum() / myo_voxels.sum().clamp_min(1.0)
        else:
            myo_to_lv_loss = logits.new_tensor(0.0)

        lv_ring = self._dilate_2d(lv_target, kernel_size=5) * myo_target * topology_mask
        if lv_ring.sum() > 0:
            myo_ring_loss = (lv_ring * (1.0 - myo_prob)).sum() / lv_ring.sum().clamp_min(1.0)
        else:
            myo_ring_loss = logits.new_tensor(0.0)

        target_myo_area = (myo_target * topology_mask).sum(dim=(-1, -2)).squeeze(1)
        pred_myo_area = (myo_prob * topology_mask).sum(dim=(-1, -2)).squeeze(1)
        valid_myo_slices = target_myo_area > 0
        if valid_myo_slices.any():
            slice_inter = (myo_prob * myo_target * topology_mask).sum(dim=(-1, -2)).squeeze(1)
            slice_denom = ((myo_prob + myo_target) * topology_mask).sum(dim=(-1, -2)).squeeze(1)
            slice_dice = (2.0 * slice_inter + self.smooth) / (slice_denom + self.smooth)
            slice_weight = target_myo_area[valid_myo_slices].clamp_min(1.0).rsqrt()
            slice_weight = slice_weight / slice_weight.mean().clamp_min(self.smooth)
            thin_myo_dice_loss = ((1.0 - slice_dice[valid_myo_slices]) * slice_weight).sum() / slice_weight.sum().clamp_min(self.smooth)
            myo_area_loss = torch.abs(pred_myo_area[valid_myo_slices] - target_myo_area[valid_myo_slices])
            myo_area_loss = (myo_area_loss / target_myo_area[valid_myo_slices].clamp_min(1.0)).mean()
        else:
            thin_myo_dice_loss = logits.new_tensor(0.0)
            myo_area_loss = logits.new_tensor(0.0)

        image_boundary_loss = logits.new_tensor(0.0)
        if image is not None and self.image_boundary_weight > 0:
            foreground = ((lv_target + myo_target) > 0).float() * topology_mask
            boundary_zone = (self._dilate_2d(foreground, kernel_size=5) - self._erode_2d(foreground, kernel_size=3)).clamp_min(0.0)
            lv_myo_zone = (self._dilate_2d(lv_target, kernel_size=7) * (lv_target + myo_target).clamp_max(1.0) * topology_mask).clamp_max(1.0)
            image_weight = (boundary_zone + lv_myo_zone).clamp_min(0.0)
            grad = self._image_gradient(image).to(dtype=probs.dtype, device=probs.device).clamp(0.0, 5.0)
            if image_weight.sum() > 0:
                image_boundary_loss = (ce_map * image_weight * (1.0 + grad)).sum() / image_weight.sum().clamp_min(1.0)

        total = (
            dice_loss
            + self.ce_weight * ce_loss
            + self.apical_myo_dice_weight * apical_myo_loss
            + self.lv_dice_weight * lv_dice_loss
            + self.lv_to_myo_weight * lv_to_myo_loss
            + self.myo_to_lv_weight * myo_to_lv_loss
            + self.myo_ring_weight * myo_ring_loss
            + self.thin_myo_weight * thin_myo_dice_loss
            + self.myo_area_weight * myo_area_loss
            + self.image_boundary_weight * image_boundary_loss
        )
        return (
            total,
            dice_loss,
            ce_loss,
            apical_myo_loss,
            lv_dice_loss,
            lv_to_myo_loss,
            myo_to_lv_loss,
            myo_ring_loss,
            thin_myo_dice_loss,
            myo_area_loss,
            image_boundary_loss,
        )


def dice_score_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    nb_class: int,
    mask: torch.Tensor | None = None,
) -> float:
    pred = torch.argmax(logits, dim=1)
    if mask is None:
        mask = torch.ones_like(pred, dtype=torch.float32)
    else:
        mask = mask.squeeze(1).to(dtype=torch.float32, device=pred.device)

    scores = []
    for cls in range(1, nb_class):
        p = ((pred == cls).float() * mask)
        t = ((target == cls).float() * mask)
        denom = p.sum() + t.sum()
        if denom.item() == 0:
            continue
        scores.append(((2.0 * (p * t).sum() + 1e-6) / (denom + 1e-6)).item())
    return float(sum(scores) / max(len(scores), 1))


def dice_score_for_class_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    class_id: int,
    mask: torch.Tensor | None = None,
) -> float:
    pred = torch.argmax(logits, dim=1)
    if mask is None:
        mask_4d = torch.ones_like(pred, dtype=torch.float32)
    else:
        mask_4d = mask.squeeze(1).to(dtype=torch.float32, device=pred.device)
    p = ((pred == class_id).float() * mask_4d)
    t = ((target == class_id).float() * mask_4d)
    denom = p.sum() + t.sum()
    if denom.item() == 0:
        return float("nan")
    return float(((2.0 * (p * t).sum() + 1e-6) / (denom + 1e-6)).item())


def class_confusion_rate_from_logits(
    logits: torch.Tensor,
    target: torch.Tensor,
    target_class: int,
    pred_class: int,
    mask: torch.Tensor | None = None,
) -> float:
    pred = torch.argmax(logits, dim=1)
    if mask is None:
        valid = torch.ones_like(pred, dtype=torch.float32)
    else:
        valid = mask.squeeze(1).to(dtype=torch.float32, device=pred.device)
    target_voxels = ((target == target_class).float() * valid)
    denom = target_voxels.sum()
    if denom.item() == 0:
        return float("nan")
    confused = (((pred == pred_class).float() * target_voxels).sum() / denom.clamp_min(1.0)).item()
    return float(confused)


@dataclass
class StageWeights:
    motion: float = 1.0
    seg: float = 1.0
    mc_seg: float = 1.0
    hr_seg: float = 1.0
    hr_ce: float = 0.0
    hr_boundary: float = 0.0
    # Deprecated no-op kept only for old notebook/checkpoint compatibility.
    lax: float = 1.0
    mc_image: float = 0.0
    hr_image: float = 0.0
    polar: float = 0.05


class MultiTaskLoss(nn.Module):
    def __init__(self, nb_class: int, seg_weights: StageWeights, image_weights: StageWeights):
        super().__init__()
        self.nb_class = nb_class
        self.seg_weights = seg_weights
        self.image_weights = image_weights
        self.dice = SoftDiceLoss(nb_class=nb_class)
        self.apex_seg = ApexAwareSegLoss(nb_class=nb_class)
        self.register_buffer("hr_ce_class_weights", torch.tensor([0.05, 1.0, 3.0, 1.0], dtype=torch.float32))
        self.current_epoch = 0
        self.full_stage_start_epoch = 100
        self.mc_warmup_epochs = 0
        self.mc_warmup_motion_weight = 2.0
        self.mc_warmup_mc_seg_weight = 2.0
        self.mc_warmup_hr_seg_weight = 0.0
        self.sr_teacher_epochs = 0
        self.sr_teacher_motion_weight = 0.0
        self.sr_teacher_mc_seg_weight = 0.0
        self.sr_teacher_hr_seg_weight = 2.0
        self.joint_oracle_start_prob = 0.0
        self.joint_oracle_end_prob = 0.0
        self.joint_oracle_decay_epochs = 1

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = int(epoch)

    def full_phase(self, stage: str) -> str:
        if stage not in {"full", "image"}:
            return stage
        elapsed = max(0, self.current_epoch - self.full_stage_start_epoch)
        if elapsed < int(self.mc_warmup_epochs):
            return "mc_warmup"
        if elapsed < int(self.mc_warmup_epochs) + int(self.sr_teacher_epochs):
            return "sr_teacher"
        return "joint"

    def _mc_warmup_active(self, stage: str) -> bool:
        return self.full_phase(stage) == "mc_warmup"

    def _sr_teacher_active(self, stage: str) -> bool:
        return self.full_phase(stage) == "sr_teacher"

    def joint_oracle_prob(self, stage: str) -> float:
        if self.full_phase(stage) != "joint":
            return 0.0
        elapsed = max(0, self.current_epoch - self.full_stage_start_epoch)
        joint_elapsed = elapsed - int(self.mc_warmup_epochs) - int(self.sr_teacher_epochs)
        decay_epochs = max(1, int(self.joint_oracle_decay_epochs))
        alpha = min(max(joint_elapsed / float(decay_epochs), 0.0), 1.0)
        start = float(self.joint_oracle_start_prob)
        end = float(self.joint_oracle_end_prob)
        return max(0.0, min(1.0, start * (1.0 - alpha) + end * alpha))

    def _hr_shape_gate(self, hr_base_loss: torch.Tensor) -> float:
        del hr_base_loss
        return 0.0

    def _polar_smoothness(self, motion: torch.Tensor) -> torch.Tensor:
        if motion.size(1) < 2:
            return motion.new_tensor(0.0)
        radius = torch.sqrt(motion[..., 0].square() + motion[..., 1].square() + 1e-6)
        theta = torch.atan2(motion[..., 1], motion[..., 0] + 1e-6)
        return F.l1_loss(radius[:, 1:], radius[:, :-1]) + F.l1_loss(theta[:, 1:], theta[:, :-1])

    @staticmethod
    def _lax_target_to_dhw(target: Any, device: torch.device) -> torch.Tensor | None:
        if isinstance(target, (list, tuple)):
            if len(target) != 1 or not torch.is_tensor(target[0]):
                return None
            target = target[0].unsqueeze(0)
        if not torch.is_tensor(target):
            return None
        if target.numel() <= 1:
            return None
        target = target.to(device=device, dtype=torch.long, non_blocking=True)
        if target.dim() == 3:
            # [H, W, D] -> [1, D, H, W]
            target = target.unsqueeze(0).permute(0, 3, 1, 2).contiguous()
        elif target.dim() == 4:
            # [B, H, W, D] -> [B, D, H, W]
            target = target.permute(0, 3, 1, 2).contiguous()
        elif target.dim() == 5 and target.size(1) == 1:
            # [B, 1, H, W, D] -> [B, D, H, W]
            target = target[:, 0].permute(0, 3, 1, 2).contiguous()
        else:
            return None
        return target

    def _lax_supervision_loss(
        self,
        outputs: dict[str, Any],
        lax_batch: dict[str, Any],
        reference: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        lax_logits = outputs.get("lax_logits", {}) or {}
        lax_masks = outputs.get("lax_valid_mask", {}) or {}
        view_names = ("two_chamber", "three_chamber", "four_chamber")
        losses: list[torch.Tensor] = []
        dice_scores: dict[str, float] = {}
        for view_name in view_names:
            logits = lax_logits.get(view_name)
            view_target = lax_batch.get(view_name, {}) if isinstance(lax_batch, dict) else {}
            target = self._lax_target_to_dhw(view_target.get("seg"), reference.device)
            if logits is None or target is None:
                continue
            if logits.shape[0] != target.shape[0]:
                continue
            mask = lax_masks.get(view_name)
            if torch.is_tensor(mask):
                mask = mask.to(device=logits.device, dtype=logits.dtype, non_blocking=True)
            else:
                mask = None
            loss = self.dice(logits, target, mask=mask)
            losses.append(loss)
            dice_scores[view_name] = dice_score_from_logits(
                logits.detach(),
                target,
                self.nb_class,
                mask=mask,
            )
        if not losses:
            return _zero_like_reference(reference), dice_scores
        return torch.stack(losses).mean(), dice_scores

    def forward(self, outputs: dict[str, Any], batch: dict[str, Any], stage: str) -> tuple[torch.Tensor, dict[str, float]]:
        weights = self.image_weights if stage == "image" else self.seg_weights
        metrics: dict[str, float] = {}
        full_phase = self.full_phase(stage)
        mc_warmup_active = self._mc_warmup_active(stage)
        sr_teacher_active = self._sr_teacher_active(stage)
        motion_weight = float(weights.motion)
        mc_seg_weight = float(weights.mc_seg)
        hr_seg_weight = float(weights.hr_seg)
        if mc_warmup_active:
            motion_weight = float(self.mc_warmup_motion_weight)
            mc_seg_weight = float(self.mc_warmup_mc_seg_weight)
            hr_seg_weight = float(self.mc_warmup_hr_seg_weight)
        elif sr_teacher_active:
            motion_weight = float(self.sr_teacher_motion_weight)
            mc_seg_weight = float(self.sr_teacher_mc_seg_weight)
            hr_seg_weight = float(self.sr_teacher_hr_seg_weight)

        device = outputs["motion"].device
        motion_gt = batch["motion"].to(device)
        lr_seg = batch["sax"]["lr_seg"].to(device)
        lr_image = batch["sax"]["lr_image"].to(device)
        lax_batch = batch.get("lax", {})
        source_dataset = batch.get("source_dataset", "unknown")
        if isinstance(source_dataset, (list, tuple)):
            source_names = [str(value).strip() for value in source_dataset]
        else:
            source_names = [str(source_dataset).strip()]
        has_whs_hr = all(name.upper() == "WHS" for name in source_names)
        if stage in {"full", "image"} and not has_whs_hr:
            raise RuntimeError(
                "Full stage expects WHS-only batches because HR supervision exists only for WHS. "
                f"Got source_dataset={source_names}. Re-run the data-loader cell so full_train_loader "
                "is built from full_train_ds."
            )
        if stage in {"full", "image"} and not outputs.get("sr_executed", False) and not mc_warmup_active:
            raise RuntimeError(
                "Full stage received a batch where EDSR/SR was not executed. "
                f"source_dataset={source_names}, sr_executed={outputs.get('sr_executed', False)}."
            )

        lr_mask = _seg_valid_mask_from_image(lr_image)
        hr_mask = None

        lr_seg_clean_for_motion = batch["sax"].get("lr_seg_clean", batch["sax"]["lr_seg"]).to(device)
        motion_slice_mask = (lr_seg_clean_for_motion > 0).any(dim=(1, 2)).to(
            device=outputs["motion"].device,
            dtype=outputs["motion"].dtype,
        ).unsqueeze(-1)
        motion_abs = torch.abs(outputs["motion"] - motion_gt)
        motion_denom = motion_slice_mask.sum() * motion_abs.shape[-1]
        if motion_denom.item() > 0:
            motion_loss = (motion_abs * motion_slice_mask).sum() / motion_denom.clamp_min(1.0)
        else:
            motion_loss = F.l1_loss(outputs["motion"], motion_gt)
        seg_target = lr_seg.permute(0, 3, 1, 2)
        if stage == "seg":
            (
                seg_loss,
                seg_dice_loss,
                seg_ce_loss,
                seg_apical_myo_loss,
                seg_lv_dice_loss,
                seg_lv_to_myo_loss,
                seg_myo_to_lv_loss,
                seg_myo_ring_loss,
                seg_thin_myo_dice_loss,
                seg_myo_area_loss,
                seg_image_boundary_loss,
            ) = self.apex_seg(
                outputs["seg_logits"],
                seg_target,
                mask=lr_mask,
                image=lr_image,
            )
        else:
            seg_loss = _zero_like_reference(motion_loss)
            seg_dice_loss = _zero_like_reference(motion_loss)
            seg_ce_loss = _zero_like_reference(motion_loss)
            seg_apical_myo_loss = _zero_like_reference(motion_loss)
            seg_lv_dice_loss = _zero_like_reference(motion_loss)
            seg_lv_to_myo_loss = _zero_like_reference(motion_loss)
            seg_myo_to_lv_loss = _zero_like_reference(motion_loss)
            seg_myo_ring_loss = _zero_like_reference(motion_loss)
            seg_thin_myo_dice_loss = _zero_like_reference(motion_loss)
            seg_myo_area_loss = _zero_like_reference(motion_loss)
            seg_image_boundary_loss = _zero_like_reference(motion_loss)
        if stage in {"full", "image"}:
            lr_seg_clean = batch["sax"].get("lr_seg_clean", batch["sax"]["lr_seg"]).to(device)
            lr_seg_clean_target = lr_seg_clean.permute(0, 3, 1, 2)
            mc_seg_loss = self.dice(outputs["mc_seg_logits"], lr_seg_clean_target)
            skip_hr_supervision = mc_warmup_active and not outputs.get("sr_executed", False)
            if skip_hr_supervision:
                hr_seg = None
                hr_image = None
                hr_seg_target = None
                hr_base_loss = _zero_like_reference(motion_loss)
                hr_ce_loss = _zero_like_reference(motion_loss)
                hr_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_global_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_bce_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_area_loss = _zero_like_reference(motion_loss)
                hr_thin_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_terminal_myo_area_loss = _zero_like_reference(motion_loss)
                hr_image_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_dice_loss = _zero_like_reference(motion_loss)
                hr_lv_to_myo_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_area_loss = _zero_like_reference(motion_loss)
                hr_seg_loss = _zero_like_reference(motion_loss)
            elif has_whs_hr and outputs.get("sr_executed", False):
                hr_seg = batch["sax"]["hr_seg"].to(device)
                hr_image = batch["sax"]["hr_image"].to(device)
                hr_seg_target = hr_seg.permute(0, 3, 1, 2)
                hr_base_loss = self.dice(outputs["hr_seg_logits"], hr_seg_target)
                if weights.hr_ce > 0:
                    hr_ce_loss = F.cross_entropy(
                        outputs["hr_seg_logits"],
                        hr_seg_target,
                        weight=self.hr_ce_class_weights.to(
                            device=outputs["hr_seg_logits"].device,
                            dtype=outputs["hr_seg_logits"].dtype,
                        ),
                    )
                else:
                    hr_ce_loss = _zero_like_reference(motion_loss)
                hr_boundary_weight = float(getattr(weights, "hr_boundary", 0.0))
                if hr_boundary_weight > 0:
                    hr_boundary_loss = multiclass_boundary_dice_loss(
                        outputs["hr_seg_logits"],
                        hr_seg_target,
                        self.nb_class,
                        ignore_bg=True,
                    )
                else:
                    hr_boundary_loss = _zero_like_reference(motion_loss)

                hr_apical_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_global_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_bce_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_area_loss = _zero_like_reference(motion_loss)
                hr_thin_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_terminal_myo_area_loss = _zero_like_reference(motion_loss)
                hr_image_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_dice_loss = _zero_like_reference(motion_loss)
                hr_lv_to_myo_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_area_loss = _zero_like_reference(motion_loss)
                hr_seg_loss = (
                    hr_base_loss
                    + weights.hr_ce * hr_ce_loss
                    + hr_boundary_weight * hr_boundary_loss
                )
            else:
                hr_seg = None
                hr_image = None
                hr_base_loss = _zero_like_reference(motion_loss)
                hr_ce_loss = _zero_like_reference(motion_loss)
                hr_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_global_myo_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_bce_loss = _zero_like_reference(motion_loss)
                hr_apical_myo_area_loss = _zero_like_reference(motion_loss)
                hr_thin_myo_dice_loss = _zero_like_reference(motion_loss)
                hr_terminal_myo_area_loss = _zero_like_reference(motion_loss)
                hr_image_boundary_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_dice_loss = _zero_like_reference(motion_loss)
                hr_lv_to_myo_loss = _zero_like_reference(motion_loss)
                hr_apical_lv_area_loss = _zero_like_reference(motion_loss)
                hr_seg_loss = _zero_like_reference(motion_loss)
            polar_loss = _zero_like_reference(motion_loss)
            if has_whs_hr and outputs.get("sr_executed", False) and float(weights.lax) > 0.0:
                lax_loss, lax_dice_scores = self._lax_supervision_loss(outputs, lax_batch, motion_loss)
            else:
                lax_loss = _zero_like_reference(motion_loss)
                lax_dice_scores = {}
        else:
            lr_seg_clean = batch["sax"].get("lr_seg_clean", batch["sax"]["lr_seg"])
            hr_seg = batch["sax"]["hr_seg"]
            hr_image = batch["sax"]["hr_image"]
            hr_mask = None
            mc_seg_loss = _zero_like_reference(motion_loss)
            hr_base_loss = _zero_like_reference(motion_loss)
            hr_ce_loss = _zero_like_reference(motion_loss)
            hr_boundary_loss = _zero_like_reference(motion_loss)
            hr_apical_myo_dice_loss = _zero_like_reference(motion_loss)
            hr_apical_myo_boundary_loss = _zero_like_reference(motion_loss)
            hr_global_myo_boundary_loss = _zero_like_reference(motion_loss)
            hr_apical_myo_bce_loss = _zero_like_reference(motion_loss)
            hr_apical_myo_area_loss = _zero_like_reference(motion_loss)
            hr_thin_myo_dice_loss = _zero_like_reference(motion_loss)
            hr_terminal_myo_area_loss = _zero_like_reference(motion_loss)
            hr_image_boundary_loss = _zero_like_reference(motion_loss)
            hr_apical_lv_dice_loss = _zero_like_reference(motion_loss)
            hr_lv_to_myo_loss = _zero_like_reference(motion_loss)
            hr_apical_lv_area_loss = _zero_like_reference(motion_loss)
            hr_seg_loss = _zero_like_reference(motion_loss)
            polar_loss = _zero_like_reference(motion_loss)
            lax_loss = _zero_like_reference(motion_loss)
            lax_dice_scores = {}

        mc_image_target = lr_image.permute(0, 3, 1, 2).unsqueeze(1)
        hr_image_target = None if hr_image is None else hr_image.permute(0, 3, 1, 2).unsqueeze(1)
        has_hr_target = bool(has_whs_hr and outputs.get("sr_executed", False) and hr_seg is not None)
        if stage not in {"full", "image"} or outputs.get("mc_image") is None:
            mc_image_loss = _zero_like_reference(motion_loss)
        else:
            mc_image_loss = _masked_l1(outputs["mc_image"], mc_image_target, lr_mask)
        if stage not in {"full", "image"} or outputs.get("hr_image") is None or hr_image_target is None:
            hr_image_loss = _zero_like_reference(motion_loss)
        else:
            hr_image_loss = _masked_l1(outputs["hr_image"], hr_image_target, hr_mask)

        if stage == "seg":
            total = weights.seg * seg_loss
        else:
            total = (
                motion_weight * motion_loss
                + mc_seg_weight * mc_seg_loss
                + hr_seg_weight * hr_seg_loss
                + weights.mc_image * mc_image_loss
                + weights.hr_image * hr_image_loss
                + weights.lax * lax_loss
                + weights.polar * polar_loss
            )

        metrics["loss"] = float(total.item())
        metrics["motion"] = float(motion_loss.item())
        metrics["mae"] = float(motion_loss.item())
        metrics["seg"] = float(seg_loss.item())
        metrics["seg_dice_loss"] = float(seg_dice_loss.item())
        metrics["seg_ce_loss"] = float(seg_ce_loss.item())
        metrics["seg_apical_myo_loss"] = float(seg_apical_myo_loss.item())
        metrics["seg_lv_dice_loss"] = float(seg_lv_dice_loss.item())
        metrics["seg_lv_to_myo_loss"] = float(seg_lv_to_myo_loss.item())
        metrics["seg_myo_to_lv_loss"] = float(seg_myo_to_lv_loss.item())
        metrics["seg_myo_ring_loss"] = float(seg_myo_ring_loss.item())
        metrics["seg_thin_myo_dice_loss"] = float(seg_thin_myo_dice_loss.item())
        metrics["seg_myo_area_loss"] = float(seg_myo_area_loss.item())
        metrics["seg_image_boundary_loss"] = float(seg_image_boundary_loss.item())
        metrics["mc_seg"] = float(mc_seg_loss.item())
        metrics["lr_dice_loss"] = float(mc_seg_loss.item())
        metrics["hr_seg"] = float(hr_seg_loss.item()) if stage == "seg" or has_whs_hr else float("nan")
        metrics["hr_base_dice_loss"] = float(hr_base_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_ce_loss"] = float(hr_ce_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_boundary_loss"] = float(hr_boundary_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_boundary_weight"] = float(getattr(weights, "hr_boundary", 0.0))
        metrics["hr_apical_myo_dice_loss"] = float(hr_apical_myo_dice_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_apical_myo_boundary_loss"] = float(hr_apical_myo_boundary_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_global_myo_boundary_loss"] = float(hr_global_myo_boundary_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_apical_myo_bce_loss"] = float(hr_apical_myo_bce_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_apical_myo_area_loss"] = float(hr_apical_myo_area_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_thin_myo_dice_loss"] = float(hr_thin_myo_dice_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_terminal_myo_area_loss"] = float(hr_terminal_myo_area_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_image_boundary_loss"] = float(hr_image_boundary_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_apical_lv_dice_loss"] = float(hr_apical_lv_dice_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_lv_to_myo_loss"] = float(hr_lv_to_myo_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["hr_apical_lv_area_loss"] = float(hr_apical_lv_area_loss.item()) if stage != "seg" and has_whs_hr else float("nan")
        metrics["lax"] = float(lax_loss.item())
        metrics["polar"] = float(polar_loss.item())
        metrics["mc_image"] = float(mc_image_loss.item())
        metrics["hr_image"] = float(hr_image_loss.item())
        metrics["mc_warmup_active"] = float(mc_warmup_active)
        metrics["sr_teacher_active"] = float(sr_teacher_active)
        metrics["full_phase_id"] = {"mc_warmup": 1.0, "sr_teacher": 2.0, "joint": 3.0}.get(full_phase, 0.0)
        metrics["joint_oracle_prob"] = float(self.joint_oracle_prob(stage))
        metrics["joint_oracle_active"] = float(
            full_phase == "joint"
            and bool(batch.get("force_oracle_mc", False))
        )
        metrics["motion_weight"] = float(motion_weight)
        metrics["mc_seg_weight"] = float(mc_seg_weight)
        metrics["hr_seg_weight"] = float(hr_seg_weight)
        metrics["dice_mc"] = 0.0 if stage == "seg" else dice_score_from_logits(
            outputs["mc_seg_logits"],
            lr_seg_clean.permute(0, 3, 1, 2),
            self.nb_class,
        )
        metrics["lr_dice"] = metrics["dice_mc"]
        metrics["dice_seg"] = dice_score_from_logits(
            outputs["seg_logits"],
            lr_seg.permute(0, 3, 1, 2),
            self.nb_class,
            mask=lr_mask,
        )
        metrics["corrupted_seg_dice"] = metrics["dice_seg"]
        metrics["dice_seg_myo"] = dice_score_for_class_from_logits(
            outputs["seg_logits"],
            lr_seg.permute(0, 3, 1, 2),
            class_id=2,
            mask=lr_mask,
        )
        metrics["seg_lv_to_myo_rate"] = class_confusion_rate_from_logits(
            outputs["seg_logits"],
            lr_seg.permute(0, 3, 1, 2),
            target_class=1,
            pred_class=2,
            mask=lr_mask,
        )
        metrics["seg_myo_to_lv_rate"] = class_confusion_rate_from_logits(
            outputs["seg_logits"],
            lr_seg.permute(0, 3, 1, 2),
            target_class=2,
            pred_class=1,
            mask=lr_mask,
        )
        hr_metric_mask = None
        if has_hr_target:
            hr_metric_target = hr_seg.permute(0, 3, 1, 2)
            hr_metric_mask = (hr_metric_target > 0).any(dim=(-1, -2), keepdim=True)[:, None]
            hr_metric_mask = hr_metric_mask.to(dtype=outputs["hr_seg_logits"].dtype)
        metrics["dice_hr"] = (
            0.0
            if stage == "seg"
            else (
                dice_score_from_logits(
                    outputs["hr_seg_logits"],
                    hr_metric_target,
                    self.nb_class,
                    mask=hr_metric_mask,
                )
                if has_hr_target
                else float("nan")
            )
        )
        metrics["hd95_hr"] = (
            hausdorff95_from_logits(
                outputs["hr_seg_logits"],
                hr_metric_target,
                self.nb_class,
                ignore_bg=True,
            )
            if has_hr_target and not torch.is_grad_enabled()
            else float("nan")
        )
        metrics["dice_hr_lv"] = (
            0.0
            if stage == "seg"
            else (
                dice_score_for_class_from_logits(
                    outputs["hr_seg_logits"],
                    hr_metric_target,
                    class_id=1,
                    mask=hr_metric_mask,
                )
                if has_hr_target
                else float("nan")
            )
        )
        metrics["dice_hr_myo"] = (
            0.0
            if stage == "seg"
            else (
                dice_score_for_class_from_logits(
                    outputs["hr_seg_logits"],
                    hr_metric_target,
                    class_id=2,
                    mask=hr_metric_mask,
                )
                if has_hr_target
                else float("nan")
            )
        )
        metrics["hr_lv_to_myo_rate"] = (
            0.0
            if stage == "seg"
            else (
                class_confusion_rate_from_logits(
                    outputs["hr_seg_logits"],
                    hr_seg.permute(0, 3, 1, 2),
                    target_class=1,
                    pred_class=2,
                )
                if has_hr_target
                else float("nan")
            )
        )
        metrics["dice_lax_2ch"] = float(lax_dice_scores.get("two_chamber", 0.0))
        metrics["dice_lax_3ch"] = float(lax_dice_scores.get("three_chamber", 0.0))
        metrics["dice_lax_4ch"] = float(lax_dice_scores.get("four_chamber", 0.0))
        return total, metrics


def move_batch_to_device(batch: Any, device: torch.device, stage: str | None = None):
    """
    Move only tensors that are actually needed on-device for the current stage.

    This avoids copying large supervision-only tensors such as HR/LAX targets to
    GPU during the lightweight segmentation stage.
    """
    if not isinstance(batch, dict):
        if torch.is_tensor(batch):
            return batch.to(device, non_blocking=True)
        if isinstance(batch, list):
            return [move_batch_to_device(value, device, stage=stage) for value in batch]
        return batch

    moved = dict(batch)

    # Keep metadata and LAX supervision on CPU; they are moved lazily only when needed.
    if "meta" in moved:
        moved["meta"] = batch["meta"]
    if "lax" in moved:
        moved["lax"] = batch["lax"]

    if "motion" in moved and torch.is_tensor(batch["motion"]):
        moved["motion"] = batch["motion"].to(device, non_blocking=True)
    if "run_super_resolution" in batch:
        moved["run_super_resolution"] = bool(batch["run_super_resolution"])
    if "force_identity_mc" in batch:
        moved["force_identity_mc"] = bool(batch["force_identity_mc"])
    if "force_oracle_mc" in batch:
        moved["force_oracle_mc"] = bool(batch["force_oracle_mc"])
    if "disable_mc_refine" in batch:
        moved["disable_mc_refine"] = bool(batch["disable_mc_refine"])
    if "use_clean_lr_for_full" in batch:
        moved["use_clean_lr_for_full"] = bool(batch["use_clean_lr_for_full"])

    if "sax" in batch and isinstance(batch["sax"], dict):
        sax_src = batch["sax"]
        sax_dst = dict(sax_src)
        for key in ("lr_image", "lr_seg"):
            if key in sax_src and torch.is_tensor(sax_src[key]):
                sax_dst[key] = sax_src[key].to(device, non_blocking=True)

        # Only move additional supervision tensors once the full stage is active.
        if stage in {"full", "image"}:
            run_sr = bool(batch.get("run_super_resolution", True))
            keys = ["lr_seg_clean", "lr_image_clean"]
            if run_sr:
                keys.extend(["hr_seg", "hr_image"])
            for key in keys:
                if key in sax_src and torch.is_tensor(sax_src[key]):
                    sax_dst[key] = sax_src[key].to(device, non_blocking=True)
        moved["sax"] = sax_dst

    return moved


def train_one_epoch_staged(
    model,
    loader,
    optimizer,
    criterion,
    device,
    epoch: int,
    stage: str,
    grad_accum_steps: int = 10,
    use_amp: bool = False,
):
    model.train()
    model.set_stage(stage)
    if hasattr(criterion, "set_epoch"):
        criterion.set_epoch(epoch)
    running: dict[str, float] = {}
    counts: dict[str, int] = {}
    pbar = tqdm(loader, desc=f"Epoch {epoch:03d} [{stage} train]", leave=False)
    optimizer.zero_grad()
    amp_enabled = bool(use_amp and getattr(device, "type", None) == "cuda")
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    for step_idx, batch in enumerate(pbar, start=1):
        full_phase = criterion.full_phase(stage) if hasattr(criterion, "full_phase") else stage
        if full_phase == "mc_warmup":
            batch = dict(batch)
            batch["run_super_resolution"] = False
            batch["disable_mc_refine"] = True
        elif full_phase == "sr_teacher":
            batch = dict(batch)
            batch["run_super_resolution"] = True
            batch["force_identity_mc"] = True
            batch["use_clean_lr_for_full"] = True
            batch["disable_mc_refine"] = True
        elif full_phase == "joint" and hasattr(criterion, "joint_oracle_prob"):
            oracle_prob = float(criterion.joint_oracle_prob(stage))
            if oracle_prob > 0.0 and torch.rand((), device="cpu").item() < oracle_prob:
                batch = dict(batch)
                batch["run_super_resolution"] = True
                batch["force_oracle_mc"] = True
                batch["disable_mc_refine"] = True
        batch = move_batch_to_device(batch, device, stage=stage)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = model(batch)
            loss, metrics = criterion(outputs, batch, stage)
            scaled_loss = loss / grad_accum_steps

        if amp_enabled:
            scaler.scale(scaled_loss).backward()
        else:
            scaled_loss.backward()

        if step_idx % grad_accum_steps == 0 or step_idx == len(loader):
            if amp_enabled:
                scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            if amp_enabled:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad()

        for key, value in metrics.items():
            if math.isfinite(value):
                running[key] = running.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
        display_dice = metrics["dice_mc"] if metrics.get("mc_warmup_active", 0.0) else metrics["dice_hr"]
        pbar.set_postfix(loss=f"{metrics['loss']:.3f}", dice=f"{display_dice:.3f}")

    return {key: value / max(counts.get(key, 0), 1) for key, value in running.items()}


@torch.no_grad()
def validate_staged(model, loader, criterion, device, stage: str, use_amp: bool = False):
    model.eval()
    model.set_stage(stage)
    full_phase = criterion.full_phase(stage) if hasattr(criterion, "full_phase") else stage
    running: dict[str, float] = {}
    counts: dict[str, int] = {}
    amp_enabled = bool(use_amp and getattr(device, "type", None) == "cuda")
    for batch in tqdm(loader, desc=f"[{stage} val]", leave=False):
        if full_phase == "mc_warmup":
            batch = dict(batch)
            batch["run_super_resolution"] = False
            batch["disable_mc_refine"] = True
        elif full_phase == "sr_teacher":
            batch = dict(batch)
            batch["run_super_resolution"] = True
            batch["force_identity_mc"] = True
            batch["use_clean_lr_for_full"] = True
            batch["disable_mc_refine"] = True
        batch = move_batch_to_device(batch, device, stage=stage)
        with torch.cuda.amp.autocast(enabled=amp_enabled):
            outputs = model(batch)
            _, metrics = criterion(outputs, batch, stage)
        for key, value in metrics.items():
            if math.isfinite(value):
                running[key] = running.get(key, 0.0) + value
                counts[key] = counts.get(key, 0) + 1
    return {key: value / max(counts.get(key, 0), 1) for key, value in running.items()}
