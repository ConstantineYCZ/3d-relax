from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import init


def _init_conv(module: nn.Module):
    if isinstance(module, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose3d, nn.ConvTranspose2d)):
        init.kaiming_normal_(module.weight, nonlinearity="leaky_relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def _num_groups(channels: int, max_groups: int = 8) -> int:
    for groups in range(min(max_groups, channels), 0, -1):
        if channels % groups == 0:
            return groups
    return 1


def _norm3d(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_num_groups(channels), channels)


def _norm2d(channels: int) -> nn.GroupNorm:
    return nn.GroupNorm(_num_groups(channels), channels)


class Residual3d(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _norm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=False),
            _norm3d(channels),
        )
        self.block.apply(_init_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.leaky_relu(self.block(x) + x, negative_slope=0.1, inplace=True)


class RefConvBnRelu(nn.Module):
    """Reference implementation block used by the full-stage motion/SR pipeline."""

    def __init__(self, in_ch, out_ch, kernel_size, stride=1, batchnorm=False, activation=False):
        super().__init__()
        pad = tuple(k // 2 for k in kernel_size) if isinstance(kernel_size, (tuple, list)) else kernel_size // 2
        layers = []
        conv = nn.Conv3d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, padding=pad, bias=False)
        init.orthogonal_(conv.weight)
        layers.append(conv)
        if batchnorm:
            layers.append(_norm3d(out_ch))
        if activation:
            layers.append(nn.LeakyReLU(negative_slope=0.1, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x):
        return self.block(x)


class RefResBlock(nn.Module):
    """Reference-style residual block for the full-stage motion/SR pipeline."""

    def __init__(self, in_ch, out_ch, res_scale: float = 1.0):
        super().__init__()
        self.conv1 = RefConvBnRelu(in_ch, out_ch, (3, 3, 3), batchnorm=True, activation=True)
        self.conv2 = RefConvBnRelu(out_ch, out_ch, (3, 3, 3), batchnorm=True, activation=False)
        self.shortcut = RefConvBnRelu(in_ch, out_ch, (1, 1, 1), batchnorm=False, activation=False)
        self.res_scale = float(res_scale)

    def forward(self, x):
        residual = self.shortcut(x)
        out = self.conv1(x)
        out = self.conv2(out)
        return residual + out * self.res_scale


class SRChannelAttention3d(nn.Module):
    """Lightweight 3D channel attention for the SR branch."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.attn = nn.Sequential(
            nn.AdaptiveAvgPool3d(1),
            nn.Conv3d(channels, hidden, kernel_size=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.attn(x)


class SRResidualAttentionBlock3d(nn.Module):
    """EDSR-style no-BN residual block with channel attention."""

    def __init__(self, channels: int, res_scale: float = 0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv3d(channels, channels, kernel_size=3, padding=1, bias=True),
            SRChannelAttention3d(channels),
        )
        self.res_scale = float(res_scale)
        self.body.apply(_init_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x) * self.res_scale


class RefFullyConnect(nn.Module):
    """Reference two-layer MLP head for one slice's motion prediction."""

    def __init__(self, in_features, output_num, hidden=64, dropout: float = 0.2):
        super().__init__()
        fc1 = nn.Linear(in_features, hidden, bias=False)
        init.orthogonal_(fc1.weight)
        fc2 = nn.Linear(hidden, output_num, bias=False)
        init.orthogonal_(fc2.weight)
        self.net = nn.Sequential(
            fc1,
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=float(dropout)),
            fc2,
        )

    def forward(self, x):
        return self.net(x)


class RefLazyFullyConnect(nn.Module):
    """Reference motion head registered before its flattened input size is known."""

    def __init__(self, output_num: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.LazyLinear(hidden, bias=False),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(hidden, output_num, bias=False),
        )
        init.orthogonal_(self.net[-1].weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_translation_matrix(tx: torch.Tensor, ty: torch.Tensor) -> torch.Tensor:
    ones = torch.ones_like(tx)
    zeros = torch.zeros_like(tx)
    row0 = torch.cat([ones, zeros, tx], dim=-1).unsqueeze(1)
    row1 = torch.cat([zeros, ones, ty], dim=-1).unsqueeze(1)
    return torch.cat([row0, row1], dim=1)


def apply_stn(
    slice_img: torch.Tensor,
    tx: torch.Tensor,
    ty: torch.Tensor,
    mode: str = "nearest",
) -> torch.Tensor:
    theta = make_translation_matrix(tx, ty)
    grid = F.affine_grid(theta, slice_img.size(), align_corners=False)
    return F.grid_sample(
        slice_img,
        grid,
        mode=mode,
        padding_mode="zeros",
        align_corners=False,
    )


class EncoderStage3d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, downsample_xy: bool):
        super().__init__()
        stride = (1, 2, 2) if downsample_xy else (1, 1, 1)
        self.block = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            _norm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(out_channels),
        )
        self.block.apply(_init_conv)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class DecoderStage3d(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int):
        super().__init__()
        self.merge = nn.Sequential(
            nn.Conv3d(in_channels + skip_channels, out_channels, kernel_size=1, bias=False),
            _norm3d(out_channels),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(out_channels),
        )
        self.merge.apply(_init_conv)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-3:], mode="trilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.merge(x)


class CrossAttentionFusion3D(nn.Module):
    def __init__(self, channels: int, attn_channels: int | None = None, token_hw: tuple[int, int] = (4, 4)):
        super().__init__()
        attn_channels = attn_channels or max(16, channels // 2)
        self.token_hw = token_hw
        self.query_proj = nn.Conv3d(channels, attn_channels, kernel_size=1, bias=False)
        self.key_proj = nn.Conv3d(channels, attn_channels, kernel_size=1, bias=False)
        self.value_proj = nn.Conv3d(channels, attn_channels, kernel_size=1, bias=False)
        self.out_proj = nn.Sequential(
            nn.Conv3d(attn_channels, channels, kernel_size=1, bias=False),
            _norm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.concat_fuse = nn.Sequential(
            nn.Conv3d(channels * 3, channels, kernel_size=1, bias=False),
            _norm3d(channels),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(channels),
        )
        _init_conv(self.query_proj)
        _init_conv(self.key_proj)
        _init_conv(self.value_proj)
        self.out_proj.apply(_init_conv)
        self.concat_fuse.apply(_init_conv)
        self.scale = math.sqrt(float(attn_channels))

    def forward(self, seg_feat: torch.Tensor, motion_feat: torch.Tensor) -> dict[str, torch.Tensor]:
        batch_size, channels, depth, height, width = seg_feat.shape
        pooled_seg = F.adaptive_avg_pool3d(seg_feat, (depth, self.token_hw[0], self.token_hw[1]))
        pooled_motion = F.adaptive_avg_pool3d(motion_feat, (depth, self.token_hw[0], self.token_hw[1]))
        query = self.query_proj(pooled_seg).flatten(2).transpose(1, 2)
        key = self.key_proj(pooled_motion).flatten(2)
        value = self.value_proj(pooled_motion).flatten(2).transpose(1, 2)
        attention_matrix = torch.matmul(query, key) / max(self.scale, 1.0)
        attention_matrix = torch.softmax(attention_matrix, dim=-1)
        attention_value = torch.matmul(attention_matrix, value).transpose(1, 2).reshape(
            batch_size, -1, depth, self.token_hw[0], self.token_hw[1]
        )
        attention_value = F.interpolate(attention_value, size=(depth, height, width), mode="trilinear", align_corners=False)
        attention_product = self.out_proj(attention_value)
        concat_feature = torch.cat([seg_feat, motion_feat, attention_product], dim=1)
        fused_feature = self.concat_fuse(concat_feature)
        return {
            "query": query,
            "key": key,
            "value": value,
            "attention_matrix": attention_matrix,
            "attention_product": attention_product,
            "concat_feature": concat_feature,
            "fused_feature": fused_feature,
        }


class DualInteractionEncoder3D(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: list[int], output_num_motion: int):
        super().__init__()
        self.seg_stages = nn.ModuleList()
        self.motion_stages = nn.ModuleList()
        self.interactions = nn.ModuleList()
        self.seg_updates = nn.ModuleList()
        self.motion_updates = nn.ModuleList()

        prev_seg = in_channels
        prev_motion = in_channels
        for idx, channels in enumerate(hidden_channels):
            downsample_xy = idx < len(hidden_channels) - 1
            self.seg_stages.append(EncoderStage3d(prev_seg, channels, downsample_xy=downsample_xy))
            self.motion_stages.append(EncoderStage3d(prev_motion, channels, downsample_xy=downsample_xy))
            self.interactions.append(CrossAttentionFusion3D(channels))
            self.seg_updates.append(
                nn.Sequential(
                    nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
                    _norm3d(channels),
                    nn.LeakyReLU(0.1, inplace=True),
                    Residual3d(channels),
                )
            )
            self.motion_updates.append(
                nn.Sequential(
                    nn.Conv3d(channels * 2, channels, kernel_size=1, bias=False),
                    _norm3d(channels),
                    nn.LeakyReLU(0.1, inplace=True),
                    Residual3d(channels),
                )
            )
            self.seg_updates[-1].apply(_init_conv)
            self.motion_updates[-1].apply(_init_conv)
            prev_seg = channels
            prev_motion = channels

        context_channels = hidden_channels[-1]
        self.scale_aligners = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(channels, context_channels, kernel_size=1, bias=False),
                    _norm3d(context_channels),
                    nn.LeakyReLU(0.1, inplace=True),
                )
                for channels in hidden_channels
            ]
        )
        for aligner in self.scale_aligners:
            aligner.apply(_init_conv)

        self.motion_context = nn.Sequential(
            nn.Linear(context_channels * len(hidden_channels), max(context_channels, 64)),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(max(context_channels, 64), max(context_channels, 64)),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.motion_head = nn.Sequential(
            nn.Linear(max(context_channels, 64), max(context_channels, 64)),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Linear(max(context_channels, 64), output_num_motion),
        )
        for module in list(self.motion_context) + list(self.motion_head):
            if isinstance(module, nn.Linear):
                init.orthogonal_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, image: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
        seg_x = image
        motion_x = image
        seg_scales: list[torch.Tensor] = []
        motion_scales: list[torch.Tensor] = []
        fused_scales: list[torch.Tensor] = []
        concat_scales: list[torch.Tensor] = []
        attention_products: list[torch.Tensor] = []
        attention_matrices: list[torch.Tensor] = []
        queries: list[torch.Tensor] = []
        keys: list[torch.Tensor] = []
        values: list[torch.Tensor] = []

        for seg_stage, motion_stage, interaction, seg_update, motion_update in zip(
            self.seg_stages,
            self.motion_stages,
            self.interactions,
            self.seg_updates,
            self.motion_updates,
        ):
            seg_raw = seg_stage(seg_x)
            motion_raw = motion_stage(motion_x)
            interaction_outputs = interaction(seg_raw, motion_raw)
            fused_feature = interaction_outputs["fused_feature"]

            seg_x = seg_update(torch.cat([seg_raw, fused_feature], dim=1))
            motion_x = motion_update(torch.cat([motion_raw, fused_feature], dim=1))

            seg_scales.append(seg_x)
            motion_scales.append(motion_x)
            fused_scales.append(fused_feature)
            concat_scales.append(interaction_outputs["concat_feature"])
            attention_products.append(interaction_outputs["attention_product"])
            attention_matrices.append(interaction_outputs["attention_matrix"])
            queries.append(interaction_outputs["query"])
            keys.append(interaction_outputs["key"])
            values.append(interaction_outputs["value"])

        target_dhw = fused_scales[-1].shape[-3:]
        pooled_scales = []
        aligned_fused_scales = []
        for fused_scale, aligner in zip(fused_scales, self.scale_aligners):
            aligned = aligner(fused_scale)
            if aligned.shape[-3:] != target_dhw:
                aligned = F.interpolate(aligned, size=target_dhw, mode="trilinear", align_corners=False)
            aligned_fused_scales.append(aligned)
            pooled_scales.append(aligned.mean(dim=(-2, -1)).transpose(1, 2))

        motion_context = self.motion_context(torch.cat(pooled_scales, dim=-1))
        motion = self.motion_head(motion_context)
        return motion, {
            "seg_scales": seg_scales,
            "motion_scales": motion_scales,
            "fused_scales": fused_scales,
            "aligned_fused_scales": aligned_fused_scales,
            "concat_scales": concat_scales,
            "attention_products": attention_products,
            "attention_matrices": attention_matrices,
            "queries": queries,
            "keys": keys,
            "values": values,
            "motion_context": motion_context,
        }

    def forward_segmentation(self, image: torch.Tensor) -> dict[str, Any]:
        seg_x = image
        seg_scales: list[torch.Tensor] = []
        for seg_stage in self.seg_stages:
            seg_x = seg_stage(seg_x)
            seg_scales.append(seg_x)
        return {"seg_scales": seg_scales}


class SegmentationDecoder3D(nn.Module):
    def __init__(self, hidden_channels: list[int], out_channels: int):
        super().__init__()
        bottleneck_channels = hidden_channels[-1]
        self.bottleneck = nn.Sequential(
            nn.Conv3d(bottleneck_channels, bottleneck_channels, kernel_size=3, padding=1, bias=False),
            _norm3d(bottleneck_channels),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(bottleneck_channels),
        )
        self.bottleneck.apply(_init_conv)

        skip_channels = list(reversed(hidden_channels[:-1]))
        decoder_in = bottleneck_channels
        self.decoder = nn.ModuleList()
        for skip_ch in skip_channels:
            self.decoder.append(DecoderStage3d(decoder_in, skip_ch, skip_ch))
            decoder_in = skip_ch
        self.seg_head = nn.Conv3d(decoder_in, out_channels, kernel_size=1)
        self.slice_refine_head = nn.Sequential(
            nn.Conv2d(decoder_in, decoder_in, kernel_size=3, padding=1, bias=False),
            _norm2d(decoder_in),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(decoder_in, out_channels, kernel_size=1),
        )
        _init_conv(self.seg_head)
        self.slice_refine_head.apply(_init_conv)

    def forward(self, seg_scales: list[torch.Tensor], output_shape: tuple[int, int, int]) -> torch.Tensor:
        x = self.bottleneck(seg_scales[-1])
        for stage, skip in zip(self.decoder, reversed(seg_scales[:-1])):
            x = stage(x, skip)
        if x.shape[-3:] != output_shape:
            x = F.interpolate(x, size=output_shape, mode="trilinear", align_corners=False)
        logits_3d = self.seg_head(x)
        batch_size, channels, depth, height, width = x.shape
        slice_features = x.permute(0, 2, 1, 3, 4).reshape(batch_size * depth, channels, height, width)
        slice_logits = self.slice_refine_head(slice_features)
        slice_logits = slice_logits.reshape(batch_size, depth, -1, height, width).permute(0, 2, 1, 3, 4)
        return logits_3d + slice_logits


class EDSRSegSR(nn.Module):
    """
    Reference-style SR block:
      1. input is slice-as-channel one-hot segmentation, shape [B, S*C, 1, H, W]
      2. upsample only along depth
      3. residual body + final class logits
    """

    def __init__(self, in_channels: int, feat_channels: int, out_channels: int, scale_factor: int = 5):
        super().__init__()
        self.scale_factor = scale_factor
        self.head = nn.Sequential(
            nn.Conv3d(in_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            _norm3d(feat_channels),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.body = nn.ModuleList([Residual3d(feat_channels) for _ in range(5)])
        self.last_conv = nn.Sequential(
            nn.Conv3d(feat_channels, feat_channels, kernel_size=3, padding=1, bias=False),
            _norm3d(feat_channels),
        )
        self.tail = nn.Conv3d(feat_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.head.apply(_init_conv)
        for block in self.body:
            block.apply(_init_conv)
        self.last_conv.apply(_init_conv)
        _init_conv(self.tail)

    def forward(self, x: torch.Tensor, target_depth: int | None = None) -> torch.Tensor:
        stem = self.head(x)
        feat = stem
        for block in self.body:
            feat = block(feat)
        feat = self.last_conv(feat) + stem
        if target_depth is None:
            feat = F.interpolate(feat, scale_factor=(self.scale_factor, 1, 1), mode="nearest")
        else:
            feat = F.interpolate(feat, size=(target_depth, feat.shape[-2], feat.shape[-1]), mode="nearest")
        return self.tail(feat)


class SliceAwareMotionEncoder(nn.Module):
    """Slice-aware MC encoder that preserves z/slice order and predicts per-slice tx/ty."""

    def __init__(
        self,
        in_channels: int,
        seg_feature_channels: int,
        hidden_channels: list[int],
        output_num: int,
        nb_class: int,
        seg_channel_start: int = 0,
    ):
        super().__init__()
        self.nb_class = int(nb_class)
        self.seg_channel_start = int(seg_channel_start)
        self.stages = nn.ModuleList()
        prev_ch = in_channels
        for idx, channels in enumerate(hidden_channels):
            self.stages.append(EncoderStage3d(prev_ch, channels, downsample_xy=idx > 0))
            prev_ch = channels

        context_ch = hidden_channels[-1]
        self.seg_feature_proj = nn.Sequential(
            nn.Conv3d(seg_feature_channels, context_ch, kernel_size=1, bias=False),
            _norm3d(context_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.fuse = nn.Sequential(
            nn.Conv3d(context_ch * 2, context_ch, kernel_size=1, bias=False),
            _norm3d(context_ch),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(context_ch),
        )
        self.slice_context = nn.Sequential(
            nn.Conv1d(context_ch, context_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(context_ch), context_ch),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv1d(context_ch, context_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_num_groups(context_ch), context_ch),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.motion_head_pool_size = (12, 2, 2)
        pooled_features = context_ch * self.motion_head_pool_size[0] * self.motion_head_pool_size[1] * self.motion_head_pool_size[2]
        self.slice_motion_heads = nn.ModuleList(
            [RefFullyConnect(in_features=pooled_features, output_num=output_num, hidden=64, dropout=0.35) for _ in range(12)]
        )
        self.motion_range = 0.15
        self.seed_range = 0.25

        self.seg_feature_proj.apply(_init_conv)
        self.fuse.apply(_init_conv)
        self.slice_context.apply(_init_conv)
        for head in self.slice_motion_heads:
            final_layer = head.net[-1]
            nn.init.zeros_(final_layer.weight)
            if final_layer.bias is not None:
                nn.init.zeros_(final_layer.bias)

    @staticmethod
    def _centroid_motion_seed(x: torch.Tensor, nb_class: int, seg_channel_start: int = 0) -> torch.Tensor:
        """Estimate a nonzero slice-wise translation seed from foreground centroids.

        The synthetic corruption is an in-plane slice translation. If a slice is
        shifted right/down, its foreground centroid also moves right/down. STN
        uses the same positive normalized tx/ty to move content back left/up, so
        centroid residuals are a useful correction seed. The network predicts a
        learned residual on top of this seed instead of having to escape the
        all-zero motion solution from scratch.
        """
        batch_size, _, depth, height, width = x.shape
        seg_prob = x[:, seg_channel_start : seg_channel_start + nb_class].clamp_min(0.0)
        foreground = seg_prob[:, 1:].sum(dim=1).clamp(0.0, 1.0)  # [B,S,H,W]
        weight = foreground

        valid = (foreground.sum(dim=(-2, -1), keepdim=True) > 4.0).float()
        yy = torch.linspace(-1.0, 1.0, height, device=x.device, dtype=x.dtype).view(1, 1, height, 1)
        xx = torch.linspace(-1.0, 1.0, width, device=x.device, dtype=x.dtype).view(1, 1, 1, width)
        mass = weight.sum(dim=(-2, -1)).clamp_min(1e-6)
        cx = (weight * xx).sum(dim=(-2, -1)) / mass
        cy = (weight * yy).sum(dim=(-2, -1)) / mass
        centers = torch.stack([cx, cy], dim=1)  # [B,2,S]

        valid_1d = valid.squeeze(-1).squeeze(-1).unsqueeze(1)  # [B,1,S]
        centers = centers * valid_1d
        kernel_size = 5 if depth >= 5 else (3 if depth >= 3 else 1)
        if kernel_size > 1:
            pad = kernel_size // 2
            smooth_num = F.avg_pool1d(
                F.pad(centers, (pad, pad), mode="replicate"),
                kernel_size=kernel_size,
                stride=1,
            )
            smooth_den = F.avg_pool1d(
                F.pad(valid_1d, (pad, pad), mode="replicate"),
                kernel_size=kernel_size,
                stride=1,
            ).clamp_min(1e-6)
            smooth = smooth_num / smooth_den
        else:
            smooth = centers

        seed = (centers - smooth).transpose(1, 2).contiguous()  # [B,S,2]
        seed = seed * valid.squeeze(-1).squeeze(-1).unsqueeze(-1)
        return seed

    def forward(self, x: torch.Tensor, seg_feature: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        motion_seed = self._centroid_motion_seed(
            x,
            nb_class=self.nb_class,
            seg_channel_start=self.seg_channel_start,
        )
        h = x
        for stage in self.stages:
            h = stage(h)
        seg_ctx = F.interpolate(seg_feature, size=h.shape[-3:], mode="trilinear", align_corners=False)
        seg_ctx = self.seg_feature_proj(seg_ctx)
        fused = self.fuse(torch.cat([h, seg_ctx], dim=1))
        # Chen-style per-slice heads with a small 2x2 spatial token grid. This
        # keeps enough layout information for motion while avoiding the large
        # 4x4 flatten that overfit the training patients.
        flat_context = F.adaptive_avg_pool3d(fused, self.motion_head_pool_size).flatten(1)
        residuals = []
        for slice_idx in range(fused.shape[2]):
            if slice_idx < len(self.slice_motion_heads):
                residuals.append(self.slice_motion_heads[slice_idx](flat_context).unsqueeze(1))
            else:
                residuals.append(self.slice_motion_heads[-1](flat_context).unsqueeze(1))
        residual = self.motion_range * torch.tanh(torch.cat(residuals, dim=1))
        seed = self.seed_range * torch.tanh(motion_seed / max(self.seed_range, 1e-6))
        motion = (seed + residual).clamp(-0.35, 0.35)
        return motion, fused


class ChenStyleMotionEncoder(nn.Module):
    """Chen-style full-stage MC encoder with per-slice dense motion heads."""

    def __init__(
        self,
        in_channels: int,
        nb_class: int,
        output_num: int,
        seg_feature_channels: int,
        seg_channel_start: int = 2,
    ):
        super().__init__()
        self.nb_class = int(nb_class)
        self.seg_channel_start = int(seg_channel_start)
        self.output_num = int(output_num)
        self.stem = RefConvBnRelu(in_channels, 8, (3, 3, 3), batchnorm=True, activation=True)
        self.blocks = nn.ModuleList(
            [
                RefResBlock(8, 32),
                RefResBlock(32, 64),
                RefResBlock(64, 128),
                RefResBlock(128, 256),
            ]
        )
        self.pool = nn.MaxPool3d(kernel_size=(1, 2, 2), stride=(1, 2, 2))
        self.reduce = RefConvBnRelu(256, 16, (1, 1, 1), batchnorm=False, activation=False)
        self.seg_feature_proj = nn.Sequential(
            nn.Conv3d(seg_feature_channels, 16, kernel_size=1, bias=False),
            _norm3d(16),
            nn.LeakyReLU(0.1, inplace=True),
        )
        self.seg_feature_gate = nn.Parameter(torch.tensor(0.10, dtype=torch.float32))
        self.dropout = nn.Dropout(p=0.35)
        self.motion_head_pool_size = (12, 16, 16)
        pooled_features = 16 * self.motion_head_pool_size[0] * self.motion_head_pool_size[1] * self.motion_head_pool_size[2]
        self.slice_motion_heads = nn.ModuleList(
            [RefFullyConnect(in_features=pooled_features, output_num=output_num, hidden=64, dropout=0.35) for _ in range(12)]
        )
        self.motion_range = 0.15
        self.seed_range = 0.25
        for head in self.slice_motion_heads:
            final_layer = head.net[-1]
            nn.init.zeros_(final_layer.weight)
            if final_layer.bias is not None:
                nn.init.zeros_(final_layer.bias)
        self.seg_feature_proj.apply(_init_conv)

    def forward(self, x: torch.Tensor, seg_feature: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        motion_seed = SliceAwareMotionEncoder._centroid_motion_seed(
            x,
            nb_class=self.nb_class,
            seg_channel_start=self.seg_channel_start,
        )
        h = self.stem(x)
        for idx, block in enumerate(self.blocks):
            h = block(h)
            if idx < len(self.blocks) - 1:
                h = self.pool(h)
        h = self.reduce(h)
        if seg_feature is not None:
            seg_ctx = F.interpolate(seg_feature, size=h.shape[-3:], mode="trilinear", align_corners=False)
            seg_ctx = self.seg_feature_proj(seg_ctx)
            h = h + self.seg_feature_gate.clamp(0.0, 0.5) * seg_ctx
        flat_context = F.adaptive_avg_pool3d(h, self.motion_head_pool_size).flatten(1)
        flat_context = self.dropout(flat_context)
        residuals = []
        for slice_idx in range(h.shape[2]):
            head = self.slice_motion_heads[slice_idx] if slice_idx < len(self.slice_motion_heads) else self.slice_motion_heads[-1]
            residuals.append(head(flat_context).unsqueeze(1))
        residual = self.motion_range * torch.tanh(torch.cat(residuals, dim=1))
        seed = self.seed_range * torch.tanh(motion_seed / max(self.seed_range, 1e-6))
        motion = (seed + residual).clamp(-0.35, 0.35)
        return motion, h


class ReferenceFullPipeline(nn.Module):
    """
    Reference-style full-stage pipeline:
      motion-corrupted image + LR seg + frozen seg encoder context -> motion/MC;
      corrected LR image + weak MC seg prior -> image-guided SR -> HR probs.
    The frozen seg encoder context is deliberately used only before MC, not as
    an EDSR input, to avoid letting seg-stage feature mistakes dominate HR.
    """

    def __init__(
        self,
        nb_class: int,
        final_hr_img_dim: tuple[int, int, int],
        nb_filters_motion: list[int],
        output_num_motion: int = 2,
        nb_filters_super_res: int = 128,
        n_slices: int = 12,
    ):
        super().__init__()
        self.nb_class = nb_class
        self.final_hr_img_dim = final_hr_img_dim
        self.n_slices = n_slices
        self.output_num = output_num_motion

        # MC sees corrupted LR image, a scalar foreground map, and the 4-class
        # corrupted LR seg. The foreground channel keeps Chen's compact
        # geometry cue while preserving the experiment's nb_class=4 labels.
        mc_in_channels = 2 + nb_class
        self.mc_use_seg_feature = True
        self.motion_encoder = ChenStyleMotionEncoder(
            in_channels=mc_in_channels,
            nb_class=nb_class,
            output_num=output_num_motion,
            seg_feature_channels=nb_filters_motion[-1],
            seg_channel_start=2,
        )
        self.mc_refine_body = nn.Sequential(
            nn.Conv3d(nb_class + 1, max(nb_filters_motion[0], 32), kernel_size=3, padding=1, bias=False),
            _norm3d(max(nb_filters_motion[0], 32)),
            nn.LeakyReLU(0.1, inplace=True),
            Residual3d(max(nb_filters_motion[0], 32)),
        )
        self.mc_refine_final = nn.Conv3d(max(nb_filters_motion[0], 32), nb_class, kernel_size=3, padding=1)
        self.mc_refine_body.apply(_init_conv)
        nn.init.zeros_(self.mc_refine_final.weight)
        nn.init.zeros_(self.mc_refine_final.bias)
        self.mc_refine_scale = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

        self.sr_seg_scale = 0.20
        self.sr_prior_logit_scale = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        sr_img_ch = max(nb_filters_super_res // 2, 8)
        sr_seg_ch = nb_filters_super_res - sr_img_ch
        self.sr_image_stem = RefConvBnRelu(2, sr_img_ch, (3, 3, 3), batchnorm=False, activation=True)
        self.sr_seg_stem = RefConvBnRelu(nb_class, sr_seg_ch, (3, 3, 3), batchnorm=False, activation=True)
        self.sr_fuse = RefConvBnRelu(nb_filters_super_res, nb_filters_super_res, (3, 3, 3), batchnorm=False, activation=True)
        self.sr_fusion_gate = nn.Conv3d(nb_filters_super_res, nb_filters_super_res, kernel_size=1, bias=True)
        nn.init.zeros_(self.sr_fusion_gate.weight)
        nn.init.zeros_(self.sr_fusion_gate.bias)
        self.sr_res = nn.ModuleList(
            [SRResidualAttentionBlock3d(nb_filters_super_res, res_scale=0.1) for _ in range(12)]
        )
        self.sr_last_conv = RefConvBnRelu(nb_filters_super_res, nb_filters_super_res, (3, 3, 3), batchnorm=False, activation=False)
        self.sr_final_conv = nn.Conv3d(nb_filters_super_res, nb_class, kernel_size=3, padding=1, bias=False)
        init.orthogonal_(self.sr_final_conv.weight)

    def forward(
        self,
        seg: torch.Tensor,
        image: torch.Tensor,
        seg_feature: torch.Tensor,
        run_super_resolution: bool = True,
        force_identity_motion: bool = False,
        forced_motion: torch.Tensor | None = None,
        disable_mc_refine: bool = False,
        detach_mc_for_sr: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
        """
        seg   : [B, H, W, S, 1] motion-corrupted LR labels.
        image : [B, H, W, S] motion-corrupted LR image.
        returns:
          motion      : [B, S, 2]
          lr_stack    : [B, S, H, W] aligned LR hard labels
          final_hr    : [B, C, H, W, D_hr] image-guided HR logits
          mc_image    : [B, S, H, W] aligned LR image stack
        """
        seg_labels = seg.squeeze(-1).permute(0, 3, 1, 2).long().clamp(0, self.nb_class - 1)
        seg_onehot = F.one_hot(seg_labels, num_classes=self.nb_class).permute(0, 4, 1, 2, 3).float()
        image_volume = image.permute(0, 3, 1, 2).unsqueeze(1).float()

        if force_identity_motion:
            batch_size = image.shape[0]
            combined_results = image.new_zeros((batch_size, self.n_slices, self.output_num))
            mc_probabilities = seg_onehot
            mc_image_stack = image.permute(0, 3, 1, 2).float()
        else:
            if forced_motion is None:
                foreground = seg_onehot[:, 1:].sum(dim=1, keepdim=True).clamp(0.0, 1.0)
                joint_input = torch.cat([image_volume, foreground, seg_onehot], dim=1)
                seg_feature_for_mc = seg_feature
                if not self.mc_use_seg_feature:
                    seg_feature_for_mc = torch.zeros_like(seg_feature)
                combined_results, _ = self.motion_encoder(joint_input, seg_feature_for_mc)  # [B,S,2]
            else:
                combined_results = forced_motion.to(device=image.device, dtype=image.dtype)

            aligned_probabilities = []
            aligned_images = []
            input_onehot = seg_onehot.permute(0, 2, 1, 3, 4).contiguous()
            image_slices = image.permute(0, 3, 1, 2).float()
            for s in range(self.n_slices):
                tx = combined_results[:, s, 0:1]
                ty = combined_results[:, s, 1:2]
                slice_prob = apply_stn(input_onehot[:, s], tx, ty, mode="nearest")
                slice_image = apply_stn(image_slices[:, s : s + 1], tx, ty, mode="bilinear")
                probability_sum = slice_prob.sum(dim=1, keepdim=True)
                normalized = slice_prob / probability_sum.clamp_min(1e-6)
                background = torch.zeros_like(normalized)
                background[:, 0:1] = 1.0
                slice_prob = torch.where(probability_sum > 1e-6, normalized, background)
                aligned_probabilities.append(slice_prob.unsqueeze(2))
                aligned_images.append(slice_image)

            mc_probabilities = torch.cat(aligned_probabilities, dim=2)  # [B,C,S,H,W]
            mc_image_stack = torch.cat(aligned_images, dim=1)  # [B,S,H,W]
            if not disable_mc_refine:
                refine_input = torch.cat([mc_probabilities, mc_image_stack.unsqueeze(1)], dim=1)
                refine_delta = self.mc_refine_final(self.mc_refine_body(refine_input))
                refine_scale = self.mc_refine_scale.clamp(0.0, 0.15)
                mc_logits = torch.log(mc_probabilities.clamp_min(1e-4)) + refine_scale * refine_delta
                mc_probabilities = torch.softmax(mc_logits, dim=1)
        lr_stack = torch.argmax(mc_probabilities, dim=1)  # [B,S,H,W]
        if not run_super_resolution:
            return combined_results, lr_stack, None, mc_probabilities, mc_image_stack

        # Feed SR with soft MC probabilities, not argmax labels. Hard argmax
        # cuts off HR gradients from the MC path and throws away boundary
        # uncertainty, which is exactly where the SR target needs information.
        if detach_mc_for_sr:
            mc_probabilities = mc_probabilities.detach()
            mc_image_stack = mc_image_stack.detach()
        sr_probabilities = mc_probabilities.float()

        batch_size, _, _, height, width = sr_probabilities.shape
        seg_prior = sr_probabilities * self.sr_seg_scale  # [B,C,S,H,W]
        image_prior = mc_image_stack.unsqueeze(1)  # [B,1,S,H,W]
        image_mean = image_prior.mean(dim=(2, 3, 4), keepdim=True)
        image_std = image_prior.std(dim=(2, 3, 4), keepdim=True).clamp_min(1e-6)
        image_prior = (image_prior - image_mean) / image_std

        target_depth = int(self.final_hr_img_dim[2])
        prior_up = F.interpolate(
            sr_probabilities.float(),
            size=(target_depth, height, width),
            mode="trilinear",
            align_corners=False,
        )
        prior_up = prior_up / prior_up.sum(dim=1, keepdim=True).clamp_min(1e-6)
        prior_logits = torch.log(prior_up.clamp_min(1e-4))
        image_up = F.interpolate(
            image_prior.float(),
            size=(target_depth, height, width),
            mode="trilinear",
            align_corners=False,
        )
        seg_up = F.interpolate(
            seg_prior.float(),
            size=(target_depth, height, width),
            mode="trilinear",
            align_corners=False,
        )
        z_coord = torch.linspace(
            -1.0,
            1.0,
            steps=target_depth,
            device=image_up.device,
            dtype=image_up.dtype,
        ).view(1, 1, target_depth, 1, 1)
        z_coord = z_coord.expand(batch_size, 1, target_depth, height, width)
        image_context = torch.cat([image_up, z_coord], dim=1)
        image_feat = self.sr_image_stem(image_context)
        seg_feat = self.sr_seg_stem(seg_up)
        e0 = self.sr_fuse(torch.cat([image_feat, seg_feat], dim=1))
        fusion_gate = torch.sigmoid(self.sr_fusion_gate(e0))
        e0 = e0 * (1.0 + 0.2 * (fusion_gate - 0.5))
        e = e0
        for res in self.sr_res:
            e = res(e)
        e_last = self.sr_last_conv(e)
        e_add = e_last + e0
        feat = self.sr_final_conv(e_add)  # [B,C,D_hr,H,W]
        prior_scale = self.sr_prior_logit_scale.clamp(0.0, 0.75)
        feat = feat + prior_scale * prior_logits
        final_hr_logits = feat.permute(0, 1, 3, 4, 2).contiguous()
        return combined_results, lr_stack, final_hr_logits, mc_probabilities, mc_image_stack


def _prepare_legacy_input(x: torch.Tensor) -> dict[str, Any]:
    seg = x.squeeze(-1).contiguous()
    return {
        "sax": {
            "lr_image": seg.float(),
            "lr_seg": seg.long(),
            "hr_image": None,
            "hr_seg": None,
        },
        "motion": None,
        "ed_seg": None,
        "es_seg": None,
        "meta": {},
        "_legacy": True,
    }


def _as_batched_tensor(x: torch.Tensor | None, dtype: torch.dtype | None = None) -> torch.Tensor | None:
    if x is None:
        return None
    if x.dim() == 2:
        x = x.unsqueeze(0)
    if x.dim() == 3:
        x = x.unsqueeze(0)
    if dtype is not None:
        x = x.to(dtype=dtype)
    return x


class MainModel(nn.Module):
    def __init__(
        self,
        nb_class: int,
        final_hr_img_dim: tuple[int, int, int],
        nb_filters_motion: list[int],
        output_num_motion: int = 2,
        nb_filters_super_res: int = 64,
        n_slices: int = 12,
    ):
        super().__init__()
        self.nb_class = nb_class
        self.final_hr_img_dim = final_hr_img_dim
        self.n_slices = n_slices
        self.output_num_motion = output_num_motion
        self.training_stage = "seg"

        self.dual_encoder = DualInteractionEncoder3D(1, nb_filters_motion, output_num_motion=output_num_motion)
        self.segmentation_decoder = SegmentationDecoder3D(nb_filters_motion, out_channels=nb_class)
        self.reference_full = ReferenceFullPipeline(
            nb_class=nb_class,
            final_hr_img_dim=final_hr_img_dim,
            nb_filters_motion=nb_filters_motion,
            output_num_motion=output_num_motion,
            nb_filters_super_res=nb_filters_super_res,
            n_slices=n_slices,
        )
        self.freeze_mc_for_sr = False
        self.set_stage("seg")

    def set_stage(self, stage: str):
        if stage not in {"seg", "full", "image"}:
            raise ValueError("stage must be 'seg', 'full', or 'image'")
        self.training_stage = stage
        seg_trainable = stage == "seg"
        full_trainable = stage in {"full", "image"}

        # Segmentation-only warmup: train only the segmentation backbone.
        for parameter in self.dual_encoder.seg_stages.parameters():
            parameter.requires_grad = seg_trainable
        for parameter in self.segmentation_decoder.parameters():
            parameter.requires_grad = seg_trainable

        # Legacy motion/full modules remain frozen; reference_full owns the full-stage behavior now.
        for module in (
            self.dual_encoder.motion_stages,
            self.dual_encoder.interactions,
            self.dual_encoder.seg_updates,
            self.dual_encoder.motion_updates,
            self.dual_encoder.scale_aligners,
            self.dual_encoder.motion_context,
            self.dual_encoder.motion_head,
        ):
            for parameter in module.parameters():
                parameter.requires_grad = False

        for parameter in self.reference_full.parameters():
            parameter.requires_grad = full_trainable
        if full_trainable and bool(getattr(self, "freeze_mc_for_sr", False)):
            for module in (
                self.reference_full.motion_encoder,
                self.reference_full.mc_refine_body,
                self.reference_full.mc_refine_final,
            ):
                for parameter in module.parameters():
                    parameter.requires_grad = False
            self.reference_full.mc_refine_scale.requires_grad = False

    @staticmethod
    def _make_polar_grid(batch_size: int, height: int, width: int, depth: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        yy, xx = torch.meshgrid(
            torch.linspace(-1.0, 1.0, height, device=device),
            torch.linspace(-1.0, 1.0, width, device=device),
            indexing="ij",
        )
        radius = torch.sqrt(xx.square() + yy.square()).clamp(0.0, 1.5)
        theta = torch.atan2(yy, xx) / math.pi
        radius = radius.unsqueeze(0).unsqueeze(0).unsqueeze(2).expand(batch_size, 1, depth, height, width)
        theta = theta.unsqueeze(0).unsqueeze(0).unsqueeze(2).expand(batch_size, 1, depth, height, width)
        return radius, theta

    @staticmethod
    def _warp_stack(stack: torch.Tensor, motion: torch.Tensor, mode: str) -> torch.Tensor:
        batch_size, channels, depth, _, _ = stack.shape
        warped_slices = []
        for slice_idx in range(depth):
            current = stack[:, :, slice_idx]
            theta = torch.zeros(batch_size, 2, 3, device=stack.device, dtype=stack.dtype)
            theta[:, 0, 0] = 1.0
            theta[:, 1, 1] = 1.0
            theta[:, 0, 2] = motion[:, slice_idx, 0]
            theta[:, 1, 2] = motion[:, slice_idx, 1]
            grid = F.affine_grid(theta, current.size(), align_corners=False)
            warped = F.grid_sample(current, grid, mode=mode, padding_mode="zeros", align_corners=False)
            warped_slices.append(warped.unsqueeze(2))
        return torch.cat(warped_slices, dim=2)

    @staticmethod
    def _reslice_volume_affine(
        volume: torch.Tensor,
        source_affine: torch.Tensor,
        target_affine: torch.Tensor,
        target_shape: tuple[int, int, int],
        mode: str = "bilinear",
    ) -> torch.Tensor:
        target_h, target_w, target_d = target_shape
        batch_size, _, src_d, src_h, src_w = volume.shape
        if source_affine.dim() == 2:
            source_affine = source_affine.unsqueeze(0).expand(batch_size, -1, -1)
        if target_affine.dim() == 2:
            target_affine = target_affine.unsqueeze(0).expand(batch_size, -1, -1)

        z_coords = torch.linspace(0, target_d - 1, target_d, device=volume.device, dtype=volume.dtype)
        x_coords = torch.linspace(0, target_h - 1, target_h, device=volume.device, dtype=volume.dtype)
        y_coords = torch.linspace(0, target_w - 1, target_w, device=volume.device, dtype=volume.dtype)
        zz, xx, yy = torch.meshgrid(z_coords, x_coords, y_coords, indexing="ij")
        target_vox = torch.stack(
            [xx.reshape(-1), yy.reshape(-1), zz.reshape(-1), torch.ones_like(xx).reshape(-1)],
            dim=0,
        )

        grids = []
        for batch_idx in range(batch_size):
            src_aff = source_affine[batch_idx].to(dtype=volume.dtype, device=volume.device)
            tgt_aff = target_affine[batch_idx].to(dtype=volume.dtype, device=volume.device)
            src_vox = torch.linalg.inv(src_aff) @ (tgt_aff @ target_vox)
            grid_x = 2.0 * (src_vox[1] / max(src_w - 1, 1)) - 1.0
            grid_y = 2.0 * (src_vox[0] / max(src_h - 1, 1)) - 1.0
            grid_z = 2.0 * (src_vox[2] / max(src_d - 1, 1)) - 1.0
            grids.append(torch.stack([grid_x, grid_y, grid_z], dim=1).view(target_d, target_h, target_w, 3))
        sampling_grid = torch.stack(grids, dim=0)
        return F.grid_sample(volume, sampling_grid, mode=mode, padding_mode="zeros", align_corners=True)

    @staticmethod
    def _meta_affine(meta_entry: Any) -> torch.Tensor | None:
        if meta_entry is None:
            return None
        available = meta_entry.get("available")
        if available is not None:
            if isinstance(available, torch.Tensor):
                if float(available.max().item()) <= 0.0:
                    return None
            elif float(available) <= 0.0:
                return None
        affine = meta_entry.get("affine")
        if affine is None:
            return None
        if isinstance(affine, torch.Tensor):
            return affine.float()
        return torch.as_tensor(affine, dtype=torch.float32)

    @staticmethod
    def _pick_affine(*entries: Any) -> torch.Tensor | None:
        for entry in entries:
            affine = MainModel._meta_affine(entry)
            if affine is not None:
                return affine
        return None

    @staticmethod
    def _probabilities_to_logits(probabilities: torch.Tensor) -> torch.Tensor:
        probabilities = probabilities.clamp_min(1e-6)
        probabilities = probabilities / probabilities.sum(dim=1, keepdim=True).clamp_min(1e-6)
        return torch.log(probabilities)

    def _prepare_reference_sr_input(self, seg_indices: torch.Tensor) -> torch.Tensor:
        """
        Reference-style SR input:
            seg_indices : [B, D, H, W]
            output      : [B, D*C, 1, H, W]
        """
        onehot = F.one_hot(seg_indices.clamp(0, self.nb_class - 1).long(), num_classes=self.nb_class).float()
        # [B, D, H, W, C] -> [B, D, C, H, W]
        onehot = onehot.permute(0, 1, 4, 2, 3).contiguous()
        batch_size, depth, classes, height, width = onehot.shape
        return onehot.reshape(batch_size, depth * classes, height, width).unsqueeze(2)

    @staticmethod
    def _reslice_seg_logits(
        seg_logits: torch.Tensor,
        source_affine: torch.Tensor | None,
        target_affine: torch.Tensor | None,
        target_shape: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        if target_shape is None or source_affine is None or target_affine is None:
            return seg_logits
        return MainModel._reslice_volume_affine(seg_logits, source_affine, target_affine, target_shape, mode="bilinear")

    @staticmethod
    def _reslice_valid_mask(
        source_volume: torch.Tensor,
        source_affine: torch.Tensor | None,
        target_affine: torch.Tensor | None,
        target_shape: tuple[int, int, int] | None,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        if target_shape is None:
            return torch.ones_like(source_volume[:, :1])
        if source_affine is None or target_affine is None:
            batch_size = source_volume.shape[0]
            target_h, target_w, target_d = target_shape
            return torch.ones(
                (batch_size, 1, target_d, target_h, target_w),
                dtype=source_volume.dtype,
                device=source_volume.device,
            )

        occupancy = torch.ones_like(source_volume[:, :1], dtype=source_volume.dtype, device=source_volume.device)
        resliced = MainModel._reslice_volume_affine(
            occupancy,
            source_affine=source_affine,
            target_affine=target_affine,
            target_shape=target_shape,
            mode="bilinear",
        )
        return (resliced > threshold).to(dtype=source_volume.dtype)

    @staticmethod
    def _normalize_target_shape(target_tensor: torch.Tensor | None) -> tuple[int, int, int] | None:
        if target_tensor is None or not torch.is_tensor(target_tensor) or target_tensor.numel() <= 1:
            return None
        dims = tuple(int(dim) for dim in target_tensor.shape[1:])
        if len(dims) == 3:
            return dims
        if len(dims) == 2:
            return dims[0], dims[1], 1
        return None

    @staticmethod
    def _fallback_project_logits_to_lax_shape(
        seg_logits: torch.Tensor,
        target_shape: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        """Differentiable fallback when affine-based LAX reslicing has no overlap.

        External datasets such as HVSMR may provide LAX masks without a reliable
        affine relationship to the reconstructed HR SAX volume. In that case
        affine reslicing can sample completely outside the HR volume and produce
        all-zero logits/masks, so LAX loss cannot train anything. This fallback
        keeps the loss connected to the HR logits by resizing the HR logits to
        the LAX target plane shape.
        """
        if target_shape is None:
            return seg_logits
        target_h, target_w, target_d = target_shape
        return F.interpolate(
            seg_logits,
            size=(int(target_d), int(target_h), int(target_w)),
            mode="trilinear",
            align_corners=False,
        )

    @staticmethod
    def _project_decoder_logits_to_target_space(
        decoder_logits: torch.Tensor,
        hr_target: torch.Tensor | None,
        target_shape: tuple[int, int, int] | None,
    ) -> torch.Tensor:
        if target_shape is None:
            return decoder_logits

        target_h, target_w, target_d = target_shape
        if decoder_logits.shape[-3:] == (target_d, target_h, target_w):
            return decoder_logits

        return F.interpolate(
            decoder_logits,
            size=(target_d, target_h, target_w),
            mode="trilinear",
            align_corners=False,
        )

    def _prepare_multimodal_input(self, batch: dict[str, Any]) -> dict[str, Any]:
        sax = batch["sax"]
        lax = batch.get("lax", {})
        lr_image = _as_batched_tensor(sax["lr_image"], torch.float32)
        lr_image_clean = _as_batched_tensor(sax.get("lr_image_clean"), torch.float32)
        lr_seg = _as_batched_tensor(sax["lr_seg"], torch.long)
        lr_seg_clean = _as_batched_tensor(sax.get("lr_seg_clean"), torch.long)
        hr_image = _as_batched_tensor(sax.get("hr_image"), torch.float32)
        hr_seg = _as_batched_tensor(sax.get("hr_seg"), torch.long)
        motion_gt = batch.get("motion")
        if motion_gt is not None:
            if motion_gt.dim() == 2:
                motion_gt = motion_gt.unsqueeze(0)
            motion_gt = motion_gt.to(dtype=torch.float32)
        return {
            "lr_image": lr_image,
            "lr_image_clean": lr_image_clean,
            "lr_seg": lr_seg,
            "lr_seg_clean": lr_seg_clean,
            "hr_image": hr_image,
            "hr_seg": hr_seg,
            "lax": lax,
            "motion": motion_gt,
            "meta": batch.get("meta", {}),
            "source_dataset": batch.get("source_dataset", "unknown"),
        }

    def forward(self, x: torch.Tensor | dict[str, Any]):
        legacy_mode = isinstance(x, torch.Tensor)
        if legacy_mode:
            batch = _prepare_legacy_input(x)
            sax_batch = self._prepare_multimodal_input(batch)
            run_sr_requested = True
        else:
            sax_batch = self._prepare_multimodal_input(x)
            run_sr_requested = bool(x.get("run_super_resolution", True))
        use_clean_lr_for_full = bool(x.get("use_clean_lr_for_full", False)) if not legacy_mode else False
        force_identity_mc = bool(x.get("force_identity_mc", False)) if not legacy_mode else False
        force_oracle_mc = bool(x.get("force_oracle_mc", False)) if not legacy_mode else False
        disable_mc_refine = bool(x.get("disable_mc_refine", False)) if not legacy_mode else False
        run_lax_reslice = bool(x.get("run_lax", False)) if not legacy_mode else False

        lr_image = sax_batch["lr_image"]
        lr_seg_target = sax_batch["lr_seg"].clamp(0, self.nb_class - 1)
        lr_seg_clean_raw = sax_batch["lr_seg_clean"] if sax_batch["lr_seg_clean"] is not None else sax_batch["lr_seg"]
        lr_seg_clean_target = lr_seg_clean_raw.clamp(0, self.nb_class - 1)
        if use_clean_lr_for_full:
            reference_lr_image = sax_batch["lr_image_clean"] if sax_batch["lr_image_clean"] is not None else lr_image
            reference_lr_seg_target = lr_seg_clean_target
        else:
            reference_lr_image = lr_image
            reference_lr_seg_target = lr_seg_target
        batch_size, height, width, depth = lr_image.shape
        device = lr_image.device
        source_dataset = sax_batch.get("source_dataset", "unknown")
        if isinstance(source_dataset, (list, tuple)):
            source_names = [str(value).strip() for value in source_dataset]
        else:
            source_names = [str(source_dataset).strip()] * batch_size
        run_super_resolution = all(name.upper() == "WHS" for name in source_names) and run_sr_requested

        image_3d = lr_image.permute(0, 3, 1, 2).unsqueeze(1)
        if self.training_stage == "seg":
            encoder_features = self.dual_encoder.forward_segmentation(image_3d)
            seg_logits = self.segmentation_decoder(encoder_features["seg_scales"], output_shape=image_3d.shape[-3:])
            seg_probs = torch.softmax(seg_logits, dim=1)
            seg_indices = torch.argmax(seg_logits, dim=1)
            motion_pred = image_3d.new_zeros((batch_size, depth, self.output_num_motion))
            simulated_motion = motion_pred
            motion_field = image_3d.new_zeros((batch_size, self.output_num_motion, depth, height, width))
            mc_seg_probs = seg_probs
            mc_seg_logits = seg_logits
            hr_seg_decoder_logits = None
        else:
            self.dual_encoder.seg_stages.eval()
            self.segmentation_decoder.eval()
            with torch.no_grad():
                encoder_features = self.dual_encoder.forward_segmentation(image_3d)
                seg_logits = self.segmentation_decoder(
                    encoder_features["seg_scales"],
                    output_shape=image_3d.shape[-3:],
                )
            seg_input_ref = reference_lr_seg_target.unsqueeze(-1).float()  # [B, H, W, S, 1]
            motion_pred, mc_stack, hr_probs_ref, mc_seg_probs, mc_image_stack = self.reference_full(
                seg_input_ref,
                reference_lr_image,
                encoder_features["seg_scales"][-1],
                run_super_resolution=run_super_resolution,
                force_identity_motion=force_identity_mc,
                forced_motion=sax_batch["motion"] if force_oracle_mc else None,
                disable_mc_refine=disable_mc_refine,
                detach_mc_for_sr=bool(getattr(self, "freeze_mc_for_sr", False)),
            )
            simulated_motion = motion_pred.clone()
            motion_field = motion_pred.unsqueeze(-2).unsqueeze(-2).expand(-1, -1, height, width, -1)
            motion_field = motion_field.permute(0, 4, 1, 2, 3).contiguous()
            mc_seg_logits = self._probabilities_to_logits(mc_seg_probs)
            if hr_probs_ref is not None:
                hr_seg_decoder_logits = hr_probs_ref.permute(0, 1, 4, 2, 3).contiguous()
            else:
                target_depth = self.final_hr_img_dim[2]
                hr_seg_decoder_logits = image_3d.new_zeros(
                    (batch_size, self.nb_class, target_depth, height, width)
                )

        hr_target_shape = None
        if sax_batch["hr_seg"] is not None:
            hr_target_shape = tuple(int(dim) for dim in sax_batch["hr_seg"].shape[1:])
        elif sax_batch["hr_image"] is not None:
            hr_target_shape = tuple(int(dim) for dim in sax_batch["hr_image"].shape[1:])

        meta = sax_batch.get("meta", {})
        source_affine = self._pick_affine(meta.get("sax_lr_image"), meta.get("sax_lr_seg"))
        lax_batch = sax_batch.get("lax", {})
        if self.training_stage in {"full", "image"} and run_super_resolution:
            hr_affine = self._pick_affine(meta.get("sax_hr_seg"), meta.get("sax_hr_image"))
            hr_seg_logits = self._project_decoder_logits_to_target_space(
                hr_seg_decoder_logits,
                sax_batch["hr_seg"],
                hr_target_shape,
            )

            lax_outputs: dict[str, torch.Tensor] = {}
            lax_predictions: dict[str, torch.Tensor] = {}
            lax_valid_masks: dict[str, torch.Tensor] = {}
            if run_lax_reslice:
                lax_views = {
                    "two_chamber": ("lax_2ch_seg", "lax_2ch_image"),
                    "three_chamber": ("lax_3ch_seg", "lax_3ch_image"),
                    "four_chamber": ("lax_4ch_seg", "lax_4ch_image"),
                }
                for view_name, (seg_meta_key, image_meta_key) in lax_views.items():
                    view_target = lax_batch.get(view_name, {})
                    target_seg = view_target.get("seg")
                    target_shape = self._normalize_target_shape(target_seg)
                    target_affine = self._pick_affine(meta.get(seg_meta_key), meta.get(image_meta_key))
                    view_logits = self._reslice_seg_logits(
                        hr_seg_logits,
                        source_affine=hr_affine,
                        target_affine=target_affine,
                        target_shape=target_shape,
                    )
                    view_valid_mask = self._reslice_valid_mask(
                        hr_seg_logits,
                        source_affine=hr_affine,
                        target_affine=target_affine,
                        target_shape=target_shape,
                    )
                    if (
                        target_shape is not None
                        and torch.is_tensor(target_seg)
                        and bool((target_seg > 0).any().item())
                        and float(view_valid_mask.detach().sum().item()) <= 0.0
                    ):
                        view_logits = self._fallback_project_logits_to_lax_shape(hr_seg_logits, target_shape)
                        view_valid_mask = torch.ones(
                            (view_logits.shape[0], 1, view_logits.shape[2], view_logits.shape[3], view_logits.shape[4]),
                            dtype=view_logits.dtype,
                            device=view_logits.device,
                        )
                    lax_outputs[view_name] = view_logits
                    lax_predictions[view_name] = torch.argmax(view_logits, dim=1)
                    lax_valid_masks[view_name] = view_valid_mask
        else:
            if self.training_stage in {"full", "image"} and not run_super_resolution:
                target_d, target_h, target_w = depth, height, width
            else:
                target_d = hr_target_shape[2] if hr_target_shape is not None else depth
                target_h = hr_target_shape[0] if hr_target_shape is not None else height
                target_w = hr_target_shape[1] if hr_target_shape is not None else width
            hr_seg_decoder_logits = mc_seg_probs.new_zeros((batch_size, self.nb_class, target_d, target_h, target_w))
            hr_seg_logits = hr_seg_decoder_logits
            lax_outputs = {}
            lax_predictions = {}
            lax_valid_masks = {}

        radius, theta = self._make_polar_grid(batch_size, height, width, depth, device)
        outputs = {
            "motion": motion_pred,
            "simulated_motion": simulated_motion,
            "motion_field": motion_field,
            "seg_logits": seg_logits,
            "seg": torch.argmax(seg_logits, dim=1),
            "mc_seg_logits": mc_seg_logits,
            "mc_seg": torch.argmax(mc_seg_logits, dim=1),
            "hr_seg_decoder_logits": hr_seg_decoder_logits,
            "hr_seg_logits": hr_seg_logits,
            "hr_seg": torch.argmax(hr_seg_logits, dim=1),
            "lax_logits": lax_outputs,
            "lax_seg": lax_predictions,
            "lax_valid_mask": lax_valid_masks,
            "mc_image": mc_image_stack.unsqueeze(1) if self.training_stage in {"full", "image"} else None,
            "hr_image_decoder": None,
            "hr_image": None,
            "polar": {
                "radius": radius,
                "theta": theta,
                "motion_polar": torch.cat(
                    [
                        torch.sqrt(motion_pred[..., 0:1].square() + motion_pred[..., 1:2].square() + 1e-6),
                        torch.atan2(motion_pred[..., 1:2], motion_pred[..., 0:1] + 1e-6),
                    ],
                    dim=-1,
                ),
            },
            "encoder_features": encoder_features,
            "targets": {
                "motion": sax_batch["motion"],
                "lr_seg": lr_seg_target,
                "lr_seg_clean": lr_seg_clean_target,
                "hr_seg": sax_batch["hr_seg"],
                "hr_image": sax_batch["hr_image"],
                "lax": lax_batch,
            },
            "stage": self.training_stage,
            "sr_executed": run_super_resolution and self.training_stage in {"full", "image"},
            "lax_reslice_executed": run_lax_reslice and run_super_resolution and self.training_stage in {"full", "image"},
            "source_dataset": source_names,
            "full_input_source": "motion_corrupted_dataset_lr_image_and_lr_seg",
            "mc_uses_seg_encoder_features": True,
            "hr_uses_seg_encoder_features": False,
            "hr_input_source": "corrected_lr_image_plus_weak_mc_seg_prior",
            "full_input_seg": reference_lr_seg_target,
            "full_input_image": reference_lr_image,
            "full_uses_clean_lr_input": use_clean_lr_for_full,
            "force_identity_mc": force_identity_mc,
            "force_oracle_mc": force_oracle_mc,
            "disable_mc_refine": disable_mc_refine,
        }

        if legacy_mode:
            final_lr = seg_logits.permute(0, 1, 3, 4, 2).contiguous()
            final_hr = torch.softmax(hr_seg_logits, dim=1).permute(0, 1, 3, 4, 2).contiguous()
            return outputs["motion"], final_lr, final_hr
        return outputs


def build_model(
    nb_class: int,
    final_hr_img_dim: tuple[int, int, int],
    nb_filters_motion: list[int],
    output_num_motion: int = 2,
    nb_filters_super_res: int = 64,
    n_slices: int = 12,
) -> MainModel:
    return MainModel(
        nb_class=nb_class,
        final_hr_img_dim=final_hr_img_dim,
        nb_filters_motion=nb_filters_motion,
        output_num_motion=output_num_motion,
        nb_filters_super_res=nb_filters_super_res,
        n_slices=n_slices,
    )


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(
        nb_class=4,
        final_hr_img_dim=(128, 128, 60),
        nb_filters_motion=[32, 64, 128, 256],
        output_num_motion=2,
        nb_filters_super_res=32,
        n_slices=12,
    ).to(device)
    dummy = torch.randn(2, 128, 128, 12, 1, device=device)
    motion, lr_out, hr_out = model(dummy)
    print(motion.shape, lr_out.shape, hr_out.shape)
