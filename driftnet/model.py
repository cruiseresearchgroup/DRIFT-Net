"""
The prototype of this framework is ScOT, and when use_spectral=True the model replaces the original SwinV2 modules with DRIFT-Net modules.

A lot of this file is taken from the transformers library and changed to our purposes. Huggingface Transformers is licensed under
Apache 2.0 License, see trainer.py for details.

We follow https://github.com/huggingface/transformers/blob/v4.35.2/src/transformers/models/swinv2/configuration_swinv2.py
and https://github.com/huggingface/transformers/blob/v4.35.2/src/transformers/models/swinv2/modeling_swinv2.py#L1129

The class ConvNeXtBlock is taken from the facebookresearch/ConvNeXt repository and is licensed under the MIT License,

MIT License

Copyright (c) Meta Platforms, Inc. and affiliates.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

from dataclasses import dataclass
from typing import Optional, Union, Tuple, List
import collections
import math

import torch
from torch import nn, Tensor
import torch.nn.functional as F

from transformers import (
    Swinv2PreTrainedModel,
    PretrainedConfig,
)
from transformers.models.swinv2.modeling_swinv2 import (
    Swinv2EncoderOutput,
    Swinv2Attention,
    Swinv2DropPath,
    Swinv2Intermediate,
    Swinv2Output,
    window_reverse,
    window_partition,
)
from transformers.utils import ModelOutput


class _LegacyRadialBandGate(nn.Module):
    def __init__(
        self,
        h_fft: int,
        w_fft: int,
        num_bands: int = 6,
        hidden: int = 128,
        pool: str = "mean",
    ):
        super().__init__()
        self.h_fft = h_fft
        self.w_fft = w_fft
        self.num_bands = num_bands
        self.pool = pool

        yy = torch.arange(h_fft).float().unsqueeze(1)
        xx = torch.arange(w_fft).float().unsqueeze(0)
        ry = yy / max(h_fft - 1, 1)
        rx = xx / max(w_fft - 1, 1)
        r = torch.sqrt(ry**2 + rx**2)
        r = r / (r.max() + 1e-8)
        band_id = torch.clamp((r * num_bands).floor(), max=num_bands - 1).long()
        band_id_flat = band_id.reshape(-1)
        band_counts = torch.zeros(num_bands, dtype=torch.float32)
        for b in range(num_bands):
            band_counts[b] = (band_id_flat == b).sum().float().clamp_(min=1.0)

        self.register_buffer("band_id_flat", band_id_flat, persistent=False)
        self.register_buffer("band_counts", band_counts, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(num_bands, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_bands),
            nn.Sigmoid(),
        )

    def forward(self, feat_flat: torch.Tensor) -> torch.Tensor:
        batch_size, channels, freq_len = feat_flat.shape
        idx = self.band_id_flat.view(1, 1, freq_len).expand(
            batch_size, channels, freq_len
        )
        sums = torch.zeros(
            batch_size,
            channels,
            self.num_bands,
            device=feat_flat.device,
            dtype=feat_flat.dtype,
        )
        sums.scatter_add_(2, idx, feat_flat)
        means = sums / (self.band_counts.view(1, 1, -1) + 1e-6)
        alpha_band = self.mlp(means.view(batch_size * channels, self.num_bands)).view(
            batch_size, channels, self.num_bands
        )
        return torch.gather(alpha_band, 2, idx)


class _LegacySpectralGateBlock(nn.Module):
    def __init__(self, config, dim, patch_grid, drop_path=0.0):
        super().__init__()
        self.config = config
        self.FFT_norm = config.fft_norm

        init_range = config.initializer_range
        real = torch.randn(dim, dim) * init_range
        imag = torch.randn(dim, dim) * init_range
        self.weight = nn.Parameter(torch.complex(real, imag))

        self.conv_local = nn.Conv2d(
            dim, dim, kernel_size=3, padding=1, groups=dim, bias=False
        )
        self.linear = nn.Linear(dim, dim)

        norm_cls = LayerNorm if not config.use_conditioning else ConditionalLayerNorm
        self.norm = norm_cls(dim, eps=config.layer_norm_eps)
        self.drop_path = Swinv2DropPath(drop_path) if drop_path > 0 else nn.Identity()

        res = patch_grid if isinstance(patch_grid, int) else patch_grid[0]
        w_fft = res // 2 + 1
        self.band_gate = _LegacyRadialBandGate(
            h_fft=res,
            w_fft=w_fft,
            num_bands=config.num_bands,
            hidden=config.gate_hidden,
        )

        self.kx = nn.Parameter(torch.tensor(0.25))
        self.ky = nn.Parameter(torch.tensor(0.25))
        self.last_gate_loss = None

    def forward(self, x, time, U_true=None):
        self.last_gate_loss = None
        batch_size, seq_len, channels = x.shape
        h = w = int(seq_len**0.5)
        x2 = x.view(batch_size, h, w, channels).permute(0, 3, 1, 2)
        amp_device = "cuda" if x2.is_cuda else "cpu"

        with torch.amp.autocast(device_type=amp_device, enabled=False):
            xf = torch.fft.rfft2(x2.float(), norm=self.FFT_norm)
            _, _, h_fft, w_fft = xf.shape

            kx = int(torch.sigmoid(self.kx.float()) * h_fft)
            ky = int(torch.sigmoid(self.ky.float()) * w_fft)
            mask = torch.zeros(h_fft, w_fft, dtype=torch.bool, device=xf.device)
            mask[:kx, :ky] = True

            xf_low = xf * mask[None, None]
            xf_low_flat = xf_low.view(batch_size, channels, -1)
            xf_low_mapped = (self.weight @ xf_low_flat).view(
                batch_size, channels, h_fft, w_fft
            )
            xf_high = xf - xf_low

            feat_pred = (xf_high.abs().flatten(2) - xf_low.abs().flatten(2)).abs()
            alpha_pred = self.band_gate(feat_pred).view(
                batch_size, channels, h_fft, w_fft
            )

            lam = getattr(self.config, "gate_distill_lambda", 0.0)
            if (U_true is not None) and self.training and lam > 0.0:
                true_f = torch.fft.rfft2(U_true.float(), norm=self.FFT_norm)
                feat_tgt = (true_f - xf).abs().flatten(2)
                alpha_tgt = (
                    self.band_gate(feat_tgt).view(batch_size, channels, h_fft, w_fft).detach()
                )
                a_pred = alpha_pred.flatten(2).mean(-1)
                a_tgt = alpha_tgt.flatten(2).mean(-1)
                self.last_gate_loss = F.mse_loss(a_pred, a_tgt)

            xf_fused = alpha_pred * xf_low_mapped + (1.0 - alpha_pred) * xf_high
            x_spec = torch.fft.irfft2(xf_fused, s=(h, w), norm=self.FFT_norm).to(
                x2.dtype
            )

        xl = self.conv_local(x2)
        xc = (
            self.linear(x2.permute(0, 2, 3, 1).reshape(batch_size, seq_len, channels))
            .reshape(batch_size, h, w, channels)
            .permute(0, 3, 1, 2)
        )

        y = (x_spec + xl + xc).permute(0, 2, 3, 1).reshape(batch_size, seq_len, channels)
        y = self.norm(y, time)
        return self.drop_path(y)


def _build_isotropic_freq_buffers(h: int, w: int, num_bands: int, device=None):
    w_fft = w // 2 + 1
    fy = torch.fft.fftfreq(h, d=1.0, device=device).abs() * 2.0
    fx = torch.fft.rfftfreq(w, d=1.0, device=device).abs() * 2.0
    r = torch.sqrt((fy[:, None].square() + fx[None, :].square()) * 0.5)
    band_id = torch.clamp((r * num_bands).floor(), max=num_bands - 1).long()
    band_id_flat = band_id.reshape(-1)

    freq_len = h * w_fft
    pool_mat_t = torch.zeros(num_bands, freq_len, dtype=torch.float32, device=device)
    for b in range(num_bands):
        mask = band_id_flat == b
        cnt = mask.sum().clamp(min=1).to(torch.float32)
        pool_mat_t[b] = mask.to(torch.float32) / cnt
    return fy[:, None], fx[None, :], band_id_flat, pool_mat_t


class RadialBandGate(nn.Module):
    def __init__(self, h: int, w: int, num_bands: int = 6, hidden: int = 64):
        super().__init__()
        self.h = h
        self.w = w
        self.w_fft = w // 2 + 1
        self.num_bands = num_bands

        _, _, band_id_flat, pool_mat_t = _build_isotropic_freq_buffers(h, w, num_bands)
        self.register_buffer("band_id_flat", band_id_flat, persistent=False)
        self.register_buffer("pool_mat_t", pool_mat_t, persistent=False)

        self.mlp = nn.Sequential(
            nn.Linear(num_bands, hidden),
            nn.GELU(),
            nn.Linear(hidden, num_bands),
            nn.Sigmoid(),
        )

    def forward(self, mag_sq: torch.Tensor) -> torch.Tensor:
        batch_size, h_fft, w_fft, channels = mag_sq.shape
        if h_fft == self.h and w_fft == self.w_fft:
            band_id_flat = self.band_id_flat
            pool_mat_t = self.pool_mat_t
        else:
            _, _, band_id_flat, pool_mat_t = _build_isotropic_freq_buffers(
                h_fft, (w_fft - 1) * 2, self.num_bands, device=mag_sq.device
            )

        feat = torch.log1p(mag_sq.reshape(batch_size, h_fft * w_fft, channels))
        means = torch.matmul(pool_mat_t.to(feat.dtype), feat).transpose(1, 2)
        alpha_band = self.mlp(means).transpose(1, 2).contiguous()
        return alpha_band.index_select(1, band_id_flat).view(
            batch_size, h_fft, w_fft, channels
        )


class ComplexBlockMLP(nn.Module):
    def __init__(self, dim: int, num_blocks: int = 8, mlp_ratio: float = 0.5):
        super().__init__()
        while dim % num_blocks != 0 and num_blocks > 1:
            num_blocks -= 1
        self.num_blocks = num_blocks
        self.block_size = dim // num_blocks
        hidden_ch = max(num_blocks * 4, int(round(2 * dim * mlp_ratio)))
        hidden_ch = ((hidden_ch + num_blocks - 1) // num_blocks) * num_blocks
        self.hidden_per_block = hidden_ch // num_blocks

        d2 = 2 * self.block_size
        hb = self.hidden_per_block
        self.weight1 = nn.Parameter(torch.empty(num_blocks, d2, hb))
        self.bias1 = nn.Parameter(torch.empty(num_blocks, 1, hb))
        self.weight2 = nn.Parameter(torch.empty(num_blocks, hb, d2))
        self.bias2 = nn.Parameter(torch.empty(num_blocks, 1, d2))
        self.reset_parameters()

    def reset_parameters(self):
        bound1 = 1.0 / math.sqrt(2 * self.block_size)
        bound2 = 1.0 / math.sqrt(self.hidden_per_block)
        with torch.no_grad():
            self.weight1.uniform_(-bound1, bound1)
            self.bias1.uniform_(-bound1, bound1)
            self.weight2.uniform_(-bound2, bound2)
            self.bias2.uniform_(-bound2, bound2)

    def forward(
        self, z_r: torch.Tensor, z_i: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, height, w_fft, channels = z_r.shape
        n_tokens = batch_size * height * w_fft
        k = self.num_blocks
        d = self.block_size

        zr_k = z_r.reshape(n_tokens, k, d).transpose(0, 1)
        zi_k = z_i.reshape(n_tokens, k, d).transpose(0, 1)
        x_k = torch.stack((zr_k, zi_k), dim=-1).reshape(k, n_tokens, 2 * d).to(
            self.weight1.dtype
        )
        h_act = F.gelu(torch.bmm(x_k, self.weight1) + self.bias1)
        y_ri = (
            (torch.bmm(h_act, self.weight2) + self.bias2)
            .float()
            .transpose(0, 1)
            .reshape(batch_size, height, w_fft, channels, 2)
        )
        return y_ri[..., 0], y_ri[..., 1]


class SpectralWaveletGateBlock(nn.Module):
    def __init__(self, config, dim: int, patch_grid, drop_path: float = 0.0):
        super().__init__()
        self.config = config
        self.dim = dim
        h, w = (
            (patch_grid, patch_grid)
            if isinstance(patch_grid, int)
            else (patch_grid[0], patch_grid[1])
        )
        self.h = h
        self.w = w
        self.w_fft = w // 2 + 1

        fy, fx, _, _ = _build_isotropic_freq_buffers(h, w, config.num_bands)
        self.register_buffer("fy_sq", fy.square(), persistent=False)
        self.register_buffer("fx_sq", fx.square(), persistent=False)

        self.kx = nn.Parameter(torch.tensor(0.5))
        self.ky = nn.Parameter(torch.tensor(0.5))
        self.mask_sharpness = getattr(config, "mask_sharpness", 6.0)

        mode_w = torch.zeros(h, self.w_fft, dim, 2)
        mode_w[..., 0] = 1.0 + torch.randn(h, self.w_fft, dim) * 0.02
        mode_w[..., 1] = torch.randn(h, self.w_fft, dim) * 0.02
        self.mode_weight = nn.Parameter(mode_w)

        self.spec_mlp = ComplexBlockMLP(
            dim=dim,
            num_blocks=getattr(config, "spectral_num_blocks", 8),
            mlp_ratio=getattr(config, "spectral_mlp_ratio", 0.5),
        )

        self.band_gate = RadialBandGate(
            h=h,
            w=w,
            num_bands=config.num_bands,
            hidden=min(getattr(config, "gate_hidden", 64), 64),
        )

        spatial_ratio = getattr(config, "spatial_ratio", 0.5)
        c_sp = max(8, int(round(dim * spatial_ratio)))
        k_sp = 5 if min(h, w) >= 8 else 3
        pad_mode = getattr(config, "spatial_padding_mode", "zeros")
        self.c_sp = c_sp

        self.spatial_in = nn.Linear(dim, 2 * c_sp, bias=True)
        self.spatial_dw = nn.Conv2d(
            c_sp,
            c_sp,
            kernel_size=k_sp,
            padding=k_sp // 2,
            groups=c_sp,
            padding_mode=pad_mode,
            bias=True,
        )
        self.spatial_out = nn.Linear(c_sp, dim, bias=True)

        self.spec_scale = nn.Parameter(torch.ones(1, 1, dim))
        self.local_scale = nn.Parameter(torch.ones(1, 1, dim))

        self.last_gate_loss = None

    def _get_mode_weight_and_freqs(self, h: int, w: int, device):
        w_fft = w // 2 + 1
        if h == self.h and w_fft == self.w_fft:
            return self.mode_weight, self.fy_sq, self.fx_sq
        fy, fx, _, _ = _build_isotropic_freq_buffers(
            h, w, self.config.num_bands, device=device
        )
        mw = self.mode_weight.permute(3, 2, 0, 1)
        mw = F.interpolate(mw, size=(h, w_fft), mode="bilinear", align_corners=False)
        mw = mw.permute(2, 3, 1, 0).contiguous()
        return mw, fy.square(), fx.square()

    def forward(self, x: torch.Tensor, time=None, U_true=None) -> torch.Tensor:
        self.last_gate_loss = None
        batch_size, seq_len, channels = x.shape
        h = w = int(seq_len**0.5)

        x_hw = x.view(batch_size, h, w, channels)
        amp_device = "cuda" if x_hw.is_cuda else "cpu"

        with torch.amp.autocast(device_type=amp_device, enabled=False):
            xf = torch.fft.rfft2(x_hw.float(), dim=(1, 2), norm="ortho")
            xf_r = xf.real
            xf_i = xf.imag
            mw, fy_sq, fx_sq = self._get_mode_weight_and_freqs(h, w, xf.device)

            inv_cx_sq = 1.0 / (0.15 + 0.85 * torch.sigmoid(self.kx.float())).square()
            inv_cy_sq = 1.0 / (0.15 + 0.85 * torch.sigmoid(self.ky.float())).square()
            dist_sq = fy_sq * inv_cy_sq + fx_sq * inv_cx_sq
            soft_mask = torch.sigmoid(self.mask_sharpness * (1.0 - dist_sq))[
                None, :, :, None
            ]

            mw_f = mw.float()
            hr = mw_f[..., 0]
            hi = mw_f[..., 1]
            zf_r = xf_r * hr - xf_i * hi
            zf_i = xf_r * hi + xf_i * hr
            mag_sq = xf_r.square() + xf_i.square()
            alpha = self.band_gate(mag_sq)

        zm_r, zm_i = self.spec_mlp(zf_r, zf_i)

        with torch.amp.autocast(device_type=amp_device, enabled=False):
            zo_r = xf_r + alpha * ((zf_r - xf_r) + soft_mask * zm_r)
            zo_i = xf_i + alpha * ((zf_i - xf_i) + soft_mask * zm_i)
            x_spec = (
                torch.fft.irfft2(
                    torch.complex(zo_r, zo_i), s=(h, w), dim=(1, 2), norm="ortho"
                )
                .to(x.dtype)
                .reshape(batch_size, seq_len, channels)
            )

        u, v = self.spatial_in(x).chunk(2, dim=-1)
        u_dw = (
            self.spatial_dw(u.view(batch_size, h, w, self.c_sp).permute(0, 3, 1, 2))
            .permute(0, 2, 3, 1)
            .reshape(batch_size, seq_len, self.c_sp)
        )
        x_local = self.spatial_out(u_dw * F.gelu(v))

        return self.spec_scale * x_spec + self.local_scale * x_local


@dataclass
class ScOTOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    output: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor]] = None
    attentions: Optional[Tuple[torch.FloatTensor]] = None
    reshaped_hidden_states: Optional[Tuple[torch.FloatTensor]] = None


class ScOTConfig(PretrainedConfig):
    model_type = "swinv2"
    attribute_map = {
        "num_attention_heads": "num_heads",
        "num_hidden_layers": "num_layers",
    }

    def __init__(
        self,
        image_size=224,
        patch_size=4,
        num_channels=3,
        num_out_channels=1,
        embed_dim=96,
        depths=[2, 2, 6, 2],
        num_heads=[3, 6, 12, 24],
        skip_connections=[True, True, True],
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        drop_path_rate=0.1,
        hidden_act="gelu",
        use_absolute_embeddings=False,
        initializer_range=0.02,
        layer_norm_eps=1e-5,
        p=1,
        channel_slice_list_normalized_loss=None,
        residual_model="convnext",
        use_conditioning=False,
        learn_residual=False,
        use_spectral=True,
        spectral_block=None,
        fft_norm="ortho",
        num_bands=6,
        band_pool="mean",
        gate_hidden=64,
        hf_loss_lambda=0.0,
        hf_loss_alpha=1.5,
        gate_distill_lambda=0.0,
        spectral_num_blocks=None,
        spectral_mlp_ratio=0.5,
        spatial_ratio=0.5,
        spatial_padding_mode="zeros",
        mask_sharpness=6.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        if spectral_block is None:
            if fft_norm == "forward" and spectral_num_blocks is None:
                spectral_block = "legacy"
            else:
                spectral_block = "dual"
        self.use_spectral = use_spectral
        self.spectral_block = spectral_block
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.embed_dim = embed_dim
        self.depths = depths
        self.num_layers = len(depths)
        self.num_heads = num_heads
        self.skip_connections = skip_connections
        self.window_size = window_size
        self.mlp_ratio = mlp_ratio
        self.qkv_bias = qkv_bias
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.drop_path_rate = drop_path_rate
        self.hidden_act = hidden_act
        self.use_absolute_embeddings = use_absolute_embeddings
        self.use_conditioning = use_conditioning
        self.learn_residual = learn_residual if self.use_conditioning else False
        self.layer_norm_eps = layer_norm_eps
        self.initializer_range = initializer_range
        self.gate_distill_lambda = gate_distill_lambda

        self.hidden_size = int(embed_dim * 2 ** (len(depths) - 1))
        self.pretrained_window_sizes = (0, 0, 0, 0)
        self.num_out_channels = num_out_channels
        self.p = p
        self.channel_slice_list_normalized_loss = channel_slice_list_normalized_loss
        self.residual_model = residual_model

        self.fft_norm = fft_norm
        self.use_band_gate = True
        self.num_bands = num_bands
        self.band_pool = band_pool
        self.gate_hidden = gate_hidden
        self.hf_loss_lambda = hf_loss_lambda
        self.hf_loss_alpha = hf_loss_alpha
        self.spectral_num_blocks = (
            8 if spectral_num_blocks is None else spectral_num_blocks
        )
        self.spectral_mlp_ratio = spectral_mlp_ratio
        self.spatial_ratio = spatial_ratio
        self.spatial_padding_mode = spatial_padding_mode
        self.mask_sharpness = mask_sharpness


class LayerNorm(nn.LayerNorm):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, x, time):
        return super().forward(x)


class ConditionalLayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Linear(1, dim)
        self.bias = nn.Linear(1, dim)

    def forward(self, x, time):
        x = F.layer_norm(x, (x.shape[-1],), eps=self.eps)
        time = time.reshape(-1, 1).type_as(x)
        weight = self.weight(time).unsqueeze(1)
        bias = self.bias(time).unsqueeze(1)
        if x.dim() == 4:
            weight = weight.unsqueeze(1)
            bias = bias.unsqueeze(1)
        return weight * x + bias


class ConvNeXtBlock(nn.Module):
    def __init__(self, config, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        pad_mode = (
            getattr(config, "spatial_padding_mode", "zeros")
            if (config.use_spectral and getattr(config, "spectral_block", "dual") != "legacy")
            else "zeros"
        )
        self.dwconv = nn.Conv2d(
            dim, dim, kernel_size=7, padding=3, groups=dim, padding_mode=pad_mode
        )
        if config.use_conditioning:
            layer_norm = ConditionalLayerNorm
        else:
            layer_norm = LayerNorm
        self.norm = layer_norm(dim, eps=config.layer_norm_eps)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.weight = (
            nn.Parameter(layer_scale_init_value * torch.ones((dim)), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = Swinv2DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x, time):
        batch_size, sequence_length, hidden_size = x.shape
        input_dim = int(sequence_length**0.5)

        shortcut = x
        x = x.reshape(batch_size, input_dim, input_dim, hidden_size)
        x = x.permute(0, 3, 1, 2)
        x = self.dwconv(x)
        x = x.permute(0, 2, 3, 1)
        x = self.norm(x, time)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        if self.weight is not None:
            x = self.weight * x
        x = x.reshape(batch_size, sequence_length, hidden_size)

        x = shortcut + self.drop_path(x)
        return x


class ResNetBlock(nn.Module):
    def __init__(self, config, dim):
        super().__init__()
        kernel_size = 3
        pad = (kernel_size - 1) // 2
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=pad)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=kernel_size, stride=1, padding=pad)
        self.bn1 = nn.BatchNorm2d(dim)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x, time):
        batch_size, sequence_length, hidden_size = x.shape
        input_dim = int(sequence_length**0.5)

        shortcut = x
        x = x.reshape(batch_size, input_dim, input_dim, hidden_size)
        x = x.permute(0, 3, 1, 2)
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.leaky_relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x.permute(0, 2, 3, 1)
        x = x.reshape(batch_size, sequence_length, hidden_size)
        x = x + shortcut
        return x


class ScOTPatchEmbeddings(nn.Module):
    def __init__(self, config):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_channels, hidden_size = config.num_channels, config.embed_dim
        image_size = (
            image_size
            if isinstance(image_size, collections.abc.Iterable)
            else (image_size, image_size)
        )
        patch_size = (
            patch_size
            if isinstance(patch_size, collections.abc.Iterable)
            else (patch_size, patch_size)
        )
        num_patches = (image_size[1] // patch_size[1]) * (
            image_size[0] // patch_size[0]
        )
        self.image_size = image_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.num_patches = num_patches
        self.grid_size = (
            image_size[0] // patch_size[0],
            image_size[1] // patch_size[1],
        )

        self.projection = nn.Conv2d(
            num_channels, hidden_size, kernel_size=patch_size, stride=patch_size
        )

    def maybe_pad(self, pixel_values, height, width):
        if width % self.patch_size[1] != 0:
            pad_values = (0, self.patch_size[1] - width % self.patch_size[1])
            pixel_values = F.pad(pixel_values, pad_values)
        if height % self.patch_size[0] != 0:
            pad_values = (0, 0, 0, self.patch_size[0] - height % self.patch_size[0])
            pixel_values = F.pad(pixel_values, pad_values)
        return pixel_values

    def forward(
        self, pixel_values: Optional[torch.FloatTensor]
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        _, num_channels, height, width = pixel_values.shape
        if num_channels != self.num_channels:
            raise ValueError(
                "Make sure that the channel dimension of the pixel values match with the one set in the configuration."
            )
        pixel_values = self.maybe_pad(pixel_values, height, width)
        embeddings = self.projection(pixel_values)
        _, _, height, width = embeddings.shape
        output_dimensions = (height, width)
        embeddings = embeddings.flatten(2).transpose(1, 2)

        return embeddings, output_dimensions


class ScOTEmbeddings(nn.Module):
    def __init__(self, config, use_mask_token=False):
        super().__init__()

        self.patch_embeddings = ScOTPatchEmbeddings(config)
        num_patches = self.patch_embeddings.num_patches
        self.patch_grid = self.patch_embeddings.grid_size
        self.mask_token = (
            nn.Parameter(torch.zeros(1, 1, config.embed_dim))
            if use_mask_token
            else None
        )

        if config.use_absolute_embeddings:
            self.position_embeddings = nn.Parameter(
                torch.zeros(1, num_patches, config.embed_dim)
            )
        else:
            self.position_embeddings = None

        if config.use_conditioning:
            layer_norm = ConditionalLayerNorm
        else:
            layer_norm = LayerNorm

        self.norm = layer_norm(config.embed_dim)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor],
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        time: Optional[torch.FloatTensor] = None,
    ) -> Tuple[torch.Tensor, Tuple[int, int]]:
        embeddings, output_dimensions = self.patch_embeddings(pixel_values)
        embeddings = self.norm(embeddings, time)
        batch_size, seq_len, _ = embeddings.size()

        if bool_masked_pos is not None:
            mask_tokens = self.mask_token.expand(batch_size, seq_len, -1)
            mask = bool_masked_pos.unsqueeze(-1).type_as(mask_tokens)
            embeddings = embeddings * (1.0 - mask) + mask_tokens * mask

        if self.position_embeddings is not None:
            embeddings = embeddings + self.position_embeddings

        embeddings = self.dropout(embeddings)

        return embeddings, output_dimensions


class ScOTLayer(nn.Module):
    def __init__(
        self,
        config,
        dim,
        input_resolution,
        num_heads,
        drop_path=0.0,
        shift_size=0,
        pretrained_window_size=0,
    ):
        super().__init__()
        self.config = config
        self.chunk_size_feed_forward = config.chunk_size_feed_forward
        self.shift_size = shift_size
        self.window_size = config.window_size
        self.input_resolution = input_resolution
        self.set_shift_and_window_size(input_resolution)

        if self.config.use_spectral:
            if getattr(self.config, "spectral_block", "dual") == "legacy":
                self.attention = _LegacySpectralGateBlock(
                    config=self.config,
                    dim=dim,
                    patch_grid=self.input_resolution,
                    drop_path=drop_path,
                )
            else:
                self.attention = SpectralWaveletGateBlock(
                    config=self.config,
                    dim=dim,
                    patch_grid=self.input_resolution,
                    drop_path=drop_path,
                )
            self.attn_type = "spectral"
        else:
            self.attention = Swinv2Attention(
                config=config,
                dim=dim,
                num_heads=num_heads,
                window_size=self.window_size,
                pretrained_window_size=(self.window_size, self.window_size),
            )
            self.attn_type = "window"

        if config.use_conditioning:
            layer_norm = ConditionalLayerNorm
        else:
            layer_norm = LayerNorm
        self.layernorm_before = layer_norm(dim, eps=config.layer_norm_eps)
        self.drop_path = Swinv2DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.intermediate = Swinv2Intermediate(config, dim)
        self.output = Swinv2Output(config, dim)
        self.layernorm_after = layer_norm(dim, eps=config.layer_norm_eps)
        self.attn_mask_cache = {}
        self.pad_cache = {}

    def set_shift_and_window_size(self, input_resolution):
        target_window_size = (
            self.window_size
            if isinstance(self.window_size, collections.abc.Iterable)
            else (self.window_size, self.window_size)
        )
        target_shift_size = (
            self.shift_size
            if isinstance(self.shift_size, collections.abc.Iterable)
            else (self.shift_size, self.shift_size)
        )
        window_dim = (
            input_resolution[0].item()
            if torch.is_tensor(input_resolution[0])
            else input_resolution[0]
        )
        self.window_size = (
            window_dim if window_dim <= target_window_size[0] else target_window_size[0]
        )
        self.shift_size = (
            0
            if input_resolution
            <= (
                self.window_size
                if isinstance(self.window_size, collections.abc.Iterable)
                else (self.window_size, self.window_size)
            )
            else target_shift_size[0]
        )

    def get_attn_mask(self, height, width, dtype):
        cache_key = (height, width, self.shift_size, self.window_size, dtype)
        if cache_key in self.attn_mask_cache:
            return self.attn_mask_cache[cache_key]

        if self.shift_size > 0:
            img_mask = torch.zeros((1, height, width, 1), dtype=dtype)
            height_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            width_slices = (
                slice(0, -self.window_size),
                slice(-self.window_size, -self.shift_size),
                slice(-self.shift_size, None),
            )
            count = 0
            for height_slice in height_slices:
                for width_slice in width_slices:
                    img_mask[:, height_slice, width_slice, :] = count
                    count += 1

            mask_windows = window_partition(img_mask, self.window_size)
            mask_windows = mask_windows.view(-1, self.window_size * self.window_size)
            attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
            attn_mask = attn_mask.masked_fill(
                attn_mask != 0, float(-100.0)
            ).masked_fill(attn_mask == 0, float(0.0))
        else:
            attn_mask = None
        self.attn_mask_cache[cache_key] = attn_mask
        return attn_mask

    def maybe_pad(self, hidden_states, height, width):
        cache_key = (height, width, self.window_size)
        if cache_key in self.pad_cache:
            pad_values = self.pad_cache[cache_key]
            if pad_values[3] > 0 or pad_values[5] > 0:
                hidden_states = F.pad(hidden_states, pad_values)
            return hidden_states, pad_values

        pad_right = (self.window_size - width % self.window_size) % self.window_size
        pad_bottom = (self.window_size - height % self.window_size) % self.window_size
        pad_values = (0, 0, 0, pad_right, 0, pad_bottom)
        self.pad_cache[cache_key] = pad_values

        if pad_right > 0 or pad_bottom > 0:
            hidden_states = F.pad(hidden_states, pad_values)
        return hidden_states, pad_values

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: torch.Tensor,
        head_mask: Optional[torch.FloatTensor] = None,
        U_true: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
        always_partition: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, ...]:
        shortcut = hidden_states

        if self.config.use_spectral:
            attention_outputs = (None, None)
            attn_out = self.attention(shortcut, time, U_true=U_true)
            self.last_gate_loss = getattr(self.attention, "last_gate_loss", None)
            if getattr(self.config, "spectral_block", "dual") == "legacy":
                hidden_states = shortcut + attn_out
            else:
                hidden_states = shortcut + self.drop_path(
                    self.layernorm_before(attn_out, time)
                )
        else:
            if not always_partition:
                self.set_shift_and_window_size(input_dimensions)
            height, width = input_dimensions
            batch_size, _, channels = hidden_states.size()

            hidden_states_4d = hidden_states.view(batch_size, height, width, channels)
            hidden_states_4d, pad_values = self.maybe_pad(
                hidden_states_4d, height, width
            )
            _, height_pad, width_pad, _ = hidden_states_4d.shape

            if self.shift_size > 0:
                shifted = torch.roll(
                    hidden_states_4d,
                    shifts=(-self.shift_size, -self.shift_size),
                    dims=(1, 2),
                )
            else:
                shifted = hidden_states_4d

            windows = window_partition(shifted, self.window_size)
            windows = windows.view(-1, self.window_size * self.window_size, channels)

            attn_mask = self.get_attn_mask(
                height_pad, width_pad, dtype=hidden_states.dtype
            )
            if attn_mask is not None:
                attn_mask = attn_mask.to(windows.device)

            attention_outputs = self.attention(
                windows,
                attn_mask,
                head_mask,
                output_attentions=output_attentions,
            )
            attn_out = attention_outputs[0]

            attn_windows = attn_out.view(
                -1, self.window_size, self.window_size, channels
            )
            rev = window_reverse(attn_windows, self.window_size, height_pad, width_pad)

            if self.shift_size > 0:
                rev = torch.roll(
                    rev, shifts=(self.shift_size, self.shift_size), dims=(1, 2)
                )

            if pad_values[3] > 0 or pad_values[5] > 0:
                rev = rev[:, :height, :width, :].contiguous()

            merged = rev.view(batch_size, height * width, channels)
            hidden_states = shortcut + self.drop_path(
                self.layernorm_before(merged, time)
            )

        residual = hidden_states
        layer_output = self.output(self.intermediate(hidden_states))
        layer_output = residual + self.drop_path(
            self.layernorm_after(layer_output, time)
        )

        layer_outputs = (
            (layer_output, attention_outputs[1])
            if output_attentions
            else (layer_output,)
        )
        return layer_outputs


class ScOTPatchRecovery(nn.Module):
    def __init__(self, config):
        super().__init__()
        image_size, patch_size = config.image_size, config.patch_size
        num_out_channels, hidden_size = config.num_out_channels, config.embed_dim
        image_size = (
            image_size
            if isinstance(image_size, collections.abc.Iterable)
            else (image_size, image_size)
        )
        patch_size = (
            patch_size
            if isinstance(patch_size, collections.abc.Iterable)
            else (patch_size, patch_size)
        )
        num_patches = (image_size[0] // patch_size[0]) * (
            image_size[1] // patch_size[1]
        )
        self.num_patches = num_patches
        self.patch_size = patch_size
        self.image_size = image_size
        self.num_out_channels = num_out_channels
        self.grid_size = (
            image_size[0] // patch_size[0],
            image_size[1] // patch_size[1],
        )

        self.projection = nn.ConvTranspose2d(
            in_channels=hidden_size,
            out_channels=num_out_channels,
            kernel_size=patch_size,
            stride=patch_size,
        )
        pad_mode = (
            getattr(config, "spatial_padding_mode", "zeros")
            if (config.use_spectral and getattr(config, "spectral_block", "dual") != "legacy")
            else "zeros"
        )
        self.mixup = nn.Conv2d(
            num_out_channels,
            num_out_channels,
            kernel_size=5,
            stride=1,
            padding=2,
            padding_mode=pad_mode,
            bias=False,
        )

    def maybe_crop(self, pixel_values, height, width):
        if pixel_values.shape[2] > height:
            pixel_values = pixel_values[:, :, :height, :]
        if pixel_values.shape[3] > width:
            pixel_values = pixel_values[:, :, :, :width]
        return pixel_values

    def forward(self, hidden_states):
        hidden_states = hidden_states.transpose(1, 2)
        hidden_states = hidden_states.reshape(
            hidden_states.shape[0], hidden_states.shape[1], *self.grid_size
        )

        output = self.projection(hidden_states)
        output = self.maybe_crop(output, self.image_size[0], self.image_size[1])
        return self.mixup(output)


class ScOTPatchMerging(nn.Module):
    def __init__(
        self, input_resolution: Tuple[int, int], dim: int, norm_layer=LayerNorm
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.reduction = nn.Linear(4 * dim, 2 * dim, bias=False)
        self.norm = norm_layer(2 * dim)

    def maybe_pad(self, input_feature, height, width):
        should_pad = (height % 2 == 1) or (width % 2 == 1)
        if should_pad:
            pad_values = (0, 0, 0, width % 2, 0, height % 2)
            input_feature = F.pad(input_feature, pad_values)
        return input_feature

    def forward(
        self,
        input_feature: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: torch.Tensor,
    ) -> torch.Tensor:
        height, width = input_dimensions
        batch_size, _, num_channels = input_feature.shape

        input_feature = input_feature.view(batch_size, height, width, num_channels)
        input_feature = self.maybe_pad(input_feature, height, width)
        input_feature_0 = input_feature[:, 0::2, 0::2, :]
        input_feature_1 = input_feature[:, 1::2, 0::2, :]
        input_feature_2 = input_feature[:, 0::2, 1::2, :]
        input_feature_3 = input_feature[:, 1::2, 1::2, :]
        input_feature = torch.cat(
            [input_feature_0, input_feature_1, input_feature_2, input_feature_3], -1
        )
        input_feature = input_feature.view(batch_size, -1, 4 * num_channels)

        input_feature = self.reduction(input_feature)
        input_feature = self.norm(input_feature, time)

        return input_feature


class ScOTPatchUnmerging(nn.Module):
    def __init__(
        self,
        input_resolution: Tuple[int, int],
        dim: int,
        norm_layer=LayerNorm,
    ) -> None:
        super().__init__()
        self.input_resolution = input_resolution
        self.dim = dim
        self.upsample = nn.Linear(dim, 2 * dim, bias=False)
        self.mixup = nn.Linear(dim // 2, dim // 2, bias=False)
        self.norm = norm_layer(dim // 2)

    def maybe_crop(self, input_feature, height, width):
        height_in, width_in = input_feature.shape[1], input_feature.shape[2]
        if height_in > height:
            input_feature = input_feature[:, :height, :, :]
        if width_in > width:
            input_feature = input_feature[:, :, :width, :]
        return input_feature

    def forward(
        self,
        input_feature: torch.Tensor,
        output_dimensions: Tuple[int, int],
        time: torch.Tensor,
    ) -> torch.Tensor:
        output_height, output_width = output_dimensions
        batch_size, seq_len, hidden_size = input_feature.shape
        input_height = input_width = int(seq_len**0.5)
        input_feature = self.upsample(input_feature)
        input_feature = input_feature.reshape(
            batch_size, input_height, input_width, 2, 2, hidden_size // 2
        )
        input_feature = input_feature.permute(0, 1, 3, 2, 4, 5)
        input_feature = input_feature.reshape(
            batch_size, 2 * input_height, 2 * input_width, hidden_size // 2
        )

        input_feature = self.maybe_crop(input_feature, output_height, output_width)
        input_feature = input_feature.reshape(batch_size, -1, hidden_size // 2)

        input_feature = self.norm(input_feature, time)
        return self.mixup(input_feature)


class ScOTEncodeStage(nn.Module):
    def __init__(
        self,
        config,
        dim,
        input_resolution,
        depth,
        num_heads,
        drop_path,
        downsample,
        pretrained_window_size=0,
    ):
        super().__init__()
        self.config = config
        self.dim = dim
        window_size = (
            config.window_size
            if isinstance(config.window_size, collections.abc.Iterable)
            else (config.window_size, config.window_size)
        )
        self.blocks = nn.ModuleList(
            [
                ScOTLayer(
                    config=config,
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    shift_size=(
                        [0, 0]
                        if (i % 2 == 0)
                        else [window_size[0] // 2, window_size[1] // 2]
                    ),
                    drop_path=drop_path[i],
                    pretrained_window_size=pretrained_window_size,
                )
                for i in range(depth)
            ]
        )

        if downsample is not None:
            if config.use_conditioning:
                layer_norm = ConditionalLayerNorm
            else:
                layer_norm = LayerNorm
            self.downsample = downsample(
                input_resolution, dim=dim, norm_layer=layer_norm
            )
        else:
            self.downsample = None

        self.pointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: torch.Tensor,
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = False,
        always_partition: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, ...]:
        height, width = input_dimensions
        inputs = hidden_states

        for i, layer_module in enumerate(self.blocks):
            layer_head_mask = head_mask[i] if head_mask is not None else None

            layer_outputs = layer_module(
                hidden_states,
                input_dimensions,
                time,
                head_mask=layer_head_mask,
                output_attentions=output_attentions,
                always_partition=always_partition,
            )

            hidden_states = layer_outputs[0]

        hidden_states_before_downsampling = hidden_states
        if self.downsample is not None:
            height_downsampled, width_downsampled = (height + 1) // 2, (width + 1) // 2
            output_dimensions = (height, width, height_downsampled, width_downsampled)
            hidden_states = self.downsample(
                hidden_states_before_downsampling + inputs, input_dimensions, time
            )
        else:
            output_dimensions = (height, width, height, width)

        stage_outputs = (
            hidden_states,
            hidden_states_before_downsampling,
            output_dimensions,
        )

        if output_attentions:
            stage_outputs += layer_outputs[1:]
        return stage_outputs


class ScOTDecodeStage(nn.Module):
    def __init__(
        self,
        config,
        dim,
        input_resolution,
        depth,
        num_heads,
        drop_path,
        upsample,
        upsampled_size,
        pretrained_window_size=0,
    ):
        super().__init__()
        self.config = config
        self.dim = dim
        if (
            getattr(config, "spectral_block", "dual") == "legacy"
            or getattr(config, "gate_distill_lambda", 0.0) > 0.0
        ):
            self.U_true_conv = nn.Conv2d(config.num_out_channels, dim, kernel_size=1)
            self.U_true_projection = nn.Linear(config.num_out_channels, dim)
        else:
            self.U_true_conv = None
            self.U_true_projection = None

        window_size = (
            config.window_size
            if isinstance(config.window_size, collections.abc.Iterable)
            else (config.window_size, config.window_size)
        )
        self.blocks = nn.ModuleList(
            [
                ScOTLayer(
                    config=config,
                    dim=dim,
                    input_resolution=input_resolution,
                    num_heads=num_heads,
                    shift_size=(
                        [0, 0]
                        if (i % 2 == 0)
                        else [window_size[0] // 2, window_size[1] // 2]
                    ),
                    drop_path=drop_path[depth - 1 - i],
                    pretrained_window_size=pretrained_window_size,
                )
                for i in reversed(range(depth))
            ]
        )

        if upsample is not None:
            if config.use_conditioning:
                layer_norm = ConditionalLayerNorm
            else:
                layer_norm = LayerNorm
            self.upsample = upsample(input_resolution, dim=dim, norm_layer=layer_norm)
            self.upsampled_size = upsampled_size
        else:
            self.upsample = None

        self.pointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: torch.Tensor,
        U_true: Optional[Tensor] = None,
        head_mask: Optional[torch.Tensor] = None,
        output_attentions: Optional[bool] = False,
        always_partition: Optional[bool] = False,
    ) -> Tuple[torch.Tensor, ...]:
        height, width = input_dimensions

        if U_true is not None and self.U_true_conv is not None:
            u_resized = F.interpolate(
                U_true,
                size=input_dimensions,
                mode="bilinear",
                align_corners=False,
            )
            u_true_resized = self.U_true_conv(u_resized)
        else:
            u_true_resized = None

        stage_gate_loss = 0.0

        for i, layer_module in enumerate(self.blocks):
            layer_head_mask = head_mask[i] if head_mask is not None else None

            layer_outputs = layer_module(
                hidden_states,
                input_dimensions,
                time,
                U_true=u_true_resized,
                head_mask=layer_head_mask,
                output_attentions=output_attentions,
                always_partition=always_partition,
            )

            hidden_states = layer_outputs[0]

            gl = getattr(layer_module, "last_gate_loss", None)
            if gl is not None:
                stage_gate_loss = stage_gate_loss + gl

        self.last_gate_loss = stage_gate_loss

        hidden_states_before_upsampling = hidden_states
        if self.upsample is not None:
            height_upsampled, width_upsampled = self.upsampled_size
            output_dimensions = (height, width, height_upsampled, width_upsampled)
            hidden_states = self.upsample(
                hidden_states_before_upsampling,
                (height_upsampled, width_upsampled),
                time,
            )
        else:
            output_dimensions = (height, width, height, width)

        stage_outputs = (
            hidden_states,
            hidden_states_before_upsampling,
            output_dimensions,
        )

        if output_attentions:
            stage_outputs += layer_outputs[1:]
        return stage_outputs


class ScOTEncoder(nn.Module):
    def __init__(self, config, grid_size, pretrained_window_sizes=(0, 0, 0, 0)):
        super().__init__()
        self.num_layers = len(config.depths)
        self.config = config
        if self.config.pretrained_window_sizes is not None:
            pretrained_window_sizes = config.pretrained_window_sizes
        drop_rates_encode_decode = torch.linspace(
            0, config.drop_path_rate, 2 * sum(config.depths)
        )
        dpr = [
            x.item()
            for x in drop_rates_encode_decode[: drop_rates_encode_decode.shape[0] // 2]
        ]
        self.layers = nn.ModuleList(
            [
                ScOTEncodeStage(
                    config=config,
                    dim=int(config.embed_dim * 2**i_layer),
                    input_resolution=(
                        grid_size[0] // (2**i_layer),
                        grid_size[1] // (2**i_layer),
                    ),
                    depth=config.depths[i_layer],
                    num_heads=config.num_heads[i_layer],
                    drop_path=dpr[
                        sum(config.depths[:i_layer]) : sum(config.depths[: i_layer + 1])
                    ],
                    downsample=(
                        ScOTPatchMerging if (i_layer < self.num_layers - 1) else None
                    ),
                    pretrained_window_size=pretrained_window_sizes[i_layer],
                )
                for i_layer in range(self.num_layers)
            ]
        )

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        time: torch.Tensor,
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = False,
        output_hidden_states: Optional[bool] = False,
        output_hidden_states_before_downsampling: Optional[bool] = False,
        always_partition: Optional[bool] = False,
        return_dict: Optional[bool] = True,
    ) -> Union[Tuple, Swinv2EncoderOutput]:
        all_hidden_states = () if output_hidden_states else None
        all_reshaped_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None

        if output_hidden_states:
            batch_size, _, hidden_size = hidden_states.shape
            reshaped_hidden_state = hidden_states.view(
                batch_size, *input_dimensions, hidden_size
            )
            reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
            all_hidden_states += (hidden_states,)
            all_reshaped_hidden_states += (reshaped_hidden_state,)

        for i, layer_module in enumerate(self.layers):
            layer_head_mask = head_mask[i] if head_mask is not None else None

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer_module.__call__,
                    hidden_states,
                    input_dimensions,
                    time,
                    layer_head_mask,
                    output_attentions,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states,
                    input_dimensions,
                    time,
                    layer_head_mask,
                    output_attentions,
                    always_partition,
                )

            hidden_states = layer_outputs[0]
            hidden_states_before_downsampling = layer_outputs[1]
            output_dimensions = layer_outputs[2]

            input_dimensions = (output_dimensions[-2], output_dimensions[-1])

            if output_hidden_states and output_hidden_states_before_downsampling:
                batch_size, _, hidden_size = hidden_states_before_downsampling.shape
                reshaped_hidden_state = hidden_states_before_downsampling.view(
                    batch_size,
                    *(output_dimensions[0], output_dimensions[1]),
                    hidden_size,
                )
                reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
                all_hidden_states += (hidden_states_before_downsampling,)
                all_reshaped_hidden_states += (reshaped_hidden_state,)
            elif output_hidden_states and not output_hidden_states_before_downsampling:
                batch_size, _, hidden_size = hidden_states.shape
                reshaped_hidden_state = hidden_states.view(
                    batch_size, *input_dimensions, hidden_size
                )
                reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
                all_hidden_states += (hidden_states,)
                all_reshaped_hidden_states += (reshaped_hidden_state,)

            if output_attentions:
                all_self_attentions += layer_outputs[3:]

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, all_hidden_states, all_self_attentions]
                if v is not None
            )

        return Swinv2EncoderOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            reshaped_hidden_states=all_reshaped_hidden_states,
        )


class ScOTDecoder(nn.Module):
    def __init__(self, config, grid_size, pretrained_window_sizes=(0, 0, 0, 0)):
        super().__init__()
        self.num_layers = len(config.depths)
        self.config = config
        if self.config.pretrained_window_sizes is not None:
            pretrained_window_sizes = config.pretrained_window_sizes
        drop_rates_encode_decode = torch.linspace(
            0, config.drop_path_rate, 2 * sum(config.depths)
        )
        dpr = [
            x.item()
            for x in drop_rates_encode_decode[drop_rates_encode_decode.shape[0] // 2 :]
        ]
        self.layers = nn.ModuleList(
            [
                ScOTDecodeStage(
                    config=config,
                    dim=int(config.embed_dim * 2**i_layer),
                    input_resolution=(
                        grid_size[0] // (2**i_layer),
                        grid_size[1] // (2**i_layer),
                    ),
                    depth=config.depths[i_layer],
                    num_heads=config.num_heads[i_layer],
                    drop_path=dpr[
                        sum(config.depths[i_layer + 1 :]) : sum(config.depths[i_layer:])
                    ],
                    upsample=ScOTPatchUnmerging if i_layer > 0 else None,
                    upsampled_size=(
                        grid_size[0] // (2 ** (i_layer - 1)),
                        grid_size[1] // (2 ** (i_layer - 1)),
                    ),
                    pretrained_window_size=pretrained_window_sizes[i_layer],
                )
                for i_layer in reversed(range(self.num_layers))
            ]
        )

        self.gradient_checkpointing = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_dimensions: Tuple[int, int],
        skip_states: List[torch.FloatTensor],
        time: torch.Tensor,
        U_true: Optional[Tensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = False,
        output_hidden_states: Optional[bool] = False,
        output_hidden_states_before_upsampling: Optional[bool] = False,
        always_partition: Optional[bool] = False,
        return_dict: Optional[bool] = True,
    ) -> Union[Tuple, Swinv2EncoderOutput]:
        all_hidden_states = () if output_hidden_states else None
        all_reshaped_hidden_states = () if output_hidden_states else None
        all_self_attentions = () if output_attentions else None
        lambda_gate = getattr(self.config, "gate_distill_lambda", 0.0)
        if not (self.training and lambda_gate > 0.0):
            U_true = None

        if output_hidden_states:
            batch_size, _, hidden_size = hidden_states.shape
            reshaped_hidden_state = hidden_states.view(
                batch_size, *input_dimensions, hidden_size
            )
            reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
            all_hidden_states += (hidden_states,)
            all_reshaped_hidden_states += (reshaped_hidden_state,)
        gate_loss_total = 0.0

        for i, layer_module in enumerate(self.layers):
            layer_head_mask = head_mask[i] if head_mask is not None else None
            if i != 0 and skip_states[len(skip_states) - i] is not None:
                hidden_states = hidden_states + skip_states[len(skip_states) - i]

            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    layer_module.__call__,
                    hidden_states,
                    input_dimensions,
                    time,
                    U_true=U_true,
                    head_mask=layer_head_mask,
                    output_attentions=output_attentions,
                    always_partition=always_partition,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states,
                    input_dimensions,
                    time,
                    U_true=U_true,
                    head_mask=layer_head_mask,
                    output_attentions=output_attentions,
                    always_partition=always_partition,
                )

            hidden_states = layer_outputs[0]
            hidden_states_before_upsampling = layer_outputs[1]
            output_dimensions = layer_outputs[2]
            gl = getattr(layer_module, "last_gate_loss", None)
            if gl is not None:
                gate_loss_total = gate_loss_total + gl
            input_dimensions = (output_dimensions[-2], output_dimensions[-1])

            if output_hidden_states and output_hidden_states_before_upsampling:
                batch_size, _, hidden_size = hidden_states_before_upsampling.shape
                reshaped_hidden_state = hidden_states_before_upsampling.view(
                    batch_size,
                    *(output_dimensions[0], output_dimensions[1]),
                    hidden_size,
                )
                reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
                all_hidden_states += (hidden_states_before_upsampling,)
                all_reshaped_hidden_states += (reshaped_hidden_state,)
            elif output_hidden_states and not output_hidden_states_before_upsampling:
                batch_size, _, hidden_size = hidden_states.shape
                reshaped_hidden_state = hidden_states.view(
                    batch_size, *input_dimensions, hidden_size
                )
                reshaped_hidden_state = reshaped_hidden_state.permute(0, 3, 1, 2)
                all_hidden_states += (hidden_states,)
                all_reshaped_hidden_states += (reshaped_hidden_state,)

            if output_attentions:
                all_self_attentions += layer_outputs[3:]

        self.last_gate_loss = gate_loss_total

        if not return_dict:
            return tuple(
                v
                for v in [hidden_states, all_hidden_states, all_self_attentions]
                if v is not None
            )

        return Swinv2EncoderOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_self_attentions,
            reshaped_hidden_states=all_reshaped_hidden_states,
        )


class ScOT(Swinv2PreTrainedModel):
    def __init__(self, config, use_mask_token=False):
        super().__init__(config)

        self.config = config
        self.num_layers_encoder = len(config.depths)
        self.num_layers_decoder = len(config.depths)
        self.num_features = int(config.embed_dim * 2 ** (self.num_layers_encoder - 1))

        self.embeddings = ScOTEmbeddings(config, use_mask_token=use_mask_token)
        self.encoder = ScOTEncoder(config, self.embeddings.patch_grid)
        self.decoder = ScOTDecoder(config, self.embeddings.patch_grid)
        self.patch_recovery = ScOTPatchRecovery(config)

        if config.residual_model == "convnext":
            res_model = ConvNeXtBlock
        elif config.residual_model == "resnet":
            res_model = ResNetBlock
        else:
            raise ValueError("residual_model must be 'convnext' or 'resnet'")

        self.residual_blocks = nn.ModuleList(
            [
                (
                    nn.ModuleList(
                        [
                            res_model(config, config.embed_dim * 2**i)
                            for _ in range(depth)
                        ]
                    )
                    if depth > 0
                    else nn.ModuleList([nn.Identity()])
                )
                for i, depth in enumerate(config.skip_connections)
            ]
        )

        h = w = (
            config.image_size
            if isinstance(config.image_size, int)
            else config.image_size[0]
        )
        fy = torch.fft.fftfreq(h, d=1.0).abs()
        fx = torch.fft.rfftfreq(w, d=1.0).abs()
        ry = fy / (fy.max() + 1e-8)
        rx = fx / (fx.max() + 1e-8)
        r = torch.sqrt(ry[:, None] ** 2 + rx[None, :] ** 2)
        w_hf = (r / (r.max() + 1e-8)).pow(config.hf_loss_alpha)
        self.register_buffer("_hf_weight", w_hf, persistent=False)

        self.post_init()

    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, ComplexBlockMLP):
            module.reset_parameters()
        elif isinstance(module, SpectralWaveletGateBlock):
            with torch.no_grad():
                module.mode_weight[..., 0].normal_(mean=1.0, std=0.02)
                module.mode_weight[..., 1].normal_(mean=0.0, std=0.02)
                module.spec_scale.fill_(1.0)
                module.local_scale.fill_(1.0)

    def _compute_hf_weight(self, height: int, width: int, device, dtype):
        if self._hf_weight.shape == (height, width // 2 + 1):
            return self._hf_weight.to(device=device, dtype=dtype)
        fy = torch.fft.fftfreq(height, d=1.0, device=device).abs()
        fx = torch.fft.rfftfreq(width, d=1.0, device=device).abs()
        ry = fy / (fy.max() + 1e-8)
        rx = fx / (fx.max() + 1e-8)
        r = torch.sqrt(ry[:, None] ** 2 + rx[None, :] ** 2)
        return (r / (r.max() + 1e-8)).pow(self.config.hf_loss_alpha).to(dtype)

    def get_input_embeddings(self):
        return self.embeddings.patch_embeddings

    def _prune_heads(self, heads_to_prune):
        for layer, heads in heads_to_prune.items():
            self.encoder.layers[layer].attention.prune_heads(heads)
        for layer, heads in reversed(heads_to_prune.items()):
            self.decoder.layers[layer].attention.prune_heads(heads)

    def _downsample(self, image, target_size):
        amp_device = "cuda" if image.is_cuda else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            image_size = image.shape[-2]
            freqs = torch.fft.fftfreq(image_size, d=1 / image_size, device=image.device)
            sel = torch.logical_and(
                freqs >= -target_size / 2, freqs <= target_size / 2 - 1
            )
            image_hat = torch.fft.fft2(image.float(), norm="forward")
            image_hat = image_hat[:, :, sel, :][:, :, :, sel]
            out = torch.fft.ifft2(image_hat, norm="forward").real
        return out.to(image.dtype)

    def _upsample(self, image, target_size):
        amp_device = "cuda" if image.is_cuda else "cpu"
        with torch.amp.autocast(device_type=amp_device, enabled=False):
            image_size = image.shape[-2]
            image_hat = torch.fft.fft2(image.float(), norm="forward")
            image_hat = torch.fft.fftshift(image_hat)
            pad_size = (target_size - image_size) // 2
            real = F.pad(
                image_hat.real, (pad_size, pad_size, pad_size, pad_size), value=0.0
            )
            imag = F.pad(
                image_hat.imag, (pad_size, pad_size, pad_size, pad_size), value=0.0
            )
            image_hat = torch.fft.ifftshift(torch.complex(real, imag))
            out = torch.fft.ifft2(image_hat, norm="forward").real
        return out.to(image.dtype)

    def forward(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        time: Optional[torch.FloatTensor] = None,
        bool_masked_pos: Optional[torch.BoolTensor] = None,
        head_mask: Optional[torch.FloatTensor] = None,
        pixel_mask: Optional[torch.BoolTensor] = None,
        labels: Optional[torch.FloatTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, ScOTOutput]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )

        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )

        if pixel_values is None:
            raise ValueError("pixel_values cannot be None")

        head_mask = self.get_head_mask(
            head_mask, self.num_layers_encoder + self.num_layers_decoder
        )

        if isinstance(head_mask, list):
            head_mask_encoder = head_mask[: self.num_layers_encoder]
            head_mask_decoder = head_mask[self.num_layers_encoder :]
        else:
            head_mask_encoder, head_mask_decoder = head_mask.split(
                [self.num_layers_encoder, self.num_layers_decoder]
            )

        image_size = pixel_values.shape[2]
        target_image_size = (
            self.config.image_size
            if isinstance(self.config.image_size, int)
            else self.config.image_size[0]
        )
        if image_size != target_image_size:
            if image_size < target_image_size:
                pixel_values = self._upsample(pixel_values, target_image_size)
            else:
                pixel_values = self._downsample(pixel_values, target_image_size)

        embedding_output, input_dimensions = self.embeddings(
            pixel_values, bool_masked_pos=bool_masked_pos, time=time
        )

        encoder_outputs = self.encoder(
            embedding_output,
            input_dimensions,
            time,
            head_mask=head_mask_encoder,
            output_attentions=output_attentions,
            output_hidden_states=True,
            output_hidden_states_before_downsampling=True,
            return_dict=return_dict,
        )

        if return_dict:
            skip_states = list(encoder_outputs.hidden_states[1:])
        else:
            skip_states = list(encoder_outputs[1][1:])

        for i in range(len(skip_states)):
            for block in self.residual_blocks[i]:
                if isinstance(block, nn.Identity):
                    skip_states[i] = block(skip_states[i])
                else:
                    skip_states[i] = block(skip_states[i], time)

        input_dim = int(skip_states[-1].shape[1] ** 0.5)

        lambda_gate = getattr(self.config, "gate_distill_lambda", 0.0)
        u_for_distill = labels if (self.training and lambda_gate > 0.0) else None

        decoder_output = self.decoder(
            skip_states[-1],
            (input_dim, input_dim),
            time=time,
            U_true=u_for_distill,
            skip_states=skip_states[:-1],
            head_mask=head_mask_decoder,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        sequence_output = decoder_output[0]
        prediction = self.patch_recovery(sequence_output)
        if self.config.learn_residual:
            if self.config.num_channels > self.config.num_out_channels:
                base = pixel_values[:, 0 : self.config.num_out_channels]
            else:
                base = pixel_values
            prediction = prediction + base

        if image_size != target_image_size:
            if image_size > target_image_size:
                prediction = self._upsample(prediction, image_size)
            else:
                prediction = self._downsample(prediction, image_size)

        if pixel_mask is not None and labels is not None:
            prediction[pixel_mask] = labels[pixel_mask].type_as(prediction)

        loss = None
        if labels is not None:
            amp_device = "cuda" if prediction.is_cuda else "cpu"
            with torch.amp.autocast(device_type=amp_device, enabled=False):
                pred_f = prediction.float()
                lbl_f = labels.float()
                if self.config.p == 1:
                    loss_fn = F.l1_loss
                elif self.config.p == 2:
                    loss_fn = F.mse_loss
                else:
                    raise ValueError("p must be 1 or 2")
                if self.config.channel_slice_list_normalized_loss is not None:
                    slices = self.config.channel_slice_list_normalized_loss
                    loss = torch.mean(
                        torch.stack(
                            [
                                loss_fn(
                                    pred_f[:, slices[i] : slices[i + 1]],
                                    lbl_f[:, slices[i] : slices[i + 1]],
                                )
                                / (
                                    loss_fn(
                                        lbl_f[:, slices[i] : slices[i + 1]],
                                        torch.zeros_like(
                                            lbl_f[:, slices[i] : slices[i + 1]]
                                        ),
                                    )
                                    + 1e-10
                                )
                                for i in range(len(slices) - 1)
                            ]
                        )
                    )
                else:
                    loss = loss_fn(pred_f, lbl_f)

                if self.config.use_spectral and self.config.hf_loss_lambda > 0.0:
                    err = pred_f - lbl_f
                    _, _, height, width = err.shape
                    w = self._compute_hf_weight(height, width, err.device, err.dtype)
                    ef = torch.fft.rfft2(err, norm="ortho")
                    tf = torch.fft.rfft2(lbl_f, norm="ortho")
                    w_anch = 1.0 + 3.0 * w
                    num = torch.sqrt(
                        ((ef.real.square() + ef.imag.square()) * w_anch).mean() + 1e-12
                    )
                    den = torch.sqrt(
                        ((tf.real.square() + tf.imag.square()) * w_anch).mean() + 1e-12
                    )
                    loss = loss + self.config.hf_loss_lambda * (num / (den + 1e-8))

        if self.training and lambda_gate > 0.0:
            gl_total = getattr(self.decoder, "last_gate_loss", None)
            if gl_total is not None:
                loss = (loss if loss is not None else 0.0) + lambda_gate * gl_total

        if not return_dict:
            output = (prediction,) + decoder_output[1:] + encoder_outputs[1:]
            return ((loss,) + output) if loss is not None else output

        return ScOTOutput(
            loss=loss,
            output=prediction,
            hidden_states=(
                decoder_output.hidden_states + encoder_outputs.hidden_states
                if output_hidden_states is not None and output_hidden_states is True
                else None
            ),
            attentions=(
                decoder_output.attentions + encoder_outputs.attentions
                if output_attentions is not None and output_attentions is True
                else None
            ),
            reshaped_hidden_states=(
                decoder_output.reshaped_hidden_states
                + encoder_outputs.reshaped_hidden_states
                if output_hidden_states is not None and output_hidden_states is True
                else None
            ),
        )


DriftNetConfig = ScOTConfig
DriftNet = ScOT
