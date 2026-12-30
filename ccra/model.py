from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    channels: int = 128
    max_samples: int = 1280
    patch_size: int = 16
    hidden_dim: int = 256
    encoder_layers: int = 4
    attention_heads: int = 8
    dropout: float = 0.1
    text_dim: int = 768
    projection_hidden_dim: int = 512
    embedding_dim: int = 256
    backbone: str = "patch_transformer"
    conformer_filters: int = 40
    struct_module: str = "none"
    struct_dim: int = 32
    struct_kernel: int = 7
    struct_queries: int = 4
    struct_fusion: str = "residual"
    struct_share_bands: bool = False


class PatchTransformerEEGEncoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.patch = nn.Conv1d(config.channels, config.hidden_dim, kernel_size=config.patch_size, stride=config.patch_size)
        patch_count = (config.max_samples + config.patch_size - 1) // config.patch_size
        self.position = nn.Parameter(torch.empty(1, patch_count, config.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=config.hidden_dim, nhead=config.attention_heads,
            dim_feedforward=4 * config.hidden_dim, dropout=config.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, config.encoder_layers, norm=nn.LayerNorm(config.hidden_dim), enable_nested_tensor=False)
        self.pool_query = nn.Parameter(torch.empty(1, 1, config.hidden_dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.pool = nn.MultiheadAttention(config.hidden_dim, config.attention_heads, batch_first=True)
        self.pool_norm = nn.LayerNorm(config.hidden_dim)

    def forward(self, eeg: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError("Use BandPowerEEGEncoder for word-level band tokens")


class BandChannelStem(nn.Module):
    def __init__(self, hidden_dim: int, band_dim: int = 32, kernel_size: int = 1, share_bands: bool = False):
        super().__init__()
        self.band_norm = nn.LayerNorm(105)
        self.spatial_dwconv = (
            nn.Conv1d(8, 8, kernel_size, padding=kernel_size // 2, groups=8, bias=False)
            if kernel_size > 1 else None
        )
        n_band_w = 1 if share_bands else 8
        self.band_weight = nn.Parameter(torch.empty(n_band_w, 105, band_dim))
        nn.init.normal_(self.band_weight, std=1.0 / math.sqrt(105))
        self.band_bias = nn.Parameter(torch.zeros(8, band_dim))
        self.out_proj = nn.Linear(8 * band_dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, w, _ = x.shape
        u = x.reshape(b * w, 8, 105)
        u = self.band_norm(u)
        if self.spatial_dwconv is not None:
            u = self.spatial_dwconv(u)
        bw = self.band_weight.expand(8, -1, -1) if self.band_weight.shape[0] == 1 else self.band_weight
        u = torch.einsum("bnc,ncd->bnd", u, bw) + self.band_bias
        return self.out_proj(u.reshape(b, w, -1))


class BandPowerEEGEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, max_w: int = 56):
        super().__init__()
        self.config = cfg
        self.proj = nn.Linear(840, cfg.hidden_dim)
        self.position = nn.Parameter(torch.empty(1, max_w, cfg.hidden_dim))
        nn.init.normal_(self.position, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=cfg.hidden_dim, nhead=cfg.attention_heads,
            dim_feedforward=4 * cfg.hidden_dim, dropout=cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, cfg.encoder_layers, norm=nn.LayerNorm(cfg.hidden_dim))
        self.pool_query = nn.Parameter(torch.empty(1, 1, cfg.hidden_dim))
        nn.init.normal_(self.pool_query, std=0.02)
        self.pool = nn.MultiheadAttention(cfg.hidden_dim, cfg.attention_heads, batch_first=True)
        self.pool_norm = nn.LayerNorm(cfg.hidden_dim)

        self.band_branch = None
        if cfg.struct_module in ("band_stem", "band_conv_stem"):
            k = 1 if cfg.struct_module == "band_stem" else cfg.struct_kernel
            self.band_branch = BandChannelStem(cfg.hidden_dim, cfg.struct_dim, k, cfg.struct_share_bands)
        elif cfg.struct_module != "none":
            raise ValueError(f"Unknown struct_module: {cfg.struct_module}")
        if self.band_branch is not None and cfg.struct_fusion == "replace":
            self.proj = None

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.band_branch is not None and self.config.struct_fusion == "replace":
            h = self.band_branch(x) + self.position[:, :x.shape[1]]
        elif self.band_branch is not None:
            h = self.proj(x) + self.band_branch(x) + self.position[:, :x.shape[1]]
        else:
            h = self.proj(x) + self.position[:, :x.shape[1]]
        h = self.transformer(h, src_key_padding_mask=~mask.bool())
        q = self.pool_query.expand(x.shape[0], -1, -1)
        pooled, _ = self.pool(q, h, h, key_padding_mask=~mask.bool(), need_weights=False)
        return self.pool_norm(pooled[:, 0])


def projection(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Module:
    return nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, output_dim))


class RetrievalModel(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.eeg_encoder = PatchTransformerEEGEncoder(config)
        self.eeg_projection = projection(config.hidden_dim, config.projection_hidden_dim, config.embedding_dim)
        self.text_projection = projection(config.text_dim, config.projection_hidden_dim, config.embedding_dim)

    def encode_eeg(self, eeg: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        return self.eeg_projection(self.eeg_encoder(eeg, valid_mask)).float()

    def encode_text(self, frozen_text_features: torch.Tensor) -> torch.Tensor:
        return self.text_projection(frozen_text_features.detach().float()).float()

    @staticmethod
    def prefix(vectors: torch.Tensor, dimension: int) -> torch.Tensor:
        return F.normalize(vectors[..., :dimension].float(), dim=-1)

    def score(self, eeg_vectors: torch.Tensor, text_vectors: torch.Tensor, dimension: int, temperature: float) -> torch.Tensor:
        eeg = self.prefix(eeg_vectors, dimension)
        text = self.prefix(text_vectors, dimension)
        return (eeg @ text.transpose(0, 1)) / temperature


def build_model(mcfg: dict, device: str) -> RetrievalModel:
    # Keep the original init order so checkpoint keys and RNG draws are unchanged.
    model = RetrievalModel(ModelConfig(**mcfg)).to(device)
    model.eeg_encoder = BandPowerEEGEncoder(ModelConfig(**mcfg)).to(device)
    return model
