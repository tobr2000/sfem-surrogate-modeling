#!/usr/bin/env python3
"""
sfem_models_ffn.py

Plain feed-forward baseline for the SFEM surrogate pipeline.

The model is intentionally node-local: it does not use graph message passing,
physics losses, or staged surrogate inputs. It predicts only normalized
von-Mises stress. Raw-space von-Mises evaluation is handled by sfem_eval.py via
the cached per-sample normalization metadata in each batch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from sfem_models_pinn import denormalize_von_mises_from_batch_stats, infer_nominal_force_from_load_class


@dataclass
class FFNModelDefaults:
    hidden_dim: int = 256
    num_layers: int = 5
    dropout: float = 0.05
    activation: str = "gelu"
    norm_type: str = "layernorm"
    include_pos: bool = True
    include_pos_m33: bool = True
    include_x: bool = True
    include_boundary_features: bool = True
    include_load_onehot: bool = True
    include_log_load_magnitude: bool = True
    load_small: float = 20.0
    load_medium: float = 200.0
    load_large: float = 2000.0
    huber_delta: float = 1.0


def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _resolve_ffn_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if cfg is None or not isinstance(cfg, dict):
        return {}

    active_model_cfg = cfg.get("active_model_cfg", None)
    if isinstance(active_model_cfg, dict):
        return active_model_cfg

    models_cfg = cfg.get("models", None)
    if isinstance(models_cfg, dict):
        ffn_cfg = models_cfg.get("ffn", None)
        if isinstance(ffn_cfg, dict):
            return ffn_cfg

    return cfg


def _make_activation(name: str) -> nn.Module:
    name = str(name).strip().lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported FFN activation={name!r}")


def _make_norm(norm_type: str, dim: int) -> nn.Module:
    norm_type = str(norm_type).strip().lower()
    if norm_type in {"none", "identity", ""}:
        return nn.Identity()
    if norm_type == "layernorm":
        return nn.LayerNorm(dim)
    if norm_type == "batchnorm":
        return nn.BatchNorm1d(dim)
    raise ValueError(f"Unsupported FFN norm_type={norm_type!r}")


class VonMisesFFN(nn.Module):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        d = FFNModelDefaults()
        model_cfg = _resolve_ffn_cfg(cfg)

        self.include_pos = bool(_cfg_get(model_cfg, "include_pos", d.include_pos))
        self.include_pos_m33 = bool(_cfg_get(model_cfg, "include_pos_m33", d.include_pos_m33))
        self.include_x = bool(_cfg_get(model_cfg, "include_x", d.include_x))
        self.include_boundary_features = bool(
            _cfg_get(model_cfg, "include_boundary_features", d.include_boundary_features)
        )
        self.include_load_onehot = bool(
            _cfg_get(model_cfg, "include_load_onehot", d.include_load_onehot)
        )
        self.include_log_load_magnitude = bool(
            _cfg_get(model_cfg, "include_log_load_magnitude", d.include_log_load_magnitude)
        )
        self.load_small = float(_cfg_get(model_cfg, "load_small", d.load_small))
        self.load_medium = float(_cfg_get(model_cfg, "load_medium", d.load_medium))
        self.load_large = float(_cfg_get(model_cfg, "load_large", d.load_large))

        input_dim = 0
        input_dim += 3 if self.include_pos else 0
        input_dim += 3 if self.include_pos_m33 else 0
        input_dim += 12 if self.include_x else 0
        input_dim += 7 if self.include_boundary_features else 0
        input_dim += 3 if self.include_load_onehot else 0
        input_dim += 1 if self.include_log_load_magnitude else 0
        if input_dim <= 0:
            raise ValueError("FFN input_dim is zero; enable at least one input feature group.")
        self.input_dim = int(input_dim)

        hidden_dim = int(_cfg_get(model_cfg, "hidden_dim", d.hidden_dim))
        num_layers = int(_cfg_get(model_cfg, "num_layers", d.num_layers))
        dropout = float(_cfg_get(model_cfg, "dropout", d.dropout))
        activation = str(_cfg_get(model_cfg, "activation", d.activation))
        norm_type = str(_cfg_get(model_cfg, "norm_type", d.norm_type))

        layers: list[nn.Module] = []
        in_dim = self.input_dim
        for _ in range(max(num_layers, 1)):
            layers.append(nn.Linear(in_dim, hidden_dim))
            layers.append(_make_norm(norm_type, hidden_dim))
            layers.append(_make_activation(activation))
            if dropout > 0.0:
                layers.append(nn.Dropout(dropout))
            in_dim = hidden_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def _node_load_features(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        node_batch = batch["batch"].long()
        sample_load_idx = batch["load_class_idx"].long().view(-1)
        sample_load_onehot = batch["load_class_onehot"].float().view(-1, 3)

        out: Dict[str, torch.Tensor] = {}
        if self.include_load_onehot:
            out["load_onehot"] = sample_load_onehot[node_batch]

        if self.include_log_load_magnitude:
            nominal_force = infer_nominal_force_from_load_class(
                sample_load_idx,
                small=self.load_small,
                medium=self.load_medium,
                large=self.load_large,
            ).to(device=sample_load_onehot.device, dtype=sample_load_onehot.dtype)
            out["log_load_magnitude"] = torch.log10(torch.clamp(nominal_force[node_batch], min=1e-12)).view(-1, 1)

        return out

    def build_node_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        parts: list[torch.Tensor] = []

        if self.include_pos:
            parts.append(batch["pos"].float())
        if self.include_pos_m33:
            parts.append(batch["pos_m33"].float() if "pos_m33" in batch else batch["pos"].float())
        if self.include_x:
            parts.append(batch["x"].float())
        if self.include_boundary_features:
            parts.extend([
                batch["fixed_facet"].float(),
                batch["normals"].float(),
                batch["boundary_distance"].float(),
                batch["sdf"].float(),
            ])

        load_features = self._node_load_features(batch)
        if self.include_load_onehot:
            parts.append(load_features["load_onehot"])
        if self.include_log_load_magnitude:
            parts.append(load_features["log_load_magnitude"])

        x = torch.cat(parts, dim=1)
        if x.shape[1] != self.input_dim:
            raise ValueError(f"FFN input feature width mismatch: expected {self.input_dim}, got {x.shape[1]}")
        return x

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        features = self.build_node_features(batch)
        von_mises_norm = self.net(features)
        return {"von_mises_norm": von_mises_norm}


def build_ffn_model(cfg: Optional[Dict[str, Any]] = None) -> VonMisesFFN:
    return VonMisesFFN(cfg)


def ffn_loss(
    pred: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    d = FFNModelDefaults()
    model_cfg = _resolve_ffn_cfg(cfg)
    huber_delta = float(_cfg_get(model_cfg, "huber_delta", d.huber_delta))

    loss_vm_norm = F.huber_loss(
        pred["von_mises_norm"],
        batch["von_mises_norm"],
        delta=huber_delta,
        reduction="mean",
    )
    pred_vm_raw = denormalize_von_mises_from_batch_stats(pred["von_mises_norm"], batch)
    loss_vm_raw = F.huber_loss(
        pred_vm_raw,
        batch["von_mises"],
        delta=huber_delta,
        reduction="mean",
    )
    return {
        "loss_total": loss_vm_norm,
        "loss_vm_norm": loss_vm_norm,
        "loss_vm": loss_vm_raw.detach(),
    }


def ffn_forward_to_eval_dict(
    pred: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    return {"von_mises_norm": pred["von_mises_norm"]}


def _self_test() -> None:
    n = 8
    batch = {
        "pos": torch.randn(n, 3),
        "pos_m33": torch.randn(n, 3),
        "x": torch.randn(n, 12),
        "fixed_facet": torch.zeros(n, 2),
        "normals": torch.randn(n, 3),
        "boundary_distance": torch.rand(n, 1),
        "sdf": torch.rand(n, 1),
        "load_class_idx": torch.tensor([0, 2]),
        "load_class_onehot": torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        "batch": torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
        "von_mises_norm": torch.randn(n, 1),
        "von_mises": torch.rand(n, 1),
        "vm_norm_eps": torch.tensor([1e-6, 1e-6]),
        "vm_norm_mean": torch.tensor([0.0, 0.0]),
        "vm_norm_std": torch.tensor([1.0, 1.0]),
    }
    model = build_ffn_model()
    pred = model(batch)
    losses = ffn_loss(pred, batch)
    eval_pred = ffn_forward_to_eval_dict(pred)
    print("[SELFTEST] pred:", {k: tuple(v.shape) for k, v in pred.items()})
    print("[SELFTEST] losses:", {k: float(v.detach()) for k, v in losses.items()})
    print("[SELFTEST] eval_pred:", list(eval_pred.keys()))


if __name__ == "__main__":
    _self_test()
