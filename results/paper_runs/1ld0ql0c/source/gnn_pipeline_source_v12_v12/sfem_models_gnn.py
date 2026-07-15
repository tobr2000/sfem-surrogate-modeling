#!/usr/bin/env python3
"""
models_gnn.py

Multi-head graph operator style model for the augmented SFEM dataset.

Purpose
-------
This module implements a GNN/GNO-style surrogate model that consumes the data
contract prepared in data.py / sfem_data.py:

Inputs per PyG graph:
- x:          (N, 12)
- pos:        (N, 3)
- edge_index: (2, E)
- edge_attr:  (E, 11)

Targets stored in the batch:
- u:              (N, 3)
- stress_tensor:  (N, 3, 3)
- von_mises:      (N, 1)

Model outputs:
- u:              (N, 3)
- stress_raw:     (N, 6)        # symmetric tensor components
- stress_tensor:  (N, 3, 3)
- von_mises:      (N, 1)        # derived from predicted stress_tensor
- latent:         (N, hidden_dim)
- edge_latent:    (E, hidden_dim)

This file intentionally contains:
- model code
- tensor helpers
- model-specific loss
- output adapter for shared evaluation

It intentionally does NOT contain:
- training loop
- wandb logic
- checkpoint logic
- dataset preparation
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.nn import MessagePassing
    from torch_geometric.utils import scatter
except Exception as exc:
    raise RuntimeError(
        "torch_geometric is required for models_gnn.py"
    ) from exc


# ======================================================================================
# Configuration
# ======================================================================================

@dataclass
class GNNModelDefaults:
    node_in_dim: int = 12
    edge_in_dim: int = 11
    hidden_dim: int = 128
    num_blocks: int = 6
    node_encoder_layers: int = 2
    edge_encoder_layers: int = 2
    block_mlp_layers: int = 2
    decoder_layers: int = 2
    dropout: float = 0.10
    activation: str = "gelu"
    norm_type: str = "layernorm"     # layernorm | none
    aggr: str = "mean"               # mean | add | max
    prediction_mode: str = "multi_head"  # multi_head | vm_only

    # loss weights
    w_u: float = 0.45
    w_sigma: float = 0.25
    w_vm: float = 0.20
    w_vm_sigma: float = 0.10
    w_sym: float = 0.00
    w_vm_raw_aux: float = 0.00

    # optional per-target scaling
    target_scale_u: float = 1.0
    target_scale_sigma: float = 1.0
    target_scale_vm: float = 1.0

    # boundary-aware weighting
    boundary_weight_sigma: float = 2.0
    boundary_weight_vm: float = 2.0

    # huber
    huber_delta: float = 0.5


# ======================================================================================
# Utility functions
# ======================================================================================

def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _resolve_gnn_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Resolve the effective GNN config.

    Priority:
    1) cfg["active_model_cfg"]      -> preferred when orchestrator passes resolved_cfg
    2) cfg["models"]["gnn"]         -> fallback if full config is passed directly
    3) cfg                          -> fallback for direct model_cfg usage
    """
    if cfg is None or not isinstance(cfg, dict):
        return {}

    active_model_cfg = cfg.get("active_model_cfg", None)
    if isinstance(active_model_cfg, dict):
        return active_model_cfg

    models_cfg = cfg.get("models", None)
    if isinstance(models_cfg, dict):
        gnn_cfg = models_cfg.get("gnn", None)
        if isinstance(gnn_cfg, dict):
            return gnn_cfg

    return cfg

def _resolve_prediction_mode(cfg: Optional[Dict[str, Any]]) -> str:
    d = GNNModelDefaults()
    model_cfg = _resolve_gnn_cfg(cfg)
    mode = str(_cfg_get(model_cfg, "prediction_mode", d.prediction_mode)).strip().lower()
    if mode not in {"multi_head", "vm_only"}:
        raise ValueError(f"Unsupported prediction_mode={mode!r}")
    return mode


def _active_targets_from_prediction_mode(prediction_mode: str) -> list[str]:
    if prediction_mode == "vm_only":
        return ["von_mises"]
    return ["u", "stress_tensor", "von_mises"]

def _get_supervised_vm_target(batch: Any) -> torch.Tensor:
    if hasattr(batch, "von_mises_norm"):
        return batch.von_mises_norm
    if hasattr(batch, "von_mises"):
        return batch.von_mises
    raise ValueError("batch must contain attribute: von_mises_norm or von_mises")

def _get_supervised_vm_target_raw(batch: Any) -> torch.Tensor:
    if hasattr(batch, "von_mises"):
        return batch.von_mises
    raise ValueError("batch must contain attribute: von_mises")

def _get_eval_vm_target(batch: Any) -> torch.Tensor:
    if hasattr(batch, "von_mises"):
        return batch.von_mises
    raise ValueError("batch must contain attribute: von_mises")

def _get_vm_norm_stats(cfg: Optional[Dict[str, Any]]) -> Optional[Dict[str, torch.Tensor]]:
    data_cfg = cfg.get("data", {}) if isinstance(cfg, dict) else {}
    norm_cfg = data_cfg.get("normalization_stats", None)
    if not isinstance(norm_cfg, dict):
        return None

    train_ref = norm_cfg.get("train_reference", {})
    vm_stats = train_ref.get("von_mises", {})
    if vm_stats.get("transform") != "log_then_gaussian":
        return None

    return {
        "eps": torch.tensor(float(vm_stats["eps"]), dtype=torch.float32),
        "mean": torch.tensor(vm_stats["log_mean"], dtype=torch.float32),
        "std": torch.tensor(vm_stats["log_std"], dtype=torch.float32),
    }

def invert_log_then_gaussian_torch(
    arr_norm: torch.Tensor,
    eps: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    mean = mean.to(device=arr_norm.device, dtype=arr_norm.dtype)
    std = std.to(device=arr_norm.device, dtype=arr_norm.dtype)
    eps = eps.to(device=arr_norm.device, dtype=arr_norm.dtype)

    arr_log = arr_norm * std + mean
    return torch.exp(arr_log) - eps

def get_activation(name: str) -> nn.Module:
    name = str(name).lower()
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "silu":
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unsupported activation={name!r}")


def get_norm(norm_type: str, hidden_dim: int) -> nn.Module:
    norm_type = str(norm_type).lower()
    if norm_type == "layernorm":
        return nn.LayerNorm(hidden_dim)
    if norm_type == "none":
        return nn.Identity()
    raise ValueError(f"Unsupported norm_type={norm_type!r}")


def build_symmetric_stress_tensor(stress6: torch.Tensor) -> torch.Tensor:
    """
    Convert 6 unique symmetric tensor components into a full 3x3 tensor.

    Convention:
    stress6 = [s_xx, s_yy, s_zz, s_xy, s_xz, s_yz]

    Output:
        sigma = [[s_xx, s_xy, s_xz],
                 [s_xy, s_yy, s_yz],
                 [s_xz, s_yz, s_zz]]
    """
    if stress6.ndim != 2 or stress6.shape[1] != 6:
        raise ValueError(f"Expected stress6 with shape (N, 6), got {tuple(stress6.shape)}")

    s_xx = stress6[:, 0]
    s_yy = stress6[:, 1]
    s_zz = stress6[:, 2]
    s_xy = stress6[:, 3]
    s_xz = stress6[:, 4]
    s_yz = stress6[:, 5]

    out = torch.zeros(
        (stress6.shape[0], 3, 3),
        dtype=stress6.dtype,
        device=stress6.device,
    )
    out[:, 0, 0] = s_xx
    out[:, 1, 1] = s_yy
    out[:, 2, 2] = s_zz
    out[:, 0, 1] = s_xy
    out[:, 1, 0] = s_xy
    out[:, 0, 2] = s_xz
    out[:, 2, 0] = s_xz
    out[:, 1, 2] = s_yz
    out[:, 2, 1] = s_yz
    return out


def stress_tensor_to_stress6(stress_tensor: torch.Tensor) -> torch.Tensor:
    """
    Convert (N, 3, 3) stress tensor to 6-component symmetric representation.

    Convention:
    [s_xx, s_yy, s_zz, s_xy, s_xz, s_yz]
    """
    if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
        raise ValueError(
            f"Expected stress_tensor with shape (N, 3, 3), got {tuple(stress_tensor.shape)}"
        )

    return torch.stack(
        [
            stress_tensor[:, 0, 0],
            stress_tensor[:, 1, 1],
            stress_tensor[:, 2, 2],
            0.5 * (stress_tensor[:, 0, 1] + stress_tensor[:, 1, 0]),
            0.5 * (stress_tensor[:, 0, 2] + stress_tensor[:, 2, 0]),
            0.5 * (stress_tensor[:, 1, 2] + stress_tensor[:, 2, 1]),
        ],
        dim=1,
    )


def compute_von_mises_from_stress(stress_tensor: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """
    Compute Von Mises stress from a full 3x3 stress tensor.

    Uses the standard 3D stress formula:
        vm = sqrt( 0.5 * [ (sxx-syy)^2 + (syy-szz)^2 + (szz-sxx)^2
                           + 6*(sxy^2 + sxz^2 + syz^2) ] )
    """
    if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
        raise ValueError(
            f"Expected stress_tensor with shape (N, 3, 3), got {tuple(stress_tensor.shape)}"
        )

    sxx = stress_tensor[:, 0, 0]
    syy = stress_tensor[:, 1, 1]
    szz = stress_tensor[:, 2, 2]

    sxy = 0.5 * (stress_tensor[:, 0, 1] + stress_tensor[:, 1, 0])
    sxz = 0.5 * (stress_tensor[:, 0, 2] + stress_tensor[:, 2, 0])
    syz = 0.5 * (stress_tensor[:, 1, 2] + stress_tensor[:, 2, 1])

    vm_sq = 0.5 * (
        (sxx - syy) ** 2
        + (syy - szz) ** 2
        + (szz - sxx) ** 2
        + 6.0 * (sxy ** 2 + sxz ** 2 + syz ** 2)
    )
    vm_sq = torch.clamp(vm_sq, min=0.0)
    return torch.sqrt(vm_sq + eps).unsqueeze(-1)


def stress_symmetry_loss(stress_tensor: torch.Tensor) -> torch.Tensor:
    """
    Penalize asymmetry in the predicted stress tensor.
    """
    if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
        raise ValueError(
            f"Expected stress_tensor with shape (N, 3, 3), got {tuple(stress_tensor.shape)}"
        )
    return F.mse_loss(stress_tensor, stress_tensor.transpose(1, 2))


def _safe_scale(value: float) -> float:
    value = float(value)
    if abs(value) < 1e-12:
        return 1.0
    return value


def _scaled_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    delta: float,
    scale: float = 1.0,
    reduction: str = "mean",
) -> torch.Tensor:
    scale = _safe_scale(scale)
    pred_scaled = pred / scale
    target_scaled = target / scale
    return F.huber_loss(pred_scaled, target_scaled, delta=delta, reduction=reduction)


def _get_boundary_weight_vector(
    batch: Any,
    *,
    sigma_factor: float = 2.0,
    vm_factor: float = 2.0,
) -> Dict[str, torch.Tensor]:
    if hasattr(batch, "boundary_or_fixed_mask"):
        mask = batch.boundary_or_fixed_mask
    elif hasattr(batch, "boundary_node_mask"):
        mask = batch.boundary_node_mask
    else:
        raise ValueError("batch must contain boundary_or_fixed_mask or boundary_node_mask")

    if mask.ndim != 2 or mask.shape[1] != 1:
        raise ValueError(f"Boundary mask must have shape (N, 1), got {tuple(mask.shape)}")

    mask = mask.float()
    sigma_w = 1.0 + (sigma_factor - 1.0) * mask
    vm_w = 1.0 + (vm_factor - 1.0) * mask
    return {
        "sigma": sigma_w,
        "vm": vm_w,
    }


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if value.shape != weight.shape:
        raise ValueError(f"value and weight must have same shape, got {tuple(value.shape)} vs {tuple(weight.shape)}")
    denom = torch.clamp(weight.sum(), min=1e-12)
    return (value * weight).sum() / denom

# ======================================================================================
# MLP building block
# ======================================================================================

class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        activation: str = "gelu",
        dropout: float = 0.0,
        activate_last: bool = False,
    ) -> None:
        super().__init__()

        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        act = get_activation(activation)
        layers = []

        if num_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                is_last = i == len(dims) - 2
                if (not is_last) or activate_last:
                    layers.append(act)
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ======================================================================================
# Graph operator style message block
# ======================================================================================

class GNOMessageBlock(MessagePassing):
    """
    Graph-operator-style message passing block with dynamic edge-state updates.

    Design:
    - edge state is updated from [h_i, h_j, e_ij]
    - updated edge states are aggregated to destination nodes
    - node update uses [h_i, aggregated_messages]
    - residual connection on both node and edge states
    """

    def __init__(
        self,
        hidden_dim: int,
        edge_hidden_dim: Optional[int] = None,
        mlp_layers: int = 2,
        activation: str = "gelu",
        dropout: float = 0.0,
        norm_type: str = "layernorm",
        aggr: str = "mean",
    ) -> None:
        super().__init__(aggr=aggr)

        edge_hidden_dim = int(edge_hidden_dim or hidden_dim)

        self.edge_mlp = MLP(
            in_dim=hidden_dim * 3,
            hidden_dim=edge_hidden_dim,
            out_dim=hidden_dim,
            num_layers=mlp_layers,
            activation=activation,
            dropout=dropout,
            activate_last=False,
        )

        self.node_mlp = MLP(
            in_dim=hidden_dim * 2,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=mlp_layers,
            activation=activation,
            dropout=dropout,
            activate_last=False,
        )

        self.node_norm = get_norm(norm_type, hidden_dim)
        self.edge_norm = get_norm(norm_type, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.activation = get_activation(activation)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if h.ndim != 2:
            raise ValueError(f"h must be 2D, got shape {tuple(h.shape)}")
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2:
            raise ValueError(f"edge_attr must be 2D, got shape {tuple(edge_attr.shape)}")
        if edge_attr.shape[0] != edge_index.shape[1]:
            raise ValueError(
                f"edge_attr first dim must match number of edges, got "
                f"edge_attr={tuple(edge_attr.shape)} edge_index={tuple(edge_index.shape)}"
            )

        src, dst = edge_index
        edge_input = torch.cat([h[dst], h[src], edge_attr], dim=-1)
        edge_delta = self.edge_mlp(edge_input)
        e_out = edge_attr + self.dropout(edge_delta)
        e_out = self.edge_norm(e_out)
        e_out = self.activation(e_out)

        agg_msg = scatter(e_out, dst, dim=0, dim_size=h.shape[0], reduce=self.aggr)
        node_input = torch.cat([h, agg_msg], dim=-1)
        node_delta = self.node_mlp(node_input)
        h_out = h + self.dropout(node_delta)
        h_out = self.node_norm(h_out)
        h_out = self.activation(h_out)

        return h_out, e_out

# ======================================================================================
# Main multi-head GNO model
# ======================================================================================

class MultiHeadGNO(nn.Module):
    def __init__(
        self,
        node_in_dim: int = 12,
        edge_in_dim: int = 11,
        hidden_dim: int = 128,
        num_blocks: int = 6,
        node_encoder_layers: int = 2,
        edge_encoder_layers: int = 2,
        block_mlp_layers: int = 2,
        decoder_layers: int = 2,
        dropout: float = 0.10,
        activation: str = "gelu",
        norm_type: str = "layernorm",
        aggr: str = "mean",
        prediction_mode: str = "multi_head",
    ) -> None:
        super().__init__()

        self.node_in_dim = int(node_in_dim)
        self.edge_in_dim = int(edge_in_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_blocks = int(num_blocks)
        self.prediction_mode = str(prediction_mode).strip().lower()
        if self.prediction_mode not in {"multi_head", "vm_only"}:
            raise ValueError(f"Unsupported prediction_mode={self.prediction_mode!r}")

        self.node_encoder = MLP(
            in_dim=self.node_in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=node_encoder_layers,
            activation=activation,
            dropout=dropout,
            activate_last=False,
        )

        self.edge_encoder = MLP(
            in_dim=self.edge_in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=edge_encoder_layers,
            activation=activation,
            dropout=dropout,
            activate_last=False,
        )

        self.blocks = nn.ModuleList(
            [
                GNOMessageBlock(
                    hidden_dim=hidden_dim,
                    edge_hidden_dim=hidden_dim,
                    mlp_layers=block_mlp_layers,
                    activation=activation,
                    dropout=dropout,
                    norm_type=norm_type,
                    aggr=aggr,
                )
                for _ in range(num_blocks)
            ]
        )

        if self.prediction_mode == "vm_only":
            self.vm_head = MLP(
                in_dim=hidden_dim,
                hidden_dim=hidden_dim,
                out_dim=1,
                num_layers=decoder_layers,
                activation=activation,
                dropout=dropout,
                activate_last=False,
            )
        else:
            self.u_head = MLP(
                in_dim=hidden_dim,
                hidden_dim=hidden_dim,
                out_dim=3,
                num_layers=decoder_layers,
                activation=activation,
                dropout=dropout,
                activate_last=False,
            )

            self.stress6_head = MLP(
                in_dim=hidden_dim,
                hidden_dim=hidden_dim,
                out_dim=6,
                num_layers=decoder_layers,
                activation=activation,
                dropout=dropout,
                activate_last=False,
            )


    def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
        if not hasattr(batch, "x"):
            raise ValueError("Expected PyG batch/data object with attribute 'x'")
        if not hasattr(batch, "edge_index"):
            raise ValueError("Expected PyG batch/data object with attribute 'edge_index'")
        if not hasattr(batch, "edge_attr"):
            raise ValueError("Expected PyG batch/data object with attribute 'edge_attr'")

        x = batch.x
        edge_index = batch.edge_index
        edge_attr = batch.edge_attr

        if x.ndim != 2 or x.shape[1] != self.node_in_dim:
            raise ValueError(
                f"Expected x shape (N, {self.node_in_dim}), got {tuple(x.shape)}"
            )
        if edge_attr.ndim != 2 or edge_attr.shape[1] != self.edge_in_dim:
            raise ValueError(
                f"Expected edge_attr shape (E, {self.edge_in_dim}), got {tuple(edge_attr.shape)}"
            )

        h = self.node_encoder(x)
        e = self.edge_encoder(edge_attr)

        for block in self.blocks:
            h, e = block(h=h, edge_index=edge_index, edge_attr=e)

        if self.prediction_mode == "vm_only":
            vm_pred = self.vm_head(h)
            return {
                "von_mises": vm_pred,
                "latent": h,
                "edge_latent": e,
            }

        u_pred = self.u_head(h)
        stress6_pred = self.stress6_head(h)
        stress_tensor_pred = build_symmetric_stress_tensor(stress6_pred)
        vm_pred = compute_von_mises_from_stress(stress_tensor_pred)

        return {
            "u": u_pred,
            "stress_raw": stress6_pred,
            "stress_tensor": stress_tensor_pred,
            "von_mises": vm_pred,
            "latent": h,
            "edge_latent": e,
        }


# ======================================================================================
# Model construction
# ======================================================================================

def build_gnn_model(cfg: Optional[Dict[str, Any]] = None) -> MultiHeadGNO:
    d = GNNModelDefaults()
    model_cfg = _resolve_gnn_cfg(cfg)

    model = MultiHeadGNO(
        node_in_dim=_cfg_get(model_cfg, "node_in_dim", d.node_in_dim),
        edge_in_dim=_cfg_get(model_cfg, "edge_in_dim", d.edge_in_dim),
        hidden_dim=_cfg_get(model_cfg, "hidden_dim", d.hidden_dim),
        num_blocks=_cfg_get(model_cfg, "num_blocks", d.num_blocks),
        node_encoder_layers=_cfg_get(model_cfg, "node_encoder_layers", d.node_encoder_layers),
        edge_encoder_layers=_cfg_get(model_cfg, "edge_encoder_layers", d.edge_encoder_layers),
        block_mlp_layers=_cfg_get(model_cfg, "block_mlp_layers", d.block_mlp_layers),
        decoder_layers=_cfg_get(model_cfg, "decoder_layers", d.decoder_layers),
        dropout=_cfg_get(model_cfg, "dropout", d.dropout),
        activation=_cfg_get(model_cfg, "activation", d.activation),
        norm_type=_cfg_get(model_cfg, "norm_type", d.norm_type),
        aggr=_cfg_get(model_cfg, "aggr", d.aggr),
        prediction_mode=_cfg_get(model_cfg, "prediction_mode", d.prediction_mode),
    )
    return model


# ======================================================================================
# Loss
# ======================================================================================

def gnn_loss(
    pred: Dict[str, torch.Tensor],
    batch: Any,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Multi-task supervised loss for the GNN/GNO model.

    Returns a dict so train.py can log individual components.
    """
    defaults = GNNModelDefaults()
    model_cfg = _resolve_gnn_cfg(cfg)
    prediction_mode = _resolve_prediction_mode(cfg)

    huber_delta = float(_cfg_get(model_cfg, "huber_delta", defaults.huber_delta))
    w_u = float(_cfg_get(model_cfg, "w_u", defaults.w_u))
    w_sigma = float(_cfg_get(model_cfg, "w_sigma", defaults.w_sigma))
    w_vm = float(_cfg_get(model_cfg, "w_vm", defaults.w_vm))
    w_vm_sigma = float(_cfg_get(model_cfg, "w_vm_sigma", defaults.w_vm_sigma))
    w_sym = float(_cfg_get(model_cfg, "w_sym", defaults.w_sym))
    w_vm_raw_aux = float(_cfg_get(model_cfg, "w_vm_raw_aux", defaults.w_vm_raw_aux))

    target_scale_u = float(_cfg_get(model_cfg, "target_scale_u", defaults.target_scale_u))
    target_scale_sigma = float(_cfg_get(model_cfg, "target_scale_sigma", defaults.target_scale_sigma))
    target_scale_vm = float(_cfg_get(model_cfg, "target_scale_vm", defaults.target_scale_vm))

    boundary_weight_sigma = float(
        _cfg_get(model_cfg, "boundary_weight_sigma", defaults.boundary_weight_sigma)
    )
    boundary_weight_vm = float(
        _cfg_get(model_cfg, "boundary_weight_vm", defaults.boundary_weight_vm)
    )

    if prediction_mode == "vm_only":
        if "von_mises" not in pred:
            raise ValueError("pred must contain key: 'von_mises' for vm_only mode")

        vm_pred = pred["von_mises"]
        vm_true = _get_supervised_vm_target(batch)

        if hasattr(batch, "boundary_node_mask"):
            boundary_weights = _get_boundary_weight_vector(
                batch,
                sigma_factor=boundary_weight_sigma,
                vm_factor=boundary_weight_vm,
            )
            vm_w = boundary_weights["vm"].expand_as(vm_true)
        else:
            vm_w = torch.ones_like(vm_true)

        vm_err = F.huber_loss(
            vm_pred / _safe_scale(target_scale_vm),
            vm_true / _safe_scale(target_scale_vm),
            delta=huber_delta,
            reduction="none",
        )
        loss_vm = _weighted_mean(vm_err, vm_w)

        zero = torch.zeros((), device=vm_pred.device, dtype=vm_pred.dtype)
        loss_vm_raw_aux = zero

        if w_vm_raw_aux > 0.0:
            vm_stats = _get_vm_norm_stats(cfg)
            if vm_stats is not None:
                vm_pred_raw = invert_log_then_gaussian_torch(
                    vm_pred,
                    eps=vm_stats["eps"],
                    mean=vm_stats["mean"],
                    std=vm_stats["std"],
                )
                vm_true_raw = _get_supervised_vm_target_raw(batch)
                vm_raw_w = vm_w.expand_as(vm_true_raw)

                vm_raw_err = F.huber_loss(
                    vm_pred_raw / _safe_scale(target_scale_vm),
                    vm_true_raw / _safe_scale(target_scale_vm),
                    delta=huber_delta,
                    reduction="none",
                )
                loss_vm_raw_aux = _weighted_mean(vm_raw_err, vm_raw_w)

        total = w_vm * loss_vm + w_vm_raw_aux * loss_vm_raw_aux

        return {
            "loss_total": total,
            "loss_u": zero,
            "loss_sigma": zero,
            "loss_vm": loss_vm,
            "loss_vm_raw_aux": loss_vm_raw_aux,
            "loss_vm_from_sigma": zero,
            "loss_stress_symmetry": zero,
        }

    if "u" not in pred or "stress_tensor" not in pred or "von_mises" not in pred:
        raise ValueError("pred must contain keys: 'u', 'stress_tensor', 'von_mises'")

    if not hasattr(batch, "u") or not hasattr(batch, "stress_tensor") or not hasattr(batch, "von_mises"):
        raise ValueError("batch must contain attributes: u, stress_tensor, von_mises")

    u_pred = pred["u"]
    sigma_pred = pred["stress_tensor"]
    vm_pred = pred["von_mises"]

    u_true = batch.u
    sigma_true = batch.stress_tensor
    vm_true = batch.von_mises

    if sigma_true.ndim != 3 or sigma_true.shape[1:] != (3, 3):
        raise ValueError(f"batch.stress_tensor must have shape (N, 3, 3), got {tuple(sigma_true.shape)}")

    vm_from_sigma_pred = compute_von_mises_from_stress(sigma_pred)
    sigma_true_6 = stress_tensor_to_stress6(sigma_true)
    sigma_pred_6 = stress_tensor_to_stress6(sigma_pred)

    loss_u = _scaled_huber_loss(
        u_pred,
        u_true,
        delta=huber_delta,
        scale=target_scale_u,
        reduction="mean",
    )

    boundary_weights = _get_boundary_weight_vector(
        batch,
        sigma_factor=boundary_weight_sigma,
        vm_factor=boundary_weight_vm,
    )
    sigma_w = boundary_weights["sigma"].expand_as(sigma_pred_6)
    vm_w = boundary_weights["vm"].expand_as(vm_true)

    sigma_err = F.huber_loss(
        sigma_pred_6 / _safe_scale(target_scale_sigma),
        sigma_true_6 / _safe_scale(target_scale_sigma),
        delta=huber_delta,
        reduction="none",
    )
    loss_sigma = _weighted_mean(sigma_err, sigma_w)

    vm_err = F.huber_loss(
        vm_pred / _safe_scale(target_scale_vm),
        vm_true / _safe_scale(target_scale_vm),
        delta=huber_delta,
        reduction="none",
    )
    loss_vm = _weighted_mean(vm_err, vm_w)

    vm_sigma_err = F.huber_loss(
        vm_from_sigma_pred / _safe_scale(target_scale_vm),
        vm_true / _safe_scale(target_scale_vm),
        delta=huber_delta,
        reduction="none",
    )
    loss_vm_sigma = _weighted_mean(vm_sigma_err, vm_w)

    loss_sym = torch.zeros((), device=sigma_pred.device, dtype=sigma_pred.dtype)

    total = (
        w_u * loss_u
        + w_sigma * loss_sigma
        + w_vm * loss_vm
        + w_vm_sigma * loss_vm_sigma
        + w_sym * loss_sym
    )

    return {
        "loss_total": total,
        "loss_u": loss_u,
        "loss_sigma": loss_sigma,
        "loss_vm": loss_vm,
        "loss_vm_from_sigma": loss_vm_sigma,
        "loss_stress_symmetry": loss_sym,
    }




# ======================================================================================
# Evaluation adapter
# ======================================================================================

def gnn_forward_to_eval_dict(
    pred: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Convert raw model output to the eval contract for the active targets.
    """
    prediction_mode = _resolve_prediction_mode(cfg)

    if prediction_mode == "vm_only":
        if "von_mises" not in pred:
            raise ValueError("pred is missing required key 'von_mises' for vm_only mode")

        out = {
            "von_mises_norm": pred["von_mises"],
        }

        vm_stats = _get_vm_norm_stats(cfg)
        if vm_stats is not None:
            out["von_mises"] = invert_log_then_gaussian_torch(
                pred["von_mises"],
                eps=vm_stats["eps"],
                mean=vm_stats["mean"],
                std=vm_stats["std"],
            )
        else:
            out["von_mises"] = pred["von_mises"]

        return out

    required = ("u", "stress_tensor", "von_mises")
    for key in required:
        if key not in pred:
            raise ValueError(f"pred is missing required key {key!r}")

    return {
        "u": pred["u"],
        "stress_tensor": pred["stress_tensor"],
        "von_mises": pred["von_mises"],
    }


# ======================================================================================
# Minimal self-test
# ======================================================================================

def _tiny_self_test() -> None:
    class DummyBatch:
        pass

    device = torch.device("cpu")
    n_nodes = 32
    n_edges = 96

    batch = DummyBatch()
    batch.x = torch.randn(n_nodes, 12, device=device)
    batch.edge_index = torch.randint(0, n_nodes, size=(2, n_edges), device=device)
    batch.edge_attr = torch.randn(n_edges, 11, device=device)
    batch.u = torch.randn(n_nodes, 3, device=device)
    batch.stress_tensor = torch.randn(n_nodes, 3, 3, device=device)
    batch.von_mises = torch.rand(n_nodes, 1, device=device).abs()

    model = build_gnn_model()
    pred = model(batch)
    losses = gnn_loss(pred, batch)
    eval_pred = gnn_forward_to_eval_dict(pred)

    print("[SELFTEST] pred shapes:")
    for k, v in pred.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {tuple(v.shape)}")

    print("[SELFTEST] loss keys:")
    for k, v in losses.items():
        print(f"  {k}: {float(v.detach().cpu()):.6f}")

    print("[SELFTEST] eval shapes:")
    for k, v in eval_pred.items():
        print(f"  {k}: {tuple(v.shape)}")


if __name__ == "__main__":
    _tiny_self_test()
