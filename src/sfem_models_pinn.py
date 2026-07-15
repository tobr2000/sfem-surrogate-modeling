#!/usr/bin/env python3
"""
sfem_models_pinn.py

Always-physics hybrid PINN model for the SFEM surrogate pipeline.

Design intent
-------------
This version removes the practical "physics on/off" model behavior as a modeling
choice. The PINN route is always physics-informed.

Important compatibility note
----------------------------
The current orchestrator / eval path may still pass `compute_physics=False`
during validation. To avoid breaking the pipeline before we patch those files,
the forward signature still accepts that argument, but it is intentionally ignored.
Physics terms are always computed.

Expected PINN batch contract
----------------------------
The batch is expected to be a dict with at least:
- pos:                  (N, 3)
- u:                    (N, 3)
- stress_tensor:        (N, 3, 3)
- von_mises:            (N, 1)
- fixed_facet:          (N, 2)
- normals:              (N, 3)
- boundary_distance:    (N, 1)
- boundary_node_mask:   (N, 1)      or boundary_or_fixed_mask: (N, 1)
- load_class_idx:       (B,)
- load_class_onehot:    (B, 3)
- batch:                (N,)
- ptr:                  (B+1)

Model outputs
-------------
Always returns:
- u:                        (N, 3)
- strain_tensor:            (N, 3, 3)
- constitutive_sigma:       (N, 3, 3)
- stress_correction_raw:    (N, 6)
- stress_correction_tensor: (N, 3, 3)
- stress_tensor:            (N, 3, 3)    # constitutive + correction
- von_mises:                (N, 1)       # derived from stress_tensor
- body_force:               (N, 3)
- equilibrium_residual:     (N, 3)
- latent:                   (N, H)
- effective_youngs_modulus: scalar tensor
- effective_poissons_ratio: scalar tensor

Scientific positioning
----------------------
This is a strong hybrid PINN:
- displacement field u(x) is the primary physical field
- strain is derived from autograd on u(x)
- constitutive stress is derived from strain
- final stress is constitutive stress plus a learned correction field
- von Mises is derived from the final stress tensor
- equilibrium residual uses div(sigma) + b_hat
- fixed-node displacement is penalized via Dirichlet loss

This is still not a perfect full PINN reconstruction of the original FEM problem,
because the dataset does not provide the true applied nodal load vectors or
complete Neumann traction boundary conditions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import jacfwd, vmap

from sfem_models_gnn import build_gnn_model

try:
    from torch_geometric.utils import scatter
except Exception as exc:
    raise RuntimeError("torch_geometric is required for sfem_models_pinn.py") from exc


# ======================================================================================
# Configuration
# ======================================================================================

@dataclass
class PINNModelDefaults:
    coord_dim: int = 3
    node_aux_dim: int = 6          # fixed_facet(2) + normals(3) + boundary_distance(1)
    load_embed_dim: int = 16
    graph_node_in_dim: int = 92    # x(12) + load_embed(16) + stage1_node_feat(64)
    graph_edge_in_dim: int = 11
    graph_hidden_dim: int = 128
    graph_num_blocks: int = 4
    graph_node_encoder_layers: int = 2
    graph_edge_encoder_layers: int = 2
    graph_block_mlp_layers: int = 2
    graph_context_dim: int = 64
    stage1_node_feature_dim: int = 64
    graph_aggr: str = "sum"
    hidden_dim: int = 128
    trunk_layers: int = 6
    trunk_hidden_layers: int = 2
    head_layers: int = 2
    dropout: float = 0.00
    activation: str = "tanh"
    norm_type: str = "layernorm"   # layernorm | none

    # material handling
    learn_material: bool = True
    youngs_modulus: float = 2.303e9
    poissons_ratio: float = 0.4002
    youngs_modulus_min: float = 1.0e8
    youngs_modulus_max: float = 1.0e10
    poissons_ratio_min: float = 0.20
    poissons_ratio_max: float = 0.49

    # nominal load magnitudes by class
    load_small: float = 20.0
    load_medium: float = 200.0
    load_large: float = 2000.0

    # bounded body-force correction
    body_force_limit: float = 1.0e-2

    # staged surrogate refinement
    use_stage1_gnn: bool = True
    stage1_trainable: bool = False
    stage1_fuse_latent: bool = True
    stage1_fuse_u: bool = True
    stage1_fuse_sigma: bool = True
    stage1_fuse_vm: bool = True
    stage1_residual_u: bool = True
    freeze_stage1_norms_in_eval: bool = True
    learn_refinement_scale: bool = True
    refinement_scale_init: float = 1.0
    use_vm_norm_residual_head: bool = True
    vm_norm_residual_limit: float = 3.0

    # supervised / physics loss weights
    w_u: float = 0.20
    w_sigma: float = 0.20
    w_vm: float = 0.10
    w_vm_norm: float = 0.25
    w_const: float = 0.03  # regularize correction away from constitutive baseline
    w_eq: float = 0.20
    w_bc: float = 0.10
    w_sym: float = 0.01
    w_vm_sigma: float = 0.03
    w_load_reg: float = 0.01

    # optional per-target scaling
    target_scale_u: float = 1.0
    target_scale_sigma: float = 1.0
    target_scale_vm: float = 1.0
    target_scale_const: float = 1.0
    target_scale_eq: float = 1.0

    # boundary-aware weighting
    boundary_weight_eq: float = 2.0

    # supervised-loss Huber
    huber_delta: float = 0.5

    # dedicated equilibrium Huber
    equilibrium_huber_delta: float = 0.5

    # training schedule
    supervised_only_warmup_epochs: int = 0
    physics_ramp_epochs: int = 0

    # coordinate handling
    use_pos_m33_for_derivatives: bool = True
    derivative_scale_mode: str = "sample_extent_chain_rule"
    detach_graph_context_for_physics: bool = True


# ======================================================================================
# Helpers
# ======================================================================================

def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _resolve_pinn_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Resolve the effective PINN config.

    Priority:
    1) cfg["active_model_cfg"]
    2) cfg["models"]["pinn"]
    3) cfg
    """
    if cfg is None or not isinstance(cfg, dict):
        return {}

    active_model_cfg = cfg.get("active_model_cfg", None)
    if isinstance(active_model_cfg, dict):
        return active_model_cfg

    models_cfg = cfg.get("models", None)
    if isinstance(models_cfg, dict):
        pinn_cfg = models_cfg.get("pinn", None)
        if isinstance(pinn_cfg, dict):
            return pinn_cfg

    return cfg

def _resolve_and_validate_hybrid_modes(cfg: Optional[Dict[str, Any]]) -> Dict[str, str]:
    model_cfg = _resolve_pinn_cfg(cfg)

    pinn_mode = str(model_cfg.get("pinn_mode", "strict_hybrid")).strip().lower()
    supervision_mode = str(model_cfg.get("supervision_mode", "u_sigma_vm")).strip().lower()
    material_mode = str(model_cfg.get("material_mode", "learn_bounded")).strip().lower()
    body_force_mode = str(model_cfg.get("body_force_mode", "bounded_correction")).strip().lower()
    boundary_treatment_mode = str(
        model_cfg.get("boundary_treatment_mode", "dirichlet_only")
    ).strip().lower()

    supported_pinn_modes = {"strict_hybrid", "staged_refinement"}
    supported_supervision_modes = {"u_only", "u_sigma", "u_sigma_vm"}
    supported_material_modes = {"fixed", "learn_bounded"}
    supported_body_force_modes = {"off", "bounded_correction"}
    supported_boundary_modes = {"dirichlet_only", "boundary_weighted_dirichlet"}

    if pinn_mode not in supported_pinn_modes:
        raise ValueError(
            f"Unsupported pinn_mode={pinn_mode!r}. "
            f"Supported for the current implementation: {sorted(supported_pinn_modes)}"
        )
    if supervision_mode not in supported_supervision_modes:
        raise ValueError(
            f"Unsupported supervision_mode={supervision_mode!r}. "
            f"Supported: {sorted(supported_supervision_modes)}"
        )
    if material_mode not in supported_material_modes:
        raise ValueError(
            f"Unsupported material_mode={material_mode!r}. "
            f"Supported for the current implementation: {sorted(supported_material_modes)}"
        )
    if body_force_mode not in supported_body_force_modes:
        raise ValueError(
            f"Unsupported body_force_mode={body_force_mode!r}. "
            f"Supported for the current implementation: {sorted(supported_body_force_modes)}"
        )
    if boundary_treatment_mode not in supported_boundary_modes:
        raise ValueError(
            f"Unsupported boundary_treatment_mode={boundary_treatment_mode!r}. "
            f"Supported: {sorted(supported_boundary_modes)}"
        )

    return {
        "pinn_mode": pinn_mode,
        "supervision_mode": supervision_mode,
        "material_mode": material_mode,
        "body_force_mode": body_force_mode,
        "boundary_treatment_mode": boundary_treatment_mode,
    }


def _resolve_stage1_gnn_cfg(cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    model_cfg = _resolve_pinn_cfg(cfg)
    stage1_cfg = model_cfg.get("stage1_gnn", {})
    if not isinstance(stage1_cfg, dict):
        return {}

    full_cfg = cfg if isinstance(cfg, dict) else {}
    gnn_base = full_cfg.get("models", {}).get("gnn", {}) if isinstance(full_cfg.get("models", {}), dict) else {}
    if not isinstance(gnn_base, dict):
        gnn_base = {}

    merged = dict(gnn_base)
    override_model_cfg = stage1_cfg.get("model_cfg", {})
    if isinstance(override_model_cfg, dict):
        merged.update(override_model_cfg)

    # Stage-1 refinement relies on a coarse displacement field from the surrogate.
    merged["prediction_mode"] = str(merged.get("prediction_mode", "multi_head")).strip().lower()
    return {
        "enabled": bool(stage1_cfg.get("enabled", PINNModelDefaults.use_stage1_gnn)),
        "trainable": bool(stage1_cfg.get("trainable", PINNModelDefaults.stage1_trainable)),
        "checkpoint_path": stage1_cfg.get("checkpoint_path", None),
        "strict_checkpoint_load": bool(stage1_cfg.get("strict_checkpoint_load", True)),
        "model_cfg": merged,
    }


class _AttrBatchView:
    def __init__(self, payload: Dict[str, torch.Tensor]) -> None:
        self.__dict__.update(payload)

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
    if name == "tanh":
        return nn.Tanh()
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
    Convention:
    stress6 = [s_xx, s_yy, s_zz, s_xy, s_xz, s_yz]
    """
    if stress6.ndim != 2 or stress6.shape[1] != 6:
        raise ValueError(f"Expected stress6 with shape (N, 6), got {tuple(stress6.shape)}")

    s_xx = stress6[:, 0]
    s_yy = stress6[:, 1]
    s_zz = stress6[:, 2]
    s_xy = stress6[:, 3]
    s_xz = stress6[:, 4]
    s_yz = stress6[:, 5]

    row0 = torch.stack([s_xx, s_xy, s_xz], dim=1)
    row1 = torch.stack([s_xy, s_yy, s_yz], dim=1)
    row2 = torch.stack([s_xz, s_yz, s_zz], dim=1)

    return torch.stack([row0, row1, row2], dim=1)


def stress_tensor_to_stress6(stress_tensor: torch.Tensor) -> torch.Tensor:
    if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
        raise ValueError(f"Expected stress_tensor with shape (N, 3, 3), got {tuple(stress_tensor.shape)}")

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
    if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
        raise ValueError(f"Expected stress_tensor with shape (N, 3, 3), got {tuple(stress_tensor.shape)}")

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
    return F.mse_loss(stress_tensor, stress_tensor.transpose(1, 2))


def infer_nominal_force_from_load_class(
    load_class_idx: torch.Tensor,
    small: float,
    medium: float,
    large: float,
) -> torch.Tensor:
    values = torch.empty_like(load_class_idx, dtype=torch.float32)
    values[load_class_idx == 0] = float(small)
    values[load_class_idx == 1] = float(medium)
    values[load_class_idx == 2] = float(large)
    return values.unsqueeze(-1)


def _safe_scale(value: float) -> float:
    value = float(value)
    if abs(value) < 1e-12:
        return 1.0
    return value


def _weighted_mean(value: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    if value.shape != weight.shape:
        raise ValueError(
            f"value and weight must have same shape, got {tuple(value.shape)} vs {tuple(weight.shape)}"
        )
    denom = torch.clamp(weight.sum(), min=1e-12)
    return (value * weight).sum() / denom


def _get_boundary_mask(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    if "boundary_or_fixed_mask" in batch:
        mask = batch["boundary_or_fixed_mask"]
    elif "boundary_node_mask" in batch:
        mask = batch["boundary_node_mask"]
    else:
        raise ValueError("PINN batch must contain boundary_or_fixed_mask or boundary_node_mask")

    if mask.ndim != 2 or mask.shape[1] != 1:
        raise ValueError(f"Boundary mask must have shape (N, 1), got {tuple(mask.shape)}")
    return mask.float()

def normalize_von_mises_from_batch_stats(
    von_mises: torch.Tensor,
    batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    required = ("batch", "vm_norm_eps", "vm_norm_mean", "vm_norm_std")
    for key in required:
        if key not in batch:
            raise ValueError(f"batch is missing required key {key!r} for von_mises normalization")

    if von_mises.ndim != 2 or von_mises.shape[1] != 1:
        raise ValueError(f"Expected von_mises shape (N, 1), got {tuple(von_mises.shape)}")

    batch_idx = batch["batch"].long().view(-1)
    eps_per_sample = batch["vm_norm_eps"].view(-1).to(device=von_mises.device, dtype=von_mises.dtype)
    mean_per_sample = batch["vm_norm_mean"].view(-1).to(device=von_mises.device, dtype=von_mises.dtype)
    std_per_sample = batch["vm_norm_std"].view(-1).to(device=von_mises.device, dtype=von_mises.dtype)

    eps_nodes = eps_per_sample[batch_idx].view(-1, 1)
    mean_nodes = mean_per_sample[batch_idx].view(-1, 1)
    std_nodes = std_per_sample[batch_idx].view(-1, 1)

    vm_log = torch.log(torch.clamp(von_mises, min=0.0) + eps_nodes)
    return (vm_log - mean_nodes) / torch.clamp(std_nodes, min=1e-12)


def denormalize_von_mises_from_batch_stats(
    von_mises_norm: torch.Tensor,
    batch: Dict[str, torch.Tensor],
) -> torch.Tensor:
    required = ("batch", "vm_norm_eps", "vm_norm_mean", "vm_norm_std")
    for key in required:
        if key not in batch:
            raise ValueError(f"batch is missing required key {key!r} for von_mises denormalization")

    if von_mises_norm.ndim != 2 or von_mises_norm.shape[1] != 1:
        raise ValueError(f"Expected von_mises_norm shape (N, 1), got {tuple(von_mises_norm.shape)}")

    batch_idx = batch["batch"].long().view(-1)
    eps_per_sample = batch["vm_norm_eps"].view(-1).to(device=von_mises_norm.device, dtype=von_mises_norm.dtype)
    mean_per_sample = batch["vm_norm_mean"].view(-1).to(device=von_mises_norm.device, dtype=von_mises_norm.dtype)
    std_per_sample = batch["vm_norm_std"].view(-1).to(device=von_mises_norm.device, dtype=von_mises_norm.dtype)

    eps_nodes = eps_per_sample[batch_idx].view(-1, 1)
    mean_nodes = mean_per_sample[batch_idx].view(-1, 1)
    std_nodes = std_per_sample[batch_idx].view(-1, 1)

    vm_log = von_mises_norm * torch.clamp(std_nodes, min=1e-12) + mean_nodes
    return torch.clamp(torch.exp(vm_log) - eps_nodes, min=0.0)

# ======================================================================================
# MLP
# ======================================================================================

class MLP(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        out_dim: int,
        num_layers: int = 2,
        activation: str = "tanh",
        dropout: float = 0.0,
        norm_type: str = "none",
        activate_last: bool = False,
    ) -> None:
        super().__init__()
        if num_layers < 1:
            raise ValueError("num_layers must be >= 1")

        layers = []

        if num_layers == 1:
            layers.append(nn.Linear(in_dim, out_dim))
        else:
            dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
            for i in range(len(dims) - 1):
                layers.append(nn.Linear(dims[i], dims[i + 1]))
                is_last = i == len(dims) - 2
                if (not is_last) or activate_last:
                    if norm_type != "none":
                        layers.append(get_norm(norm_type, dims[i + 1]))
                    layers.append(get_activation(activation))
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GraphContextBlock(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        mlp_layers: int = 2,
        activation: str = "tanh",
        dropout: float = 0.0,
        norm_type: str = "layernorm",
        aggr: str = "sum",
    ) -> None:
        super().__init__()

        self.aggr = str(aggr).strip().lower()
        if self.aggr not in {"sum", "mean", "max", "add"}:
            raise ValueError(f"Unsupported graph aggregation mode={aggr!r}")

        self.edge_mlp = MLP(
            in_dim=hidden_dim * 3,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=mlp_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )
        self.node_mlp = MLP(
            in_dim=hidden_dim * 2,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=mlp_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )
        self.edge_norm = get_norm(norm_type, hidden_dim)
        self.node_norm = get_norm(norm_type, hidden_dim)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.activation = get_activation(activation)

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            raise ValueError(f"edge_index must have shape (2, E), got {tuple(edge_index.shape)}")
        if edge_attr.ndim != 2 or edge_attr.shape[0] != edge_index.shape[1]:
            raise ValueError(
                f"edge_attr must have shape (E, H), got edge_attr={tuple(edge_attr.shape)} "
                f"for edge_index={tuple(edge_index.shape)}"
            )

        src, dst = edge_index.long()
        edge_input = torch.cat([h[dst], h[src], edge_attr], dim=-1)
        edge_delta = self.edge_mlp(edge_input)
        e_out = self.activation(self.edge_norm(edge_attr + self.dropout(edge_delta)))

        reduce = "add" if self.aggr == "sum" else self.aggr
        agg_msg = scatter(e_out, dst, dim=0, dim_size=h.shape[0], reduce=reduce)
        node_input = torch.cat([h, agg_msg], dim=-1)
        node_delta = self.node_mlp(node_input)
        h_out = self.activation(self.node_norm(h + self.dropout(node_delta)))
        return h_out, e_out


# ======================================================================================
# PINN model
# ======================================================================================

class HybridPINN(nn.Module):
    """
    Always-physics hybrid PINN.

    Primary physical field:
        u(x)

    Derived fields:
        strain -> constitutive_sigma

    Hybrid correction:
        stress_tensor = constitutive_sigma + learned symmetric correction

    Derived scalar:
        von_mises = vm(stress_tensor)

    Physics residual:
        div(stress_tensor) + body_force
    """

    def __init__(
            self,
            coord_dim: int = 3,
            node_aux_dim: int = 6,
            load_embed_dim: int = 16,
            graph_node_in_dim: int = 92,
            graph_edge_in_dim: int = 11,
            graph_hidden_dim: int = 128,
            graph_num_blocks: int = 4,
            graph_node_encoder_layers: int = 2,
            graph_edge_encoder_layers: int = 2,
            graph_block_mlp_layers: int = 2,
            graph_context_dim: int = 64,
            stage1_node_feature_dim: int = 64,
            graph_aggr: str = "sum",
            hidden_dim: int = 128,
            trunk_layers: int = 6,
            trunk_hidden_layers: int = 2,
            head_layers: int = 2,
            dropout: float = 0.00,
            activation: str = "tanh",
            norm_type: str = "layernorm",
            learn_material: bool = True,
            youngs_modulus: float = 2.303e9,
            poissons_ratio: float = 0.4002,
            youngs_modulus_min: float = 1.0e8,
            youngs_modulus_max: float = 1.0e10,
            poissons_ratio_min: float = 0.20,
            poissons_ratio_max: float = 0.49,
            load_small: float = 20.0,
            load_medium: float = 200.0,
            load_large: float = 2000.0,
            body_force_limit: float = 1.0e-2,
            body_force_mode: str = "bounded_correction",
            use_stage1_gnn: bool = True,
            stage1_gnn_cfg: Optional[Dict[str, Any]] = None,
            stage1_trainable: bool = False,
            stage1_fuse_latent: bool = True,
            stage1_fuse_u: bool = True,
            stage1_fuse_sigma: bool = True,
            stage1_fuse_vm: bool = True,
            stage1_residual_u: bool = True,
            learn_refinement_scale: bool = True,
            refinement_scale_init: float = 1.0,
            use_vm_norm_residual_head: bool = True,
            vm_norm_residual_limit: float = 3.0,
            use_pos_m33_for_derivatives: bool = True,
            derivative_scale_mode: str = "sample_extent_chain_rule",
            detach_graph_context_for_physics: bool = True,
    ) -> None:
        super().__init__()

        self.requires_autograd_in_eval = True
        self.body_force_mode = str(body_force_mode).strip().lower()

        self.coord_dim = int(coord_dim)
        self.node_aux_dim = int(node_aux_dim)
        self.load_embed_dim = int(load_embed_dim)
        self.graph_node_in_dim = int(graph_node_in_dim)
        self.graph_edge_in_dim = int(graph_edge_in_dim)
        self.graph_hidden_dim = int(graph_hidden_dim)
        self.graph_context_dim = int(graph_context_dim)
        self.stage1_node_feature_dim = int(stage1_node_feature_dim)
        self.hidden_dim = int(hidden_dim)
        self.use_pos_m33_for_derivatives = bool(use_pos_m33_for_derivatives)
        self.derivative_scale_mode = str(derivative_scale_mode).strip().lower()
        self.detach_graph_context_for_physics = bool(detach_graph_context_for_physics)
        self.use_stage1_gnn = bool(use_stage1_gnn)
        self.stage1_trainable = bool(stage1_trainable)
        self.stage1_fuse_latent = bool(stage1_fuse_latent)
        self.stage1_fuse_u = bool(stage1_fuse_u)
        self.stage1_fuse_sigma = bool(stage1_fuse_sigma)
        self.stage1_fuse_vm = bool(stage1_fuse_vm)
        self.stage1_residual_u = bool(stage1_residual_u)
        self.learn_refinement_scale = bool(learn_refinement_scale)
        self.use_vm_norm_residual_head = bool(use_vm_norm_residual_head)
        self.vm_norm_residual_limit = float(vm_norm_residual_limit)
        self.stage1_gnn_cfg = dict(stage1_gnn_cfg or {})

        self.learn_material = bool(learn_material)

        self.youngs_modulus_ref = float(youngs_modulus)
        self.poissons_ratio_ref = float(poissons_ratio)
        self.youngs_modulus_min = float(youngs_modulus_min)
        self.youngs_modulus_max = float(youngs_modulus_max)
        self.poissons_ratio_min = float(poissons_ratio_min)
        self.poissons_ratio_max = float(poissons_ratio_max)

        self.load_small = float(load_small)
        self.load_medium = float(load_medium)
        self.load_large = float(load_large)
        self.body_force_limit = float(body_force_limit)

        if self.learn_refinement_scale:
            self.raw_refinement_scale = nn.Parameter(
                torch.tensor(float(refinement_scale_init), dtype=torch.float32).log().view(1)
            )
        else:
            self.register_buffer(
                "raw_refinement_scale",
                torch.tensor(float(refinement_scale_init), dtype=torch.float32).log().view(1),
                persistent=False,
            )

        if self.derivative_scale_mode not in {"none", "sample_extent_chain_rule"}:
            raise ValueError(f"Unsupported derivative_scale_mode={derivative_scale_mode!r}")

        if self.learn_material:
            e_init = (self.youngs_modulus_ref - self.youngs_modulus_min) / max(
                self.youngs_modulus_max - self.youngs_modulus_min, 1e-12
            )
            e_init = min(max(e_init, 1e-6), 1.0 - 1e-6)
            e_logit = torch.log(torch.tensor(e_init / (1.0 - e_init), dtype=torch.float32))

            nu_init = (self.poissons_ratio_ref - self.poissons_ratio_min) / max(
                self.poissons_ratio_max - self.poissons_ratio_min, 1e-12
            )
            nu_init = min(max(nu_init, 1e-6), 1.0 - 1e-6)
            nu_logit = torch.log(torch.tensor(nu_init / (1.0 - nu_init), dtype=torch.float32))

            self.raw_youngs_modulus = nn.Parameter(e_logit.view(1))
            self.raw_poissons_ratio = nn.Parameter(nu_logit.view(1))
        else:
            self.register_buffer("raw_youngs_modulus", torch.zeros(1), persistent=False)
            self.register_buffer("raw_poissons_ratio", torch.zeros(1), persistent=False)

        self.load_encoder = MLP(
            in_dim=4,  # load onehot (3) + nominal force scalar (1)
            hidden_dim=hidden_dim,
            out_dim=load_embed_dim,
            num_layers=2,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        self.stage1_feature_input_dim = 0
        if self.use_stage1_gnn:
            if str(self.stage1_gnn_cfg.get("prediction_mode", "multi_head")).strip().lower() != "multi_head":
                raise ValueError("Stage-1 GNN for refinement must use prediction_mode='multi_head'")

            self.stage1_gnn = build_gnn_model({"active_model_cfg": self.stage1_gnn_cfg})
            self.stage1_latent_dim = int(getattr(self.stage1_gnn, "hidden_dim", graph_hidden_dim))

            if self.stage1_fuse_latent:
                self.stage1_feature_input_dim += self.stage1_latent_dim
            if self.stage1_fuse_u:
                self.stage1_feature_input_dim += 3
            if self.stage1_fuse_sigma:
                self.stage1_feature_input_dim += 6
            if self.stage1_fuse_vm:
                self.stage1_feature_input_dim += 1

            if self.stage1_feature_input_dim <= 0:
                raise ValueError("At least one stage1_fuse_* option must be enabled when use_stage1_gnn=True")

            self.stage1_node_feature_proj = MLP(
                in_dim=self.stage1_feature_input_dim,
                hidden_dim=self.graph_hidden_dim,
                out_dim=self.stage1_node_feature_dim,
                num_layers=2,
                activation=activation,
                dropout=dropout,
                norm_type=norm_type,
                activate_last=False,
            )

            if not self.stage1_trainable:
                for param in self.stage1_gnn.parameters():
                    param.requires_grad = False
        else:
            self.stage1_gnn = None
            self.stage1_latent_dim = 0
            self.stage1_node_feature_proj = None

        self.graph_node_encoder = MLP(
            in_dim=self.graph_node_in_dim,
            hidden_dim=self.graph_hidden_dim,
            out_dim=self.graph_hidden_dim,
            num_layers=graph_node_encoder_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )
        self.graph_edge_encoder = MLP(
            in_dim=self.graph_edge_in_dim,
            hidden_dim=self.graph_hidden_dim,
            out_dim=self.graph_hidden_dim,
            num_layers=graph_edge_encoder_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )
        self.graph_blocks = nn.ModuleList(
            [
                GraphContextBlock(
                    hidden_dim=self.graph_hidden_dim,
                    mlp_layers=graph_block_mlp_layers,
                    activation=activation,
                    dropout=dropout,
                    norm_type=norm_type,
                    aggr=graph_aggr,
                )
                for _ in range(int(graph_num_blocks))
            ]
        )
        self.graph_context_proj = MLP(
            in_dim=self.graph_hidden_dim,
            hidden_dim=self.graph_hidden_dim,
            out_dim=self.graph_context_dim,
            num_layers=2,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        trunk_in_dim = (
            self.coord_dim
            + self.node_aux_dim
            + self.load_embed_dim
            + self.graph_context_dim
            + (3 if self.use_stage1_gnn and self.stage1_fuse_u else 0)
            + (self.stage1_node_feature_dim if self.use_stage1_gnn else 0)
        )
        self.trunk = MLP(
            in_dim=trunk_in_dim,
            hidden_dim=hidden_dim,
            out_dim=hidden_dim,
            num_layers=trunk_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        self.refine = nn.ModuleList(
            [
                MLP(
                    in_dim=hidden_dim,
                    hidden_dim=hidden_dim,
                    out_dim=hidden_dim,
                    num_layers=trunk_hidden_layers,
                    activation=activation,
                    dropout=dropout,
                    norm_type=norm_type,
                    activate_last=False,
                )
                for _ in range(2)
            ]
        )

        self.u_head = MLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=3,
            num_layers=head_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        self.body_force_head = MLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=3,
            num_layers=head_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        self.vm_norm_residual_head = MLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=1,
            num_layers=head_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

    def _current_material_parameters(self) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.learn_material:
            device = self.raw_youngs_modulus.device
            dtype = self.raw_youngs_modulus.dtype
            E = torch.tensor(self.youngs_modulus_ref, device=device, dtype=dtype)
            nu = torch.tensor(self.poissons_ratio_ref, device=device, dtype=dtype)
            return E, nu

        e_alpha = torch.sigmoid(self.raw_youngs_modulus)[0]
        nu_alpha = torch.sigmoid(self.raw_poissons_ratio)[0]

        E = self.youngs_modulus_min + e_alpha * (self.youngs_modulus_max - self.youngs_modulus_min)
        nu = self.poissons_ratio_min + nu_alpha * (self.poissons_ratio_max - self.poissons_ratio_min)
        return E, nu

    def _current_lame_parameters(self) -> Tuple[torch.Tensor, torch.Tensor]:
        E, nu = self._current_material_parameters()
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        return lam, mu

    def _current_refinement_scale(self) -> torch.Tensor:
        return torch.exp(self.raw_refinement_scale)[0]

    def _build_load_node_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "load_class_idx" not in batch or "load_class_onehot" not in batch or "batch" not in batch:
            raise ValueError("PINN batch must contain load_class_idx, load_class_onehot, and batch")

        sample_load_idx = batch["load_class_idx"].long()
        sample_load_onehot = batch["load_class_onehot"].float()
        node_batch = batch["batch"].long()

        nominal_force = infer_nominal_force_from_load_class(
            sample_load_idx,
            small=self.load_small,
            medium=self.load_medium,
            large=self.load_large,
        ).to(sample_load_onehot.device)

        load_sample_feat = torch.cat([sample_load_onehot, nominal_force], dim=1)  # (B, 4)
        load_embed = self.load_encoder(load_sample_feat)                           # (B, load_embed_dim)
        load_node = load_embed[node_batch]                                         # (N, load_embed_dim)
        return load_node

    def _build_graph_context(
        self,
        batch: Dict[str, torch.Tensor],
        load_node: torch.Tensor,
        stage1_node_feature: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        required = ("x", "edge_index", "edge_attr")
        for key in required:
            if key not in batch:
                raise ValueError(f"PINN batch missing required graph key {key!r}")

        x = batch["x"].float()
        edge_index = batch["edge_index"].long()
        edge_attr = batch["edge_attr"].float()

        graph_node_inputs = [x, load_node]
        if stage1_node_feature is not None:
            graph_node_inputs.append(stage1_node_feature)
        graph_node_input = torch.cat(graph_node_inputs, dim=1)
        if graph_node_input.shape[1] != self.graph_node_in_dim:
            raise ValueError(
                f"Expected graph node input dim {self.graph_node_in_dim}, got {graph_node_input.shape[1]}"
            )
        if edge_attr.ndim != 2 or edge_attr.shape[1] != self.graph_edge_in_dim:
            raise ValueError(
                f"Expected edge_attr shape (E, {self.graph_edge_in_dim}), got {tuple(edge_attr.shape)}"
            )

        h = self.graph_node_encoder(graph_node_input)
        e = self.graph_edge_encoder(edge_attr)
        for block in self.graph_blocks:
            h, e = block(h, edge_index, e)

        graph_context = self.graph_context_proj(h)
        return graph_context, e

    def load_stage1_backbone_checkpoint(self, checkpoint_path: str, strict: bool = True) -> None:
        if not self.use_stage1_gnn or self.stage1_gnn is None:
            raise ValueError("Stage-1 GNN is not enabled for this PINN model")

        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt:
            raise ValueError(f"Invalid checkpoint format for stage1 backbone: {checkpoint_path}")

        self.stage1_gnn.load_state_dict(ckpt["model_state_dict"], strict=bool(strict))

    def _run_stage1_surrogate(
        self,
        batch: Dict[str, torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        if not self.use_stage1_gnn or self.stage1_gnn is None:
            return {}

        stage1_batch = _AttrBatchView(
            {
                "x": batch["x"],
                "edge_index": batch["edge_index"],
                "edge_attr": batch["edge_attr"],
            }
        )
        if self.stage1_trainable:
            return self.stage1_gnn(stage1_batch)

        was_training = self.stage1_gnn.training
        self.stage1_gnn.eval()
        with torch.no_grad():
            out = self.stage1_gnn(stage1_batch)
        if was_training:
            self.stage1_gnn.train()
        return out

    def _build_stage1_node_feature(
        self,
        stage1_pred: Dict[str, torch.Tensor],
    ) -> Optional[torch.Tensor]:
        if not self.use_stage1_gnn or self.stage1_node_feature_proj is None:
            return None

        pieces = []
        if self.stage1_fuse_latent:
            pieces.append(stage1_pred["latent"])
        if self.stage1_fuse_u:
            pieces.append(stage1_pred["u"])
        if self.stage1_fuse_sigma:
            pieces.append(stress_tensor_to_stress6(stage1_pred["stress_tensor"]))
        if self.stage1_fuse_vm:
            pieces.append(stage1_pred["von_mises"])

        stage1_input = torch.cat(pieces, dim=1)
        return self.stage1_node_feature_proj(stage1_input)

    def _build_derivative_scale(
        self,
        batch: Dict[str, torch.Tensor],
        pos_key: str,
        ref_tensor: torch.Tensor,
    ) -> torch.Tensor:
        n_nodes = ref_tensor.shape[0]
        scale = torch.ones((n_nodes, 1, 1), dtype=ref_tensor.dtype, device=ref_tensor.device)

        if pos_key != "pos_m33" or self.derivative_scale_mode == "none" or "pos" not in batch:
            return scale

        raw_pos = batch["pos"].to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        batch_idx = batch["batch"].long().to(device=ref_tensor.device)
        n_samples = int(batch["load_class_idx"].shape[0])

        sample_scales = torch.ones((n_samples,), dtype=ref_tensor.dtype, device=ref_tensor.device)
        for sid in range(n_samples):
            mask = batch_idx == sid
            if not bool(mask.any().item()):
                continue
            pos_sample = raw_pos[mask]
            extent = pos_sample.max(dim=0).values - pos_sample.min(dim=0).values
            max_extent = torch.clamp(extent.max(), min=1e-12)
            sample_scales[sid] = 6.0 / max_extent

        return sample_scales[batch_idx].view(-1, 1, 1)

    def _single_node_core(
            self,
            pos_i: torch.Tensor,
            aux_i: torch.Tensor,
            load_i: torch.Tensor,
            graph_i: torch.Tensor,
            coarse_u_i: torch.Tensor,
            stage1_feat_i: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Node-wise point function.

        Inputs:
            pos_i:   (3,)
            aux_i:   (6,)
            load_i:  (load_embed_dim,)
            graph_i: (graph_context_dim,)
            coarse_u_i: (3,)
            stage1_feat_i: (stage1_node_feature_dim,)

        Returns:
            delta_u_i:           (3,)
            body_force_i:        (3,)
            h_i:                 (hidden_dim,)
        """
        trunk_parts = [pos_i, aux_i, load_i, graph_i]
        if self.use_stage1_gnn:
            if self.stage1_fuse_u:
                trunk_parts.append(coarse_u_i)
            trunk_parts.append(stage1_feat_i)
        trunk_in_i = torch.cat(trunk_parts, dim=0).unsqueeze(0)  # (1, D)

        h_i = self.trunk(trunk_in_i)
        for block in self.refine:
            h_i = h_i + block(h_i)

        delta_u_i = self.u_head(h_i).squeeze(0)

        if self.body_force_mode == "off":
            body_force_i = torch.zeros(
                (3,),
                dtype=h_i.dtype,
                device=h_i.device,
            )
        elif self.body_force_mode == "bounded_correction":
            body_force_i = self.body_force_limit * torch.tanh(self.body_force_head(h_i)).squeeze(0)
        else:
            raise ValueError(f"Unsupported body_force_mode={self.body_force_mode!r}")

        return delta_u_i, body_force_i, h_i.squeeze(0)

    def _single_node_u(
            self,
            pos_i: torch.Tensor,
            aux_i: torch.Tensor,
            load_i: torch.Tensor,
            graph_i: torch.Tensor,
            coarse_u_i: torch.Tensor,
            stage1_feat_i: torch.Tensor,
    ) -> torch.Tensor:
        delta_u_i, _, _ = self._single_node_core(
            pos_i,
            aux_i,
            load_i,
            graph_i,
            coarse_u_i,
            stage1_feat_i,
        )
        if self.stage1_residual_u:
            return coarse_u_i + self._current_refinement_scale() * delta_u_i
        return delta_u_i

    def _single_node_stress_tensor(
            self,
            pos_i: torch.Tensor,
            aux_i: torch.Tensor,
            load_i: torch.Tensor,
            graph_i: torch.Tensor,
            coarse_u_i: torch.Tensor,
            stage1_feat_i: torch.Tensor,
            derivative_scale_i: torch.Tensor,
    ) -> torch.Tensor:
        """
        Constitutive stress tensor for one node as a pure pointwise function of that node's inputs.
        """
        u_grad_i = jacfwd(self._single_node_u, argnums=0)(
            pos_i,
            aux_i,
            load_i,
            graph_i,
            coarse_u_i,
            stage1_feat_i,
        )  # (3, 3)
        u_grad_i = u_grad_i * derivative_scale_i
        strain_i = 0.5 * (u_grad_i + u_grad_i.transpose(0, 1))

        return self._constitutive_stress_from_strain(strain_i.unsqueeze(0)).squeeze(0)

    def _compute_strain_from_u(
            self,
            pos: torch.Tensor,
            u_pred: torch.Tensor,
            create_graph: bool,
    ) -> torch.Tensor:
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"Expected pos shape (N, 3), got {tuple(pos.shape)}")
        if u_pred.ndim != 2 or u_pred.shape[1] != 3:
            raise ValueError(f"Expected u_pred shape (N, 3), got {tuple(u_pred.shape)}")

        n_nodes = u_pred.shape[0]

        # Build 3 batched VJPs at once:
        # basis[k] selects the k-th displacement component across all nodes.
        grad_outputs = torch.zeros(
            (3, n_nodes, 3),
            dtype=u_pred.dtype,
            device=u_pred.device,
        )
        grad_outputs[0, :, 0] = 1.0
        grad_outputs[1, :, 1] = 1.0
        grad_outputs[2, :, 2] = 1.0

        grad_u_batched = torch.autograd.grad(
            outputs=u_pred,
            inputs=pos,
            grad_outputs=grad_outputs,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
            is_grads_batched=True,
        )[0]  # (3, N, 3)

        grad_u = grad_u_batched.permute(1, 0, 2).contiguous()  # (N, 3, 3)
        return grad_u

    def _constitutive_stress_from_strain(self, strain: torch.Tensor) -> torch.Tensor:
        lam, mu = self._current_lame_parameters()
        tr_eps = torch.einsum("nii->n", strain).view(-1, 1, 1)
        eye = torch.eye(3, dtype=strain.dtype, device=strain.device).unsqueeze(0).expand(strain.shape[0], -1, -1)
        sigma = lam * tr_eps * eye + 2.0 * mu * strain
        return sigma

    def _divergence_of_stress(
            self,
            pos: torch.Tensor,
            stress_tensor: torch.Tensor,
            create_graph: bool,
    ) -> torch.Tensor:
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"Expected pos shape (N, 3), got {tuple(pos.shape)}")
        if stress_tensor.ndim != 3 or stress_tensor.shape[1:] != (3, 3):
            raise ValueError(
                f"Expected stress_tensor shape (N, 3, 3), got {tuple(stress_tensor.shape)}"
            )

        n_nodes = stress_tensor.shape[0]

        # Build 9 batched VJPs at once, one for each sigma_ij component.
        grad_outputs = torch.zeros(
            (9, n_nodes, 3, 3),
            dtype=stress_tensor.dtype,
            device=stress_tensor.device,
        )

        basis_idx = 0
        for i in range(3):
            for j in range(3):
                grad_outputs[basis_idx, :, i, j] = 1.0
                basis_idx += 1

        grad_sigma_batched = torch.autograd.grad(
            outputs=stress_tensor,
            inputs=pos,
            grad_outputs=grad_outputs,
            create_graph=create_graph,
            retain_graph=True,
            allow_unused=False,
            is_grads_batched=True,
        )[0]  # (9, N, 3)

        # Reshape into:
        # grad_sigma[n, i, j, k] = d sigma_ij / d x_k
        grad_sigma = (
            grad_sigma_batched
            .view(3, 3, n_nodes, 3)
            .permute(2, 0, 1, 3)
            .contiguous()
        )  # (N, 3, 3, 3)

        div_sigma = torch.empty(
            (n_nodes, 3),
            dtype=stress_tensor.dtype,
            device=stress_tensor.device,
        )

        # div_i = sum_j d sigma_ij / d x_j
        div_sigma[:, 0] = grad_sigma[:, 0, 0, 0] + grad_sigma[:, 0, 1, 1] + grad_sigma[:, 0, 2, 2]
        div_sigma[:, 1] = grad_sigma[:, 1, 0, 0] + grad_sigma[:, 1, 1, 1] + grad_sigma[:, 1, 2, 2]
        div_sigma[:, 2] = grad_sigma[:, 2, 0, 0] + grad_sigma[:, 2, 1, 1] + grad_sigma[:, 2, 2, 2]

        return div_sigma

    def forward(
        self,
        batch: Dict[str, torch.Tensor],
        compute_physics: bool = True,
        physics_node_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        required = (
            "pos",
            "fixed_facet",
            "normals",
            "boundary_distance",
            "batch",
            "load_class_idx",
            "load_class_onehot",
        )
        for key in required:
            if key not in batch:
                raise ValueError(f"PINN batch missing required key {key!r}")

        pos_key = "pos_m33" if (self.use_pos_m33_for_derivatives and "pos_m33" in batch) else "pos"
        pos = batch[pos_key]
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"Expected {pos_key} shape (N, 3), got {tuple(pos.shape)}")

        # Use normalized coordinates for the derivative path whenever available.
        pos_for_model = pos.clone().detach().requires_grad_(True)

        fixed_facet = batch["fixed_facet"].float()
        normals = batch["normals"].float()
        boundary_distance = batch["boundary_distance"].float()

        aux = torch.cat([fixed_facet, normals, boundary_distance], dim=1)  # (N, 6)
        load_node = self._build_load_node_features(batch)
        stage1_pred = self._run_stage1_surrogate(batch)
        stage1_node_feature = self._build_stage1_node_feature(stage1_pred)
        if stage1_node_feature is None:
            stage1_node_feature = torch.zeros(
                (pos_for_model.shape[0], self.stage1_node_feature_dim),
                dtype=pos_for_model.dtype,
                device=pos_for_model.device,
            )
        coarse_u = stage1_pred.get(
            "u",
            torch.zeros((pos_for_model.shape[0], 3), dtype=pos_for_model.dtype, device=pos_for_model.device),
        )

        graph_context, graph_edge_latent = self._build_graph_context(batch, load_node, stage1_node_feature)
        graph_context_for_physics = graph_context.detach() if self.detach_graph_context_for_physics else graph_context
        derivative_scale = self._build_derivative_scale(batch, pos_key, pos_for_model)

        # ---------------------------------------------------------------------------------
        # Staged node refinement with graph-conditioned context
        # ---------------------------------------------------------------------------------
        delta_u_pred, body_force_pred, h = vmap(
            self._single_node_core,
            in_dims=(0, 0, 0, 0, 0, 0),
            randomness="different",
        )(pos_for_model, aux, load_node, graph_context, coarse_u, stage1_node_feature)
        refinement_scale = self._current_refinement_scale()
        u_pred = coarse_u + refinement_scale * delta_u_pred if self.stage1_residual_u else delta_u_pred

        # ---------------------------------------------------------------------------------
        # First derivatives: grad u(x) with chain-rule correction back to raw coordinates
        # ---------------------------------------------------------------------------------
        grad_u = self._compute_strain_from_u(
            pos=pos_for_model,
            u_pred=u_pred,
            create_graph=True,
        )
        grad_u = grad_u * derivative_scale
        strain = 0.5 * (grad_u + grad_u.transpose(1, 2))
        constitutive_sigma = self._constitutive_stress_from_strain(strain)

        stress_correction_raw = torch.zeros(
            (u_pred.shape[0], 6),
            dtype=u_pred.dtype,
            device=u_pred.device,
        )
        stress_correction_tensor = build_symmetric_stress_tensor(stress_correction_raw)
        stress_tensor_pred = constitutive_sigma
        vm_from_stress = compute_von_mises_from_stress(stress_tensor_pred)
        vm_pred = vm_from_stress

        vm_pred_norm = None
        vm_norm_required = ("batch", "vm_norm_eps", "vm_norm_mean", "vm_norm_std")
        coarse_vm_pred_norm = None
        if ("von_mises" in stage1_pred) and all(key in batch for key in vm_norm_required):
            coarse_vm_pred_norm = normalize_von_mises_from_batch_stats(stage1_pred["von_mises"], batch)

        vm_norm_residual = None
        if self.use_vm_norm_residual_head and coarse_vm_pred_norm is not None:
            residual_raw = self.vm_norm_residual_head(h)
            vm_norm_residual = self.vm_norm_residual_limit * torch.tanh(
                residual_raw / max(self.vm_norm_residual_limit, 1e-12)
            )
            vm_pred_norm = coarse_vm_pred_norm + vm_norm_residual
            vm_pred = denormalize_von_mises_from_batch_stats(vm_pred_norm, batch)
        elif all(key in batch for key in vm_norm_required):
            vm_pred_norm = normalize_von_mises_from_batch_stats(vm_pred, batch)

        n_nodes = pos_for_model.shape[0]
        equilibrium_residual = torch.zeros(
            (n_nodes, 3),
            dtype=stress_tensor_pred.dtype,
            device=stress_tensor_pred.device,
        )

        if physics_node_mask is not None:
            if physics_node_mask.ndim == 1:
                physics_node_mask = physics_node_mask.view(-1, 1)
            if physics_node_mask.ndim != 2 or physics_node_mask.shape != (n_nodes, 1):
                raise ValueError(
                    f"physics_node_mask must have shape {(n_nodes, 1)}, got {tuple(physics_node_mask.shape)}"
                )
            physics_node_mask = physics_node_mask.to(
                device=stress_tensor_pred.device,
                dtype=stress_tensor_pred.dtype,
            )
            physics_node_mask_bool = physics_node_mask.view(-1) > 0.5
        else:
            physics_node_mask = torch.ones(
                (n_nodes, 1),
                dtype=stress_tensor_pred.dtype,
                device=stress_tensor_pred.device,
            ) if compute_physics else torch.zeros(
                (n_nodes, 1),
                dtype=stress_tensor_pred.dtype,
                device=stress_tensor_pred.device,
            )
            physics_node_mask_bool = physics_node_mask.view(-1) > 0.5

        physics_active = bool(compute_physics)

        # ---------------------------------------------------------------------------------
        # Second-order path through sigma(x): exact pointwise derivative of final stress
        # Only compute when requested, optionally on a node subset.
        # grad_sigma[n, i, j, k] = d sigma_ij / d x_k at node n
        # ---------------------------------------------------------------------------------
        if physics_active:
            if bool(physics_node_mask_bool.any().item()):
                pos_phys = pos_for_model[physics_node_mask_bool]
                aux_phys = aux[physics_node_mask_bool]
                load_phys = load_node[physics_node_mask_bool]
                graph_phys = graph_context_for_physics[physics_node_mask_bool]
                coarse_u_phys = coarse_u[physics_node_mask_bool]
                stage1_feat_phys = stage1_node_feature[physics_node_mask_bool]
                derivative_scale_phys = derivative_scale[physics_node_mask_bool].view(-1, 1, 1, 1)

                grad_sigma = vmap(
                    jacfwd(self._single_node_stress_tensor, argnums=0),
                    in_dims=(0, 0, 0, 0, 0, 0, 0),
                    randomness="different",
                )(
                    pos_phys,
                    aux_phys,
                    load_phys,
                    graph_phys,
                    coarse_u_phys,
                    stage1_feat_phys,
                    derivative_scale[physics_node_mask_bool],
                )  # (N_phys, 3, 3, 3)
                grad_sigma = grad_sigma * derivative_scale_phys

                div_sigma_phys = torch.empty(
                    (pos_phys.shape[0], 3),
                    dtype=stress_tensor_pred.dtype,
                    device=stress_tensor_pred.device,
                )
                div_sigma_phys[:, 0] = (
                    grad_sigma[:, 0, 0, 0]
                    + grad_sigma[:, 0, 1, 1]
                    + grad_sigma[:, 0, 2, 2]
                )
                div_sigma_phys[:, 1] = (
                    grad_sigma[:, 1, 0, 0]
                    + grad_sigma[:, 1, 1, 1]
                    + grad_sigma[:, 1, 2, 2]
                )
                div_sigma_phys[:, 2] = (
                    grad_sigma[:, 2, 0, 0]
                    + grad_sigma[:, 2, 1, 1]
                    + grad_sigma[:, 2, 2, 2]
                )

                equilibrium_residual[physics_node_mask_bool] = (
                    div_sigma_phys + body_force_pred[physics_node_mask_bool]
                )
            else:
                physics_active = False

        E_eff, nu_eff = self._current_material_parameters()

        out = {
            "u": u_pred,
            "strain_tensor": strain,
            "constitutive_sigma": constitutive_sigma,
            "stress_correction_raw": stress_correction_raw,
            "stress_correction_tensor": stress_correction_tensor,
            "stress_tensor": stress_tensor_pred,
            "von_mises": vm_pred,
            "von_mises_from_stress": vm_from_stress,
            "body_force": body_force_pred,
            "equilibrium_residual": equilibrium_residual,
            "latent": h,
            "u_delta": delta_u_pred,
            "coarse_u": coarse_u,
            "refinement_scale": refinement_scale,
            "graph_context": graph_context,
            "graph_edge_latent": graph_edge_latent,
            "effective_youngs_modulus": E_eff,
            "effective_poissons_ratio": nu_eff,
            "pos_for_grad": pos_for_model,
            "derivative_scale": derivative_scale,
            "physics_active": torch.tensor(
                physics_active,
                dtype=torch.bool,
                device=stress_tensor_pred.device,
            ),
            "physics_node_mask": physics_node_mask,
        }

        if vm_pred_norm is not None:
            out["von_mises_norm"] = vm_pred_norm
        if vm_norm_residual is not None:
            out["vm_norm_residual"] = vm_norm_residual
        if stage1_pred:
            out["stage1_pred"] = stage1_pred
            if "stress_tensor" in stage1_pred:
                out["coarse_stress_tensor"] = stage1_pred["stress_tensor"]
            if "von_mises" in stage1_pred:
                out["coarse_von_mises"] = stage1_pred["von_mises"]
            if coarse_vm_pred_norm is not None:
                out["coarse_von_mises_norm"] = coarse_vm_pred_norm

        return out


# ======================================================================================
# Build model
# ======================================================================================

def build_pinn_model(cfg: Optional[Dict[str, Any]] = None) -> HybridPINN:
    d = PINNModelDefaults()
    model_cfg = _resolve_pinn_cfg(cfg)
    modes = _resolve_and_validate_hybrid_modes(cfg)
    stage1_cfg = _resolve_stage1_gnn_cfg(cfg)

    material_mode = modes["material_mode"]
    body_force_mode = modes["body_force_mode"]

    learn_material = bool(_cfg_get(model_cfg, "learn_material", d.learn_material))
    if material_mode == "fixed":
        learn_material = False
    elif material_mode == "learn_bounded":
        learn_material = True
    else:
        raise ValueError(f"Unsupported material_mode={material_mode!r}")

    return HybridPINN(
        coord_dim=_cfg_get(model_cfg, "coord_dim", d.coord_dim),
        node_aux_dim=_cfg_get(model_cfg, "node_aux_dim", d.node_aux_dim),
        load_embed_dim=_cfg_get(model_cfg, "load_embed_dim", d.load_embed_dim),
        graph_node_in_dim=_cfg_get(model_cfg, "graph_node_in_dim", d.graph_node_in_dim),
        graph_edge_in_dim=_cfg_get(model_cfg, "graph_edge_in_dim", d.graph_edge_in_dim),
        graph_hidden_dim=_cfg_get(model_cfg, "graph_hidden_dim", d.graph_hidden_dim),
        graph_num_blocks=_cfg_get(model_cfg, "graph_num_blocks", d.graph_num_blocks),
        graph_node_encoder_layers=_cfg_get(model_cfg, "graph_node_encoder_layers", d.graph_node_encoder_layers),
        graph_edge_encoder_layers=_cfg_get(model_cfg, "graph_edge_encoder_layers", d.graph_edge_encoder_layers),
        graph_block_mlp_layers=_cfg_get(model_cfg, "graph_block_mlp_layers", d.graph_block_mlp_layers),
        graph_context_dim=_cfg_get(model_cfg, "graph_context_dim", d.graph_context_dim),
        stage1_node_feature_dim=_cfg_get(model_cfg, "stage1_node_feature_dim", d.stage1_node_feature_dim),
        graph_aggr=_cfg_get(model_cfg, "graph_aggr", d.graph_aggr),
        hidden_dim=_cfg_get(model_cfg, "hidden_dim", d.hidden_dim),
        trunk_layers=_cfg_get(model_cfg, "trunk_layers", d.trunk_layers),
        trunk_hidden_layers=_cfg_get(model_cfg, "trunk_hidden_layers", d.trunk_hidden_layers),
        head_layers=_cfg_get(model_cfg, "head_layers", d.head_layers),
        dropout=_cfg_get(model_cfg, "dropout", d.dropout),
        activation=_cfg_get(model_cfg, "activation", d.activation),
        norm_type=_cfg_get(model_cfg, "norm_type", d.norm_type),
        learn_material=learn_material,
        youngs_modulus=_cfg_get(model_cfg, "youngs_modulus", d.youngs_modulus),
        poissons_ratio=_cfg_get(model_cfg, "poissons_ratio", d.poissons_ratio),
        youngs_modulus_min=_cfg_get(model_cfg, "youngs_modulus_min", d.youngs_modulus_min),
        youngs_modulus_max=_cfg_get(model_cfg, "youngs_modulus_max", d.youngs_modulus_max),
        poissons_ratio_min=_cfg_get(model_cfg, "poissons_ratio_min", d.poissons_ratio_min),
        poissons_ratio_max=_cfg_get(model_cfg, "poissons_ratio_max", d.poissons_ratio_max),
        load_small=_cfg_get(model_cfg, "load_small", d.load_small),
        load_medium=_cfg_get(model_cfg, "load_medium", d.load_medium),
        load_large=_cfg_get(model_cfg, "load_large", d.load_large),
        body_force_limit=_cfg_get(model_cfg, "body_force_limit", d.body_force_limit),
        body_force_mode=body_force_mode,
        use_stage1_gnn=bool(stage1_cfg.get("enabled", d.use_stage1_gnn)),
        stage1_gnn_cfg=stage1_cfg.get("model_cfg", {}),
        stage1_trainable=bool(stage1_cfg.get("trainable", d.stage1_trainable)),
        stage1_fuse_latent=_cfg_get(model_cfg, "stage1_fuse_latent", d.stage1_fuse_latent),
        stage1_fuse_u=_cfg_get(model_cfg, "stage1_fuse_u", d.stage1_fuse_u),
        stage1_fuse_sigma=_cfg_get(model_cfg, "stage1_fuse_sigma", d.stage1_fuse_sigma),
        stage1_fuse_vm=_cfg_get(model_cfg, "stage1_fuse_vm", d.stage1_fuse_vm),
        stage1_residual_u=_cfg_get(model_cfg, "stage1_residual_u", d.stage1_residual_u),
        learn_refinement_scale=_cfg_get(model_cfg, "learn_refinement_scale", d.learn_refinement_scale),
        refinement_scale_init=_cfg_get(model_cfg, "refinement_scale_init", d.refinement_scale_init),
        use_vm_norm_residual_head=_cfg_get(model_cfg, "use_vm_norm_residual_head", d.use_vm_norm_residual_head),
        vm_norm_residual_limit=_cfg_get(model_cfg, "vm_norm_residual_limit", d.vm_norm_residual_limit),
        use_pos_m33_for_derivatives=_cfg_get(model_cfg, "use_pos_m33_for_derivatives", d.use_pos_m33_for_derivatives),
        derivative_scale_mode=_cfg_get(model_cfg, "derivative_scale_mode", d.derivative_scale_mode),
        detach_graph_context_for_physics=_cfg_get(model_cfg, "detach_graph_context_for_physics", d.detach_graph_context_for_physics),
    )


# ======================================================================================
# Physics-informed losses
# ======================================================================================

def _dirichlet_bc_loss(u_pred: torch.Tensor, fixed_facet: torch.Tensor) -> torch.Tensor:
    fixed_mask = fixed_facet[:, 0:1]
    denom = torch.clamp(fixed_mask.sum(), min=1.0)
    return torch.sum((u_pred ** 2) * fixed_mask) / denom


def _stress_correction_regularization_loss(
    stress_correction_tensor: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    scale = _safe_scale(scale)
    stress_corr_6 = stress_tensor_to_stress6(stress_correction_tensor)
    return torch.mean((stress_corr_6 / scale) ** 2)


def _equilibrium_loss(
    eq_residual: torch.Tensor,
    boundary_mask: torch.Tensor,
    scale: float = 1.0,
    boundary_weight: float = 2.0,
    huber_delta: float = 0.5,
    physics_node_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    scale = _safe_scale(scale)
    scaled = eq_residual / scale

    abs_scaled = torch.abs(scaled)
    err = torch.where(
        abs_scaled <= huber_delta,
        0.5 * (scaled ** 2),
        huber_delta * (abs_scaled - 0.5 * huber_delta),
    )

    if boundary_mask.ndim != 2 or boundary_mask.shape[1] != 1:
        raise ValueError(f"boundary_mask must have shape (N, 1), got {tuple(boundary_mask.shape)}")

    weight = 1.0 + (boundary_weight - 1.0) * boundary_mask.float()

    if physics_node_mask is not None:
        if physics_node_mask.ndim != 2 or physics_node_mask.shape[1] != 1:
            raise ValueError(
                f"physics_node_mask must have shape (N, 1), got {tuple(physics_node_mask.shape)}"
            )
        weight = weight * physics_node_mask.float()

    weight = weight.expand_as(err)
    if float(weight.sum().detach().cpu()) <= 0.0:
        return torch.zeros((), dtype=eq_residual.dtype, device=eq_residual.device)

    return _weighted_mean(err, weight)


def _load_regularization_loss(body_force: torch.Tensor, fixed_facet: torch.Tensor) -> torch.Tensor:
    fixed_mask = fixed_facet[:, 0:1]
    denom = torch.clamp(fixed_mask.sum(), min=1.0)
    return torch.sum((body_force ** 2) * fixed_mask) / denom


def _mean_l2_delta(pred_a: torch.Tensor, pred_b: torch.Tensor) -> torch.Tensor:
    diff = pred_a - pred_b
    flat = diff.reshape(diff.shape[0], -1)
    return torch.mean(torch.linalg.norm(flat, dim=1))


def pinn_loss(
    pred: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    d = PINNModelDefaults()
    model_cfg = _resolve_pinn_cfg(cfg)
    modes = _resolve_and_validate_hybrid_modes(cfg)

    supervision_mode = modes["supervision_mode"]
    boundary_treatment_mode = modes["boundary_treatment_mode"]

    huber_delta = float(_cfg_get(model_cfg, "huber_delta", d.huber_delta))

    w_u = float(_cfg_get(model_cfg, "w_u", d.w_u))
    w_sigma = float(_cfg_get(model_cfg, "w_sigma", d.w_sigma))
    w_vm = float(_cfg_get(model_cfg, "w_vm", d.w_vm))
    w_vm_norm = float(_cfg_get(model_cfg, "w_vm_norm", d.w_vm_norm))
    w_const = float(_cfg_get(model_cfg, "w_const", d.w_const))
    w_eq = float(_cfg_get(model_cfg, "w_eq", d.w_eq))
    w_bc = float(_cfg_get(model_cfg, "w_bc", d.w_bc))
    w_sym = float(_cfg_get(model_cfg, "w_sym", d.w_sym))
    w_vm_sigma = float(_cfg_get(model_cfg, "w_vm_sigma", d.w_vm_sigma))
    w_load_reg = float(_cfg_get(model_cfg, "w_load_reg", d.w_load_reg))

    target_scale_u = float(_cfg_get(model_cfg, "target_scale_u", d.target_scale_u))
    target_scale_sigma = float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma))
    target_scale_vm = float(_cfg_get(model_cfg, "target_scale_vm", d.target_scale_vm))
    target_scale_const = float(_cfg_get(model_cfg, "target_scale_const", d.target_scale_const))
    target_scale_eq = float(_cfg_get(model_cfg, "target_scale_eq", d.target_scale_eq))

    boundary_weight_eq = float(_cfg_get(model_cfg, "boundary_weight_eq", d.boundary_weight_eq))
    if boundary_treatment_mode == "dirichlet_only":
        boundary_weight_eq = 1.0
    elif boundary_treatment_mode == "boundary_weighted_dirichlet":
        boundary_weight_eq = boundary_weight_eq
    else:
        raise ValueError(f"Unsupported boundary_treatment_mode={boundary_treatment_mode!r}")

    eq_huber_cfg = model_cfg.get("equilibrium_huber", {})
    if isinstance(eq_huber_cfg, dict) and bool(eq_huber_cfg.get("enabled", True)):
        equilibrium_huber_delta = float(eq_huber_cfg.get("delta", d.equilibrium_huber_delta))
    else:
        equilibrium_huber_delta = float(
            _cfg_get(model_cfg, "equilibrium_huber_delta", d.equilibrium_huber_delta)
        )

    required_pred = (
        "u",
        "stress_tensor",
        "von_mises",
        "constitutive_sigma",
        "stress_correction_tensor",
        "body_force",
        "equilibrium_residual",
    )
    for key in required_pred:
        if key not in pred:
            raise ValueError(f"pred is missing required key {key!r}")

    required_batch = (
        "u",
        "stress_tensor",
        "von_mises",
        "fixed_facet",
    )
    for key in required_batch:
        if key not in batch:
            raise ValueError(f"batch is missing required key {key!r}")

    boundary_mask = _get_boundary_mask(batch)

    loss_u = F.huber_loss(
        pred["u"] / _safe_scale(target_scale_u),
        batch["u"] / _safe_scale(target_scale_u),
        delta=huber_delta,
        reduction="mean",
    )

    loss_sigma = F.huber_loss(
        pred["stress_tensor"] / _safe_scale(target_scale_sigma),
        batch["stress_tensor"] / _safe_scale(target_scale_sigma),
        delta=huber_delta,
        reduction="mean",
    )

    loss_vm = F.huber_loss(
        pred["von_mises"] / _safe_scale(target_scale_vm),
        batch["von_mises"] / _safe_scale(target_scale_vm),
        delta=huber_delta,
        reduction="mean",
    )

    if w_vm_norm > 0.0 and ("von_mises_norm" in pred) and ("von_mises_norm" in batch):
        loss_vm_norm = F.huber_loss(
            pred["von_mises_norm"],
            batch["von_mises_norm"],
            delta=huber_delta,
            reduction="mean",
        )
    else:
        loss_vm_norm = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)

    loss_const = _stress_correction_regularization_loss(
        pred["stress_correction_tensor"],
        scale=target_scale_const,
    )

    physics_node_mask = pred.get("physics_node_mask", None)
    physics_active = pred.get("physics_active", None)
    if isinstance(physics_active, torch.Tensor):
        physics_active_flag = bool(physics_active.detach().item())
    else:
        physics_active_flag = True

    if physics_active_flag:
        loss_eq = _equilibrium_loss(
            pred["equilibrium_residual"],
            boundary_mask=boundary_mask,
            scale=target_scale_eq,
            boundary_weight=boundary_weight_eq,
            huber_delta=equilibrium_huber_delta,
            physics_node_mask=physics_node_mask,
        )
    else:
        loss_eq = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)

    loss_bc = _dirichlet_bc_loss(pred["u"], batch["fixed_facet"])
    loss_sym = stress_symmetry_loss(pred["stress_tensor"])

    vm_from_sigma = compute_von_mises_from_stress(pred["stress_tensor"])
    loss_vm_sigma = F.huber_loss(
        vm_from_sigma / _safe_scale(target_scale_vm),
        pred["von_mises"] / _safe_scale(target_scale_vm),
        delta=huber_delta,
        reduction="mean",
    )

    loss_load_reg = _load_regularization_loss(pred["body_force"], batch["fixed_facet"])

    if supervision_mode == "u_only":
        w_sigma = 0.0
        w_vm = 0.0
        w_vm_norm = 0.0
    elif supervision_mode == "u_sigma":
        w_vm = 0.0
        w_vm_norm = 0.0
    elif supervision_mode == "u_sigma_vm":
        pass
    else:
        raise ValueError(f"Unsupported supervision_mode={supervision_mode!r}")

    current_epoch = int(cfg.get("current_epoch", 1)) if isinstance(cfg, dict) else 1
    supervised_only_warmup_epochs = int(
        _cfg_get(model_cfg, "supervised_only_warmup_epochs", d.supervised_only_warmup_epochs)
    )
    physics_ramp_epochs = int(_cfg_get(model_cfg, "physics_ramp_epochs", d.physics_ramp_epochs))

    if current_epoch <= supervised_only_warmup_epochs:
        physics_weight_factor = 0.0
    elif physics_ramp_epochs > 0:
        physics_weight_factor = min(
            1.0,
            max(0.0, float(current_epoch - supervised_only_warmup_epochs) / float(physics_ramp_epochs)),
        )
    else:
        physics_weight_factor = 1.0

    w_const *= physics_weight_factor
    w_eq *= physics_weight_factor
    w_bc *= physics_weight_factor
    w_sym *= physics_weight_factor
    w_load_reg *= physics_weight_factor

    loss_total = (
        w_u * loss_u
        + w_sigma * loss_sigma
        + w_vm * loss_vm
        + w_vm_norm * loss_vm_norm
        + w_const * loss_const
        + w_eq * loss_eq
        + w_bc * loss_bc
        + w_sym * loss_sym
        + w_vm_sigma * loss_vm_sigma
        + w_load_reg * loss_load_reg
    )

    coarse_u = pred.get("coarse_u", None)
    coarse_vm = pred.get("coarse_von_mises", None)
    coarse_sigma = pred.get("coarse_stress_tensor", None)
    if isinstance(coarse_u, torch.Tensor):
        refine_u_delta = _mean_l2_delta(pred["u"], coarse_u)
    else:
        refine_u_delta = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)
    if isinstance(coarse_vm, torch.Tensor):
        refine_vm_delta = _mean_l2_delta(pred["von_mises"], coarse_vm)
    else:
        refine_vm_delta = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)
    if isinstance(coarse_sigma, torch.Tensor):
        refine_sigma_delta = _mean_l2_delta(pred["stress_tensor"], coarse_sigma)
    else:
        refine_sigma_delta = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)
    refinement_scale = pred.get(
        "refinement_scale",
        torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device),
    )
    vm_norm_residual = pred.get("vm_norm_residual", None)
    if isinstance(vm_norm_residual, torch.Tensor):
        vm_norm_residual_l2 = _mean_l2_delta(
            vm_norm_residual,
            torch.zeros_like(vm_norm_residual),
        )
    else:
        vm_norm_residual_l2 = torch.zeros((), dtype=pred["u"].dtype, device=pred["u"].device)

    return {
        "loss_total": loss_total,
        "loss_u": loss_u,
        "loss_sigma": loss_sigma,
        "loss_vm": loss_vm,
        "loss_vm_norm": loss_vm_norm,
        "loss_constitutive_consistency": loss_const,
        "loss_equilibrium": loss_eq,
        "loss_boundary_dirichlet": loss_bc,
        "loss_symmetry": loss_sym,
        "loss_vm_sigma": loss_vm_sigma,
        "loss_load_reg": loss_load_reg,
        "physics_active": torch.tensor(float(physics_active_flag), device=pred["u"].device),
        "physics_weight_factor": torch.tensor(float(physics_weight_factor), device=pred["u"].device),
        "refine_delta_u_l2": refine_u_delta,
        "refine_delta_vm_l2": refine_vm_delta,
        "refine_delta_sigma_l2": refine_sigma_delta,
        "refinement_scale": refinement_scale,
        "vm_norm_residual_l2": vm_norm_residual_l2,
    }


# ======================================================================================
# Eval adapter
# ======================================================================================

def pinn_forward_to_eval_dict(
    pred: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    required = ("u", "stress_tensor", "von_mises")
    for key in required:
        if key not in pred:
            raise ValueError(f"pred is missing required key {key!r}")

    out = {
        "u": pred["u"],
        "stress_tensor": pred["stress_tensor"],
        "von_mises": pred["von_mises"],
    }

    if "von_mises_norm" in pred:
        out["von_mises_norm"] = pred["von_mises_norm"]

    return out


# ======================================================================================
# Minimal self-test
# ======================================================================================

def _self_test() -> None:
    device = torch.device("cpu")
    n1, n2 = 20, 24
    n = n1 + n2

    batch = {
        "x": torch.randn(n, 12, device=device),
        "pos": torch.randn(n, 3, device=device),
        "pos_m33": torch.randn(n, 3, device=device),
        "edge_index": torch.randint(0, n, size=(2, n * 4), device=device),
        "edge_attr": torch.randn(n * 4, 11, device=device),
        "u": torch.randn(n, 3, device=device),
        "stress_tensor": torch.randn(n, 3, 3, device=device),
        "von_mises": torch.rand(n, 1, device=device).abs(),
        "fixed_facet": torch.randint(0, 2, size=(n, 2), device=device).float(),
        "normals": torch.randn(n, 3, device=device),
        "boundary_distance": torch.rand(n, 1, device=device),
        "boundary_node_mask": torch.randint(0, 2, size=(n, 1), device=device).float(),
        "von_mises_norm": torch.randn(n, 1, device=device),
        "vm_norm_eps": torch.tensor([1e-6, 1e-6], dtype=torch.float32, device=device),
        "vm_norm_mean": torch.tensor([0.0, 0.0], dtype=torch.float32, device=device),
        "vm_norm_std": torch.tensor([1.0, 1.0], dtype=torch.float32, device=device),
        "batch": torch.cat([
            torch.zeros(n1, dtype=torch.long, device=device),
            torch.ones(n2, dtype=torch.long, device=device),
        ]),
        "ptr": torch.tensor([0, n1, n], dtype=torch.long, device=device),
        "load_class_idx": torch.tensor([0, 2], dtype=torch.long, device=device),
        "load_class_onehot": torch.tensor(
            [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=torch.float32,
            device=device,
        ),
    }

    model = build_pinn_model()
    pred = model(batch, compute_physics=True, physics_node_mask=None)
    losses = pinn_loss(pred, batch)
    eval_pred = pinn_forward_to_eval_dict(pred)

    print("[SELFTEST] pred shapes:")
    for k, v in pred.items():
        if isinstance(v, torch.Tensor):
            print(f"  {k}: {tuple(v.shape)}")

    print("[SELFTEST] loss keys:")
    for k, v in losses.items():
        if isinstance(v, torch.Tensor) and v.ndim == 0:
            print(f"  {k}: {float(v.detach().cpu()):.6f}")
        else:
            print(f"  {k}: {v}")

    print("[SELFTEST] eval shapes:")
    for k, v in eval_pred.items():
        print(f"  {k}: {tuple(v.shape)}")


if __name__ == "__main__":
    _self_test()
