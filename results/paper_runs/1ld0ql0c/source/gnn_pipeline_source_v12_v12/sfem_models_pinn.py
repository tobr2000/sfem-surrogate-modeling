#!/usr/bin/env python3
"""
models_pinn.py

Physics-informed multi-head surrogate model for the augmented SFEM dataset.

Purpose
-------
This module implements a mechanics-informed PINN-style model that consumes the
batch contract prepared by data.py / sfem_data.py and matches the
shared evaluation contract used by eval.py and train.py.

Expected PINN batch contract
----------------------------
The batch is expected to be a dict with at least:
- pos:                (N, 3)
- u:                  (N, 3)
- stress_tensor:      (N, 3, 3)
- von_mises:          (N, 1)
- fixed_facet:        (N, 2)
- normals:            (N, 3)
- boundary_distance:  (N, 1)
- boundary_node_mask: (N, 1)
- load_class_idx:     (B,)
- load_class_onehot:  (B, 3)
- batch:              (N,)
- ptr:                (B+1,)

Model outputs
-------------
Training mode (`compute_physics=True`):
- u:                  (N, 3)
- stress_raw:         (N, 6)
- stress_tensor:      (N, 3, 3)
- von_mises:          (N, 1)
- constitutive_sigma: (N, 3, 3)
- strain_tensor:      (N, 3, 3)
- body_force:         (N, 3)
- equilibrium_residual: (N, 3)
- latent:             (N, H)

Eval mode (`compute_physics=False`):
- u:                  (N, 3)
- stress_raw:         (N, 6)
- stress_tensor:      (N, 3, 3)
- von_mises:          (N, 1)
- body_force:         (N, 3)
- latent:             (N, H)

Important limitation
--------------------
The dataset does not provide the exact applied nodal load vector for each sample.
So the PDE residual here uses:
- constitutive consistency from displacement gradients
- equilibrium residual div(sigma) + b_hat
- boundary-condition penalties
- optional nominal-force conditioning derived from load class

This is a serious mechanics-informed surrogate, but not a perfect reconstruction
of the original FEM boundary-value problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================================
# Configuration
# ======================================================================================

@dataclass
class PINNModelDefaults:
    coord_dim: int = 3
    node_aux_dim: int = 6          # fixed_facet(2) + normals(3) + boundary_distance(1)
    load_embed_dim: int = 16
    hidden_dim: int = 128
    trunk_layers: int = 6
    trunk_hidden_layers: int = 2
    head_layers: int = 2
    dropout: float = 0.05
    activation: str = "tanh"
    norm_type: str = "layernorm"   # layernorm | none

    # nominal material placeholders
    youngs_modulus: float = 2.303e9
    poissons_ratio: float = 0.4002

    # nominal load magnitudes by class
    load_small: float = 20.0
    load_medium: float = 200.0
    load_large: float = 2000.0

    # loss weights
    w_u: float = 0.60
    w_sigma: float = 0.10
    w_vm: float = 0.10
    w_const: float = 0.05
    w_eq: float = 0.03
    w_bc: float = 0.20
    w_sym: float = 0.00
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

    # bounded body-force correction
    body_force_limit: float = 0.01

    # curriculum schedule
    curriculum_enabled: bool = True
    curriculum_stage_1_end: int = 10
    curriculum_stage_2_end: int = 25
    curriculum_stage_3_end: int = 40

    # huber
    huber_delta: float = 0.5


# ======================================================================================
# Helpers
# ======================================================================================

def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _get_supervised_vm_target(batch: Dict[str, Any]) -> torch.Tensor:
    if "von_mises_norm" in batch:
        return batch["von_mises_norm"]
    if "von_mises" in batch:
        return batch["von_mises"]
    raise ValueError("batch must contain 'von_mises_norm' or 'von_mises'")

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
    if stress6.ndim != 2 or stress6.shape[1] != 6:
        raise ValueError(f"Expected stress6 with shape (N, 6), got {tuple(stress6.shape)}")

    s_xx = stress6[:, 0]
    s_yy = stress6[:, 1]
    s_zz = stress6[:, 2]
    s_xy = stress6[:, 3]
    s_xz = stress6[:, 4]
    s_yz = stress6[:, 5]

    out = torch.zeros((stress6.shape[0], 3, 3), dtype=stress6.dtype, device=stress6.device)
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


def get_lame_parameters(youngs_modulus: float, poissons_ratio: float) -> Tuple[float, float]:
    E = float(youngs_modulus)
    nu = float(poissons_ratio)
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    return lam, mu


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


def _get_curriculum_multipliers(cfg: Optional[Dict[str, Any]], defaults: PINNModelDefaults) -> Dict[str, float]:
    model_cfg = _resolve_pinn_cfg(cfg)

    enabled = bool(_cfg_get(model_cfg, "curriculum_enabled", defaults.curriculum_enabled))
    if not enabled:
        return {
            "u": 1.0,
            "sigma": 1.0,
            "vm": 1.0,
            "const": 1.0,
            "eq": 1.0,
            "bc": 1.0,
            "vm_sigma": 1.0,
            "load_reg": 1.0,
        }

    epoch = int(_cfg_get(cfg, "current_epoch", 1))  # current_epoch is injected by train.py at top level
    s1 = int(_cfg_get(model_cfg, "curriculum_stage_1_end", defaults.curriculum_stage_1_end))
    s2 = int(_cfg_get(model_cfg, "curriculum_stage_2_end", defaults.curriculum_stage_2_end))
    s3 = int(_cfg_get(model_cfg, "curriculum_stage_3_end", defaults.curriculum_stage_3_end))

    if epoch <= s1:
        return {
            "u": 1.0,
            "sigma": 0.0,
            "vm": 0.0,
            "const": 0.0,
            "eq": 0.0,
            "bc": 1.0,
            "vm_sigma": 0.0,
            "load_reg": 0.0,
        }
    if epoch <= s2:
        return {
            "u": 1.0,
            "sigma": 1.0,
            "vm": 1.0,
            "const": 0.0,
            "eq": 0.0,
            "bc": 1.0,
            "vm_sigma": 0.0,
            "load_reg": 0.0,
        }
    if epoch <= s3:
        return {
            "u": 1.0,
            "sigma": 1.0,
            "vm": 1.0,
            "const": 1.0,
            "eq": 0.0,
            "bc": 1.0,
            "vm_sigma": 0.0,
            "load_reg": 0.0,
        }
    return {
        "u": 1.0,
        "sigma": 1.0,
        "vm": 1.0,
        "const": 1.0,
        "eq": 1.0,
        "bc": 1.0,
        "vm_sigma": 1.0,
        "load_reg": 1.0,
    }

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

        act_name = activation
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
                    layers.append(get_activation(act_name))
                    if dropout > 0.0:
                        layers.append(nn.Dropout(dropout))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ======================================================================================
# PINN model
# ======================================================================================

class MultiHeadPINN(nn.Module):
    """
    Multi-head MLP PINN with:
    - coordinate trunk
    - sample-level load embedding
    - node auxiliary inputs
    - output heads for displacement, stress, and von Mises
    - optional autograd-based strain / constitutive / equilibrium physics branch
    - learned but bounded body-force correction term for equilibrium residual

    Important:
    - during training with physics losses, call forward(..., compute_physics=True)
    - during validation / evaluation for supervised metrics only, call forward(..., compute_physics=False)
    """

    def __init__(
            self,
            coord_dim: int = 3,
            node_aux_dim: int = 6,
            load_embed_dim: int = 16,
            hidden_dim: int = 128,
            trunk_layers: int = 6,
            trunk_hidden_layers: int = 2,
            head_layers: int = 2,
            dropout: float = 0.05,
            activation: str = "tanh",
            norm_type: str = "layernorm",
            youngs_modulus: float = 2.303e9,
            poissons_ratio: float = 0.4002,
            load_small: float = 20.0,
            load_medium: float = 200.0,
            load_large: float = 2000.0,
            body_force_limit: float = 0.01,
    ) -> None:
        super().__init__()

        self.coord_dim = int(coord_dim)
        self.node_aux_dim = int(node_aux_dim)
        self.load_embed_dim = int(load_embed_dim)
        self.hidden_dim = int(hidden_dim)

        self.youngs_modulus = float(youngs_modulus)
        self.poissons_ratio = float(poissons_ratio)
        self.lambda_lame, self.mu_lame = get_lame_parameters(self.youngs_modulus, self.poissons_ratio)

        self.load_small = float(load_small)
        self.load_medium = float(load_medium)
        self.load_large = float(load_large)
        self.body_force_limit = float(body_force_limit)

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

        trunk_in_dim = self.coord_dim + self.node_aux_dim + self.load_embed_dim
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

        self.stress6_head = MLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=6,
            num_layers=head_layers,
            activation=activation,
            dropout=dropout,
            norm_type=norm_type,
            activate_last=False,
        )

        self.vm_head = MLP(
            in_dim=hidden_dim,
            hidden_dim=hidden_dim,
            out_dim=1,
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

    def _compute_strain_from_u(self, pos: torch.Tensor, u_pred: torch.Tensor) -> torch.Tensor:
        """
        Small-strain tensor from displacement gradients via autograd.
        """
        grads = []
        for comp in range(3):
            grad_comp = torch.autograd.grad(
                outputs=u_pred[:, comp].sum(),
                inputs=pos,
                create_graph=True,
                retain_graph=True,
                allow_unused=False,
            )[0]
            grads.append(grad_comp)

        # grad_u[i, a, b] = d u_a / d x_b
        grad_u = torch.stack(grads, dim=1)  # (N, 3, 3)
        strain = 0.5 * (grad_u + grad_u.transpose(1, 2))
        return strain

    def _constitutive_stress_from_strain(self, strain: torch.Tensor) -> torch.Tensor:
        """
        Linear isotropic elasticity:
            sigma = lambda * tr(eps) * I + 2 mu eps
        """
        tr_eps = torch.einsum("nii->n", strain).view(-1, 1, 1)
        eye = torch.eye(3, dtype=strain.dtype, device=strain.device).unsqueeze(0).expand(strain.shape[0], -1, -1)
        sigma = self.lambda_lame * tr_eps * eye + 2.0 * self.mu_lame * strain
        return sigma

    def _divergence_of_stress(self, pos: torch.Tensor, stress_tensor: torch.Tensor) -> torch.Tensor:
        """
        div(sigma): (N, 3)
        component i = sum_j d sigma_{ij} / d x_j
        """
        div_terms = []
        for i in range(3):
            sigma_i = stress_tensor[:, i, :]  # (N, 3)
            div_i = 0.0
            for j in range(3):
                grad_sigma_ij = torch.autograd.grad(
                    outputs=sigma_i[:, j].sum(),
                    inputs=pos,
                    create_graph=True,
                    retain_graph=True,
                    allow_unused=False,
                )[0]
                div_i = div_i + grad_sigma_ij[:, j]
            div_terms.append(div_i)
        return torch.stack(div_terms, dim=1)

    def forward(
            self,
            batch: Dict[str, torch.Tensor],
            compute_physics: bool = True,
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

        pos = batch["pos"]
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise ValueError(f"Expected pos shape (N, 3), got {tuple(pos.shape)}")

        if compute_physics:
            pos_for_model = pos.clone().detach().requires_grad_(True)
        else:
            pos_for_model = pos

        fixed_facet = batch["fixed_facet"].float()
        normals = batch["normals"].float()
        boundary_distance = batch["boundary_distance"].float()

        aux = torch.cat([fixed_facet, normals, boundary_distance], dim=1)  # (N, 6)
        load_node = self._build_load_node_features(batch)

        trunk_in = torch.cat([pos_for_model, aux, load_node], dim=1)
        h = self.trunk(trunk_in)

        for block in self.refine:
            h = h + block(h)

        u_pred = self.u_head(h)
        stress6_pred = self.stress6_head(h)
        stress_tensor_pred = build_symmetric_stress_tensor(stress6_pred)

        vm_pred = self.vm_head(h)
        body_force_pred = self.body_force_limit * torch.tanh(self.body_force_head(h))

        out = {
            "u": u_pred,
            "stress_raw": stress6_pred,
            "stress_tensor": stress_tensor_pred,
            "von_mises": vm_pred,
            "body_force": body_force_pred,
            "latent": h,
        }

        if not compute_physics:
            return out

        strain = self._compute_strain_from_u(pos_for_model, u_pred)
        constitutive_sigma = self._constitutive_stress_from_strain(strain)
        div_sigma = self._divergence_of_stress(pos_for_model, stress_tensor_pred)
        equilibrium_residual = div_sigma + body_force_pred

        out.update(
            {
                "constitutive_sigma": constitutive_sigma,
                "strain_tensor": strain,
                "equilibrium_residual": equilibrium_residual,
                "pos_for_grad": pos_for_model,
            }
        )
        return out


# ======================================================================================
# Build model
# ======================================================================================

def build_pinn_model(cfg: Optional[Dict[str, Any]] = None) -> MultiHeadPINN:
    d = PINNModelDefaults()
    return MultiHeadPINN(
        coord_dim=_cfg_get(cfg, "coord_dim", d.coord_dim),
        node_aux_dim=_cfg_get(cfg, "node_aux_dim", d.node_aux_dim),
        load_embed_dim=_cfg_get(cfg, "load_embed_dim", d.load_embed_dim),
        hidden_dim=_cfg_get(cfg, "hidden_dim", d.hidden_dim),
        trunk_layers=_cfg_get(cfg, "trunk_layers", d.trunk_layers),
        trunk_hidden_layers=_cfg_get(cfg, "trunk_hidden_layers", d.trunk_hidden_layers),
        head_layers=_cfg_get(cfg, "head_layers", d.head_layers),
        dropout=_cfg_get(cfg, "dropout", d.dropout),
        activation=_cfg_get(cfg, "activation", d.activation),
        norm_type=_cfg_get(cfg, "norm_type", d.norm_type),
        youngs_modulus=_cfg_get(cfg, "youngs_modulus", d.youngs_modulus),
        poissons_ratio=_cfg_get(cfg, "poissons_ratio", d.poissons_ratio),
        load_small=_cfg_get(cfg, "load_small", d.load_small),
        load_medium=_cfg_get(cfg, "load_medium", d.load_medium),
        load_large=_cfg_get(cfg, "load_large", d.load_large),
        body_force_limit=_cfg_get(cfg, "body_force_limit", d.body_force_limit),
    )


# ======================================================================================
# Physics-informed losses
# ======================================================================================

def _dirichlet_bc_loss(u_pred: torch.Tensor, fixed_facet: torch.Tensor) -> torch.Tensor:
    """
    Conservative interpretation:
    - fixed_facet[:, 0] acts as the main fixed/Dirichlet indicator
    - if no such nodes exist, return zero
    """
    fixed_mask = fixed_facet[:, 0:1]
    denom = torch.clamp(fixed_mask.sum(), min=1.0)
    return torch.sum((u_pred ** 2) * fixed_mask) / denom


def _constitutive_consistency_loss(
    sigma_pred: torch.Tensor,
    sigma_const: torch.Tensor,
    scale: float = 1.0,
) -> torch.Tensor:
    sigma_pred_6 = stress_tensor_to_stress6(sigma_pred)
    sigma_const_6 = stress_tensor_to_stress6(sigma_const)
    scale = _safe_scale(scale)
    return F.mse_loss(sigma_pred_6 / scale, sigma_const_6 / scale)


def _equilibrium_loss(
    eq_residual: torch.Tensor,
    boundary_mask: torch.Tensor,
    scale: float = 1.0,
    boundary_weight: float = 2.0,
) -> torch.Tensor:
    scale = _safe_scale(scale)
    err = (eq_residual / scale) ** 2

    if boundary_mask.ndim != 2 or boundary_mask.shape[1] != 1:
        raise ValueError(f"boundary_mask must have shape (N, 1), got {tuple(boundary_mask.shape)}")

    weight = 1.0 + (boundary_weight - 1.0) * boundary_mask.float()
    weight = weight.expand_as(err)
    return _weighted_mean(err, weight)


def _load_regularization_loss(body_force: torch.Tensor, fixed_facet: torch.Tensor) -> torch.Tensor:
    """
    Weak regularizer:
    - discourage large learned body-force corrections on strongly fixed nodes
    """
    fixed_mask = fixed_facet[:, 0:1]
    denom = torch.clamp(fixed_mask.sum(), min=1.0)
    return torch.sum((body_force ** 2) * fixed_mask) / denom


def pinn_loss(
    pred: Dict[str, torch.Tensor],
    batch: Dict[str, torch.Tensor],
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    d = PINNModelDefaults()
    model_cfg = _resolve_pinn_cfg(cfg)

    huber_delta = float(_cfg_get(model_cfg, "huber_delta", d.huber_delta))
    w_u = float(_cfg_get(model_cfg, "w_u", d.w_u))
    w_sigma = float(_cfg_get(model_cfg, "w_sigma", d.w_sigma))
    w_vm = float(_cfg_get(model_cfg, "w_vm", d.w_vm))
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

    curriculum = _get_curriculum_multipliers(cfg, d)

    required_pred = ("u", "stress_tensor", "von_mises", "body_force")
    for key in required_pred:
        if key not in pred:
            raise ValueError(f"pred missing required key {key!r}")

    required_batch = ("u", "stress_tensor", "von_mises", "fixed_facet")
    for key in required_batch:
        if key not in batch:
            raise ValueError(f"batch missing required key {key!r}")

    u_pred = pred["u"]
    sigma_pred = pred["stress_tensor"]
    vm_pred = pred["von_mises"]
    body_force = pred["body_force"]

    u_true = batch["u"]
    sigma_true = batch["stress_tensor"]
    vm_true_supervised = _get_supervised_vm_target(batch)
    fixed_facet = batch["fixed_facet"]
    boundary_mask = _get_boundary_mask(batch)

    sigma_true_6 = stress_tensor_to_stress6(sigma_true)
    sigma_pred_6 = stress_tensor_to_stress6(sigma_pred)
    vm_from_sigma_pred = compute_von_mises_from_stress(sigma_pred)

    loss_u = _scaled_huber_loss(
        u_pred, u_true, delta=huber_delta, scale=target_scale_u, reduction="mean"
    )
    loss_sigma = _scaled_huber_loss(
        sigma_pred_6, sigma_true_6, delta=huber_delta, scale=target_scale_sigma, reduction="mean"
    )
    loss_vm = _scaled_huber_loss(
        vm_pred, vm_true_supervised, delta=huber_delta, scale=target_scale_vm, reduction="mean"
    )
    if "von_mises_norm" in batch:
        loss_vm_sigma = torch.zeros((), device=vm_pred.device, dtype=vm_pred.dtype)
    else:
        loss_vm_sigma = _scaled_huber_loss(
            vm_from_sigma_pred,
            vm_true_supervised,
            delta=huber_delta,
            scale=target_scale_vm,
            reduction="mean",
        )

    if all(k in pred for k in ("constitutive_sigma", "equilibrium_residual")):
        sigma_const = pred["constitutive_sigma"]
        eq_residual = pred["equilibrium_residual"]

        loss_const = _constitutive_consistency_loss(
            sigma_pred, sigma_const, scale=target_scale_const
        )
        loss_eq = _equilibrium_loss(
            eq_residual,
            boundary_mask=boundary_mask,
            scale=target_scale_eq,
            boundary_weight=boundary_weight_eq,
        )
    else:
        zero = torch.zeros((), device=u_pred.device, dtype=u_pred.dtype)
        loss_const = zero
        loss_eq = zero

    loss_bc = _dirichlet_bc_loss(u_pred, fixed_facet)
    loss_sym = torch.zeros((), device=u_pred.device, dtype=u_pred.dtype)
    loss_load_reg = _load_regularization_loss(body_force, fixed_facet)

    total = (
        (curriculum["u"] * w_u) * loss_u
        + (curriculum["sigma"] * w_sigma) * loss_sigma
        + (curriculum["vm"] * w_vm) * loss_vm
        + (curriculum["const"] * w_const) * loss_const
        + (curriculum["eq"] * w_eq) * loss_eq
        + (curriculum["bc"] * w_bc) * loss_bc
        + (1.0 * w_sym) * loss_sym
        + (curriculum["vm_sigma"] * w_vm_sigma) * loss_vm_sigma
        + (curriculum["load_reg"] * w_load_reg) * loss_load_reg
    )

    return {
        "loss_total": total,
        "loss_u": loss_u,
        "loss_sigma": loss_sigma,
        "loss_vm": loss_vm,
        "loss_vm_from_sigma": loss_vm_sigma,
        "loss_constitutive": loss_const,
        "loss_equilibrium": loss_eq,
        "loss_boundary_dirichlet": loss_bc,
        "loss_stress_symmetry": loss_sym,
        "loss_load_regularization": loss_load_reg,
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


# ======================================================================================
# Minimal self-test
# ======================================================================================

def _self_test() -> None:
    device = torch.device("cpu")
    n1, n2 = 20, 24
    n = n1 + n2

    batch = {
        "pos": torch.randn(n, 3, device=device),
        "u": torch.randn(n, 3, device=device),
        "stress_tensor": torch.randn(n, 3, 3, device=device),
        "von_mises": torch.rand(n, 1, device=device).abs(),
        "fixed_facet": torch.randint(0, 2, size=(n, 2), device=device).float(),
        "normals": torch.randn(n, 3, device=device),
        "boundary_distance": torch.rand(n, 1, device=device),
        "boundary_node_mask": torch.randint(0, 2, size=(n, 1), device=device).float(),
        "batch": torch.cat([
            torch.zeros(n1, dtype=torch.long, device=device),
            torch.ones(n2, dtype=torch.long, device=device),
        ]),
        "ptr": torch.tensor([0, n1, n], dtype=torch.long, device=device),
        "load_class_idx": torch.tensor([0, 2], dtype=torch.long, device=device),
        "load_class_onehot": torch.tensor([[1., 0., 0.], [0., 0., 1.]], dtype=torch.float32, device=device),
    }

    model = build_pinn_model()
    pred = model(batch)
    losses = pinn_loss(pred, batch)
    eval_pred = pinn_forward_to_eval_dict(pred)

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
    _self_test()
