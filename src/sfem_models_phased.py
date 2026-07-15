#!/usr/bin/env python3
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from sfem_models_pinn import (
    GraphContextBlock,
    MLP,
    _dirichlet_bc_loss,
    _equilibrium_loss,
    _load_regularization_loss,
    _safe_scale,
    build_symmetric_stress_tensor,
    compute_von_mises_from_stress,
    denormalize_von_mises_from_batch_stats,
    infer_nominal_force_from_load_class,
    normalize_von_mises_from_batch_stats,
    stress_symmetry_loss,
)


@dataclass
class PhaseModelDefaults:
    load_embed_dim: int = 16
    graph_hidden_dim: int = 128
    graph_num_blocks: int = 5
    graph_node_encoder_layers: int = 2
    graph_edge_encoder_layers: int = 2
    graph_block_mlp_layers: int = 2
    graph_context_dim: int = 64
    hidden_dim: int = 160
    trunk_layers: int = 4
    head_layers: int = 2
    dropout: float = 0.0
    activation: str = "tanh"
    norm_type: str = "layernorm"
    graph_aggr: str = "sum"
    load_small: float = 20.0
    load_medium: float = 200.0
    load_large: float = 2000.0
    youngs_modulus: float = 2.303e9
    poissons_ratio: float = 0.4002
    youngs_modulus_min: float = 1.0e8
    youngs_modulus_max: float = 1.0e10
    poissons_ratio_min: float = 0.20
    poissons_ratio_max: float = 0.49
    body_force_limit: float = 1.0e-2
    boundary_weight_eq: float = 2.0
    huber_delta: float = 0.5
    equilibrium_huber_delta: float = 0.5
    target_scale_u: float = 1.0
    target_scale_sigma: float = 1.0
    target_scale_vm: float = 1.0
    target_scale_eq: float = 1.0
    target_scale_const: float = 1.0
    use_pos_m33_for_derivatives: bool = True
    derivative_scale_mode: str = "sample_extent_chain_rule"
    predict_stress: bool = True
    use_phase_a_latent: bool = True
    use_phase_b_latent: bool = True
    use_constitutive_stress_input: bool = True
    use_constitutive_vm_input: bool = True
    vm_norm_residual_limit: float = 3.0
    phase_c_refine_stress: bool = False


def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _resolve_phase_cfg(cfg: Optional[Dict[str, Any]], phase_name: str) -> Dict[str, Any]:
    if cfg is None or not isinstance(cfg, dict):
        return {}
    active_model_cfg = cfg.get("active_model_cfg", None)
    if isinstance(active_model_cfg, dict):
        return active_model_cfg
    models_cfg = cfg.get("models", None)
    if isinstance(models_cfg, dict):
        phase_cfg = models_cfg.get(phase_name, None)
        if isinstance(phase_cfg, dict):
            return phase_cfg
    return cfg


def _get_boundary_mask(batch: Dict[str, torch.Tensor]) -> torch.Tensor:
    if "boundary_or_fixed_mask" in batch:
        return batch["boundary_or_fixed_mask"].float()
    if "boundary_node_mask" in batch:
        return batch["boundary_node_mask"].float()
    raise ValueError("batch must contain boundary_or_fixed_mask or boundary_node_mask")


class _PhaseGraphBackbone(nn.Module):
    def __init__(
        self,
        *,
        node_input_dim: int,
        edge_input_dim: int,
        load_embed_dim: int,
        graph_hidden_dim: int,
        graph_num_blocks: int,
        graph_node_encoder_layers: int,
        graph_edge_encoder_layers: int,
        graph_block_mlp_layers: int,
        graph_context_dim: int,
        hidden_dim: int,
        trunk_layers: int,
        dropout: float,
        activation: str,
        norm_type: str,
        graph_aggr: str,
        load_small: float,
        load_medium: float,
        load_large: float,
    ) -> None:
        super().__init__()
        self.load_small = float(load_small)
        self.load_medium = float(load_medium)
        self.load_large = float(load_large)
        self.load_encoder = MLP(in_dim=4, hidden_dim=hidden_dim, out_dim=load_embed_dim, num_layers=2, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.graph_node_encoder = MLP(in_dim=node_input_dim, hidden_dim=graph_hidden_dim, out_dim=graph_hidden_dim, num_layers=graph_node_encoder_layers, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.graph_edge_encoder = MLP(in_dim=edge_input_dim, hidden_dim=graph_hidden_dim, out_dim=graph_hidden_dim, num_layers=graph_edge_encoder_layers, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.graph_blocks = nn.ModuleList([GraphContextBlock(hidden_dim=graph_hidden_dim, mlp_layers=graph_block_mlp_layers, activation=activation, dropout=dropout, norm_type=norm_type, aggr=graph_aggr) for _ in range(int(graph_num_blocks))])
        self.graph_context_proj = MLP(in_dim=graph_hidden_dim, hidden_dim=graph_hidden_dim, out_dim=graph_context_dim, num_layers=2, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.trunk = MLP(in_dim=3 + 6 + load_embed_dim + graph_context_dim, hidden_dim=hidden_dim, out_dim=hidden_dim, num_layers=trunk_layers, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)

    def build_load_node_features(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        sample_load_idx = batch["load_class_idx"].long()
        sample_load_onehot = batch["load_class_onehot"].float()
        node_batch = batch["batch"].long()
        nominal_force = infer_nominal_force_from_load_class(sample_load_idx, small=self.load_small, medium=self.load_medium, large=self.load_large).to(sample_load_onehot.device)
        load_sample_feat = torch.cat([sample_load_onehot, nominal_force], dim=1)
        return self.load_encoder(load_sample_feat)[node_batch]

    def build_graph_context(self, node_input: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        h = self.graph_node_encoder(node_input)
        e = self.graph_edge_encoder(edge_attr)
        for block in self.graph_blocks:
            h, e = block(h, edge_index, e)
        return self.graph_context_proj(h)

    def build_trunk_hidden(self, pos: torch.Tensor, aux: torch.Tensor, load_node: torch.Tensor, graph_context: torch.Tensor) -> torch.Tensor:
        return self.trunk(torch.cat([pos, aux, load_node, graph_context], dim=1))


class PhaseADisplacementModel(nn.Module):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        d = PhaseModelDefaults()
        model_cfg = _resolve_phase_cfg(cfg, "phase_a")
        self.use_pos_m33_for_derivatives = bool(_cfg_get(model_cfg, "use_pos_m33_for_derivatives", d.use_pos_m33_for_derivatives))
        self.derivative_scale_mode = str(_cfg_get(model_cfg, "derivative_scale_mode", d.derivative_scale_mode)).strip().lower()
        self.body_force_limit = float(_cfg_get(model_cfg, "body_force_limit", d.body_force_limit))
        self.youngs_modulus_ref = float(_cfg_get(model_cfg, "youngs_modulus", d.youngs_modulus))
        self.poissons_ratio_ref = float(_cfg_get(model_cfg, "poissons_ratio", d.poissons_ratio))
        self.youngs_modulus_min = float(_cfg_get(model_cfg, "youngs_modulus_min", d.youngs_modulus_min))
        self.youngs_modulus_max = float(_cfg_get(model_cfg, "youngs_modulus_max", d.youngs_modulus_max))
        self.poissons_ratio_min = float(_cfg_get(model_cfg, "poissons_ratio_min", d.poissons_ratio_min))
        self.poissons_ratio_max = float(_cfg_get(model_cfg, "poissons_ratio_max", d.poissons_ratio_max))
        self.requires_autograd_in_eval = True

        load_embed_dim = int(_cfg_get(model_cfg, "load_embed_dim", d.load_embed_dim))
        hidden_dim = int(_cfg_get(model_cfg, "hidden_dim", d.hidden_dim))
        activation = str(_cfg_get(model_cfg, "activation", d.activation))
        dropout = float(_cfg_get(model_cfg, "dropout", d.dropout))
        norm_type = str(_cfg_get(model_cfg, "norm_type", d.norm_type))
        self.backbone = _PhaseGraphBackbone(
            node_input_dim=12 + load_embed_dim,
            edge_input_dim=11,
            load_embed_dim=load_embed_dim,
            graph_hidden_dim=int(_cfg_get(model_cfg, "graph_hidden_dim", d.graph_hidden_dim)),
            graph_num_blocks=int(_cfg_get(model_cfg, "graph_num_blocks", d.graph_num_blocks)),
            graph_node_encoder_layers=int(_cfg_get(model_cfg, "graph_node_encoder_layers", d.graph_node_encoder_layers)),
            graph_edge_encoder_layers=int(_cfg_get(model_cfg, "graph_edge_encoder_layers", d.graph_edge_encoder_layers)),
            graph_block_mlp_layers=int(_cfg_get(model_cfg, "graph_block_mlp_layers", d.graph_block_mlp_layers)),
            graph_context_dim=int(_cfg_get(model_cfg, "graph_context_dim", d.graph_context_dim)),
            hidden_dim=hidden_dim,
            trunk_layers=int(_cfg_get(model_cfg, "trunk_layers", d.trunk_layers)),
            dropout=dropout,
            activation=activation,
            norm_type=norm_type,
            graph_aggr=str(_cfg_get(model_cfg, "graph_aggr", d.graph_aggr)),
            load_small=float(_cfg_get(model_cfg, "load_small", d.load_small)),
            load_medium=float(_cfg_get(model_cfg, "load_medium", d.load_medium)),
            load_large=float(_cfg_get(model_cfg, "load_large", d.load_large)),
        )
        self.u_head = MLP(hidden_dim, hidden_dim, 3, num_layers=int(_cfg_get(model_cfg, "head_layers", d.head_layers)), activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.body_force_head = MLP(hidden_dim, hidden_dim, 3, num_layers=2, activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)

        e_init = min(max((self.youngs_modulus_ref - self.youngs_modulus_min) / max(self.youngs_modulus_max - self.youngs_modulus_min, 1e-12), 1e-6), 1.0 - 1e-6)
        nu_init = min(max((self.poissons_ratio_ref - self.poissons_ratio_min) / max(self.poissons_ratio_max - self.poissons_ratio_min, 1e-12), 1e-6), 1.0 - 1e-6)
        self.raw_youngs_modulus = nn.Parameter(torch.log(torch.tensor(e_init / (1.0 - e_init), dtype=torch.float32)).view(1))
        self.raw_poissons_ratio = nn.Parameter(torch.log(torch.tensor(nu_init / (1.0 - nu_init), dtype=torch.float32)).view(1))

    def _current_lame_parameters(self) -> Tuple[torch.Tensor, torch.Tensor]:
        e_alpha = torch.sigmoid(self.raw_youngs_modulus)[0]
        nu_alpha = torch.sigmoid(self.raw_poissons_ratio)[0]
        E = self.youngs_modulus_min + e_alpha * (self.youngs_modulus_max - self.youngs_modulus_min)
        nu = self.poissons_ratio_min + nu_alpha * (self.poissons_ratio_max - self.poissons_ratio_min)
        lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
        mu = E / (2.0 * (1.0 + nu))
        return lam, mu

    def _build_derivative_scale(self, batch: Dict[str, torch.Tensor], pos_key: str, ref_tensor: torch.Tensor) -> torch.Tensor:
        if pos_key != "pos_m33" or self.derivative_scale_mode == "none" or "pos" not in batch:
            return torch.ones((ref_tensor.shape[0], 1, 1), dtype=ref_tensor.dtype, device=ref_tensor.device)
        raw_pos = batch["pos"].to(device=ref_tensor.device, dtype=ref_tensor.dtype)
        batch_idx = batch["batch"].long().to(device=ref_tensor.device)
        n_samples = int(batch["load_class_idx"].shape[0])
        sample_scales = torch.ones((n_samples,), dtype=ref_tensor.dtype, device=ref_tensor.device)
        for sid in range(n_samples):
            mask = batch_idx == sid
            if not bool(mask.any().item()):
                continue
            extent = raw_pos[mask].max(dim=0).values - raw_pos[mask].min(dim=0).values
            sample_scales[sid] = 6.0 / torch.clamp(extent.max(), min=1e-12)
        return sample_scales[batch_idx].view(-1, 1, 1)

    def _compute_grad_u(self, pos: torch.Tensor, u_pred: torch.Tensor, create_graph: bool) -> torch.Tensor:
        n_nodes = u_pred.shape[0]
        grad_outputs = torch.zeros((3, n_nodes, 3), dtype=u_pred.dtype, device=u_pred.device)
        grad_outputs[0, :, 0] = 1.0
        grad_outputs[1, :, 1] = 1.0
        grad_outputs[2, :, 2] = 1.0
        grad_u_batched = torch.autograd.grad(outputs=u_pred, inputs=pos, grad_outputs=grad_outputs, create_graph=create_graph, retain_graph=True, allow_unused=False, is_grads_batched=True)[0]
        return grad_u_batched.permute(1, 0, 2).contiguous()

    def _constitutive_stress_from_strain(self, strain: torch.Tensor) -> torch.Tensor:
        lam, mu = self._current_lame_parameters()
        tr_eps = torch.einsum("nii->n", strain).view(-1, 1, 1)
        eye = torch.eye(3, dtype=strain.dtype, device=strain.device).unsqueeze(0).expand(strain.shape[0], -1, -1)
        return lam * tr_eps * eye + 2.0 * mu * strain

    def _divergence_of_stress(self, pos: torch.Tensor, stress_tensor: torch.Tensor, create_graph: bool) -> torch.Tensor:
        n_nodes = stress_tensor.shape[0]
        grad_outputs = torch.zeros((9, n_nodes, 3, 3), dtype=stress_tensor.dtype, device=stress_tensor.device)
        basis_idx = 0
        for i in range(3):
            for j in range(3):
                grad_outputs[basis_idx, :, i, j] = 1.0
                basis_idx += 1
        grad_sigma_batched = torch.autograd.grad(outputs=stress_tensor, inputs=pos, grad_outputs=grad_outputs, create_graph=create_graph, retain_graph=True, allow_unused=False, is_grads_batched=True)[0]
        grad_sigma = grad_sigma_batched.view(3, 3, n_nodes, 3).permute(2, 0, 1, 3).contiguous()
        div_sigma = torch.empty((n_nodes, 3), dtype=stress_tensor.dtype, device=stress_tensor.device)
        div_sigma[:, 0] = grad_sigma[:, 0, 0, 0] + grad_sigma[:, 0, 1, 1] + grad_sigma[:, 0, 2, 2]
        div_sigma[:, 1] = grad_sigma[:, 1, 0, 0] + grad_sigma[:, 1, 1, 1] + grad_sigma[:, 1, 2, 2]
        div_sigma[:, 2] = grad_sigma[:, 2, 0, 0] + grad_sigma[:, 2, 1, 1] + grad_sigma[:, 2, 2, 2]
        return div_sigma

    def forward(self, batch: Dict[str, torch.Tensor], compute_physics: bool = True, physics_node_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        pos_key = "pos_m33" if (self.use_pos_m33_for_derivatives and "pos_m33" in batch) else "pos"
        pos = batch[pos_key].float()
        pos_for_model = pos.clone().detach().requires_grad_(bool(compute_physics))
        aux = torch.cat([batch["fixed_facet"].float(), batch["normals"].float(), batch["boundary_distance"].float()], dim=1)
        load_node = self.backbone.build_load_node_features(batch)
        graph_context = self.backbone.build_graph_context(torch.cat([batch["x"].float(), load_node], dim=1), batch["edge_index"].long(), batch["edge_attr"].float())
        latent = self.backbone.build_trunk_hidden(pos_for_model, aux, load_node, graph_context)
        u_pred = self.u_head(latent)
        body_force = self.body_force_limit * torch.tanh(self.body_force_head(latent))
        n = u_pred.shape[0]
        strain = torch.zeros((n, 3, 3), dtype=u_pred.dtype, device=u_pred.device)
        constitutive_sigma = torch.zeros((n, 3, 3), dtype=u_pred.dtype, device=u_pred.device)
        equilibrium_residual = torch.zeros((n, 3), dtype=u_pred.dtype, device=u_pred.device)
        if compute_physics:
            derivative_scale = self._build_derivative_scale(batch, pos_key, pos_for_model)
            grad_u = self._compute_grad_u(pos_for_model, u_pred, create_graph=True) * derivative_scale
            strain = 0.5 * (grad_u + grad_u.transpose(1, 2))
            constitutive_sigma = self._constitutive_stress_from_strain(strain)
            equilibrium_residual = self._divergence_of_stress(pos_for_model, constitutive_sigma, create_graph=True) + body_force
        return {
            "u": u_pred,
            "latent": latent,
            "strain_tensor": strain,
            "constitutive_sigma": constitutive_sigma,
            "stress_tensor": constitutive_sigma,
            "stress_correction_tensor": torch.zeros_like(constitutive_sigma),
            "body_force": body_force,
            "equilibrium_residual": equilibrium_residual,
            "effective_youngs_modulus": (self.youngs_modulus_min + torch.sigmoid(self.raw_youngs_modulus)[0] * (self.youngs_modulus_max - self.youngs_modulus_min)),
            "effective_poissons_ratio": (self.poissons_ratio_min + torch.sigmoid(self.raw_poissons_ratio)[0] * (self.poissons_ratio_max - self.poissons_ratio_min)),
            "physics_active": torch.tensor(float(bool(compute_physics)), device=u_pred.device),
        }


class _FrozenUpstreamMixin:
    def _load_checkpoint_into(self, module: nn.Module, checkpoint_path: str, strict: bool = True, key: str = "model_state_dict") -> None:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt
        if not isinstance(state_dict, dict):
            raise ValueError(f"Invalid checkpoint format at {checkpoint_path}")
        module.load_state_dict(state_dict, strict=bool(strict))

    def _freeze_module(self, module: nn.Module) -> None:
        module.eval()
        for param in module.parameters():
            param.requires_grad = False


class PhaseBStressVMModel(nn.Module, _FrozenUpstreamMixin):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        d = PhaseModelDefaults()
        model_cfg = _resolve_phase_cfg(cfg, "phase_b")
        self.use_phase_a_latent = bool(_cfg_get(model_cfg, "use_phase_a_latent", d.use_phase_a_latent))
        load_embed_dim = int(_cfg_get(model_cfg, "load_embed_dim", d.load_embed_dim))
        hidden_dim = int(_cfg_get(model_cfg, "hidden_dim", d.hidden_dim))
        activation = str(_cfg_get(model_cfg, "activation", d.activation))
        dropout = float(_cfg_get(model_cfg, "dropout", d.dropout))
        norm_type = str(_cfg_get(model_cfg, "norm_type", d.norm_type))
        self.phase_a_model = build_phase_a_model(cfg)
        extra_node_dim = 3 + (hidden_dim if self.use_phase_a_latent else 0)
        self.backbone = _PhaseGraphBackbone(
            node_input_dim=12 + load_embed_dim + extra_node_dim,
            edge_input_dim=11,
            load_embed_dim=load_embed_dim,
            graph_hidden_dim=int(_cfg_get(model_cfg, "graph_hidden_dim", d.graph_hidden_dim)),
            graph_num_blocks=int(_cfg_get(model_cfg, "graph_num_blocks", d.graph_num_blocks)),
            graph_node_encoder_layers=int(_cfg_get(model_cfg, "graph_node_encoder_layers", d.graph_node_encoder_layers)),
            graph_edge_encoder_layers=int(_cfg_get(model_cfg, "graph_edge_encoder_layers", d.graph_edge_encoder_layers)),
            graph_block_mlp_layers=int(_cfg_get(model_cfg, "graph_block_mlp_layers", d.graph_block_mlp_layers)),
            graph_context_dim=int(_cfg_get(model_cfg, "graph_context_dim", d.graph_context_dim)),
            hidden_dim=hidden_dim,
            trunk_layers=int(_cfg_get(model_cfg, "trunk_layers", d.trunk_layers)),
            dropout=dropout,
            activation=activation,
            norm_type=norm_type,
            graph_aggr=str(_cfg_get(model_cfg, "graph_aggr", d.graph_aggr)),
            load_small=float(_cfg_get(model_cfg, "load_small", d.load_small)),
            load_medium=float(_cfg_get(model_cfg, "load_medium", d.load_medium)),
            load_large=float(_cfg_get(model_cfg, "load_large", d.load_large)),
        )
        self.stress_head = MLP(hidden_dim, hidden_dim, 6, num_layers=int(_cfg_get(model_cfg, "head_layers", d.head_layers)), activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.vm_norm_head = MLP(hidden_dim, hidden_dim, 1, num_layers=int(_cfg_get(model_cfg, "head_layers", d.head_layers)), activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.requires_autograd_in_eval = False

    def load_phase_a_checkpoint(self, checkpoint_path: str, strict: bool = True) -> None:
        self._load_checkpoint_into(self.phase_a_model, checkpoint_path, strict=strict)
        self._freeze_module(self.phase_a_model)

    def forward(self, batch: Dict[str, torch.Tensor], **_: Any) -> Dict[str, torch.Tensor]:
        with torch.no_grad():
            phase_a_pred = self.phase_a_model(batch, compute_physics=False)
        load_node = self.backbone.build_load_node_features(batch)
        node_inputs = [batch["x"].float(), load_node, phase_a_pred["u"]]
        if self.use_phase_a_latent:
            node_inputs.append(phase_a_pred["latent"])
        graph_context = self.backbone.build_graph_context(torch.cat(node_inputs, dim=1), batch["edge_index"].long(), batch["edge_attr"].float())
        aux = torch.cat([batch["fixed_facet"].float(), batch["normals"].float(), batch["boundary_distance"].float()], dim=1)
        pos = batch["pos_m33"].float() if "pos_m33" in batch else batch["pos"].float()
        latent = self.backbone.build_trunk_hidden(pos, aux, load_node, graph_context)
        stress_tensor = build_symmetric_stress_tensor(self.stress_head(latent))
        vm_norm = self.vm_norm_head(latent)
        von_mises = denormalize_von_mises_from_batch_stats(vm_norm, batch)
        return {
            "u": phase_a_pred["u"],
            "latent": latent,
            "stress_tensor": stress_tensor,
            "von_mises_norm": vm_norm,
            "von_mises": von_mises,
            "von_mises_from_stress": compute_von_mises_from_stress(stress_tensor),
            "constitutive_sigma": phase_a_pred["constitutive_sigma"],
            "phase_a_latent": phase_a_pred["latent"],
        }


class PhaseCRefinementModel(nn.Module, _FrozenUpstreamMixin):
    def __init__(self, cfg: Optional[Dict[str, Any]] = None) -> None:
        super().__init__()
        d = PhaseModelDefaults()
        model_cfg = _resolve_phase_cfg(cfg, "phase_c")
        self.use_phase_a_latent = bool(_cfg_get(model_cfg, "use_phase_a_latent", d.use_phase_a_latent))
        self.use_phase_b_latent = bool(_cfg_get(model_cfg, "use_phase_b_latent", d.use_phase_b_latent))
        self.use_constitutive_stress_input = bool(_cfg_get(model_cfg, "use_constitutive_stress_input", d.use_constitutive_stress_input))
        self.use_constitutive_vm_input = bool(_cfg_get(model_cfg, "use_constitutive_vm_input", d.use_constitutive_vm_input))
        self.phase_c_refine_stress = bool(_cfg_get(model_cfg, "phase_c_refine_stress", d.phase_c_refine_stress))
        self.vm_norm_residual_limit = float(_cfg_get(model_cfg, "vm_norm_residual_limit", d.vm_norm_residual_limit))
        load_embed_dim = int(_cfg_get(model_cfg, "load_embed_dim", d.load_embed_dim))
        hidden_dim = int(_cfg_get(model_cfg, "hidden_dim", d.hidden_dim))
        activation = str(_cfg_get(model_cfg, "activation", d.activation))
        dropout = float(_cfg_get(model_cfg, "dropout", d.dropout))
        norm_type = str(_cfg_get(model_cfg, "norm_type", d.norm_type))
        self.phase_a_model = build_phase_a_model(cfg)
        self.phase_b_model = build_phase_b_model(cfg)
        extra_node_dim = 3 + 1 + 6
        if self.use_constitutive_stress_input:
            extra_node_dim += 6
        if self.use_constitutive_vm_input:
            extra_node_dim += 1
        if self.use_phase_a_latent:
            extra_node_dim += hidden_dim
        if self.use_phase_b_latent:
            extra_node_dim += hidden_dim
        self.backbone = _PhaseGraphBackbone(
            node_input_dim=12 + load_embed_dim + extra_node_dim,
            edge_input_dim=11,
            load_embed_dim=load_embed_dim,
            graph_hidden_dim=int(_cfg_get(model_cfg, "graph_hidden_dim", d.graph_hidden_dim)),
            graph_num_blocks=int(_cfg_get(model_cfg, "graph_num_blocks", d.graph_num_blocks)),
            graph_node_encoder_layers=int(_cfg_get(model_cfg, "graph_node_encoder_layers", d.graph_node_encoder_layers)),
            graph_edge_encoder_layers=int(_cfg_get(model_cfg, "graph_edge_encoder_layers", d.graph_edge_encoder_layers)),
            graph_block_mlp_layers=int(_cfg_get(model_cfg, "graph_block_mlp_layers", d.graph_block_mlp_layers)),
            graph_context_dim=int(_cfg_get(model_cfg, "graph_context_dim", d.graph_context_dim)),
            hidden_dim=hidden_dim,
            trunk_layers=int(_cfg_get(model_cfg, "trunk_layers", d.trunk_layers)),
            dropout=dropout,
            activation=activation,
            norm_type=norm_type,
            graph_aggr=str(_cfg_get(model_cfg, "graph_aggr", d.graph_aggr)),
            load_small=float(_cfg_get(model_cfg, "load_small", d.load_small)),
            load_medium=float(_cfg_get(model_cfg, "load_medium", d.load_medium)),
            load_large=float(_cfg_get(model_cfg, "load_large", d.load_large)),
        )
        self.vm_residual_head = MLP(hidden_dim, hidden_dim, 1, num_layers=int(_cfg_get(model_cfg, "head_layers", d.head_layers)), activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.stress_residual_head = MLP(hidden_dim, hidden_dim, 6, num_layers=int(_cfg_get(model_cfg, "head_layers", d.head_layers)), activation=activation, dropout=dropout, norm_type=norm_type, activate_last=False)
        self.requires_autograd_in_eval = False

    def load_phase_a_checkpoint(self, checkpoint_path: str, strict: bool = True) -> None:
        self._load_checkpoint_into(self.phase_a_model, checkpoint_path, strict=strict)
        self._freeze_module(self.phase_a_model)

    def load_phase_b_checkpoint(self, checkpoint_path: str, strict: bool = True) -> None:
        self._load_checkpoint_into(self.phase_b_model, checkpoint_path, strict=strict)
        self._freeze_module(self.phase_b_model)

    def forward(self, batch: Dict[str, torch.Tensor], **_: Any) -> Dict[str, torch.Tensor]:
        with torch.enable_grad():
            phase_a_pred = self.phase_a_model(batch, compute_physics=True)
        with torch.no_grad():
            phase_b_pred = self.phase_b_model(batch)
        load_node = self.backbone.build_load_node_features(batch)
        stress6 = torch.stack([phase_b_pred["stress_tensor"][:, 0, 0], phase_b_pred["stress_tensor"][:, 1, 1], phase_b_pred["stress_tensor"][:, 2, 2], phase_b_pred["stress_tensor"][:, 0, 1], phase_b_pred["stress_tensor"][:, 0, 2], phase_b_pred["stress_tensor"][:, 1, 2]], dim=1)
        constitutive_sigma = phase_a_pred["constitutive_sigma"]
        constitutive_stress6 = torch.stack([constitutive_sigma[:, 0, 0], constitutive_sigma[:, 1, 1], constitutive_sigma[:, 2, 2], constitutive_sigma[:, 0, 1], constitutive_sigma[:, 0, 2], constitutive_sigma[:, 1, 2]], dim=1)
        constitutive_von_mises = compute_von_mises_from_stress(constitutive_sigma)
        constitutive_von_mises_norm = normalize_von_mises_from_batch_stats(constitutive_von_mises, batch)
        node_inputs = [batch["x"].float(), load_node, phase_a_pred["u"], phase_b_pred["von_mises_norm"], stress6]
        if self.use_constitutive_stress_input:
            node_inputs.append(constitutive_stress6)
        if self.use_constitutive_vm_input:
            node_inputs.append(constitutive_von_mises_norm)
        if self.use_phase_a_latent:
            node_inputs.append(phase_a_pred["latent"])
        if self.use_phase_b_latent:
            node_inputs.append(phase_b_pred["latent"])
        graph_context = self.backbone.build_graph_context(torch.cat(node_inputs, dim=1), batch["edge_index"].long(), batch["edge_attr"].float())
        aux = torch.cat([batch["fixed_facet"].float(), batch["normals"].float(), batch["boundary_distance"].float()], dim=1)
        pos = batch["pos_m33"].float() if "pos_m33" in batch else batch["pos"].float()
        latent = self.backbone.build_trunk_hidden(pos, aux, load_node, graph_context)
        vm_residual = self.vm_norm_residual_limit * torch.tanh(self.vm_residual_head(latent) / max(self.vm_norm_residual_limit, 1e-12))
        von_mises_norm = phase_b_pred["von_mises_norm"] + vm_residual
        if self.phase_c_refine_stress:
            stress_residual = build_symmetric_stress_tensor(self.stress_residual_head(latent))
            stress_tensor = phase_b_pred["stress_tensor"] + stress_residual
        else:
            stress_residual = torch.zeros_like(phase_b_pred["stress_tensor"])
            stress_tensor = phase_b_pred["stress_tensor"]
        von_mises_from_stress = compute_von_mises_from_stress(stress_tensor)
        von_mises_from_stress_norm = normalize_von_mises_from_batch_stats(von_mises_from_stress, batch)
        return {
            "u": phase_a_pred["u"],
            "latent": latent,
            "stress_tensor": stress_tensor,
            "constitutive_sigma": constitutive_sigma,
            "stress_correction_tensor": stress_tensor - constitutive_sigma,
            "stress_residual_tensor": stress_residual,
            "von_mises_norm": von_mises_norm,
            "von_mises": denormalize_von_mises_from_batch_stats(von_mises_norm, batch),
            "von_mises_from_stress": von_mises_from_stress,
            "von_mises_from_stress_norm": von_mises_from_stress_norm,
            "constitutive_von_mises": constitutive_von_mises,
            "constitutive_von_mises_norm": constitutive_von_mises_norm,
            "coarse_u": phase_a_pred["u"],
            "coarse_stress_tensor": phase_b_pred["stress_tensor"],
            "coarse_von_mises": phase_b_pred["von_mises"],
            "coarse_von_mises_norm": phase_b_pred["von_mises_norm"],
            "phase_a_latent": phase_a_pred["latent"],
            "phase_b_latent": phase_b_pred["latent"],
            "vm_norm_residual": vm_residual,
        }


def phase_a_loss(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    d = PhaseModelDefaults()
    model_cfg = _resolve_phase_cfg(cfg, "phase_a")
    loss_u = F.huber_loss(pred["u"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_u", d.target_scale_u))), batch["u"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_u", d.target_scale_u))), delta=float(_cfg_get(model_cfg, "huber_delta", d.huber_delta)), reduction="mean")
    loss_eq = _equilibrium_loss(pred["equilibrium_residual"], _get_boundary_mask(batch), scale=float(_cfg_get(model_cfg, "target_scale_eq", d.target_scale_eq)), boundary_weight=float(_cfg_get(model_cfg, "boundary_weight_eq", d.boundary_weight_eq)), huber_delta=float(_cfg_get(model_cfg, "equilibrium_huber_delta", d.equilibrium_huber_delta)), physics_node_mask=None)
    loss_bc = _dirichlet_bc_loss(pred["u"], batch["fixed_facet"])
    loss_load_reg = _load_regularization_loss(pred["body_force"], batch["fixed_facet"])
    loss_total = float(_cfg_get(model_cfg, "w_u", 1.0)) * loss_u + float(_cfg_get(model_cfg, "w_eq", 0.2)) * loss_eq + float(_cfg_get(model_cfg, "w_bc", 0.1)) * loss_bc + float(_cfg_get(model_cfg, "w_load_reg", 0.01)) * loss_load_reg
    return {"loss_total": loss_total, "loss_u": loss_u, "loss_equilibrium": loss_eq, "loss_boundary_dirichlet": loss_bc, "loss_load_reg": loss_load_reg}


def phase_b_loss(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    d = PhaseModelDefaults()
    model_cfg = _resolve_phase_cfg(cfg, "phase_b")
    huber_delta = float(_cfg_get(model_cfg, "huber_delta", d.huber_delta))
    loss_sigma = F.huber_loss(pred["stress_tensor"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma))), batch["stress_tensor"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma))), delta=huber_delta, reduction="mean")
    loss_vm_norm = F.huber_loss(pred["von_mises_norm"], batch["von_mises_norm"], delta=huber_delta, reduction="mean")
    loss_vm = F.huber_loss(pred["von_mises"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_vm", d.target_scale_vm))), batch["von_mises"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_vm", d.target_scale_vm))), delta=huber_delta, reduction="mean")
    loss_sym = stress_symmetry_loss(pred["stress_tensor"])
    loss_total = float(_cfg_get(model_cfg, "w_sigma", 0.10)) * loss_sigma + float(_cfg_get(model_cfg, "w_vm_norm", 0.40)) * loss_vm_norm + float(_cfg_get(model_cfg, "w_vm", 0.0)) * loss_vm + float(_cfg_get(model_cfg, "w_sym", 0.0)) * loss_sym
    return {"loss_total": loss_total, "loss_sigma": loss_sigma, "loss_vm_norm": loss_vm_norm, "loss_vm": loss_vm, "loss_sym": loss_sym}


def phase_c_loss(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    d = PhaseModelDefaults()
    model_cfg = _resolve_phase_cfg(cfg, "phase_c")
    huber_delta = float(_cfg_get(model_cfg, "huber_delta", d.huber_delta))
    loss_sigma = F.huber_loss(pred["stress_tensor"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma))), batch["stress_tensor"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma))), delta=huber_delta, reduction="mean")
    loss_vm_norm = F.huber_loss(pred["von_mises_norm"], batch["von_mises_norm"], delta=huber_delta, reduction="mean")
    loss_vm = F.huber_loss(pred["von_mises"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_vm", d.target_scale_vm))), batch["von_mises"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_vm", d.target_scale_vm))), delta=huber_delta, reduction="mean")
    loss_const = F.huber_loss(
        pred["von_mises_norm"],
        pred["constitutive_von_mises_norm"].detach(),
        delta=huber_delta,
        reduction="mean",
    )
    loss_vm_stress_consistency = F.huber_loss(
        pred["von_mises_norm"],
        pred["von_mises_from_stress_norm"],
        delta=huber_delta,
        reduction="mean",
    )
    loss_vm_residual_reg = torch.mean((pred["vm_norm_residual"] / max(float(_cfg_get(model_cfg, "vm_norm_residual_limit", d.vm_norm_residual_limit)), 1e-12)) ** 2)
    loss_sigma_residual_reg = torch.mean((pred["stress_residual_tensor"] / _safe_scale(float(_cfg_get(model_cfg, "target_scale_sigma", d.target_scale_sigma)))) ** 2)
    loss_sym = stress_symmetry_loss(pred["stress_tensor"])
    loss_total = (
        float(_cfg_get(model_cfg, "w_sigma", 0.0)) * loss_sigma
        + float(_cfg_get(model_cfg, "w_vm_norm", 0.60)) * loss_vm_norm
        + float(_cfg_get(model_cfg, "w_vm", 0.0)) * loss_vm
        + float(_cfg_get(model_cfg, "w_const", 0.03)) * loss_const
        + float(_cfg_get(model_cfg, "w_vm_stress_consistency", 0.08)) * loss_vm_stress_consistency
        + float(_cfg_get(model_cfg, "w_vm_residual_reg", 0.01)) * loss_vm_residual_reg
        + float(_cfg_get(model_cfg, "w_sigma_residual_reg", 0.0)) * loss_sigma_residual_reg
        + float(_cfg_get(model_cfg, "w_sym", 0.0)) * loss_sym
    )
    return {
        "loss_total": loss_total,
        "loss_sigma": loss_sigma,
        "loss_vm_norm": loss_vm_norm,
        "loss_vm": loss_vm,
        "loss_constitutive_consistency": loss_const,
        "loss_vm_stress_consistency": loss_vm_stress_consistency,
        "loss_vm_residual_reg": loss_vm_residual_reg,
        "loss_sigma_residual_reg": loss_sigma_residual_reg,
        "loss_sym": loss_sym,
    }


def phase_a_forward_to_eval_dict(pred: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    return {"u": pred["u"]}


def phase_b_forward_to_eval_dict(pred: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    out = {"von_mises": pred["von_mises"], "stress_tensor": pred["stress_tensor"]}
    if "von_mises_norm" in pred:
        out["von_mises_norm"] = pred["von_mises_norm"]
    return out


def phase_c_forward_to_eval_dict(pred: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]] = None) -> Dict[str, torch.Tensor]:
    out = {"von_mises": pred["von_mises"], "stress_tensor": pred["stress_tensor"]}
    if "von_mises_norm" in pred:
        out["von_mises_norm"] = pred["von_mises_norm"]
    return out


def build_phase_a_model(cfg: Optional[Dict[str, Any]] = None) -> PhaseADisplacementModel:
    return PhaseADisplacementModel(cfg)


def build_phase_b_model(cfg: Optional[Dict[str, Any]] = None) -> PhaseBStressVMModel:
    return PhaseBStressVMModel(cfg)


def build_phase_c_model(cfg: Optional[Dict[str, Any]] = None) -> PhaseCRefinementModel:
    return PhaseCRefinementModel(cfg)
