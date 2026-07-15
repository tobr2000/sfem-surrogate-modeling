#!/usr/bin/env python3
"""
eval.py

Shared evaluation utilities for the SFEM surrogate pipeline.

Purpose
-------
This module provides a shared evaluation/reporting core for both:
- GNN / GNO models
- PINN models

Both model families are expected to expose predictions in the canonical format:
    {
        "u": Tensor[N, 3],
        "stress_tensor": Tensor[N, 3, 3],
        "von_mises": Tensor[N, 1],
    }

And the target batch should expose:
- node-level tensors:
    batch["u"] or batch.u
    batch["stress_tensor"] or batch.stress_tensor
    batch["von_mises"] or batch.von_mises
- node-to-sample assignment:
    batch["batch"] or batch.batch
- optional sample-level metadata:
    load_class_idx
    sample_path

This file intentionally contains:
- metric utilities
- batch canonicalization helpers
- pooled metrics
- per-sample metrics
- per-load-class metrics
- timing helpers
- shared evaluation loop with model-specific eval-time forward handling

This file intentionally does NOT contain:
- model architecture code
- optimizer / training loop
- wandb run initialization
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch


# ======================================================================================
# Errors / config
# ======================================================================================

class EvalError(RuntimeError):
    pass


@dataclass
class EvalDefaults:
    eps: float = 1e-12


# ======================================================================================
# Generic helpers
# ======================================================================================

def _get_attr_or_key(obj: Any, name: str) -> Any:
    if isinstance(obj, dict):
        if name in obj:
            return obj[name]
        raise KeyError(name)
    if hasattr(obj, name):
        return getattr(obj, name)
    raise AttributeError(name)


def _has_attr_or_key(obj: Any, name: str) -> bool:
    if isinstance(obj, dict):
        return name in obj
    return hasattr(obj, name)


def _to_tensor(x: Any, device: Optional[torch.device] = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device) if device is not None else x
    return torch.as_tensor(x, device=device)


def _to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _safe_float(x: Any) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)


def _flatten_feature_dims(x: torch.Tensor) -> torch.Tensor:
    if x.ndim < 2:
        raise EvalError(f"Expected tensor with ndim >= 2, got shape {tuple(x.shape)}")
    return x.reshape(x.shape[0], -1)


def _infer_batch_index_from_ptr(ptr: torch.Tensor) -> torch.Tensor:
    if ptr.ndim != 1 or ptr.numel() < 2:
        raise EvalError(f"Expected ptr shape (B+1,), got {tuple(ptr.shape)}")
    counts = ptr[1:] - ptr[:-1]
    batch_ids = []
    for i, count in enumerate(counts.tolist()):
        batch_ids.append(torch.full((int(count),), i, dtype=torch.long, device=ptr.device))
    return torch.cat(batch_ids, dim=0) if batch_ids else torch.zeros((0,), dtype=torch.long, device=ptr.device)

def _normalize_active_targets(active_targets: Optional[list[str]] = None) -> list[str]:
    if active_targets is None:
        return ["u", "stress_tensor", "von_mises"]

    out = [str(x).strip() for x in active_targets]
    valid = {"u", "stress_tensor", "von_mises"}
    invalid = [x for x in out if x not in valid]
    if invalid:
        raise EvalError(f"Unsupported active_targets={invalid!r}")
    if len(out) == 0:
        raise EvalError("active_targets must not be empty")
    return out


def _first_active_target(active_targets: list[str]) -> str:
    if len(active_targets) == 0:
        raise EvalError("active_targets must not be empty")
    return active_targets[0]

# ======================================================================================
# Canonical extraction
# ======================================================================================

def canonicalize_predictions(
    pred: Dict[str, torch.Tensor],
    active_targets: Optional[list[str]] = None,
) -> Dict[str, torch.Tensor]:
    active_targets = _normalize_active_targets(active_targets)
    out: Dict[str, torch.Tensor] = {}

    for key in active_targets:
        if key == "von_mises":
            # vm-only / normalized-output path:
            # allow either raw-space von_mises directly or normalized-space von_mises_norm.
            if "von_mises" in pred:
                if not isinstance(pred["von_mises"], torch.Tensor):
                    raise EvalError("Prediction value for 'von_mises' must be a torch.Tensor")
                out["von_mises"] = pred["von_mises"]
            elif "von_mises_norm" in pred:
                if not isinstance(pred["von_mises_norm"], torch.Tensor):
                    raise EvalError("Prediction value for 'von_mises_norm' must be a torch.Tensor")
                out["von_mises_norm"] = pred["von_mises_norm"]
            else:
                raise EvalError(
                    "Prediction dict missing required key 'von_mises' or fallback key 'von_mises_norm'"
                )
            continue

        if key not in pred:
            raise EvalError(f"Prediction dict missing required key {key!r}")
        if not isinstance(pred[key], torch.Tensor):
            raise EvalError(f"Prediction value for {key!r} must be a torch.Tensor")
        out[key] = pred[key]

    if "von_mises_norm" in pred and "von_mises_norm" not in out:
        if not isinstance(pred["von_mises_norm"], torch.Tensor):
            raise EvalError("Prediction value for 'von_mises_norm' must be a torch.Tensor")
        out["von_mises_norm"] = pred["von_mises_norm"]

    return out


def canonicalize_targets_and_metadata(
    batch: Any,
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Any]:
    active_targets = _normalize_active_targets(active_targets)
    out: Dict[str, Any] = {}

    for key in active_targets:
        try:
            out[key] = _get_attr_or_key(batch, key)
        except (AttributeError, KeyError) as exc:
            raise EvalError(f"Batch missing required target field {key!r}") from exc

    if _has_attr_or_key(batch, "batch"):
        out["batch"] = _get_attr_or_key(batch, "batch")
    elif _has_attr_or_key(batch, "ptr"):
        out["ptr"] = _get_attr_or_key(batch, "ptr")
        out["batch"] = _infer_batch_index_from_ptr(_to_tensor(out["ptr"]))
    else:
        raise EvalError("Batch must provide either 'batch' or 'ptr' for per-sample evaluation")

    optional_keys = (
        "load_class_idx",
        "load_class_onehot",
        "sample_path",
        "ptr",
        "von_mises_norm",
        "vm_norm_eps",
        "vm_norm_mean",
        "vm_norm_std",
    )
    for key in optional_keys:
        if key not in out and _has_attr_or_key(batch, key):
            out[key] = _get_attr_or_key(batch, key)

    for key in active_targets:
        out[key] = _to_tensor(out[key])

    out["batch"] = _to_tensor(out["batch"]).long()

    if "von_mises_norm" in out:
        out["von_mises_norm"] = _to_tensor(out["von_mises_norm"])

    if "load_class_idx" in out:
        out["load_class_idx"] = _to_tensor(out["load_class_idx"]).long()

    for key in ("vm_norm_eps", "vm_norm_mean", "vm_norm_std"):
        if key in out:
            out[key] = _to_tensor(out[key]).view(-1)

    return out


def make_eval_pair(
    pred: Dict[str, torch.Tensor],
    batch: Any,
    active_targets: Optional[list[str]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    active_targets = _normalize_active_targets(active_targets)

    pred_can = canonicalize_predictions(pred, active_targets=active_targets)
    target_can = canonicalize_targets_and_metadata(batch, active_targets=active_targets)

    # Important:
    # if vm-only prediction is emitted in normalized space, reconstruct raw-space
    # von_mises here using per-sample normalization metadata from the batch.
    pred_can = maybe_denormalize_prediction_von_mises(pred_can, target_can)

    ref_key = _first_active_target(active_targets)
    n_nodes = pred_can[ref_key].shape[0]

    for key in active_targets:
        if key not in pred_can:
            raise EvalError(f"Prediction field {key!r} is missing after canonicalization")
        if pred_can[key].shape[0] != n_nodes:
            raise EvalError(f"Prediction field {key!r} has inconsistent first dim")

    for key in list(active_targets) + ["batch"]:
        if target_can[key].shape[0] != n_nodes:
            raise EvalError(
                f"Target field {key!r} first dim {target_can[key].shape[0]} "
                f"does not match prediction node count {n_nodes}"
            )

    if "von_mises_norm" in pred_can and pred_can["von_mises_norm"].shape[0] != n_nodes:
        raise EvalError("Prediction field 'von_mises_norm' has inconsistent first dim")

    if "von_mises_norm" in target_can and target_can["von_mises_norm"].shape[0] != n_nodes:
        raise EvalError("Target field 'von_mises_norm' has inconsistent first dim")

    return pred_can, target_can

def _require_vm_norm_stats(target: Dict[str, Any]) -> None:
    required = ("vm_norm_eps", "vm_norm_mean", "vm_norm_std", "batch")
    missing = [k for k in required if k not in target]
    if missing:
        raise EvalError(
            f"Per-sample von-Mises denormalization requires target fields {missing!r}"
        )


def _expand_samplewise_param_to_nodes(
    sample_values: torch.Tensor,
    batch_idx: torch.Tensor,
) -> torch.Tensor:
    sample_values = _to_tensor(sample_values)
    batch_idx = _to_tensor(batch_idx).long()

    if sample_values.ndim == 2 and sample_values.shape[1] == 1:
        sample_values = sample_values.view(-1)
    elif sample_values.ndim != 1:
        raise EvalError(
            f"Expected per-sample normalization tensor with shape (B,) or (B,1), "
            f"got {tuple(sample_values.shape)}"
        )

    if batch_idx.ndim != 1:
        raise EvalError(f"Expected batch index with shape (N,), got {tuple(batch_idx.shape)}")

    if batch_idx.numel() == 0:
        return torch.zeros((0,), dtype=sample_values.dtype, device=sample_values.device)

    max_sid = int(torch.max(batch_idx).detach().cpu().item())
    if sample_values.shape[0] <= max_sid:
        raise EvalError(
            f"Per-sample normalization tensor length {sample_values.shape[0]} "
            f"is too small for batch ids up to {max_sid}"
        )

    return sample_values[batch_idx]


def denormalize_von_mises_from_batch_stats(
    von_mises_norm: torch.Tensor,
    target: Dict[str, Any],
) -> torch.Tensor:
    _require_vm_norm_stats(target)

    vm_norm = _to_tensor(von_mises_norm)
    if vm_norm.ndim != 2 or vm_norm.shape[1] != 1:
        raise EvalError(
            f"Expected von_mises_norm prediction with shape (N, 1), got {tuple(vm_norm.shape)}"
        )

    batch_idx = _to_tensor(target["batch"]).long().to(device=vm_norm.device)

    eps_nodes = _expand_samplewise_param_to_nodes(
        _to_tensor(target["vm_norm_eps"], device=vm_norm.device,).to(dtype=vm_norm.dtype),
        batch_idx,
    ).view(-1, 1)

    mean_nodes = _expand_samplewise_param_to_nodes(
        _to_tensor(target["vm_norm_mean"], device=vm_norm.device).to(dtype=vm_norm.dtype),
        batch_idx,
    ).view(-1, 1)

    std_nodes = _expand_samplewise_param_to_nodes(
        _to_tensor(target["vm_norm_std"], device=vm_norm.device).to(dtype=vm_norm.dtype),
        batch_idx,
    ).view(-1, 1)

    vm_log = vm_norm * std_nodes + mean_nodes
    vm_raw = torch.exp(vm_log) - eps_nodes
    return torch.clamp(vm_raw, min=0.0)


def maybe_denormalize_prediction_von_mises(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, Any],
) -> Dict[str, torch.Tensor]:
    out = dict(pred)

    has_raw = "von_mises" in out
    has_norm = "von_mises_norm" in out

    if has_raw:
        return out

    if has_norm:
        out["von_mises"] = denormalize_von_mises_from_batch_stats(out["von_mises_norm"], target)
        return out

    return out

# ======================================================================================
# Metric functions
# ======================================================================================

def mse_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return torch.mean((y_pred - y_true) ** 2)


def rmse_torch(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    return torch.sqrt(mse_torch(y_true, y_pred) + eps)


def mae_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return torch.mean(torch.abs(y_pred - y_true))


def maxae_torch(y_true: torch.Tensor, y_pred: torch.Tensor) -> torch.Tensor:
    return torch.max(torch.abs(y_pred - y_true))


def huber_torch(y_true: torch.Tensor, y_pred: torch.Tensor, delta: float = 0.5) -> torch.Tensor:
    return torch.nn.functional.huber_loss(y_pred, y_true, delta=delta, reduction="mean")


def r2_torch(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    y_true_flat = _flatten_feature_dims(y_true)
    y_pred_flat = _flatten_feature_dims(y_pred)

    ss_res = torch.sum((y_true_flat - y_pred_flat) ** 2)
    y_mean = torch.mean(y_true_flat, dim=0, keepdim=True)
    ss_tot = torch.sum((y_true_flat - y_mean) ** 2)

    if torch.abs(ss_tot) < eps:
        return torch.tensor(0.0, device=y_true.device, dtype=y_true.dtype)

    return 1.0 - ss_res / (ss_tot + eps)


def nrmse_torch(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    rmse = rmse_torch(y_true, y_pred, eps=eps)
    y_true_flat = _flatten_feature_dims(y_true)
    denom = torch.max(y_true_flat) - torch.min(y_true_flat)
    if torch.abs(denom) < eps:
        denom = torch.std(y_true_flat)
    if torch.abs(denom) < eps:
        denom = torch.tensor(1.0, device=y_true.device, dtype=y_true.dtype)
    return rmse / (denom + eps)


def pearsonr_torch(y_true: torch.Tensor, y_pred: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    yt = _flatten_feature_dims(y_true).reshape(-1)
    yp = _flatten_feature_dims(y_pred).reshape(-1)

    yt_center = yt - yt.mean()
    yp_center = yp - yp.mean()

    num = torch.sum(yt_center * yp_center)
    den = torch.sqrt(torch.sum(yt_center ** 2) * torch.sum(yp_center ** 2) + eps)
    return num / den


def spearmanr_numpy(y_true: torch.Tensor, y_pred: torch.Tensor) -> float:
    yt = _flatten_feature_dims(y_true).detach().cpu().numpy().reshape(-1)
    yp = _flatten_feature_dims(y_pred).detach().cpu().numpy().reshape(-1)

    yt_rank = np.argsort(np.argsort(yt))
    yp_rank = np.argsort(np.argsort(yp))

    yt_rank = yt_rank.astype(np.float64)
    yp_rank = yp_rank.astype(np.float64)

    yt_rank -= yt_rank.mean()
    yp_rank -= yp_rank.mean()

    denom = math.sqrt(float(np.sum(yt_rank ** 2) * np.sum(yp_rank ** 2)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(yt_rank * yp_rank) / denom)


def metric_bundle_torch(
    y_true: torch.Tensor,
    y_pred: torch.Tensor,
    huber_delta: float = 0.5,
    eps: float = 1e-12,
) -> Dict[str, float]:
    return {
        "mse": _safe_float(mse_torch(y_true, y_pred)),
        "rmse": _safe_float(rmse_torch(y_true, y_pred, eps=eps)),
        "mae": _safe_float(mae_torch(y_true, y_pred)),
        "maxae": _safe_float(maxae_torch(y_true, y_pred)),
        "huber": _safe_float(huber_torch(y_true, y_pred, delta=huber_delta)),
        "r2": _safe_float(r2_torch(y_true, y_pred, eps=eps)),
        "nrmse": _safe_float(nrmse_torch(y_true, y_pred, eps=eps)),
        "pearsonr": _safe_float(pearsonr_torch(y_true, y_pred, eps=eps)),
        "spearmanr": float(spearmanr_numpy(y_true, y_pred)),
    }


# ======================================================================================
# Per-target metric wrappers
# ======================================================================================

def compute_optional_vm_norm_metrics(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, Any],
    huber_delta: float = 0.5,
    eps: float = 1e-12,
) -> Optional[Dict[str, float]]:
    if "von_mises_norm" not in pred:
        return None
    if "von_mises_norm" not in target:
        return None

    return metric_bundle_torch(
        target["von_mises_norm"],
        pred["von_mises_norm"],
        huber_delta=huber_delta,
        eps=eps,
    )

def compute_target_metrics(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, Any],
    huber_delta: float = 0.5,
    eps: float = 1e-12,
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Dict[str, float]]:
    active_targets = _normalize_active_targets(active_targets)
    out: Dict[str, Dict[str, float]] = {}

    for key in active_targets:
        out[key] = metric_bundle_torch(target[key], pred[key], huber_delta=huber_delta, eps=eps)

    return out

def _safe_zero_tensor_like(ref: torch.Tensor) -> torch.Tensor:
    return torch.zeros((), dtype=ref.dtype, device=ref.device)


def compute_optional_physics_metrics(
    raw_pred: Dict[str, torch.Tensor],
    batch: Any,
    eps: float = 1e-12,
) -> Optional[Dict[str, float]]:
    """
    Compute physics-side metrics when the model exposes them.

    Main paper-facing keys:
    - constitutive_consistency
    - equilibrium_residual
    - boundary_violation

    Additional detailed keys are kept for debugging.
    """
    if not isinstance(raw_pred, dict):
        return None

    has_any = any(
        key in raw_pred
        for key in (
            "equilibrium_residual",
            "stress_correction_tensor",
            "constitutive_sigma",
            "stress_tensor",
            "body_force",
            "effective_youngs_modulus",
            "effective_poissons_ratio",
        )
    )
    if not has_any:
        return None

    out: Dict[str, float] = {}
    physics_active = raw_pred.get("physics_active", None)
    if isinstance(physics_active, torch.Tensor):
        physics_active_flag = bool(physics_active.detach().item())
    elif physics_active is None:
        physics_active_flag = True
    else:
        physics_active_flag = bool(physics_active)

    if physics_active_flag and "equilibrium_residual" in raw_pred:
        eq = _to_tensor(raw_pred["equilibrium_residual"])
        if eq.ndim != 2 or eq.shape[1] != 3:
            raise EvalError(
                f"equilibrium_residual must have shape (N, 3), got {tuple(eq.shape)}"
            )
        eq_l2 = torch.linalg.norm(eq, dim=1)
        out["equilibrium_residual"] = _safe_float(torch.mean(eq_l2))
        out["equilibrium_residual_max"] = _safe_float(torch.max(eq_l2))
        out["equilibrium_residual_rmse"] = _safe_float(torch.sqrt(torch.mean(eq ** 2) + eps))

    if "stress_correction_tensor" in raw_pred:
        corr = _to_tensor(raw_pred["stress_correction_tensor"])
        if corr.ndim != 3 or corr.shape[1:] != (3, 3):
            raise EvalError(
                f"stress_correction_tensor must have shape (N, 3, 3), got {tuple(corr.shape)}"
            )
        corr_flat_l2 = torch.linalg.norm(corr.reshape(corr.shape[0], -1), dim=1)
        out["constitutive_consistency"] = _safe_float(torch.mean(corr_flat_l2))
        out["constitutive_consistency_max"] = _safe_float(torch.max(corr_flat_l2))
        out["constitutive_consistency_rmse"] = _safe_float(torch.sqrt(torch.mean(corr ** 2) + eps))

    elif "constitutive_sigma" in raw_pred and "stress_tensor" in raw_pred:
        sigma = _to_tensor(raw_pred["stress_tensor"])
        sigma_const = _to_tensor(raw_pred["constitutive_sigma"])
        if sigma.ndim != 3 or sigma.shape[1:] != (3, 3):
            raise EvalError(f"stress_tensor must have shape (N, 3, 3), got {tuple(sigma.shape)}")
        if sigma_const.ndim != 3 or sigma_const.shape[1:] != (3, 3):
            raise EvalError(f"constitutive_sigma must have shape (N, 3, 3), got {tuple(sigma_const.shape)}")

        diff = sigma - sigma_const
        diff_l2 = torch.linalg.norm(diff.reshape(diff.shape[0], -1), dim=1)
        out["constitutive_consistency"] = _safe_float(torch.mean(diff_l2))
        out["constitutive_consistency_max"] = _safe_float(torch.max(diff_l2))
        out["constitutive_consistency_rmse"] = _safe_float(torch.sqrt(torch.mean(diff ** 2) + eps))

    if "body_force" in raw_pred:
        bf = _to_tensor(raw_pred["body_force"])
        if bf.ndim != 2 or bf.shape[1] != 3:
            raise EvalError(f"body_force must have shape (N, 3), got {tuple(bf.shape)}")
        bf_l2 = torch.linalg.norm(bf, dim=1)
        out["body_force"] = _safe_float(torch.mean(bf_l2))
        out["body_force_max"] = _safe_float(torch.max(bf_l2))
        out["body_force_rmse"] = _safe_float(torch.sqrt(torch.mean(bf ** 2) + eps))

    if "effective_youngs_modulus" in raw_pred:
        out["effective_youngs_modulus"] = _safe_float(raw_pred["effective_youngs_modulus"])

    if "effective_poissons_ratio" in raw_pred:
        out["effective_poissons_ratio"] = _safe_float(raw_pred["effective_poissons_ratio"])

    if "u" in raw_pred and _has_attr_or_key(batch, "fixed_facet"):
        u_pred = _to_tensor(raw_pred["u"])
        fixed_facet = _to_tensor(_get_attr_or_key(batch, "fixed_facet")).float()

        if fixed_facet.ndim == 2 and fixed_facet.shape[1] >= 1:
            fixed_mask = fixed_facet[:, 0:1]
            denom = torch.clamp(fixed_mask.sum(), min=1.0)
            bc_mse = torch.sum((u_pred ** 2) * fixed_mask) / denom
            out["boundary_violation"] = _safe_float(torch.sqrt(bc_mse + eps))

    return out


def aggregate_physics_metrics(
    per_batch_physics: List[Optional[Dict[str, float]]],
) -> Optional[Dict[str, float]]:
    valid = [x for x in per_batch_physics if isinstance(x, dict) and len(x) > 0]
    if len(valid) == 0:
        return None

    keys = sorted({k for d in valid for k in d.keys()})
    out: Dict[str, float] = {}

    for key in keys:
        vals = [float(d[key]) for d in valid if key in d]
        if len(vals) == 0:
            continue
        out[key] = float(np.mean(np.asarray(vals, dtype=np.float64)))

    return out


def _build_auxiliary_prediction_dict(raw_pred: Dict[str, torch.Tensor]) -> Dict[str, Dict[str, torch.Tensor]]:
    if not isinstance(raw_pred, dict):
        return {}

    aux: Dict[str, Dict[str, torch.Tensor]] = {}

    coarse_required = ("coarse_u", "coarse_stress_tensor", "coarse_von_mises")
    if all(isinstance(raw_pred.get(key, None), torch.Tensor) for key in coarse_required):
        coarse_pred = {
            "u": raw_pred["coarse_u"],
            "stress_tensor": raw_pred["coarse_stress_tensor"],
            "von_mises": raw_pred["coarse_von_mises"],
        }
        if isinstance(raw_pred.get("coarse_von_mises_norm", None), torch.Tensor):
            coarse_pred["von_mises_norm"] = raw_pred["coarse_von_mises_norm"]
        aux["coarse"] = coarse_pred

    return aux

# ======================================================================================
# Per-sample evaluation
# ======================================================================================

def unique_sorted_batch_ids(batch_idx: torch.Tensor) -> List[int]:
    ids = torch.unique(batch_idx.detach().cpu()).tolist()
    return sorted(int(x) for x in ids)


def gather_sample_mask(batch_idx: torch.Tensor, sample_id: int) -> torch.Tensor:
    return batch_idx == int(sample_id)


def compute_per_sample_metrics(
    pred: Dict[str, torch.Tensor],
    target: Dict[str, Any],
    huber_delta: float = 0.5,
    eps: float = 1e-12,
    active_targets: Optional[list[str]] = None,
) -> List[Dict[str, Any]]:
    active_targets = _normalize_active_targets(active_targets)
    batch_idx = target["batch"]
    sample_ids = unique_sorted_batch_ids(batch_idx)

    has_vm_norm = ("von_mises_norm" in pred) and ("von_mises_norm" in target)

    results: List[Dict[str, Any]] = []

    for sid in sample_ids:
        mask = gather_sample_mask(batch_idx, sid)
        if torch.sum(mask) == 0:
            continue

        entry: Dict[str, Any] = {"sample_id": int(sid)}

        if "sample_path" in target and isinstance(target["sample_path"], list) and sid < len(target["sample_path"]):
            entry["sample_path"] = target["sample_path"][sid]

        if "load_class_idx" in target and sid < int(target["load_class_idx"].shape[0]):
            entry["load_class_idx"] = int(target["load_class_idx"][sid].detach().cpu().item())

        entry["n_nodes"] = int(torch.sum(mask).detach().cpu().item())
        metrics: Dict[str, Any] = {}

        for key in active_targets:
            metrics[key] = metric_bundle_torch(
                target[key][mask],
                pred[key][mask],
                huber_delta=huber_delta,
                eps=eps,
            )

        # Optional normalized von-Mises metrics for paper-replication logging.
        if has_vm_norm:
            metrics["von_mises_norm"] = metric_bundle_torch(
                target["von_mises_norm"][mask],
                pred["von_mises_norm"][mask],
                huber_delta=huber_delta,
                eps=eps,
            )

        entry["metrics"] = metrics
        results.append(entry)

    return results


def summarize_per_sample_metrics(
    per_sample_metrics: List[Dict[str, Any]],
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Any]:
    active_targets = _normalize_active_targets(active_targets)
    metric_names = ("r2", "rmse", "mae", "nrmse")

    summary_targets = list(active_targets)

    # If normalized von-Mises metrics were attached during per-sample evaluation,
    # summarize them too without changing the main active target contract.
    has_vm_norm = any(
        isinstance(entry, dict)
        and "metrics" in entry
        and isinstance(entry["metrics"], dict)
        and "von_mises_norm" in entry["metrics"]
        for entry in per_sample_metrics
    )
    if has_vm_norm and "von_mises_norm" not in summary_targets:
        summary_targets.append("von_mises_norm")

    out: Dict[str, Any] = {}
    for target_name in summary_targets:
        out[target_name] = {}
        for metric_name in metric_names:
            vals = [
                x["metrics"][target_name][metric_name]
                for x in per_sample_metrics
                if target_name in x.get("metrics", {})
            ]

            if len(vals) == 0:
                out[target_name][metric_name] = {
                    "mean": float("nan"),
                    "median": float("nan"),
                    "p10": float("nan"),
                    "p50": float("nan"),
                    "p90": float("nan"),
                }
                continue

            arr = np.asarray(vals, dtype=np.float64)
            out[target_name][metric_name] = {
                "mean": float(np.mean(arr)),
                "median": float(np.median(arr)),
                "p10": float(np.percentile(arr, 10)),
                "p50": float(np.percentile(arr, 50)),
                "p90": float(np.percentile(arr, 90)),
            }
    return out


# ======================================================================================
# Per-load-class aggregation
# ======================================================================================

def compute_per_load_class_metrics(
    per_sample_metrics: List[Dict[str, Any]],
    load_class_name_map: Optional[Dict[int, str]] = None,
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Any]:
    load_class_name_map = load_class_name_map or {
        0: "small_Load",
        1: "medium_Load",
        2: "large_Load",
    }

    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for entry in per_sample_metrics:
        if "load_class_idx" not in entry:
            continue
        idx = int(entry["load_class_idx"])
        grouped.setdefault(idx, []).append(entry)

    out: Dict[str, Any] = {}
    for idx, entries in grouped.items():
        label = load_class_name_map.get(idx, f"class_{idx}")
        out[label] = summarize_per_sample_metrics(entries, active_targets=active_targets)

    return out


# ======================================================================================
# Checkpoint selection score
# ======================================================================================

def compute_weighted_val_score(
    pooled_metrics: Dict[str, Dict[str, float]],
    weights: Optional[Dict[str, float]] = None,
    active_targets: Optional[list[str]] = None,
    pooled_vm_norm: Optional[Dict[str, float]] = None,
) -> float:
    active_targets = _normalize_active_targets(active_targets)

    if weights is None:
        weights = {
            "u": 0.35,
            "stress_tensor": 0.25,
            "von_mises": 0.40,
        }

    filtered_weights = {k: float(weights.get(k, 0.0)) for k in active_targets}

    weight_sum = sum(filtered_weights.values())
    if weight_sum <= 0.0:
        uniform_weight = 1.0 / float(len(active_targets))
        filtered_weights = {k: uniform_weight for k in active_targets}
        weight_sum = sum(filtered_weights.values())

    score = 0.0
    for key in active_targets:
        if key == "von_mises" and pooled_vm_norm is not None and active_targets == ["von_mises"]:
            if "nrmse" not in pooled_vm_norm:
                raise EvalError("pooled_vm_norm missing 'nrmse'")
            metric_value = float(pooled_vm_norm["nrmse"])
        else:
            if key not in pooled_metrics:
                raise EvalError(f"pooled_metrics missing target {key!r}")
            if "nrmse" not in pooled_metrics[key]:
                raise EvalError(f"pooled_metrics[{key!r}] missing 'nrmse'")
            metric_value = float(pooled_metrics[key]["nrmse"])

        score += filtered_weights[key] * metric_value

    return float(score / weight_sum)


# ======================================================================================
# Timing
# ======================================================================================

def now_perf() -> float:
    return time.perf_counter()


def elapsed_sec(start: float, end: Optional[float] = None) -> float:
    end = time.perf_counter() if end is None else end
    return float(end - start)

def call_model_for_eval(
    model: torch.nn.Module,
    batch: Any,
    model_forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, torch.Tensor]:
    """
    Shared eval-time model call.

    Some models, especially always-physics PINNs, still require autograd during
    forward in evaluation mode because they compute spatial derivatives inside
    forward. For those models, disable parameter-grad accumulation but keep
    autograd enabled for the forward graph itself.
    """
    requires_autograd_in_eval = bool(getattr(model, "requires_autograd_in_eval", False))

    if requires_autograd_in_eval:
        grad_ctx = torch.enable_grad()
    else:
        grad_ctx = torch.no_grad()

    with grad_ctx:
        if model_forward_kwargs is not None:
            return model(batch, **model_forward_kwargs)
        return model(batch)

# ======================================================================================
# Batch evaluation
# ======================================================================================

def evaluate_single_batch(
    pred: Dict[str, torch.Tensor],
    batch: Any,
    huber_delta: float = 0.5,
    eps: float = 1e-12,
    val_score_weights: Optional[Dict[str, float]] = None,
    active_targets: Optional[list[str]] = None,
    raw_pred: Optional[Dict[str, torch.Tensor]] = None,
) -> Dict[str, Any]:
    active_targets = _normalize_active_targets(active_targets)
    pred_can, target_can = make_eval_pair(pred, batch, active_targets=active_targets)

    pooled = compute_target_metrics(
        pred_can,
        target_can,
        huber_delta=huber_delta,
        eps=eps,
        active_targets=active_targets,
    )
    pooled_vm_norm = compute_optional_vm_norm_metrics(
        pred_can,
        target_can,
        huber_delta=huber_delta,
        eps=eps,
    )
    per_sample = compute_per_sample_metrics(
        pred_can,
        target_can,
        huber_delta=huber_delta,
        eps=eps,
        active_targets=active_targets,
    )
    per_sample_summary = summarize_per_sample_metrics(per_sample, active_targets=active_targets)
    per_load_class = compute_per_load_class_metrics(per_sample, active_targets=active_targets)

    weighted_val_score = compute_weighted_val_score(
        pooled,
        weights=val_score_weights,
        active_targets=active_targets,
        pooled_vm_norm=pooled_vm_norm,
    )
    physics_metrics = compute_optional_physics_metrics(
        raw_pred if raw_pred is not None else pred,
        batch,
        eps=eps,
    )

    ref_key = _first_active_target(active_targets)

    return {
        "pooled": pooled,
        "pooled_vm_norm": pooled_vm_norm,
        "physics": physics_metrics,
        "per_sample": per_sample,
        "per_sample_summary": per_sample_summary,
        "per_load_class": per_load_class,
        "weighted_val_score": weighted_val_score,
        "n_samples": len(per_sample),
        "n_nodes": int(pred_can[ref_key].shape[0]),
        "vm_denorm_used": bool(
            ("von_mises_norm" in pred_can) and ("von_mises" in pred_can)
        ),
    }


# ======================================================================================
# Aggregation across many batches
# ======================================================================================

def _concat_pred_target_pairs(
    pairs: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]],
    active_targets: Optional[list[str]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    active_targets = _normalize_active_targets(active_targets)
    if len(pairs) == 0:
        raise EvalError("Cannot concatenate zero prediction-target pairs")

    pred_parts = [p for p, _ in pairs]
    tgt_parts = [t for _, t in pairs]

    pred_out: Dict[str, torch.Tensor] = {}
    for key in active_targets:
        pred_out[key] = torch.cat([part[key].detach().cpu() for part in pred_parts], dim=0)

    tgt_out: Dict[str, Any] = {}
    for key in active_targets:
        tgt_out[key] = torch.cat([part[key].detach().cpu() for part in tgt_parts], dim=0)

    if all("von_mises_norm" in part for part in pred_parts):
        pred_out["von_mises_norm"] = torch.cat(
            [part["von_mises_norm"].detach().cpu() for part in pred_parts],
            dim=0,
        )

    if all("von_mises_norm" in part for part in tgt_parts):
        tgt_out["von_mises_norm"] = torch.cat(
            [part["von_mises_norm"].detach().cpu() for part in tgt_parts],
            dim=0,
        )

    batch_parts = []
    sample_path_parts: List[str] = []
    load_class_idx_parts = []
    vm_norm_eps_parts = []
    vm_norm_mean_parts = []
    vm_norm_std_parts = []

    offset = 0
    for tgt in tgt_parts:
        b = tgt["batch"].detach().cpu()
        b_unique = torch.unique(b)
        if b_unique.numel() == 0:
            continue

        local_ids = sorted(int(x) for x in b_unique.tolist())
        remapped = torch.empty_like(b)
        for local_sid in local_ids:
            remapped[b == local_sid] = offset
            offset += 1
        batch_parts.append(remapped)

        if "sample_path" in tgt and isinstance(tgt["sample_path"], list):
            sample_path_parts.extend([str(x) for x in tgt["sample_path"]])

        if "load_class_idx" in tgt:
            load_class_idx_parts.append(tgt["load_class_idx"].detach().cpu())

        if "vm_norm_eps" in tgt:
            vm_norm_eps_parts.append(tgt["vm_norm_eps"].detach().cpu().view(-1))
        if "vm_norm_mean" in tgt:
            vm_norm_mean_parts.append(tgt["vm_norm_mean"].detach().cpu().view(-1))
        if "vm_norm_std" in tgt:
            vm_norm_std_parts.append(tgt["vm_norm_std"].detach().cpu().view(-1))

    tgt_out["batch"] = torch.cat(batch_parts, dim=0)
    if sample_path_parts:
        tgt_out["sample_path"] = sample_path_parts
    if load_class_idx_parts:
        tgt_out["load_class_idx"] = torch.cat(load_class_idx_parts, dim=0)
    if vm_norm_eps_parts:
        tgt_out["vm_norm_eps"] = torch.cat(vm_norm_eps_parts, dim=0)
    if vm_norm_mean_parts:
        tgt_out["vm_norm_mean"] = torch.cat(vm_norm_mean_parts, dim=0)
    if vm_norm_std_parts:
        tgt_out["vm_norm_std"] = torch.cat(vm_norm_std_parts, dim=0)

    return pred_out, tgt_out

# ======================================================================================
# Full dataloader evaluation
# ======================================================================================

def evaluate_model_on_loader(
    model: torch.nn.Module,
    loader: Iterable[Any],
    forward_adapter: Callable[[Any], Dict[str, torch.Tensor]],
    device: Optional[torch.device] = None,
    huber_delta: float = 0.5,
    eps: float = 1e-12,
    max_batches: Optional[int] = None,
    model_forward_kwargs: Optional[Dict[str, Any]] = None,
    val_score_weights: Optional[Dict[str, float]] = None,
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Any]:
    active_targets = _normalize_active_targets(active_targets)
    model_was_training = model.training
    model.eval()

    all_pairs: List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]] = []
    per_batch_results: List[Dict[str, Any]] = []
    per_batch_physics: List[Optional[Dict[str, float]]] = []
    auxiliary_pairs: Dict[str, List[Tuple[Dict[str, torch.Tensor], Dict[str, Any]]]] = {}

    eval_t0 = now_perf()
    inference_time_sec = 0.0
    n_batches = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        if device is not None:
            batch = move_batch_to_device(batch, device)

        fwd_t0 = now_perf()
        raw_pred = call_model_for_eval(
            model,
            batch,
            model_forward_kwargs=model_forward_kwargs,
        )
        pred = forward_adapter(raw_pred)
        inference_time_sec += elapsed_sec(fwd_t0)

        pred_can, target_can = make_eval_pair(pred, batch, active_targets=active_targets)
        all_pairs.append((pred_can, target_can))

        auxiliary_pred_dicts = _build_auxiliary_prediction_dict(raw_pred)
        for aux_name, aux_pred in auxiliary_pred_dicts.items():
            aux_pred_can, aux_target_can = make_eval_pair(aux_pred, batch, active_targets=active_targets)
            auxiliary_pairs.setdefault(aux_name, []).append((aux_pred_can, aux_target_can))

        single_batch_result = evaluate_single_batch(
            pred,
            batch,
            huber_delta=huber_delta,
            eps=eps,
            val_score_weights=val_score_weights,
            active_targets=active_targets,
            raw_pred=raw_pred,
        )
        per_batch_results.append(single_batch_result)
        per_batch_physics.append(single_batch_result.get("physics", None))

        n_batches += 1

    if len(all_pairs) == 0:
        raise EvalError("No batches were evaluated")

    pred_all, target_all = _concat_pred_target_pairs(all_pairs, active_targets=active_targets)
    pooled = compute_target_metrics(
        pred_all,
        target_all,
        huber_delta=huber_delta,
        eps=eps,
        active_targets=active_targets,
    )
    pooled_vm_norm = compute_optional_vm_norm_metrics(
        pred_all,
        target_all,
        huber_delta=huber_delta,
        eps=eps,
    )
    per_sample = compute_per_sample_metrics(
        pred_all,
        target_all,
        huber_delta=huber_delta,
        eps=eps,
        active_targets=active_targets,
    )
    per_sample_summary = summarize_per_sample_metrics(per_sample, active_targets=active_targets)
    per_load_class = compute_per_load_class_metrics(per_sample, active_targets=active_targets)
    weighted_val_score = compute_weighted_val_score(
        pooled,
        weights=val_score_weights,
        active_targets=active_targets,
        pooled_vm_norm=pooled_vm_norm,
    )
    physics = aggregate_physics_metrics(per_batch_physics)

    auxiliary_results: Dict[str, Any] = {}
    for aux_name, aux_pairs in auxiliary_pairs.items():
        if len(aux_pairs) == 0:
            continue
        aux_pred_all, aux_target_all = _concat_pred_target_pairs(aux_pairs, active_targets=active_targets)
        aux_pooled = compute_target_metrics(
            aux_pred_all,
            aux_target_all,
            huber_delta=huber_delta,
            eps=eps,
            active_targets=active_targets,
        )
        aux_pooled_vm_norm = compute_optional_vm_norm_metrics(
            aux_pred_all,
            aux_target_all,
            huber_delta=huber_delta,
            eps=eps,
        )
        aux_per_sample = compute_per_sample_metrics(
            aux_pred_all,
            aux_target_all,
            huber_delta=huber_delta,
            eps=eps,
            active_targets=active_targets,
        )
        auxiliary_results[aux_name] = {
            "pooled": aux_pooled,
            "pooled_vm_norm": aux_pooled_vm_norm,
            "per_sample_summary": summarize_per_sample_metrics(aux_per_sample, active_targets=active_targets),
            "weighted_val_score": compute_weighted_val_score(
                aux_pooled,
                weights=val_score_weights,
                active_targets=active_targets,
                pooled_vm_norm=aux_pooled_vm_norm,
            ),
        }

    total_eval_sec = elapsed_sec(eval_t0)

    out = {
        "pooled": pooled,
        "pooled_vm_norm": pooled_vm_norm,
        "physics": physics,
        "per_sample": per_sample,
        "per_sample_summary": per_sample_summary,
        "per_load_class": per_load_class,
        "weighted_val_score": weighted_val_score,
        "timing": {
            "total_eval_sec": total_eval_sec,
            "inference_time_sec": inference_time_sec,
            "mean_inference_time_per_batch_sec": inference_time_sec / max(n_batches, 1),
            "n_batches": n_batches,
            "n_samples": len(per_sample),
            "n_nodes": int(pred_all[_first_active_target(active_targets)].shape[0]),
        },
        "per_batch_results": per_batch_results,
        "vm_denorm_used": bool(
            ("von_mises_norm" in pred_all) and ("von_mises" in pred_all)
        ),
        "auxiliary": auxiliary_results,
    }

    if model_was_training:
        model.train()

    return out


# ======================================================================================
# Device movement
# ======================================================================================

def move_batch_to_device(
    batch: Any,
    device: torch.device,
    non_blocking: bool = True,
) -> Any:
    use_non_blocking = bool(non_blocking and device.type == "cuda")

    if isinstance(batch, dict):
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device, non_blocking=use_non_blocking)
            else:
                out[k] = v
        return out

    if hasattr(batch, "to"):
        return batch.to(device=device, non_blocking=use_non_blocking)

    raise EvalError(f"Unsupported batch type for device movement: {type(batch)}")


# ======================================================================================
# Flatten for logging
# ======================================================================================

def flatten_metrics_for_logging(
    eval_result: Dict[str, Any],
    prefix: str = "",
) -> Dict[str, float]:
    p = f"{prefix}/" if prefix else ""
    out: Dict[str, float] = {}

    # pooled
    for target_name, metrics in eval_result.get("pooled", {}).items():
        for metric_name, value in metrics.items():
            out[f"{p}pooled/{target_name}/{metric_name}"] = float(value)

    # pooled normalized von_mises
    pooled_vm_norm = eval_result.get("pooled_vm_norm", None)
    if pooled_vm_norm is not None:
        for metric_name, value in pooled_vm_norm.items():
            out[f"{p}pooled/von_mises_norm/{metric_name}"] = float(value)

    # per-sample summaries
    for target_name, metrics in eval_result.get("per_sample_summary", {}).items():
        for metric_name, summary_dict in metrics.items():
            for stat_name, value in summary_dict.items():
                out[f"{p}per_sample/{target_name}/{metric_name}/{stat_name}"] = float(value)

    # timing
    for key, value in eval_result.get("timing", {}).items():
        out[f"{p}timing/{key}"] = float(value)

    if "weighted_val_score" in eval_result:
        out[f"{p}weighted_val_score"] = float(eval_result["weighted_val_score"])

    physics = eval_result.get("physics", None)
    if physics is not None:
        for metric_name, value in physics.items():
            out[f"{p}physics/{metric_name}"] = float(value)

    if "vm_denorm_used" in eval_result:
        out[f"{p}vm_denorm_used"] = float(bool(eval_result["vm_denorm_used"]))

    auxiliary = eval_result.get("auxiliary", {})
    if isinstance(auxiliary, dict):
        for aux_name, aux_result in auxiliary.items():
            if not isinstance(aux_result, dict):
                continue
            for target_name, metrics in aux_result.get("pooled", {}).items():
                for metric_name, value in metrics.items():
                    out[f"{p}{aux_name}/pooled/{target_name}/{metric_name}"] = float(value)

            aux_pooled_vm_norm = aux_result.get("pooled_vm_norm", None)
            if aux_pooled_vm_norm is not None:
                for metric_name, value in aux_pooled_vm_norm.items():
                    out[f"{p}{aux_name}/pooled/von_mises_norm/{metric_name}"] = float(value)

            for target_name, metrics in aux_result.get("per_sample_summary", {}).items():
                for metric_name, summary_dict in metrics.items():
                    for stat_name, value in summary_dict.items():
                        out[f"{p}{aux_name}/per_sample/{target_name}/{metric_name}/{stat_name}"] = float(value)

            if "weighted_val_score" in aux_result:
                out[f"{p}{aux_name}/weighted_val_score"] = float(aux_result["weighted_val_score"])

    return out


# ======================================================================================
# Pretty printing
# ======================================================================================

def print_eval_summary(eval_result: Dict[str, Any], title: str = "eval") -> None:
    print(f"\n[EVAL SUMMARY] {title}")

    pooled = eval_result.get("pooled", {})
    for target_name in pooled.keys():
        if target_name not in pooled:
            continue
        m = pooled[target_name]
        print(
            f"  {target_name}: "
            f"R2={m['r2']:.6f} RMSE={m['rmse']:.6f} MAE={m['mae']:.6f} "
            f"NRMSE={m['nrmse']:.6f}"
        )

    if eval_result.get("pooled_vm_norm", None) is not None:
        vmn = eval_result["pooled_vm_norm"]
        print("[EVAL] normalized von_mises:")
        print(
            f"  huber={vmn['huber']:.6f} "
            f"mae={vmn['mae']:.6f} "
            f"rmse={vmn['rmse']:.6f} "
            f"r2={vmn['r2']:.6f} "
            f"nrmse={vmn['nrmse']:.6f}"
        )

    if "per_sample_summary" in eval_result:
        pss = eval_result["per_sample_summary"]
        for target_name, target_metrics in pss.items():
            if "r2" not in target_metrics:
                continue
            r2s = target_metrics["r2"]
            print(
                f"  {target_name} per-sample R2 percentiles: "
                f"p10={r2s['p10']:.6f} p50={r2s['p50']:.6f} p90={r2s['p90']:.6f}"
            )

    if "weighted_val_score" in eval_result:
        if eval_result.get("pooled_vm_norm", None) is not None and list(pooled.keys()) == ["von_mises"]:
            print(
                f"  weighted_val_score={eval_result['weighted_val_score']:.6f} "
                f"(based on normalized von_mises nrmse)"
            )
        else:
            print(f"  weighted_val_score={eval_result['weighted_val_score']:.6f}")

    physics = eval_result.get("physics", None)
    if physics is not None:
        print("  physics:")
        for key in sorted(physics.keys()):
            print(f"    {key}={physics[key]:.6f}")

    if "timing" in eval_result:
        t = eval_result["timing"]
        print(
            f"  timing: total_eval_sec={t.get('total_eval_sec', float('nan')):.4f} "
            f"inference_time_sec={t.get('inference_time_sec', float('nan')):.4f} "
            f"mean_inference_time_per_batch_sec={t.get('mean_inference_time_per_batch_sec', float('nan')):.6f}"
        )


# ======================================================================================
# Minimal self-test
# ======================================================================================

def _self_test() -> None:
    class DummyModel(torch.nn.Module):
        def forward(self, batch: Any) -> Dict[str, torch.Tensor]:
            return {
                "u": batch["u"] + 0.05 * torch.randn_like(batch["u"]),
                "stress_tensor": batch["stress_tensor"] + 0.05 * torch.randn_like(batch["stress_tensor"]),
                "von_mises": batch["von_mises"] + 0.05 * torch.randn_like(batch["von_mises"]),
            }

    def identity_adapter(pred: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return pred

    n1, n2 = 8, 10
    batch = {
        "u": torch.randn(n1 + n2, 3),
        "stress_tensor": torch.randn(n1 + n2, 3, 3),
        "von_mises": torch.rand(n1 + n2, 1).abs(),
        "batch": torch.cat([torch.zeros(n1, dtype=torch.long), torch.ones(n2, dtype=torch.long)]),
        "load_class_idx": torch.tensor([0, 2], dtype=torch.long),
        "sample_path": ["sample_a.h5", "sample_b.h5"],
    }

    single = evaluate_single_batch(DummyModel()(batch), batch)
    print_eval_summary(single, title="single_batch")

    loader = [batch, batch]
    full = evaluate_model_on_loader(DummyModel(), loader, identity_adapter, device=None)
    print_eval_summary(full, title="loader")
    flat = flatten_metrics_for_logging(full, prefix="val")
    print(f"[SELFTEST] flattened metric count={len(flat)}")


if __name__ == "__main__":
    _self_test()
