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

import inspect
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
        if key not in pred:
            raise EvalError(f"Prediction dict missing required key {key!r}")
        if not isinstance(pred[key], torch.Tensor):
            raise EvalError(f"Prediction value for {key!r} must be a torch.Tensor")
        out[key] = pred[key]

    if "von_mises_norm" in pred:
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
    )
    for key in optional_keys:
        if key not in out and _has_attr_or_key(batch, key):
            out[key] = _get_attr_or_key(batch, key)

    if _has_attr_or_key(batch, "von_mises_norm"):
        out["von_mises_norm"] = _to_tensor(_get_attr_or_key(batch, "von_mises_norm"))

    for key in active_targets:
        out[key] = _to_tensor(out[key])

    if "load_class_idx" in out:
        out["load_class_idx"] = _to_tensor(out["load_class_idx"]).long()

    return out


def make_eval_pair(
    pred: Dict[str, torch.Tensor],
    batch: Any,
    active_targets: Optional[list[str]] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    active_targets = _normalize_active_targets(active_targets)

    pred_can = canonicalize_predictions(pred, active_targets=active_targets)
    target_can = canonicalize_targets_and_metadata(batch, active_targets=active_targets)

    ref_key = _first_active_target(active_targets)
    n_nodes = pred_can[ref_key].shape[0]

    for key in active_targets:
        if pred_can[key].shape[0] != n_nodes:
            raise EvalError(f"Prediction field {key!r} has inconsistent first dim")

    for key in list(active_targets) + ["batch"]:
        if target_can[key].shape[0] != n_nodes:
            raise EvalError(
                f"Target field {key!r} first dim {target_can[key].shape[0]} "
                f"does not match prediction node count {n_nodes}"
            )

    return pred_can, target_can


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
    if "von_mises_norm" not in pred or "von_mises_norm" not in target:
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
        entry["metrics"] = metrics
        results.append(entry)

    return results


def summarize_per_sample_metrics(
    per_sample_metrics: List[Dict[str, Any]],
    active_targets: Optional[list[str]] = None,
) -> Dict[str, Any]:
    active_targets = _normalize_active_targets(active_targets)
    metric_names = ("r2", "rmse", "mae", "nrmse")

    out: Dict[str, Any] = {}
    for target_name in active_targets:
        out[target_name] = {}
        for metric_name in metric_names:
            vals = [x["metrics"][target_name][metric_name] for x in per_sample_metrics]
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
        raise EvalError("Sum of val score weights for active targets must be > 0")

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

    Behavior:
    - if explicit model_forward_kwargs are provided, use them
    - otherwise, auto-detect whether model.forward supports `compute_physics`
      and set it to False for eval-time supervised inference
    - otherwise, fall back to plain model(batch)
    """
    if model_forward_kwargs is not None:
        return model(batch, **model_forward_kwargs)

    try:
        sig = inspect.signature(model.forward)
        if "compute_physics" in sig.parameters:
            return model(batch, compute_physics=False)
    except (TypeError, ValueError):
        pass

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

    ref_key = _first_active_target(active_targets)

    return {
        "pooled": pooled,
        "pooled_vm_norm": pooled_vm_norm,
        "per_sample": per_sample,
        "per_sample_summary": per_sample_summary,
        "per_load_class": per_load_class,
        "weighted_val_score": weighted_val_score,
        "n_samples": len(per_sample),
        "n_nodes": int(pred_can[ref_key].shape[0]),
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

    offset = 0
    for tgt in tgt_parts:
        b = tgt["batch"].detach().cpu()
        b_unique = torch.unique(b)
        if b_unique.numel() == 0:
            continue

        # remap local sample ids to global sample ids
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

    tgt_out["batch"] = torch.cat(batch_parts, dim=0)
    if sample_path_parts:
        tgt_out["sample_path"] = sample_path_parts
    if load_class_idx_parts:
        tgt_out["load_class_idx"] = torch.cat(load_class_idx_parts, dim=0)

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

    eval_t0 = now_perf()
    inference_time_sec = 0.0
    n_batches = 0

    with torch.no_grad():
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
            per_batch_results.append(
                evaluate_single_batch(
                    pred_can,
                    batch,
                    huber_delta=huber_delta,
                    eps=eps,
                    val_score_weights=val_score_weights,
                    active_targets=active_targets,
                )
            )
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

    total_eval_sec = elapsed_sec(eval_t0)

    out = {
        "pooled": pooled,
        "pooled_vm_norm": pooled_vm_norm,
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
    }

    if model_was_training:
        model.train()

    return out


# ======================================================================================
# Device movement
# ======================================================================================

def move_batch_to_device(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, dict):
        out = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                out[k] = v.to(device)
            else:
                out[k] = v
        return out

    if hasattr(batch, "to"):
        return batch.to(device)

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
        for target_name in pss.keys():
            if target_name not in pss:
                continue
            r2s = pss[target_name]["r2"]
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
