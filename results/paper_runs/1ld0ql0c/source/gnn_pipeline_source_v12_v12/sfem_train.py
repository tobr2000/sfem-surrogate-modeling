#!/usr/bin/env python3
"""
train.py

Shared training utilities for the SFEM surrogate pipeline.

Purpose
-------
This module provides the training loop, validation loop, checkpoint selection logic,
heartbeat logging, and wall-clock timeout handling for both:
- GNN / GNO models
- PINN models

This file intentionally does NOT contain:
- model architecture definitions
- dataset preparation
- wandb run initialization
- orchestration across multiple model families

Expected usage
--------------
The caller is expected to provide:
- model
- train_loader
- val_loader
- optimizer
- loss_fn(pred, batch, cfg) -> dict with "loss_total"
- forward_adapter(pred) -> canonical eval dict
- eval utilities from eval.py
- optional scheduler
- optional wandb_run object with .log(...) and .summary

Wall-clock behavior
-------------------
If cfg contains:
    runtime.wall_clock_limit = "HH:MM:SS"

then the training loop will check remaining time at:
- every training step
- every heartbeat interval
- every validation phase boundary
- every epoch boundary

If the limit is exceeded, the loop stops gracefully:
- current metrics are finalized
- a timeout checkpoint is written
- status flags are returned to the caller
"""

from __future__ import annotations

import copy
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

import torch
from torch.nn.utils import clip_grad_norm_


# ======================================================================================
# Optional imports from eval.py
# ======================================================================================

try:
    from sfem_eval import (
        evaluate_model_on_loader,
        flatten_metrics_for_logging,
        move_batch_to_device,
        print_eval_summary,
    )
except Exception:
    evaluate_model_on_loader = None
    flatten_metrics_for_logging = None
    move_batch_to_device = None
    print_eval_summary = None


# ======================================================================================
# Errors / config
# ======================================================================================

class TrainError(RuntimeError):
    pass


@dataclass
class TrainDefaults:
    max_epochs: int = 100
    grad_clip_norm: Optional[float] = 1.0
    use_amp: bool = False
    heartbeat_minutes: float = 10.0
    log_every_steps: int = 50
    validate_every_epochs: int = 1
    checkpoint_dir: str = "./checkpoints"
    keep_best_state_in_memory: bool = True

    # optional eval-time forward kwargs
    val_model_forward_kwargs: Optional[Dict[str, Any]] = None

    # checkpoint selection weights
    val_score_weights_u: float = 0.35
    val_score_weights_stress: float = 0.25
    val_score_weights_vm: float = 0.40

    # early stopping
    early_stopping_patience: Optional[int] = None
    early_stopping_min_delta: float = 0.0

    # wall clock
    wall_clock_limit: Optional[str] = None


# ======================================================================================
# Generic helpers
# ======================================================================================

def _cfg_get(cfg: Optional[Dict[str, Any]], key: str, default: Any) -> Any:
    if cfg is None:
        return default
    return cfg.get(key, default)


def _nested_cfg_get(cfg: Optional[Dict[str, Any]], path: List[str], default: Any) -> Any:
    cur = cfg
    for key in path:
        if cur is None or not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

def _resolve_active_targets(cfg: Optional[Dict[str, Any]]) -> list[str]:
    model_cfg = _nested_cfg_get(cfg, ["active_model_cfg"], {})
    prediction_mode = str(model_cfg.get("prediction_mode", "multi_head")).strip().lower()

    if prediction_mode == "vm_only":
        return ["von_mises"]

    return ["u", "stress_tensor", "von_mises"]

def _safe_float(x: Any) -> float:
    if isinstance(x, torch.Tensor):
        return float(x.detach().cpu().item())
    return float(x)


def _now() -> float:
    return time.perf_counter()


def _elapsed(start: float, end: Optional[float] = None) -> float:
    end = _now() if end is None else end
    return float(end - start)


def _parse_hhmmss_to_seconds(s: Optional[str]) -> Optional[float]:
    if s is None:
        return None
    s = str(s).strip()
    if s == "":
        return None
    parts = s.split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected HH:MM:SS format, got {s!r}")
    h, m, sec = parts
    total = int(h) * 3600 + int(m) * 60 + int(sec)
    if total <= 0:
        raise ValueError(f"Wall clock limit must be > 0, got {s!r}")
    return float(total)


def _ensure_dir(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def _state_dict_to_cpu(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in state_dict.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.detach().cpu().clone()
        else:
            out[k] = copy.deepcopy(v)
    return out

def _cfg_with_current_epoch(cfg: Optional[Dict[str, Any]], epoch: int) -> Optional[Dict[str, Any]]:
    if cfg is None:
        return {"current_epoch": int(epoch)}

    out = copy.deepcopy(cfg)
    out["current_epoch"] = int(epoch)
    return out

# ======================================================================================
# Wall-clock controller
# ======================================================================================

class WallClockController:
    def __init__(self, wall_clock_limit_str: Optional[str]) -> None:
        self.start_time = _now()
        self.limit_sec = _parse_hhmmss_to_seconds(wall_clock_limit_str)
        self.limit_str = wall_clock_limit_str

    def elapsed_sec(self) -> float:
        return _elapsed(self.start_time)

    def remaining_sec(self) -> Optional[float]:
        if self.limit_sec is None:
            return None
        return float(self.limit_sec - self.elapsed_sec())

    def exceeded(self) -> bool:
        rem = self.remaining_sec()
        if rem is None:
            return False
        return rem <= 0.0

    def status_dict(self) -> Dict[str, Any]:
        return {
            "wall_clock_limit": self.limit_str,
            "wall_clock_elapsed_sec": self.elapsed_sec(),
            "wall_clock_remaining_sec": self.remaining_sec(),
            "wall_clock_exceeded": self.exceeded(),
        }


# ======================================================================================
# Checkpoint helpers
# ======================================================================================

def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    scheduler: Optional[Any],
    epoch: int,
    global_step: int,
    best_val_score: Optional[float],
    extra_state: Optional[Dict[str, Any]] = None,
) -> Path:
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "epoch": int(epoch),
        "global_step": int(global_step),
        "best_val_score": None if best_val_score is None else float(best_val_score),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": None if optimizer is None else optimizer.state_dict(),
        "scheduler_state_dict": None if scheduler is None else scheduler.state_dict(),
        "extra_state": {} if extra_state is None else extra_state,
    }
    torch.save(payload, path)
    return path


def maybe_scheduler_step(
    scheduler: Optional[Any],
    val_score: Optional[float] = None,
) -> None:
    if scheduler is None:
        return

    # Support schedulers that expect val_score and those that do not.
    try:
        if val_score is None:
            scheduler.step()
        else:
            scheduler.step(val_score)
    except TypeError:
        scheduler.step()


# ======================================================================================
# W&B helpers
# ======================================================================================

def wandb_log_safe(
    wandb_run: Optional[Any],
    metrics: Dict[str, Any],
    step: Optional[int] = None,
) -> None:
    if wandb_run is None:
        return
    try:
        if step is None:
            wandb_run.log(metrics)
        else:
            wandb_run.log(metrics, step=step)
    except Exception as exc:
        print(f"[WARN] wandb.log failed: {exc}")


def wandb_summary_safe(
    wandb_run: Optional[Any],
    updates: Dict[str, Any],
) -> None:
    if wandb_run is None:
        return
    try:
        for k, v in updates.items():
            wandb_run.summary[k] = v
    except Exception as exc:
        print(f"[WARN] wandb.summary update failed: {exc}")


# ======================================================================================
# Core train / val steps
# ======================================================================================

def run_train_epoch(
    model: torch.nn.Module,
    loader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Dict[str, torch.Tensor], Any, Optional[Dict[str, Any]]], Dict[str, torch.Tensor]],
    device: torch.device,
    cfg: Optional[Dict[str, Any]],
    epoch: int,
    global_step_start: int,
    scheduler: Optional[Any] = None,
    use_amp: bool = False,
    grad_clip_norm: Optional[float] = 1.0,
    wandb_run: Optional[Any] = None,
    run_prefix: str = "train",
    heartbeat_minutes: float = 10.0,
    log_every_steps: int = 50,
    wall_clock: Optional[WallClockController] = None,
) -> Dict[str, Any]:
    model.train()

    if move_batch_to_device is None:
        raise TrainError("eval.move_batch_to_device could not be imported")

    scaler = torch.amp.GradScaler("cuda", enabled=use_amp and device.type == "cuda")

    epoch_t0 = _now()
    last_heartbeat_t = epoch_t0

    global_step = int(global_step_start)
    num_batches = 0

    loss_sums: Dict[str, float] = {}
    timeout_reached = False

    for batch_idx, batch in enumerate(loader):
        if wall_clock is not None and wall_clock.exceeded():
            timeout_reached = True
            break

        batch = move_batch_to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)

        step_t0 = _now()
        with torch.autocast(device_type=device.type, enabled=use_amp and device.type in {"cuda", "cpu"}):
            pred = model(batch)
            loss_cfg = _cfg_with_current_epoch(cfg, epoch)
            loss_dict = loss_fn(pred, batch, loss_cfg)
            if "loss_total" not in loss_dict:
                raise TrainError("loss_fn must return a dict containing 'loss_total'")
            loss_total = loss_dict["loss_total"]

        scaler.scale(loss_total).backward()

        grad_norm = None
        if grad_clip_norm is not None:
            scaler.unscale_(optimizer)
            grad_norm = clip_grad_norm_(model.parameters(), max_norm=float(grad_clip_norm))
            grad_norm = _safe_float(grad_norm)

        scaler.step(optimizer)
        scaler.update()

        step_sec = _elapsed(step_t0)
        global_step += 1
        num_batches += 1

        for key, value in loss_dict.items():
            loss_sums[key] = loss_sums.get(key, 0.0) + _safe_float(value)

        should_log_step = (global_step % int(log_every_steps) == 0)
        heartbeat_due = (_elapsed(last_heartbeat_t) >= float(heartbeat_minutes) * 60.0)

        if should_log_step or heartbeat_due:
            metrics = {
                f"{run_prefix}/step/{k}": _safe_float(v)
                for k, v in loss_dict.items()
            }
            metrics.update({
                f"{run_prefix}/step/epoch": int(epoch),
                f"{run_prefix}/step/global_step": int(global_step),
                f"{run_prefix}/step/batch_idx": int(batch_idx),
                f"{run_prefix}/step/step_sec": float(step_sec),
                f"{run_prefix}/step/lr": float(optimizer.param_groups[0]["lr"]),
            })
            if grad_norm is not None:
                metrics[f"{run_prefix}/step/grad_norm"] = float(grad_norm)

            if wall_clock is not None:
                metrics.update({
                    f"{run_prefix}/runtime/wall_clock_elapsed_sec": wall_clock.elapsed_sec(),
                    f"{run_prefix}/runtime/wall_clock_remaining_sec": (
                        float("nan") if wall_clock.remaining_sec() is None else wall_clock.remaining_sec()
                    ),
                })

            wandb_log_safe(wandb_run, metrics, step=global_step)

        if heartbeat_due:
            last_heartbeat_t = _now()

        if wall_clock is not None and wall_clock.exceeded():
            timeout_reached = True
            break

    epoch_sec = _elapsed(epoch_t0)
    mean_losses = {
        k: (v / max(num_batches, 1))
        for k, v in loss_sums.items()
    }

    result = {
        "epoch": int(epoch),
        "global_step_end": int(global_step),
        "num_batches": int(num_batches),
        "epoch_sec": float(epoch_sec),
        "mean_losses": mean_losses,
        "timeout_reached": bool(timeout_reached),
    }

    return result


def run_validation(
    model: torch.nn.Module,
    loader: Iterable[Any],
    forward_adapter: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    device: torch.device,
    cfg: Optional[Dict[str, Any]],
    split_name: str = "val",
    max_batches: Optional[int] = None,
    model_forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if evaluate_model_on_loader is None:
        raise TrainError("eval.evaluate_model_on_loader could not be imported")

    eval_cfg = _nested_cfg_get(cfg, ["eval"], {})
    train_cfg = _nested_cfg_get(cfg, ["train"], {})
    defaults = TrainDefaults()
    active_targets = _resolve_active_targets(cfg)

    huber_delta = float(eval_cfg.get("huber_delta", 0.5))
    raw_val_score_weights = {
        "u": float(train_cfg.get("val_score_weights_u", defaults.val_score_weights_u)),
        "stress_tensor": float(train_cfg.get("val_score_weights_stress", defaults.val_score_weights_stress)),
        "von_mises": float(train_cfg.get("val_score_weights_vm", defaults.val_score_weights_vm)),
    }
    val_score_weights = {k: raw_val_score_weights.get(k, 0.0) for k in active_targets}

    result = evaluate_model_on_loader(
        model=model,
        loader=loader,
        forward_adapter=forward_adapter,
        device=device,
        huber_delta=huber_delta,
        max_batches=max_batches,
        model_forward_kwargs=model_forward_kwargs,
        val_score_weights=val_score_weights,
        active_targets=active_targets,
    )
    return result


# ======================================================================================
# High-level trainer
# ======================================================================================

def train_model(
    model: torch.nn.Module,
    train_loader: Iterable[Any],
    val_loader: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    loss_fn: Callable[[Dict[str, torch.Tensor], Any, Optional[Dict[str, Any]]], Dict[str, torch.Tensor]],
    forward_adapter: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]],
    device: torch.device,
    cfg: Optional[Dict[str, Any]] = None,
    scheduler: Optional[Any] = None,
    wandb_run: Optional[Any] = None,
    run_name: str = "model",
    checkpoint_dir: Optional[str | Path] = None,
    max_val_batches: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Shared trainer for GNN and PINN.

    cfg layout expected:
    {
      "train": {...},
      "eval": {...},
      "runtime": {...},
      ...
    }
    """
    defaults = TrainDefaults()

    train_cfg = _nested_cfg_get(cfg, ["train"], {})
    runtime_cfg = _nested_cfg_get(cfg, ["runtime"], {})
    eval_cfg = _nested_cfg_get(cfg, ["eval"], {})

    max_epochs = int(train_cfg.get("max_epochs", defaults.max_epochs))
    grad_clip_norm = train_cfg.get("grad_clip_norm", defaults.grad_clip_norm)
    if grad_clip_norm is not None:
        grad_clip_norm = float(grad_clip_norm)

    use_amp = bool(train_cfg.get("use_amp", defaults.use_amp))
    heartbeat_minutes = float(train_cfg.get("heartbeat_minutes", defaults.heartbeat_minutes))
    log_every_steps = int(train_cfg.get("log_every_steps", defaults.log_every_steps))
    validate_every_epochs = int(train_cfg.get("validate_every_epochs", defaults.validate_every_epochs))
    keep_best_state_in_memory = bool(train_cfg.get("keep_best_state_in_memory", defaults.keep_best_state_in_memory))
    val_model_forward_kwargs = train_cfg.get("val_model_forward_kwargs", defaults.val_model_forward_kwargs)

    early_stopping_patience = train_cfg.get("early_stopping_patience", defaults.early_stopping_patience)
    if early_stopping_patience is not None:
        early_stopping_patience = int(early_stopping_patience)
    early_stopping_min_delta = float(train_cfg.get("early_stopping_min_delta", defaults.early_stopping_min_delta))

    ckpt_dir = _ensure_dir(checkpoint_dir or train_cfg.get("checkpoint_dir", defaults.checkpoint_dir))
    wall_clock_limit = runtime_cfg.get("wall_clock_limit", defaults.wall_clock_limit)
    wall_clock = WallClockController(wall_clock_limit)

    best_val_score: Optional[float] = None
    best_epoch: Optional[int] = None
    best_checkpoint_path: Optional[Path] = None
    best_state_dict_cpu: Optional[Dict[str, torch.Tensor]] = None

    global_step = 0
    no_improve_epochs = 0
    stopped_due_to_timeout = False
    stopped_early = False

    history: List[Dict[str, Any]] = []
    train_start_t = _now()

    print(f"[TRAIN] run_name={run_name}")
    print(f"[TRAIN] device={device}")
    print(f"[TRAIN] max_epochs={max_epochs}")
    print(f"[TRAIN] checkpoint_dir={ckpt_dir}")
    print(f"[TRAIN] wall_clock_limit={wall_clock_limit}")
    print(f"[TRAIN] validate_every_epochs={validate_every_epochs}")
    print(f"[TRAIN] keep_best_state_in_memory={keep_best_state_in_memory}")
    print(f"[TRAIN] val_model_forward_kwargs={val_model_forward_kwargs}")

    for epoch in range(1, max_epochs + 1):
        if wall_clock.exceeded():
            stopped_due_to_timeout = True
            break

        epoch_train = run_train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            device=device,
            cfg=cfg,
            epoch=epoch,
            global_step_start=global_step,
            scheduler=scheduler,
            use_amp=use_amp,
            grad_clip_norm=grad_clip_norm,
            wandb_run=wandb_run,
            run_prefix="train",
            heartbeat_minutes=heartbeat_minutes,
            log_every_steps=log_every_steps,
            wall_clock=wall_clock,
        )
        global_step = int(epoch_train["global_step_end"])

        train_metrics = {
            f"train/epoch/{k}": float(v)
            for k, v in epoch_train["mean_losses"].items()
        }
        train_metrics.update({
            "train/epoch/epoch": int(epoch),
            "train/epoch/global_step": int(global_step),
            "train/epoch/epoch_sec": float(epoch_train["epoch_sec"]),
            "train/epoch/lr": float(optimizer.param_groups[0]["lr"]),
        })
        if wall_clock.limit_sec is not None:
            train_metrics.update({
                "train/runtime/wall_clock_elapsed_sec": wall_clock.elapsed_sec(),
                "train/runtime/wall_clock_remaining_sec": (
                    float("nan") if wall_clock.remaining_sec() is None else wall_clock.remaining_sec()
                ),
            })
        wandb_log_safe(wandb_run, train_metrics, step=global_step)

        record: Dict[str, Any] = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "train": epoch_train,
        }

        if epoch_train["timeout_reached"]:
            stopped_due_to_timeout = True

        do_validation = (epoch % validate_every_epochs == 0) and (not stopped_due_to_timeout)

        if do_validation:
            if wall_clock.exceeded():
                stopped_due_to_timeout = True
            else:
                val_result = run_validation(
                    model=model,
                    loader=val_loader,
                    forward_adapter=forward_adapter,
                    device=device,
                    cfg=cfg,
                    split_name="val",
                    max_batches=max_val_batches,
                    model_forward_kwargs=val_model_forward_kwargs,
                )
                record["val"] = val_result

                if flatten_metrics_for_logging is not None:
                    val_flat = flatten_metrics_for_logging(val_result, prefix="val")
                    val_flat["val/epoch"] = int(epoch)
                    val_flat["val/global_step"] = int(global_step)
                    wandb_log_safe(wandb_run, val_flat, step=global_step)

                current_val_score = float(val_result["weighted_val_score"])
                improved = (
                    best_val_score is None
                    or current_val_score < (best_val_score - early_stopping_min_delta)
                )

                last_ckpt_path = save_checkpoint(
                    path=ckpt_dir / f"{run_name}_last.pt",
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    epoch=epoch,
                    global_step=global_step,
                    best_val_score=best_val_score,
                    extra_state={
                        "status": "last",
                        "run_name": run_name,
                        "val_weighted_score": current_val_score,
                        "wall_clock": wall_clock.status_dict(),
                    },
                )
                record["last_checkpoint_path"] = str(last_ckpt_path)

                if improved:
                    best_val_score = current_val_score
                    best_epoch = epoch
                    no_improve_epochs = 0

                    best_checkpoint_path = save_checkpoint(
                        path=ckpt_dir / f"{run_name}_best.pt",
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        epoch=epoch,
                        global_step=global_step,
                        best_val_score=best_val_score,
                        extra_state={
                            "status": "best",
                            "run_name": run_name,
                            "val_weighted_score": current_val_score,
                            "wall_clock": wall_clock.status_dict(),
                        },
                    )

                    if keep_best_state_in_memory:
                        best_state_dict_cpu = _state_dict_to_cpu(model.state_dict())
                else:
                    no_improve_epochs += 1

                maybe_scheduler_step(scheduler, current_val_score)

                wandb_summary_safe(wandb_run, {
                    "best_val_score": None if best_val_score is None else float(best_val_score),
                    "best_epoch": None if best_epoch is None else int(best_epoch),
                    "last_epoch": int(epoch),
                    "last_global_step": int(global_step),
                })

                if print_eval_summary is not None:
                    print_eval_summary(val_result, title=f"val epoch {epoch}")

                if early_stopping_patience is not None and no_improve_epochs >= early_stopping_patience:
                    stopped_early = True

        history.append(record)

        if stopped_due_to_timeout:
            timeout_path = save_checkpoint(
                path=ckpt_dir / f"{run_name}_timeout.pt",
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                global_step=global_step,
                best_val_score=best_val_score,
                extra_state={
                    "status": "timeout",
                    "run_name": run_name,
                    "wall_clock": wall_clock.status_dict(),
                },
            )
            print(f"[TRAIN] timeout checkpoint saved to {timeout_path}")
            break

        if stopped_early:
            print(f"[TRAIN] early stopping triggered at epoch={epoch}")
            break

    total_train_sec = _elapsed(train_start_t)

    final_last_path = save_checkpoint(
        path=ckpt_dir / f"{run_name}_final.pt",
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        epoch=history[-1]["epoch"] if history else 0,
        global_step=global_step,
        best_val_score=best_val_score,
        extra_state={
            "status": "final",
            "run_name": run_name,
            "wall_clock": wall_clock.status_dict(),
            "stopped_due_to_timeout": bool(stopped_due_to_timeout),
            "stopped_early": bool(stopped_early),
        },
    )

    summary = {
        "run_name": run_name,
        "device": str(device),
        "history": history,
        "best_val_score": None if best_val_score is None else float(best_val_score),
        "best_epoch": None if best_epoch is None else int(best_epoch),
        "best_checkpoint_path": None if best_checkpoint_path is None else str(best_checkpoint_path),
        "final_checkpoint_path": str(final_last_path),
        "global_step": int(global_step),
        "total_train_sec": float(total_train_sec),
        "stopped_due_to_timeout": bool(stopped_due_to_timeout),
        "stopped_early": bool(stopped_early),
        "wall_clock": wall_clock.status_dict(),
        "best_state_dict_cpu": best_state_dict_cpu if keep_best_state_in_memory else None,
    }

    wandb_summary_safe(wandb_run, {
        "final_status/stopped_due_to_timeout": bool(stopped_due_to_timeout),
        "final_status/stopped_early": bool(stopped_early),
        "final_status/total_train_sec": float(total_train_sec),
        "final_status/final_checkpoint_path": str(final_last_path),
        "final_status/best_checkpoint_path": (
            None if best_checkpoint_path is None else str(best_checkpoint_path)
        ),
        "final_status/best_val_score": (
            None if best_val_score is None else float(best_val_score)
        ),
        "final_status/best_epoch": (
            None if best_epoch is None else int(best_epoch)
        ),
    })

    return summary


# ======================================================================================
# Minimal self-test
# ======================================================================================

def _self_test() -> None:
    import tempfile
    from torch.utils.data import DataLoader

    class TinyDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 16

        def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
            n = 12
            return {
                "x": torch.randn(n, 12),
                "edge_index": torch.randint(0, n, (2, 40)),
                "edge_attr": torch.randn(40, 11),
                "u": torch.randn(n, 3),
                "stress_tensor": torch.randn(n, 3, 3),
                "von_mises": torch.rand(n, 1).abs(),
                "batch": torch.zeros(n, dtype=torch.long),
                "load_class_idx": torch.tensor([idx % 3], dtype=torch.long),
                "sample_path": [f"sample_{idx}.h5"],
            }

    def collate(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, Any]:
        # simple fake collate that concatenates node fields and remaps batch ids
        ptr = [0]
        for item in batch:
            ptr.append(ptr[-1] + item["x"].shape[0])

        out: Dict[str, Any] = {}
        for key in ("x", "u", "stress_tensor", "von_mises"):
            out[key] = torch.cat([item[key] for item in batch], dim=0)

        edge_list = []
        batch_vec = []
        sample_path = []
        load_idx = []
        for i, (offset, item) in enumerate(zip(ptr[:-1], batch)):
            edge_list.append(item["edge_index"] + offset)
            batch_vec.append(torch.full((item["x"].shape[0],), i, dtype=torch.long))
            sample_path.extend(item["sample_path"])
            load_idx.append(item["load_class_idx"])

        out["edge_index"] = torch.cat(edge_list, dim=1)
        out["edge_attr"] = torch.cat([item["edge_attr"] for item in batch], dim=0)
        out["batch"] = torch.cat(batch_vec, dim=0)
        out["load_class_idx"] = torch.cat(load_idx, dim=0)
        out["sample_path"] = sample_path
        return out

    class TinyModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = torch.nn.Sequential(
                torch.nn.Linear(12, 32),
                torch.nn.GELU(),
                torch.nn.Linear(32, 32),
                torch.nn.GELU(),
            )
            self.u_head = torch.nn.Linear(32, 3)
            self.s_head = torch.nn.Linear(32, 9)
            self.vm_head = torch.nn.Linear(32, 1)

        def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
            h = self.net(batch["x"])
            s = self.s_head(h).reshape(-1, 3, 3)
            return {
                "u": self.u_head(h),
                "stress_tensor": s,
                "von_mises": self.vm_head(h),
            }

    def loss_fn(pred: Dict[str, torch.Tensor], batch: Dict[str, torch.Tensor], cfg: Optional[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        loss_u = torch.nn.functional.mse_loss(pred["u"], batch["u"])
        loss_s = torch.nn.functional.mse_loss(pred["stress_tensor"], batch["stress_tensor"])
        loss_vm = torch.nn.functional.mse_loss(pred["von_mises"], batch["von_mises"])
        total = loss_u + loss_s + loss_vm
        return {
            "loss_total": total,
            "loss_u": loss_u,
            "loss_sigma": loss_s,
            "loss_vm": loss_vm,
        }

    def fwd_adapter(pred: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        return pred

    train_loader = DataLoader(TinyDataset(), batch_size=2, shuffle=True, collate_fn=collate)
    val_loader = DataLoader(TinyDataset(), batch_size=2, shuffle=False, collate_fn=collate)

    model = TinyModel()
    device = torch.device("cpu")
    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    with tempfile.TemporaryDirectory() as tmpdir:
        summary = train_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            loss_fn=loss_fn,
            forward_adapter=fwd_adapter,
            device=device,
            cfg={
                "train": {
                    "max_epochs": 2,
                    "log_every_steps": 2,
                    "heartbeat_minutes": 9999,
                    "checkpoint_dir": tmpdir,
                },
                "runtime": {
                    "wall_clock_limit": "00:30:00",
                },
                "eval": {
                    "huber_delta": 0.5,
                },
            },
            scheduler=None,
            wandb_run=None,
            run_name="tiny_model",
        )

        print("[SELFTEST] summary keys:")
        for k in summary.keys():
            print(f"  {k}")
        print(f"[SELFTEST] best_val_score={summary['best_val_score']}")
        print(f"[SELFTEST] final_checkpoint_path={summary['final_checkpoint_path']}")


if __name__ == "__main__":
    _self_test()
