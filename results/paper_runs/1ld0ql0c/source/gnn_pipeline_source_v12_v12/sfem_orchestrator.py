#!/usr/bin/env python3
"""
orchestrator.py

Pipeline orchestrator for the SFEM surrogate project.

Design rules
------------
- NO argparse.
- All parameters come only from sfem_config.yaml.
- The script looks for sfem_config.yaml in the same directory as this file.
- It can run:
    - GNN only
    - PINN only
    - both sequentially (GNN first, then PINN)
- Each model gets its own W&B run.
- Uses the shared data / train / eval contracts.

Expected local files
--------------------
- sfem_config.yaml
- sfem_data.py
- sfem_models_gnn.py
- sfem_models_pinn.py
- sfem_train.py
- sfem_eval.py

Expected important functions
----------------------------
from data import prepare_sfem_batches
from models_gnn import build_gnn_model, gnn_loss, gnn_forward_to_eval_dict
from models_pinn import build_pinn_model, pinn_loss, pinn_forward_to_eval_dict
from train import train_model
from eval import evaluate_model_on_loader, flatten_metrics_for_logging, print_eval_summary
"""

from __future__ import annotations

import copy
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml

try:
    import wandb
except Exception:
    wandb = None

from sfem_data import prepare_sfem_batches
from sfem_models_gnn import build_gnn_model, gnn_loss, gnn_forward_to_eval_dict
from sfem_models_pinn import build_pinn_model, pinn_loss, pinn_forward_to_eval_dict
from sfem_train import train_model
from sfem_eval import evaluate_model_on_loader, flatten_metrics_for_logging, print_eval_summary


# ======================================================================================
# Errors / helpers
# ======================================================================================

class OrchestratorError(RuntimeError):
    pass


@dataclass
class RunArtifacts:
    best_checkpoint_path: Optional[str]
    final_checkpoint_path: Optional[str]


def set_cwd_to_script_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)
    return script_dir


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"sfem_config.yaml not found at: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise OrchestratorError("sfem_config.yaml must load to a top-level mapping/dict")
    return cfg


def deep_get(cfg: Dict[str, Any], path: list[str], default: Any = None) -> Any:
    cur: Any = cfg
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def ensure_dir(path: str | Path) -> Path:
    p = Path(path).expanduser().resolve()
    p.mkdir(parents=True, exist_ok=True)
    return p


def choose_device(cfg: Dict[str, Any]) -> torch.device:
    runtime_cfg = deep_get(cfg, ["runtime"], {})
    force_cpu = bool(runtime_cfg.get("force_cpu", False))
    if force_cpu:
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_reproducibility(seed: Optional[int]) -> None:
    if seed is None:
        print("[INFO] No seed configured. Reproducibility is not enforced.")
        return

    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception as exc:
        print(f"[WARN] torch.use_deterministic_algorithms failed: {exc}")

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    print(f"[INFO] Reproducibility seed set to {seed}")


def model_parameter_count(model: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": int(total), "trainable": int(trainable)}


def build_optimizer(model: torch.nn.Module, cfg: Dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = cfg.get("optimizer", {})
    name = str(opt_cfg.get("name", "adam")).lower()
    lr = float(opt_cfg.get("lr", 1e-3))
    weight_decay = float(opt_cfg.get("weight_decay", 0.0))

    if name == "adam":
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "adamw":
        betas = tuple(opt_cfg.get("betas", [0.9, 0.999]))
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, betas=betas)
    if name == "sgd":
        momentum = float(opt_cfg.get("momentum", 0.9))
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, momentum=momentum)

    raise OrchestratorError(f"Unsupported optimizer name={name!r}")


def build_scheduler(optimizer: torch.optim.Optimizer, cfg: Dict[str, Any]) -> Optional[Any]:
    sched_cfg = cfg.get("scheduler", {})
    enabled = bool(sched_cfg.get("enabled", False))
    if not enabled:
        return None

    name = str(sched_cfg.get("name", "reduce_on_plateau")).lower()

    if name == "reduce_on_plateau":
        mode = str(sched_cfg.get("mode", "min"))
        factor = float(sched_cfg.get("factor", 0.5))
        patience = int(sched_cfg.get("patience", 10))
        min_lr = float(sched_cfg.get("min_lr", 1e-6))
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=factor,
            patience=patience,
            min_lr=min_lr,
        )

    if name == "step":
        step_size = int(sched_cfg.get("step_size", 25))
        gamma = float(sched_cfg.get("gamma", 0.5))
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)

    if name == "cosine":
        t_max = int(sched_cfg.get("t_max", 100))
        eta_min = float(sched_cfg.get("eta_min", 1e-6))
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=eta_min)

    raise OrchestratorError(f"Unsupported scheduler name={name!r}")


def maybe_init_wandb_run(
    cfg: Dict[str, Any],
    model_name: str,
    resolved_cfg: Dict[str, Any],
    run_dir: Path,
) -> Optional[Any]:
    wb_cfg = deep_get(cfg, ["wandb"], {})
    enabled = bool(wb_cfg.get("enabled", True))
    wandb_key = "1540ee36973d67e697979d89bf4f2509c77ba0a0"
    wandb.login(key=wandb_key)
    if not enabled:
        print(f"[INFO] W&B disabled for {model_name}")
        return None

    if wandb is None:
        print(f"[WARN] wandb package is not available. Continuing without W&B for {model_name}.")
        return None

    project = str(wb_cfg.get("project", "sfem_surrogates"))
    entity = wb_cfg.get("entity", None)
    group = wb_cfg.get("group", None)
    tags = list(wb_cfg.get("tags", [])) + [f"model:{model_name}"]
    notes = wb_cfg.get("notes", None)
    mode = str(wb_cfg.get("mode", "online"))
    job_type = str(wb_cfg.get("job_type", "train"))

    run_name_prefix = str(wb_cfg.get("run_name_prefix", "sfem"))
    ts = time.strftime("%Y%m%d_%H%M%S")
    run_name = f"{run_name_prefix}_{model_name}_{ts}"

    run = wandb.init(
        project=project,
        entity=entity,
        group=group,
        tags=tags,
        notes=notes,
        mode=mode,
        job_type=job_type,
        name=run_name,
        config=resolved_cfg,
        dir=str(run_dir),
        reinit=True,
    )
    return run


def attach_config_and_scripts_as_artifact(
    wandb_run: Optional[Any],
    config_path: Path,
    script_dir: Path,
    artifact_name: str,
) -> None:
    if wandb_run is None or wandb is None:
        return

    artifact = wandb.Artifact(
        name=artifact_name,
        type="pipeline_source",
        description="Config and pipeline source files for reproducibility",
    )

    files_to_attach = [
        config_path,
        script_dir / "sfem_data.py",
        script_dir / "sfem_models_gnn.py",
        script_dir / "sfem_models_pinn.py",
        script_dir / "sfem_train.py",
        script_dir / "sfem_eval.py",
        script_dir / "sfem_orchestrator.py",
    ]

    for p in files_to_attach:
        if p.exists():
            artifact.add_file(str(p), name=p.name)
        else:
            print(f"[WARN] Could not attach missing file to W&B artifact: {p}")

    try:
        wandb_run.log_artifact(artifact)
    except Exception as exc:
        print(f"[WARN] W&B artifact logging failed: {exc}")


def attach_checkpoints_as_artifact(
    wandb_run: Optional[Any],
    model_name: str,
    artifacts: RunArtifacts,
) -> None:
    if wandb_run is None or wandb is None:
        return

    artifact = wandb.Artifact(
        name=f"{model_name}_checkpoints",
        type="model",
        description=f"Best/final checkpoints for {model_name}",
    )

    for maybe_path in [artifacts.best_checkpoint_path, artifacts.final_checkpoint_path]:
        if maybe_path is None:
            continue
        p = Path(maybe_path)
        if p.exists():
            artifact.add_file(str(p), name=p.name)

    try:
        wandb_run.log_artifact(artifact)
    except Exception as exc:
        print(f"[WARN] W&B checkpoint artifact logging failed: {exc}")

def resolve_active_targets_for_model_cfg(model_cfg: Dict[str, Any]) -> list[str]:
    prediction_mode = str(model_cfg.get("prediction_mode", "multi_head")).strip().lower()
    if prediction_mode == "vm_only":
        return ["von_mises"]
    return ["u", "stress_tensor", "von_mises"]

def evaluate_all_splits(
    model: torch.nn.Module,
    loaders: Dict[str, Any],
    forward_adapter,
    device: torch.device,
    cfg: Dict[str, Any],
    wandb_run: Optional[Any],
    model_name: str,
    model_forward_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    eval_cfg = deep_get(cfg, ["eval"], {})
    train_cfg = deep_get(cfg, ["train"], {})
    model_cfg = deep_get(cfg, ["active_model_cfg"], {})
    active_targets = resolve_active_targets_for_model_cfg(model_cfg)

    huber_delta = float(eval_cfg.get("huber_delta", 0.5))
    max_batches = eval_cfg.get("max_batches", None)
    if max_batches is not None:
        max_batches = int(max_batches)

    raw_val_score_weights = {
        "u": float(train_cfg.get("val_score_weights_u", 0.35)),
        "stress_tensor": float(train_cfg.get("val_score_weights_stress", 0.25)),
        "von_mises": float(train_cfg.get("val_score_weights_vm", 0.40)),
    }
    val_score_weights = {k: raw_val_score_weights.get(k, 0.0) for k in active_targets}

    split_results: Dict[str, Any] = {}
    for split_name in ["train", "test", "val", "report_holdout"]:
        if split_name not in loaders:
            continue

        print(f"[EVAL] {model_name} split={split_name}")
        result = evaluate_model_on_loader(
            model=model,
            loader=loaders[split_name],
            forward_adapter=forward_adapter,
            device=device,
            huber_delta=huber_delta,
            max_batches=max_batches,
            model_forward_kwargs=model_forward_kwargs,
            val_score_weights=val_score_weights,
            active_targets=active_targets,
        )
        split_results[split_name] = result
        print_eval_summary(result, title=f"{model_name}/{split_name}")

        flat = flatten_metrics_for_logging(result, prefix=split_name)
        if wandb_run is not None:
            wandb_run.log(flat)

    return split_results


def maybe_load_best_state_in_memory(model: torch.nn.Module, train_summary: Dict[str, Any]) -> None:
    best_state = train_summary.get("best_state_dict_cpu", None)
    if best_state is not None:
        model.load_state_dict(best_state)
        print("[INFO] Loaded best in-memory model state before full evaluation.")
        return

    best_ckpt = train_summary.get("best_checkpoint_path", None)
    if best_ckpt is not None and Path(best_ckpt).exists():
        ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[INFO] Loaded best checkpoint from disk before full evaluation: {best_ckpt}")
        return

    print("[WARN] No best checkpoint/state available. Using current model state for final evaluation.")

def maybe_log_target_stats(
    wandb_run: Optional[Any],
    data_bundle: Dict[str, Any],
) -> None:
    target_stats = data_bundle.get("target_stats", None)
    if target_stats is None:
        return

    def _flatten_stats(stats: Dict[str, Any], prefix: str = "data/target_stats") -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for split_name, split_stats in stats.items():
            if not isinstance(split_stats, dict):
                continue
            for target_name, target_info in split_stats.items():
                if not isinstance(target_info, dict):
                    continue
                if "count" in target_info:
                    out[f"{prefix}/{split_name}/{target_name}/count"] = int(target_info["count"])
                if "mean" in target_info:
                    vals = target_info["mean"]
                    for i, v in enumerate(vals):
                        out[f"{prefix}/{split_name}/{target_name}/mean_{i}"] = float(v)
                if "std" in target_info:
                    vals = target_info["std"]
                    for i, v in enumerate(vals):
                        out[f"{prefix}/{split_name}/{target_name}/std_{i}"] = float(v)
        return out

    flat = _flatten_stats(target_stats)
    if flat:
        wandb_log = wandb_run.log if wandb_run is not None else None
        if wandb_log is not None:
            try:
                wandb_run.log(flat)
            except Exception as exc:
                print(f"[WARN] Failed to log target stats to W&B: {exc}")

def build_resolved_cfg_for_model(
    full_cfg: Dict[str, Any],
    model_name: str,
) -> Dict[str, Any]:
    resolved = copy.deepcopy(full_cfg)
    resolved["active_model_name"] = model_name
    resolved["active_model_cfg"] = copy.deepcopy(deep_get(full_cfg, ["models", model_name], {}))
    return resolved

def get_eval_model_forward_kwargs(
    full_cfg: Dict[str, Any],
    model_name: str,
) -> Optional[Dict[str, Any]]:
    train_cfg = copy.deepcopy(deep_get(full_cfg, ["train"], {}))
    explicit = train_cfg.get("val_model_forward_kwargs", None)
    if explicit is not None:
        return explicit

    if model_name == "pinn":
        return {"compute_physics": False}

    return None

def run_single_model(
    model_name: str,
    full_cfg: Dict[str, Any],
    data_bundle: Dict[str, Any],
    script_dir: Path,
    config_path: Path,
    device: torch.device,
    output_root: Path,
) -> Dict[str, Any]:
    if model_name not in {"gnn", "pinn"}:
        raise OrchestratorError(f"Unsupported model_name={model_name!r}")

    model_cfg = copy.deepcopy(deep_get(full_cfg, ["models", model_name], {}))
    train_cfg = copy.deepcopy(deep_get(full_cfg, ["train"], {}))

    run_root = ensure_dir(output_root / model_name)
    resolved_cfg = build_resolved_cfg_for_model(full_cfg, model_name)
    if "normalization_stats" in data_bundle:
        resolved_cfg.setdefault("data", {})
        resolved_cfg["data"]["normalization_stats"] = copy.deepcopy(data_bundle["normalization_stats"])
    eval_model_forward_kwargs = get_eval_model_forward_kwargs(full_cfg, model_name)

    wandb_run = maybe_init_wandb_run(
        cfg=full_cfg,
        model_name=model_name,
        resolved_cfg=resolved_cfg,
        run_dir=run_root,
    )

    attach_config_and_scripts_as_artifact(
        wandb_run=wandb_run,
        config_path=config_path,
        script_dir=script_dir,
        artifact_name=f"{model_name}_pipeline_source",
    )
    maybe_log_target_stats(wandb_run, data_bundle)

    if model_name == "gnn":
        model = build_gnn_model(model_cfg)
        loss_fn = gnn_loss
        forward_adapter = lambda pred: gnn_forward_to_eval_dict(pred, cfg=resolved_cfg)
        loaders = data_bundle["gnn"]["loaders"]
    else:
        model = build_pinn_model(model_cfg)
        loss_fn = pinn_loss
        forward_adapter = lambda pred: pinn_forward_to_eval_dict(pred, cfg=resolved_cfg)
        loaders = data_bundle["pinn"]["loaders"]

    model.to(device)

    param_counts = model_parameter_count(model)
    print(f"[MODEL] {model_name} params total={param_counts['total']} trainable={param_counts['trainable']}")

    if wandb_run is not None:
        wandb_run.summary["model/parameter_count_total"] = param_counts["total"]
        wandb_run.summary["model/parameter_count_trainable"] = param_counts["trainable"]
        wandb_run.summary["device"] = str(device)
        wandb_run.summary["eval/model_forward_kwargs"] = (
            None if eval_model_forward_kwargs is None else str(eval_model_forward_kwargs)
        )

    optimizer = build_optimizer(model, model_cfg)
    scheduler = build_scheduler(optimizer, model_cfg)

    checkpoint_dir = ensure_dir(run_root / "checkpoints")

    train_summary = train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        optimizer=optimizer,
        loss_fn=loss_fn,
        forward_adapter=forward_adapter,
        device=device,
        cfg=resolved_cfg,
        scheduler=scheduler,
        wandb_run=wandb_run,
        run_name=model_name,
        checkpoint_dir=checkpoint_dir,
        max_val_batches=deep_get(full_cfg, ["eval", "max_batches"], None),
    )

    maybe_load_best_state_in_memory(model, train_summary)

    eval_results = evaluate_all_splits(
        model=model,
        loaders=loaders,
        forward_adapter=forward_adapter,
        device=device,
        cfg=resolved_cfg,
        wandb_run=wandb_run,
        model_name=model_name,
        model_forward_kwargs=eval_model_forward_kwargs,
    )

    run_artifacts = RunArtifacts(
        best_checkpoint_path=train_summary.get("best_checkpoint_path", None),
        final_checkpoint_path=train_summary.get("final_checkpoint_path", None),
    )
    attach_checkpoints_as_artifact(wandb_run, model_name, run_artifacts)

    if wandb_run is not None:
        wandb_run.summary["final_status/model_name"] = model_name
        wandb_run.summary["final_status/stopped_due_to_timeout"] = bool(train_summary["stopped_due_to_timeout"])
        wandb_run.summary["final_status/stopped_early"] = bool(train_summary["stopped_early"])
        wandb_run.summary["final_status/best_val_score"] = train_summary["best_val_score"]
        wandb_run.summary["final_status/best_epoch"] = train_summary["best_epoch"]
        wandb_run.finish()

    return {
        "model_name": model_name,
        "train_summary": train_summary,
        "eval_results": eval_results,
        "param_counts": param_counts,
    }


# ======================================================================================
# Main
# ======================================================================================

def main() -> None:
    script_dir = set_cwd_to_script_dir()
    config_path = script_dir / "sfem_config.yaml"
    cfg = load_config(config_path)

    seed = deep_get(cfg, ["runtime", "seed"], 42)
    if seed == "none" or seed == "None":
        seed = None
    set_reproducibility(seed)

    device = choose_device(cfg)
    output_root = ensure_dir(deep_get(cfg, ["runtime", "output_root"], "./runs"))

    print(f"[INFO] cwd={Path.cwd()}")
    print(f"[INFO] script_dir={script_dir}")
    print(f"[INFO] config_path={config_path}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] device={device}")

    data_cfg = deep_get(cfg, ["data"], {})
    print("[INFO] Preparing data bundles...")

    data_bundle = prepare_sfem_batches(
        augmented_train_dir=data_cfg.get("augmented_train_dir", "./sfem_dataset_augmented/train"),
        augmented_val_dir=data_cfg.get("augmented_val_dir", "./sfem_dataset_augmented/val"),
        batch_size=int(data_cfg.get("batch_size", 4)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        verify_consistency=bool(data_cfg.get("verify_consistency", True)),
        verify_all_files=bool(data_cfg.get("verify_all_files", False)),
        seed=int(data_cfg.get("split_seed", 42)),
        train_ratio=float(data_cfg.get("train_ratio", 0.60)),
        test_ratio=float(data_cfg.get("test_ratio", 0.20)),
        val_ratio=float(data_cfg.get("val_ratio", 0.20)),
        shuffle_train=bool(data_cfg.get("shuffle_train", True)),
        source_mode=str(data_cfg.get("source_mode", "augmented_h5")),
        cache_root=data_cfg.get("cache_root", "./sfem_cache"),
        gnn_batch_size=int(data_cfg.get("gnn_batch_size", data_cfg.get("batch_size", 4))),
        pinn_batch_size=int(data_cfg.get("pinn_batch_size", data_cfg.get("batch_size", 4))),
        gnn_num_workers=int(data_cfg.get("gnn_num_workers", data_cfg.get("num_workers", 0))),
        pinn_num_workers=int(data_cfg.get("pinn_num_workers", data_cfg.get("num_workers", 0))),
        gnn_pin_memory=bool(data_cfg.get("gnn_pin_memory", data_cfg.get("pin_memory", False))),
        pinn_pin_memory=bool(data_cfg.get("pinn_pin_memory", data_cfg.get("pin_memory", False))),
        persistent_workers=bool(data_cfg.get("persistent_workers", False)),
        prefetch_factor=data_cfg.get("prefetch_factor", None),
    )

    print("[INFO] Data preparation finished.")
    print(f"[INFO] Split counts: "
          f"train={data_bundle['splits']['train']['count']} "
          f"test={data_bundle['splits']['test']['count']} "
          f"val={data_bundle['splits']['val']['count']} "
          f"report_holdout={data_bundle['splits']['report_holdout']['count']}")

    target_stats = data_bundle.get("target_stats", None)
    if isinstance(target_stats, dict):
        for split_name in ("train", "test", "val"):
            split_stats = target_stats.get(split_name, None)
            if not isinstance(split_stats, dict):
                continue
            print(f"[INFO] Target stats available for split={split_name}: {list(split_stats.keys())}")

    run_gnn = bool(deep_get(cfg, ["execution", "run_gnn"], True))
    run_pinn = bool(deep_get(cfg, ["execution", "run_pinn"], True))

    if not run_gnn and not run_pinn:
        raise OrchestratorError("Both execution.run_gnn and execution.run_pinn are false. Nothing to do.")

    all_results: Dict[str, Any] = {}

    if run_gnn:
        print("\n[PIPELINE] Starting GNN run...")
        all_results["gnn"] = run_single_model(
            model_name="gnn",
            full_cfg=cfg,
            data_bundle=data_bundle,
            script_dir=script_dir,
            config_path=config_path,
            device=device,
            output_root=output_root,
        )

    if run_pinn:
        print("\n[PIPELINE] Starting PINN run...")
        all_results["pinn"] = run_single_model(
            model_name="pinn",
            full_cfg=cfg,
            data_bundle=data_bundle,
            script_dir=script_dir,
            config_path=config_path,
            device=device,
            output_root=output_root,
        )

    print("\n[DONE] Pipeline finished.")
    for key, result in all_results.items():
        ts = result["train_summary"]
        print(
            f"  {key}: best_val_score={ts['best_val_score']} "
            f"best_epoch={ts['best_epoch']} "
            f"stopped_due_to_timeout={ts['stopped_due_to_timeout']} "
            f"stopped_early={ts['stopped_early']}"
        )


if __name__ == "__main__":
    main()
