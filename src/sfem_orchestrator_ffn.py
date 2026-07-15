#!/usr/bin/env python3
"""
sfem_orchestrator_ffn.py

Standalone runner for the plain feed-forward von-Mises baseline.

This file deliberately leaves the existing GNN/PINN/phased orchestrator and
config untouched. It loads sfem_config.yaml as the shared base configuration,
then overlays sfem_config_ffn.yaml for FFN-specific settings.
"""

from __future__ import annotations

import copy
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import yaml

try:
    import wandb
except Exception:
    wandb = None

from sfem_data import prepare_sfem_batches
from sfem_eval import evaluate_model_on_loader, flatten_metrics_for_logging, print_eval_summary
from sfem_models_ffn import build_ffn_model, ffn_forward_to_eval_dict, ffn_loss
from sfem_orchestrator import (
    RunArtifacts,
    attach_checkpoints_as_artifact,
    build_optimizer,
    build_scheduler,
    choose_device,
    deep_get,
    ensure_dir,
    maybe_load_best_state_in_memory,
    maybe_log_target_stats,
    model_parameter_count,
    set_reproducibility,
    summarize_eval_results_for_wandb,
)
from sfem_train import train_model


class FFNOrchestratorError(RuntimeError):
    pass


def set_cwd_to_script_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)
    return script_dir


def load_yaml_optional(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if obj is None:
        return {}
    if not isinstance(obj, dict):
        raise FFNOrchestratorError(f"Expected YAML mapping in {path}, got {type(obj)}")
    return obj


def deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def resolve_experiment_identity(full_cfg: Dict[str, Any]) -> Dict[str, str]:
    model_cfg = copy.deepcopy(deep_get(full_cfg, ["models", "ffn"], {}))
    width = int(model_cfg.get("hidden_dim", 256))
    depth = int(model_cfg.get("num_layers", 5))
    activation = str(model_cfg.get("activation", "gelu")).strip()
    variant = str(model_cfg.get("variant", f"ffn_vm_norm__w{width}__d{depth}__{activation}")).strip()
    return {
        "variant": variant,
        "run_slug": f"ffn__{variant}",
    }


def build_resolved_cfg(full_cfg: Dict[str, Any]) -> Dict[str, Any]:
    resolved = copy.deepcopy(full_cfg)
    resolved["active_model_name"] = "ffn"
    resolved["active_model_cfg"] = copy.deepcopy(deep_get(full_cfg, ["models", "ffn"], {}))
    resolved.setdefault("active_model_cfg", {})
    resolved["active_model_cfg"]["active_targets"] = ["von_mises"]
    resolved["active_model_cfg"]["prediction_mode"] = "vm_only"
    resolved["active_model_cfg"].setdefault("val_score_weights_by_target", {"von_mises": 1.0})
    resolved["experiment_identity"] = resolve_experiment_identity(full_cfg)
    resolved.setdefault("train", {})
    resolved["train"]["val_model_forward_kwargs"] = None
    return resolved


def maybe_init_wandb_run(
    full_cfg: Dict[str, Any],
    resolved_cfg: Dict[str, Any],
    run_dir: Path,
) -> Optional[Any]:
    wb_cfg = deep_get(full_cfg, ["wandb"], {})
    enabled = bool(wb_cfg.get("enabled", True))
    if not enabled:
        print("[INFO] W&B disabled for ffn")
        return None
    if wandb is None:
        print("[WARN] wandb package is not available. Continuing without W&B for ffn.")
        return None

    experiment_identity = resolved_cfg["experiment_identity"]
    project = str(wb_cfg.get("project", "sfem_surrogates"))
    entity = wb_cfg.get("entity", None)
    group = wb_cfg.get("ffn_group", wb_cfg.get("group", None))
    mode = str(wb_cfg.get("mode", "online"))
    job_type = str(wb_cfg.get("job_type", "train"))
    notes = wb_cfg.get("notes", None)
    run_name_prefix = str(wb_cfg.get("run_name_prefix", "sfem"))
    ts = time.strftime("%Y%m%d_%H%M%S")

    raw_tags = [str(x).strip() for x in wb_cfg.get("tags", []) if str(x).strip()]
    raw_tags.extend(["model:ffn", "pred:vm_only", "target:von_mises_norm"])
    tags: list[str] = []
    seen = set()
    for tag in raw_tags:
        tag = tag[:64]
        if tag and tag not in seen:
            seen.add(tag)
            tags.append(tag)

    return wandb.init(
        project=project,
        entity=entity,
        group=group,
        tags=tags,
        notes=notes,
        mode=mode,
        job_type=job_type,
        name=f"{run_name_prefix}_{experiment_identity['run_slug']}_{ts}",
        config=resolved_cfg,
        dir=str(run_dir),
        reinit=True,
    )


def attach_source_artifact(wandb_run: Optional[Any], script_dir: Path, config_paths: list[Path]) -> None:
    if wandb_run is None or wandb is None:
        return

    artifact = wandb.Artifact(
        name="ffn_pipeline_source",
        type="pipeline_source",
        description="Config and pipeline source files for the FFN baseline",
    )
    files_to_attach = [
        script_dir / "sfem_data.py",
        script_dir / "sfem_eval.py",
        script_dir / "sfem_train.py",
        script_dir / "sfem_models_ffn.py",
        script_dir / "sfem_orchestrator_ffn.py",
    ] + [p for p in config_paths if p.exists()]

    for path in files_to_attach:
        if path.exists():
            artifact.add_file(str(path), name=path.name)

    try:
        wandb_run.log_artifact(artifact)
    except Exception as exc:
        print(f"[WARN] W&B artifact logging failed: {exc}")


def evaluate_all_splits(
    model: torch.nn.Module,
    loaders: Dict[str, Any],
    device: torch.device,
    cfg: Dict[str, Any],
    wandb_run: Optional[Any],
) -> Dict[str, Any]:
    eval_cfg = deep_get(cfg, ["eval"], {})
    huber_delta = float(eval_cfg.get("huber_delta", 0.5))
    max_batches = eval_cfg.get("max_batches", None)
    if max_batches is not None:
        max_batches = int(max_batches)

    split_results: Dict[str, Any] = {}
    requested_splits = eval_cfg.get("final_eval_splits", ["val", "report_holdout"])
    for split_name in requested_splits:
        if split_name not in loaders:
            continue

        print(f"[EVAL] ffn split={split_name}")
        result = evaluate_model_on_loader(
            model=model,
            loader=loaders[split_name],
            forward_adapter=lambda pred: ffn_forward_to_eval_dict(pred, cfg=cfg),
            device=device,
            huber_delta=huber_delta,
            max_batches=max_batches,
            model_forward_kwargs=None,
            val_score_weights={"von_mises": 1.0},
            active_targets=["von_mises"],
        )
        split_results[split_name] = result
        print_eval_summary(result, title=f"ffn/{split_name}")

        if wandb_run is not None:
            wandb_run.log(flatten_metrics_for_logging(result, prefix=split_name))

    return split_results


def main() -> None:
    script_dir = set_cwd_to_script_dir()
    base_config_path = script_dir / "sfem_config.yaml"
    ffn_config_path = script_dir / "sfem_config_ffn.yaml"

    base_cfg = load_yaml_optional(base_config_path)
    if not base_cfg:
        raise FileNotFoundError(f"Base config not found or empty: {base_config_path}")
    ffn_override = load_yaml_optional(ffn_config_path)
    cfg = deep_merge(base_cfg, ffn_override)

    seed = deep_get(cfg, ["runtime", "seed"], 42)
    if seed in {"none", "None"}:
        seed = None
    set_reproducibility(seed)

    device = choose_device(cfg)
    output_root = ensure_dir(deep_get(cfg, ["runtime", "output_root"], "./runs"))
    experiment_identity = resolve_experiment_identity(cfg)
    run_root = ensure_dir(output_root / experiment_identity["run_slug"])
    resolved_cfg = build_resolved_cfg(cfg)

    print(f"[INFO] cwd={Path.cwd()}")
    print(f"[INFO] script_dir={script_dir}")
    print(f"[INFO] base_config_path={base_config_path}")
    print(f"[INFO] ffn_config_path={ffn_config_path}")
    print(f"[INFO] output_root={output_root}")
    print(f"[INFO] device={device}")
    print("[INFO] Preparing data bundle for FFN baseline...")

    data_cfg = deep_get(cfg, ["data"], {})
    data_bundle = prepare_sfem_batches(
        cache_root=data_cfg.get("cache_root", "./sfem_cache"),
        batch_size=int(data_cfg.get("batch_size", 4)),
        num_workers=int(data_cfg.get("num_workers", 0)),
        pin_memory=bool(data_cfg.get("pin_memory", False)),
        shuffle_train=bool(data_cfg.get("shuffle_train", True)),
        gnn_batch_size=int(data_cfg.get("gnn_batch_size", data_cfg.get("batch_size", 4))),
        pinn_batch_size=int(data_cfg.get("ffn_batch_size", data_cfg.get("pinn_batch_size", data_cfg.get("batch_size", 4)))),
        gnn_num_workers=int(data_cfg.get("gnn_num_workers", data_cfg.get("num_workers", 0))),
        pinn_num_workers=int(data_cfg.get("ffn_num_workers", data_cfg.get("pinn_num_workers", data_cfg.get("num_workers", 0)))),
        gnn_pin_memory=bool(data_cfg.get("gnn_pin_memory", data_cfg.get("pin_memory", False))),
        pinn_pin_memory=bool(data_cfg.get("ffn_pin_memory", data_cfg.get("pinn_pin_memory", data_cfg.get("pin_memory", False)))),
        persistent_workers=bool(data_cfg.get("persistent_workers", False)),
        prefetch_factor=data_cfg.get("prefetch_factor", None),
        packet_aware_shuffle_train=bool(data_cfg.get("packet_aware_shuffle_train", True)),
        packet_cache_size=int(data_cfg.get("packet_cache_size", 4)),
        source_mode=str(data_cfg.get("source_mode", "cached_pt")),
    )
    if "normalization_stats" in data_bundle:
        resolved_cfg.setdefault("data", {})
        resolved_cfg["data"]["normalization_stats"] = copy.deepcopy(data_bundle["normalization_stats"])

    wandb_run = maybe_init_wandb_run(cfg, resolved_cfg, run_root)
    attach_source_artifact(wandb_run, script_dir, [base_config_path, ffn_config_path])
    maybe_log_target_stats(wandb_run, data_bundle)

    model = build_ffn_model(resolved_cfg).to(device)
    param_counts = model_parameter_count(model)
    print(f"[MODEL] ffn params total={param_counts['total']} trainable={param_counts['trainable']}")

    if wandb_run is not None:
        wandb_run.summary["model/parameter_count_total"] = param_counts["total"]
        wandb_run.summary["model/parameter_count_trainable"] = param_counts["trainable"]
        wandb_run.summary["device"] = str(device)

    optimizer = build_optimizer(model, resolved_cfg)
    scheduler = build_scheduler(optimizer, resolved_cfg)
    loaders = data_bundle["pinn"]["loaders"]
    checkpoint_dir = ensure_dir(run_root / "checkpoints")

    train_summary = train_model(
        model=model,
        train_loader=loaders["train"],
        val_loader=loaders["val"],
        optimizer=optimizer,
        loss_fn=ffn_loss,
        forward_adapter=lambda pred: ffn_forward_to_eval_dict(pred, cfg=resolved_cfg),
        device=device,
        cfg=resolved_cfg,
        scheduler=scheduler,
        wandb_run=wandb_run,
        run_name=experiment_identity["run_slug"],
        checkpoint_dir=checkpoint_dir,
        max_val_batches=deep_get(cfg, ["eval", "max_batches"], None),
    )

    maybe_load_best_state_in_memory(model, train_summary)
    eval_results = evaluate_all_splits(
        model=model,
        loaders=loaders,
        device=device,
        cfg=resolved_cfg,
        wandb_run=wandb_run,
    )

    attach_checkpoints_as_artifact(
        wandb_run,
        "ffn",
        RunArtifacts(
            best_checkpoint_path=train_summary.get("best_checkpoint_path", None),
            final_checkpoint_path=train_summary.get("final_checkpoint_path", None),
        ),
    )

    if wandb_run is not None:
        wandb_run.summary["final_status/model_name"] = "ffn"
        wandb_run.summary["final_status/stopped_due_to_timeout"] = bool(train_summary["stopped_due_to_timeout"])
        wandb_run.summary["final_status/stopped_early"] = bool(train_summary["stopped_early"])
        wandb_run.summary["final_status/best_val_score"] = train_summary["best_val_score"]
        wandb_run.summary["final_status/best_epoch"] = train_summary["best_epoch"]
        wandb_run.summary.update(summarize_eval_results_for_wandb(eval_results))
        wandb_run.finish()

    print("\n[DONE] FFN baseline finished.")
    print(
        f"  ffn: best_val_score={train_summary['best_val_score']} "
        f"best_epoch={train_summary['best_epoch']} "
        f"stopped_due_to_timeout={train_summary['stopped_due_to_timeout']} "
        f"stopped_early={train_summary['stopped_early']}"
    )


if __name__ == "__main__":
    main()
