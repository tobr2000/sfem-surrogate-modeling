from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

try:
    import yaml
except ImportError as exc:  # pragma: no cover - cluster environment guard
    raise RuntimeError("PyYAML is required for analyze_sfem_regression.py") from exc


SPLIT_ORDER = ("train", "val", "report_holdout", "test")
TARGETS = ("von_mises", "von_mises_norm")


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in {path}")
    return data


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except Exception:
        return None
    return out if math.isfinite(out) else None


def to_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def scalar_from_sample(value: Any, default: float = 0.0) -> float:
    arr = to_numpy(value).reshape(-1)
    if arr.size == 0:
        return default
    val = finite_float(arr[0])
    return default if val is None else val


def load_split_index(cache_root: Path, model_name: str, split_name: str) -> list[dict[str, Any]]:
    model_root = cache_root / model_name
    split_dir = model_root / split_name
    index_path = model_root / f"{split_name}_index.yaml"
    if not split_dir.exists() or not index_path.exists():
        return []
    sidecar = load_yaml(index_path)
    entries = sidecar.get("entries", [])
    if not isinstance(entries, list):
        raise ValueError(f"Expected list under entries in {index_path}")
    out = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid split entry in {index_path}: {entry!r}")
        out.append(
            {
                "packet_path": split_dir / str(entry["packet_file"]),
                "local_index": int(entry["local_index"]),
                "sample_path": str(entry.get("sample_path", "")),
            }
        )
    return out


def sample_path_numbers(sample_path: str) -> list[float]:
    stem = Path(sample_path).stem
    nums = [float(x) for x in re.findall(r"\d+", stem)]
    out = nums[:6]
    while len(out) < 6:
        out.append(0.0)
    return out


def summarize_array(prefix: str, arr: np.ndarray, features: dict[str, float]) -> None:
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        for name in ("mean", "std", "min", "max"):
            features[f"{prefix}_{name}"] = 0.0
        return
    features[f"{prefix}_mean"] = float(np.nanmean(flat))
    features[f"{prefix}_std"] = float(np.nanstd(flat))
    features[f"{prefix}_min"] = float(np.nanmin(flat))
    features[f"{prefix}_max"] = float(np.nanmax(flat))


def extract_features(sample: dict[str, Any]) -> dict[str, float]:
    features: dict[str, float] = {}
    sample_path = str(sample.get("sample_path", ""))
    for i, val in enumerate(sample_path_numbers(sample_path)):
        features[f"path_num_{i}"] = val

    load_idx = int(round(scalar_from_sample(sample.get("load_class_idx", 0), 0.0)))
    features["load_class_idx"] = float(load_idx)
    for i in range(3):
        features[f"load_class_{i}"] = 1.0 if load_idx == i else 0.0

    n_nodes = int(round(scalar_from_sample(sample.get("n_nodes", 0), 0.0)))
    if n_nodes <= 0 and "pos" in sample:
        n_nodes = int(to_numpy(sample["pos"]).shape[0])
    features["n_nodes"] = float(n_nodes)

    if "pos" in sample:
        pos = np.asarray(to_numpy(sample["pos"]), dtype=np.float64)
        if pos.ndim == 2 and pos.shape[1] >= 3:
            mins = np.nanmin(pos[:, :3], axis=0)
            maxs = np.nanmax(pos[:, :3], axis=0)
            means = np.nanmean(pos[:, :3], axis=0)
            stds = np.nanstd(pos[:, :3], axis=0)
            for axis, name in enumerate(("x", "y", "z")):
                features[f"pos_{name}_min"] = float(mins[axis])
                features[f"pos_{name}_max"] = float(maxs[axis])
                features[f"pos_{name}_extent"] = float(maxs[axis] - mins[axis])
                features[f"pos_{name}_mean"] = float(means[axis])
                features[f"pos_{name}_std"] = float(stds[axis])

    for key in ("x", "sdf", "boundary_distance", "fixed_facet_any", "boundary_node_mask"):
        if key in sample:
            summarize_array(key, to_numpy(sample[key]), features)

    return features


def extract_node_features(sample: dict[str, Any], global_features: dict[str, float]) -> tuple[np.ndarray, list[str]]:
    node_blocks: list[np.ndarray] = []
    names: list[str] = []

    n_nodes = int(round(float(global_features.get("n_nodes", 0.0))))
    if n_nodes <= 0:
        for key in ("pos", "x", "von_mises"):
            if key in sample:
                n_nodes = int(to_numpy(sample[key]).shape[0])
                break
    if n_nodes <= 0:
        raise ValueError("Could not infer n_nodes for SFEM sample")

    for key in ("pos", "x"):
        if key in sample:
            arr = np.asarray(to_numpy(sample[key]), dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if arr.shape[0] == n_nodes:
                for col_i in range(arr.shape[1]):
                    node_blocks.append(arr[:, col_i : col_i + 1])
                    names.append(f"{key}_{col_i}")

    for key in ("sdf", "boundary_distance", "fixed_facet_any", "boundary_node_mask", "boundary_or_fixed_mask"):
        if key in sample:
            arr = np.asarray(to_numpy(sample[key]), dtype=np.float64)
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            if arr.shape[0] == n_nodes:
                node_blocks.append(arr[:, :1])
                names.append(key)

    for name in sorted(global_features):
        value = float(global_features[name])
        node_blocks.append(np.full((n_nodes, 1), value, dtype=np.float64))
        names.append(f"global_{name}")

    return np.concatenate(node_blocks, axis=1), names


def load_split_arrays(
    cache_root: Path,
    split_name: str,
    model_name: str,
    max_samples: int,
    seed: int,
) -> dict[str, Any] | None:
    refs = load_split_index(cache_root, model_name, split_name)
    if not refs:
        return None
    rng = np.random.default_rng(seed)
    chosen = np.arange(len(refs))
    if max_samples and len(chosen) > max_samples:
        chosen = rng.choice(chosen, size=max_samples, replace=False)
        chosen.sort()
    chosen_set = set(int(i) for i in chosen.tolist())

    packet_cache: dict[Path, list[dict[str, Any]]] = {}
    feature_rows: list[dict[str, float]] = []
    node_features: list[np.ndarray] = []
    node_feature_names: list[str] | None = None
    targets: dict[str, list[np.ndarray]] = {name: [] for name in TARGETS}
    sample_paths: list[str] = []
    n_nodes_seen: list[int] = []

    for ref_i, ref in enumerate(refs):
        if ref_i not in chosen_set:
            continue
        packet_path = Path(ref["packet_path"])
        if packet_path not in packet_cache:
            packet_obj = torch.load(packet_path, map_location="cpu", weights_only=False)
            samples = packet_obj.get("samples") if isinstance(packet_obj, dict) else None
            if not isinstance(samples, list):
                raise ValueError(f"Packet missing samples list: {packet_path}")
            packet_cache[packet_path] = samples
        sample = packet_cache[packet_path][int(ref["local_index"])]
        global_features = extract_features(sample)
        feature_rows.append(global_features)
        nf, nf_names = extract_node_features(sample, global_features)
        if node_feature_names is None:
            node_feature_names = nf_names
        elif node_feature_names != nf_names:
            raise ValueError("Node feature schema changed across SFEM samples")
        node_features.append(nf)
        sample_paths.append(str(sample.get("sample_path", ref["sample_path"])))
        for target_name in TARGETS:
            if target_name not in sample:
                raise KeyError(f"Sample missing {target_name}: {sample_paths[-1]}")
            y = np.asarray(to_numpy(sample[target_name]), dtype=np.float32).reshape(-1)
            targets[target_name].append(y)
            if target_name == TARGETS[0]:
                n_nodes_seen.append(int(y.shape[0]))

    return {
        "split": split_name,
        "feature_rows": feature_rows,
        "node_features": node_features,
        "node_feature_names": node_feature_names or [],
        "targets": targets,
        "sample_paths": sample_paths,
        "n": len(feature_rows),
        "n_nodes_min": int(min(n_nodes_seen)) if n_nodes_seen else 0,
        "n_nodes_max": int(max(n_nodes_seen)) if n_nodes_seen else 0,
        "n_nodes_total": int(sum(n_nodes_seen)),
    }


def stack_nodes(payload: dict[str, Any], target_name: str) -> tuple[np.ndarray, np.ndarray, list[int]]:
    x_parts = payload["node_features"]
    y_parts = payload["targets"][target_name]
    return np.concatenate(x_parts, axis=0), np.concatenate(y_parts, axis=0).reshape(-1, 1), [len(y) for y in y_parts]


def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ss_res = np.sum((yt - yp) ** 2)
    ss_tot = np.sum((yt - np.mean(yt)) ** 2)
    if ss_tot <= 1e-12:
        return float("nan")
    return float(1.0 - ss_res / ss_tot)


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def maxae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.max(np.abs(y_true - y_pred)))


def nrmse(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-12) -> float:
    denom = float(np.nanmax(y_true) - np.nanmin(y_true))
    if abs(denom) < eps:
        denom = float(np.nanstd(y_true))
    if abs(denom) < eps:
        denom = 1.0
    return rmse(y_true, y_pred) / denom


def per_sample_r2_flat(y_true: np.ndarray, y_pred: np.ndarray, lengths: list[int]) -> np.ndarray:
    out = np.full(len(lengths), np.nan, dtype=np.float64)
    offset = 0
    for i, length in enumerate(lengths):
        yt = y_true[offset : offset + length].reshape(-1)
        yp = y_pred[offset : offset + length].reshape(-1)
        offset += length
        ss_res = np.sum((yt - yp) ** 2)
        ss_tot = np.sum((yt - np.mean(yt)) ** 2)
        if ss_tot > 1e-12:
            out[i] = 1.0 - ss_res / ss_tot
    return out


def metrics(y_true: np.ndarray, y_pred: np.ndarray, lengths: list[int]) -> dict[str, Any]:
    sample_r2 = per_sample_r2_flat(y_true, y_pred, lengths)
    return {
        "r2": r2_score(y_true.reshape(-1), y_pred.reshape(-1)),
        "nrmse": nrmse(y_true, y_pred),
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "maxae": maxae(y_true, y_pred),
        "sample_r2_p10": float(np.nanquantile(sample_r2, 0.10)),
        "sample_r2_p50": float(np.nanquantile(sample_r2, 0.50)),
        "sample_r2_p90": float(np.nanquantile(sample_r2, 0.90)),
        "n_samples": int(len(lengths)),
        "n_nodes": int(y_true.shape[0]),
    }


def ridge_predict(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, alpha: float) -> np.ndarray:
    x_mean = np.mean(x_train, axis=0, keepdims=True)
    x_std = np.std(x_train, axis=0, keepdims=True)
    x_std[x_std < 1e-8] = 1.0
    xs = (x_train - x_mean) / x_std
    xt = (x_test - x_mean) / x_std
    y_mean = np.mean(y_train, axis=0, keepdims=True)
    yc = y_train - y_mean
    reg = alpha * np.eye(xs.shape[1], dtype=np.float64)
    coef = np.linalg.solve(xs.T @ xs + reg, xs.T @ yc)
    return xt @ coef + y_mean


def feature_set_indices(feature_names: list[str]) -> dict[str, np.ndarray]:
    load_idx = [i for i, name in enumerate(feature_names) if "load_class" in name]
    geometry_idx = [
        i
        for i, name in enumerate(feature_names)
        if name.startswith("pos_")
        or name.startswith("x_")
        or name in {"sdf", "boundary_distance", "fixed_facet_any", "boundary_node_mask", "boundary_or_fixed_mask"}
    ]
    return {
        "node_and_global_features_all": np.arange(len(feature_names), dtype=int),
        "load_only": np.asarray(load_idx, dtype=int),
        "node_geometry_only": np.asarray(geometry_idx, dtype=int),
    }


def choose_node_rows(n_rows: int, max_rows: int, seed: int) -> np.ndarray:
    rows = np.arange(n_rows)
    if max_rows and n_rows > max_rows:
        rng = np.random.default_rng(seed)
        rows = rng.choice(rows, size=max_rows, replace=False)
        rows.sort()
    return rows


def flatten_results(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for split_name, split_payload in results.get("baselines", {}).items():
        for target_name, target_payload in split_payload.items():
            for baseline_name, payload in target_payload.items():
                row = {
                    "split": split_name,
                    "target": target_name,
                    "baseline": baseline_name,
                }
                for key, value in payload.items():
                    if isinstance(value, (str, int, float)) or value is None:
                        row[key] = value
                rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Regression baselines for cached SFEM packet data.")
    parser.add_argument("--cache-root", type=Path, default=Path("sfem_cache"))
    parser.add_argument("--out-dir", type=Path, default=Path("sfem_regression_report"))
    parser.add_argument("--model-cache", choices=["gnn", "pinn"], default="gnn")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-eval-samples", type=int, default=0)
    parser.add_argument("--max-train-nodes", type=int, default=750000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ridge-alpha", type=float, nargs="*", default=[1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0])
    args = parser.parse_args()

    cache_root = args.cache_root.expanduser().resolve()
    split_payloads: dict[str, dict[str, Any]] = {}
    for split_name in SPLIT_ORDER:
        max_samples = args.max_train_samples if split_name == "train" else args.max_eval_samples
        payload = load_split_arrays(
            cache_root=cache_root,
            split_name=split_name,
            model_name=args.model_cache,
            max_samples=max_samples,
            seed=args.seed,
        )
        if payload is not None:
            split_payloads[split_name] = payload

    if "train" not in split_payloads:
        raise RuntimeError(f"No train split found under {cache_root}")

    feature_names = split_payloads["train"]["node_feature_names"]
    feature_sets = feature_set_indices(feature_names)

    results: dict[str, Any] = {
        "cache_root": str(cache_root),
        "model_cache": args.model_cache,
        "feature_names": feature_names,
        "splits": {
            name: {
                "n": payload["n"],
                "n_nodes_min": payload["n_nodes_min"],
                "n_nodes_max": payload["n_nodes_max"],
                "n_nodes_total": payload["n_nodes_total"],
            }
            for name, payload in split_payloads.items()
        },
        "baselines": {},
    }

    train_node_cache: dict[str, tuple[np.ndarray, np.ndarray, list[int]]] = {}
    for split_name, payload in split_payloads.items():
        if split_name == "train":
            continue
        results["baselines"][split_name] = {}
        for target_name in TARGETS:
            if target_name not in train_node_cache:
                train_node_cache[target_name] = stack_nodes(split_payloads["train"], target_name)
            x_train_all, y_train_all, _ = train_node_cache[target_name]
            x_test_all, y_test, test_lengths = stack_nodes(payload, target_name)
            train_rows = choose_node_rows(y_train_all.shape[0], args.max_train_nodes, args.seed)
            y_train = y_train_all[train_rows]
            mean_pred = np.full_like(y_test, float(np.mean(y_train)))
            target_results: dict[str, Any] = {
                f"mean_{target_name}_scalar": metrics(y_test, mean_pred, test_lengths),
            }
            for feature_set_name, feature_idx in feature_sets.items():
                if feature_idx.size == 0:
                    continue
                x_train = x_train_all[train_rows][:, feature_idx]
                x_test = x_test_all[:, feature_idx]
                candidates = []
                for alpha in args.ridge_alpha:
                    pred = ridge_predict(x_train, y_train, x_test, alpha=float(alpha))
                    candidate = metrics(y_test, pred, test_lengths)
                    candidate["alpha"] = float(alpha)
                    candidates.append(candidate)
                best = max(candidates, key=lambda item: item["r2"] if math.isfinite(item["r2"]) else -1e30)
                target_results[f"ridge_{feature_set_name}"] = best
            results["baselines"][split_name][target_name] = target_results

    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.out_dir / "sfem_regression_baselines.json", results)
    write_csv(args.out_dir / "sfem_regression_baselines_long.csv", flatten_results(results))
    print(json.dumps({k: v for k, v in results.items() if k not in {"feature_names", "baselines"}}, indent=2))
    print(f"[OK] wrote SFEM regression baselines to {args.out_dir}")


if __name__ == "__main__":
    main()
