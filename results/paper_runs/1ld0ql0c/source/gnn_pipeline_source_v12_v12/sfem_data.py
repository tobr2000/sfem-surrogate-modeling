#!/usr/bin/env python3
"""
data.py

SFEM augmented-data loader and batch preparation for:
- GNN / GNO
- PINN

Key points
----------
- Switches working directory to the directory of this script at startup.
- Uses augmented loose H5 files:
    ./sfem_dataset_augmented/train/*.h5
    ./sfem_dataset_augmented/val/*.h5
- Splits augmented train into:
    train / test / val = 60 / 20 / 20
- Keeps augmented val as:
    report_holdout
- Provides:
    - importable function: prepare_sfem_batches(...)
    - executable main() for standalone testing
- Creates no permanent files.
- Includes consistency checks.
- Times preparation so you can judge whether rebuilding each run is acceptable.

Important design choices
------------------------
1. GNN/GNO data:
   Node features:
     [Vertices(3), BoundaryDistance(1), Normals(3), Fixed_Facet(2), LoadClassOneHot(3)] => 12 dims
   Edge features:
     [relative_position(3), boundary_distance_pair(2), normals_pair(6)] => 11 dims

2. PINN data:
   Keeps explicit physics fields in dict form:
     pos, u, stress_tensor, von_mises, fixed_facet, normals, boundary_distance, boundary_node_mask,
     load_class_idx, load_class_onehot, edge_index, cell_faces, facets, batch, ptr

3. Boundary interpretation:
   Fixed_Facet[:, 0:2] is kept exactly as provided.
   We do not collapse it into one semantic until the model side.

4. Report holdout:
   The augmented original val split is NOT used for train/val/test experimentation.
"""

from __future__ import annotations

import os
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

try:
    from torch_geometric.data import Data, Batch
    from torch_geometric.loader import DataLoader as PyGDataLoader
except Exception as exc:
    raise RuntimeError(
        "torch_geometric is required for the GNN/GNO batching path."
    ) from exc


LOAD_CLASS_MAP: Dict[str, int] = {
    "small_Load": 0,
    "medium_Load": 1,
    "large_Load": 2,
}
INV_LOAD_CLASS_MAP = {v: k for k, v in LOAD_CLASS_MAP.items()}

EXPECTED_KEYS_AUGMENTED = (
    "BoundaryDistance",
    "BoundaryNodeMask",
    "Cell_Faces",
    "Facets",
    "Fixed_Facet",
    "Load_Class",
    "Normals",
    "StressTensor",
    "Vertices",
    "VonMises",
    "u",
)


def load_yaml_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    import yaml
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise SFEMDataError(f"Expected YAML mapping in {path}, got {type(obj)}")
    return obj


class SFEMDataError(RuntimeError):
    pass


@dataclass
class SplitSummary:
    name: str
    count: int


def set_cwd_to_script_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)
    return script_dir


def decode_load_class(raw_obj: np.ndarray) -> str:
    arr = np.asarray(raw_obj)
    if arr.shape == ():
        value = arr.item()
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    flat = arr.reshape(-1)
    if flat.size == 1:
        value = flat[0]
        return value.decode("utf-8") if isinstance(value, bytes) else str(value)

    if arr.dtype.kind in {"S", "U"}:
        return "".join(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in flat).strip()

    return str(flat[0])


def one_hot_load_class(load_class_idx: int) -> np.ndarray:
    out = np.zeros((3,), dtype=np.float32)
    out[load_class_idx] = 1.0
    return out


def ensure_expected_keys(keys: Sequence[str], sample_name: str) -> None:
    got = tuple(sorted(keys))
    exp = tuple(sorted(EXPECTED_KEYS_AUGMENTED))
    if got != exp:
        raise SFEMDataError(
            f"{sample_name}: unexpected augmented root keys.\n"
            f"expected={exp}\n"
            f"got={got}"
        )


def validate_index_array(arr: np.ndarray, n_nodes: int, width: int, name: str, sample_name: str) -> None:
    if arr.ndim != 2 or arr.shape[1] != width:
        raise SFEMDataError(f"{sample_name}: {name} must have shape (M, {width}), got {arr.shape}")
    if arr.size == 0:
        return
    if arr.min() < 0 or arr.max() >= n_nodes:
        raise SFEMDataError(
            f"{sample_name}: {name} index out of range [0, {n_nodes - 1}], "
            f"got min={int(arr.min())} max={int(arr.max())}"
        )


def validate_augmented_sample_dict(sample: Dict[str, np.ndarray], sample_name: str) -> None:
    ensure_expected_keys(sample.keys(), sample_name)

    pos = np.asarray(sample["Vertices"])
    u = np.asarray(sample["u"])
    stress = np.asarray(sample["StressTensor"])
    vm = np.asarray(sample["VonMises"])
    fixed = np.asarray(sample["Fixed_Facet"])
    normals = np.asarray(sample["Normals"])
    boundary_distance = np.asarray(sample["BoundaryDistance"])
    boundary_mask = np.asarray(sample["BoundaryNodeMask"])
    cell_faces = np.asarray(sample["Cell_Faces"])
    facets = np.asarray(sample["Facets"])
    load_class = decode_load_class(sample["Load_Class"])

    n = pos.shape[0]

    if pos.ndim != 2 or pos.shape[1] != 3:
        raise SFEMDataError(f"{sample_name}: Vertices must have shape (N, 3), got {pos.shape}")
    if u.shape != (n, 3):
        raise SFEMDataError(f"{sample_name}: u must have shape ({n}, 3), got {u.shape}")
    if stress.shape != (n, 3, 3):
        raise SFEMDataError(f"{sample_name}: StressTensor must have shape ({n}, 3, 3), got {stress.shape}")
    if vm.shape != (n, 1):
        raise SFEMDataError(f"{sample_name}: VonMises must have shape ({n}, 1), got {vm.shape}")
    if fixed.shape != (n, 2):
        raise SFEMDataError(f"{sample_name}: Fixed_Facet must have shape ({n}, 2), got {fixed.shape}")
    if normals.shape != (n, 3):
        raise SFEMDataError(f"{sample_name}: Normals must have shape ({n}, 3), got {normals.shape}")
    if boundary_distance.shape != (n, 1):
        raise SFEMDataError(
            f"{sample_name}: BoundaryDistance must have shape ({n}, 1), got {boundary_distance.shape}"
        )
    if boundary_mask.shape != (n, 1):
        raise SFEMDataError(
            f"{sample_name}: BoundaryNodeMask must have shape ({n}, 1), got {boundary_mask.shape}"
        )

    validate_index_array(cell_faces, n, 3, "Cell_Faces", sample_name)
    validate_index_array(facets, n, 4, "Facets", sample_name)

    for key in ("Vertices", "u", "StressTensor", "VonMises", "Fixed_Facet", "Normals", "BoundaryDistance", "BoundaryNodeMask"):
        arr = np.asarray(sample[key])
        if not np.isfinite(arr).all():
            raise SFEMDataError(f"{sample_name}: {key} contains non-finite values")

    if load_class not in LOAD_CLASS_MAP:
        raise SFEMDataError(f"{sample_name}: unexpected Load_Class={load_class!r}")

    tri_nodes = np.unique(cell_faces.reshape(-1))
    if tri_nodes.size > 0:
        max_boundary_dist = float(np.max(np.abs(boundary_distance[tri_nodes, 0])))
        if max_boundary_dist > 1e-5:
            raise SFEMDataError(
                f"{sample_name}: boundary nodes should have ~0 BoundaryDistance, got max abs {max_boundary_dist:.6e}"
            )
        if not np.all(boundary_mask[tri_nodes, 0] == 1.0):
            raise SFEMDataError(f"{sample_name}: boundary nodes are not all marked in BoundaryNodeMask")


def load_h5_sample(path: Path, verify: bool = True) -> Dict[str, np.ndarray]:
    with h5py.File(path, "r") as h5f:
        sample = {key: h5f[key][()] for key in h5f.keys()}

    if verify:
        validate_augmented_sample_dict(sample, str(path))

    return sample


def make_undirected_edge_index_from_triangles(triangles: np.ndarray, n_nodes: int) -> np.ndarray:
    tri = np.asarray(triangles, dtype=np.int64)
    if tri.size == 0:
        return np.zeros((2, 0), dtype=np.int64)

    pairs = np.concatenate(
        [
            tri[:, [0, 1]],
            tri[:, [1, 2]],
            tri[:, [2, 0]],
        ],
        axis=0,
    )
    rev = pairs[:, [1, 0]]
    all_pairs = np.concatenate([pairs, rev], axis=0)

    all_pairs = all_pairs[all_pairs[:, 0] != all_pairs[:, 1]]
    if all_pairs.size == 0:
        return np.zeros((2, 0), dtype=np.int64)

    order = np.lexsort((all_pairs[:, 1], all_pairs[:, 0]))
    all_pairs = all_pairs[order]
    unique_pairs = np.unique(all_pairs, axis=0)

    if unique_pairs.min() < 0 or unique_pairs.max() >= n_nodes:
        raise SFEMDataError(
            f"edge construction produced out-of-range node ids for n_nodes={n_nodes}"
        )

    return unique_pairs.T.astype(np.int64, copy=False)


def make_gnn_edge_attr(
    pos: np.ndarray,
    boundary_distance: np.ndarray,
    normals: np.ndarray,
    edge_index: np.ndarray,
) -> np.ndarray:
    if edge_index.shape[1] == 0:
        return np.zeros((0, 11), dtype=np.float32)

    src = edge_index[0]
    dst = edge_index[1]

    rel_pos = pos[dst] - pos[src]
    dist_pair = np.concatenate(
        [boundary_distance[src], boundary_distance[dst]],
        axis=1,
    )
    normal_pair = np.concatenate(
        [normals[src], normals[dst]],
        axis=1,
    )

    edge_attr = np.concatenate([rel_pos, dist_pair, normal_pair], axis=1).astype(np.float32, copy=False)
    if edge_attr.shape[1] != 11:
        raise SFEMDataError(f"Expected GNN edge_attr dim 11, got {edge_attr.shape}")
    return edge_attr

def derive_fixed_facet_any(fixed_facet: np.ndarray) -> np.ndarray:
    fixed = np.asarray(fixed_facet, dtype=np.float32)
    if fixed.ndim != 2 or fixed.shape[1] != 2:
        raise SFEMDataError(f"Fixed_Facet must have shape (N, 2), got {fixed.shape}")
    return (np.any(fixed != 0.0, axis=1, keepdims=True)).astype(np.float32, copy=False)


def derive_boundary_or_fixed_mask(
    boundary_node_mask: np.ndarray,
    fixed_facet: np.ndarray,
) -> np.ndarray:
    boundary = np.asarray(boundary_node_mask, dtype=np.float32)
    if boundary.ndim != 2 or boundary.shape[1] != 1:
        raise SFEMDataError(
            f"BoundaryNodeMask must have shape (N, 1), got {boundary.shape}"
        )
    fixed_any = derive_fixed_facet_any(fixed_facet)
    return np.maximum(boundary, fixed_any).astype(np.float32, copy=False)


def _as_numpy_array(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _extract_target_arrays_from_item(item: Any) -> Dict[str, np.ndarray]:
    if isinstance(item, Data):
        u = _as_numpy_array(item.u)
        stress_flat = _as_numpy_array(item.stress_flat)
        von_mises = _as_numpy_array(item.von_mises)
    elif isinstance(item, dict):
        u = _as_numpy_array(item["u"])
        stress_flat = _as_numpy_array(item["stress_flat"])
        von_mises = _as_numpy_array(item["von_mises"])
    else:
        raise SFEMDataError(f"Unsupported dataset item type for stats: {type(item)}")

    return {
        "u": u.astype(np.float64, copy=False),
        "stress_flat": stress_flat.astype(np.float64, copy=False),
        "von_mises": von_mises.astype(np.float64, copy=False),
    }

def _safe_positive_epsilon(arr: np.ndarray, min_eps: float = 1e-12) -> float:
    arr = np.asarray(arr, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return float(min_eps)

    positive = finite[finite > 0.0]
    if positive.size == 0:
        return float(min_eps)

    eps = float(np.min(positive)) * 0.5
    return float(max(eps, min_eps))


def log_transform_target(arr: np.ndarray, eps: float) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if eps <= 0.0:
        raise SFEMDataError(f"log transform eps must be > 0, got {eps}")
    return np.log(arr + eps)


def inverse_log_transform_target(arr_log: np.ndarray, eps: float) -> np.ndarray:
    arr_log = np.asarray(arr_log, dtype=np.float64)
    if eps <= 0.0:
        raise SFEMDataError(f"inverse log transform eps must be > 0, got {eps}")
    return np.exp(arr_log) - eps


def gaussian_normalize_target(
    arr: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    min_std: float = 1e-12,
) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    std_safe = np.maximum(std, min_std)
    return (arr - mean) / std_safe


def gaussian_denormalize_target(
    arr_norm: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    arr_norm = np.asarray(arr_norm, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    std = np.asarray(std, dtype=np.float64)
    return arr_norm * std + mean


def apply_log_then_gaussian(
    arr: np.ndarray,
    eps: float,
    mean: np.ndarray,
    std: np.ndarray,
    min_std: float = 1e-12,
) -> np.ndarray:
    arr_log = log_transform_target(arr, eps=eps)
    return gaussian_normalize_target(arr_log, mean=mean, std=std, min_std=min_std)


def invert_log_then_gaussian(
    arr_norm: np.ndarray,
    eps: float,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    arr_log = gaussian_denormalize_target(arr_norm, mean=mean, std=std)
    return inverse_log_transform_target(arr_log, eps=eps)

def compute_dataset_target_stats(
    dataset: Dataset,
    max_samples: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    n_items = len(dataset)
    if n_items == 0:
        raise SFEMDataError("Cannot compute target stats on an empty dataset")

    if max_samples is not None:
        n_items = min(n_items, int(max_samples))

    sums: Dict[str, Optional[np.ndarray]] = {"u": None, "stress_flat": None, "von_mises": None}
    sq_sums: Dict[str, Optional[np.ndarray]] = {"u": None, "stress_flat": None, "von_mises": None}
    counts: Dict[str, int] = {"u": 0, "stress_flat": 0, "von_mises": 0}

    for idx in range(n_items):
        arrays = _extract_target_arrays_from_item(dataset[idx])
        for key, arr in arrays.items():
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)

            if sums[key] is None:
                sums[key] = arr.sum(axis=0)
                sq_sums[key] = np.square(arr).sum(axis=0)
            else:
                sums[key] += arr.sum(axis=0)
                sq_sums[key] += np.square(arr).sum(axis=0)

            counts[key] += int(arr.shape[0])

    out: Dict[str, Dict[str, Any]] = {}
    for key in ("u", "stress_flat", "von_mises"):
        if sums[key] is None or sq_sums[key] is None or counts[key] == 0:
            raise SFEMDataError(f"Failed to compute stats for target={key}")

        mean = sums[key] / counts[key]
        var = np.maximum((sq_sums[key] / counts[key]) - np.square(mean), 0.0)
        std = np.sqrt(var)

        out[key] = {
            "count": counts[key],
            "mean": mean.astype(np.float32).tolist(),
            "std": std.astype(np.float32).tolist(),
        }

    return out

def compute_log_gaussian_target_stats(
    dataset: Dataset,
    target_keys: Sequence[str] = ("von_mises",),
    max_samples: Optional[int] = None,
) -> Dict[str, Dict[str, Any]]:
    n_items = len(dataset)
    if n_items == 0:
        raise SFEMDataError("Cannot compute normalization stats on an empty dataset")

    if max_samples is not None:
        n_items = min(n_items, int(max_samples))

    collected: Dict[str, List[np.ndarray]] = {key: [] for key in target_keys}

    for idx in range(n_items):
        arrays = _extract_target_arrays_from_item(dataset[idx])
        for key in target_keys:
            if key not in arrays:
                raise SFEMDataError(f"Target key {key!r} not available for normalization stats")
            arr = arrays[key]
            if arr.ndim == 1:
                arr = arr.reshape(-1, 1)
            collected[key].append(arr.astype(np.float64, copy=False))

    out: Dict[str, Dict[str, Any]] = {}
    for key in target_keys:
        full = np.concatenate(collected[key], axis=0)
        eps = _safe_positive_epsilon(full)
        full_log = log_transform_target(full, eps=eps)

        mean = full_log.mean(axis=0)
        std = full_log.std(axis=0)
        std = np.maximum(std, 1e-12)

        out[key] = {
            "count": int(full.shape[0]),
            "transform": "log_then_gaussian",
            "eps": float(eps),
            "log_mean": mean.astype(np.float32).tolist(),
            "log_std": std.astype(np.float32).tolist(),
        }

    return out

def attach_normalized_targets(
    fields: Dict[str, Any],
    normalization_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    if normalization_stats is None:
        return fields

    out = dict(fields)

    if "von_mises" in normalization_stats:
        vm_stats = normalization_stats["von_mises"]
        if vm_stats.get("transform") != "log_then_gaussian":
            raise SFEMDataError("von_mises normalization_stats must use transform='log_then_gaussian'")

        vm_norm = apply_log_then_gaussian(
            out["von_mises"],
            eps=float(vm_stats["eps"]),
            mean=np.asarray(vm_stats["log_mean"], dtype=np.float64),
            std=np.asarray(vm_stats["log_std"], dtype=np.float64),
        ).astype(np.float32, copy=False)

        out["von_mises_norm"] = vm_norm

    if "stress_flat" in normalization_stats:
        s_stats = normalization_stats["stress_flat"]
        if s_stats.get("transform") != "log_then_gaussian":
            raise SFEMDataError("stress_flat normalization_stats must use transform='log_then_gaussian'")

        # Stress tensor components can be negative. We must not blindly log-transform stress_flat.
        # So for now we only allow log+Gaussian on stress_flat if all values are strictly positive.
        stress_flat = np.asarray(out["stress_flat"], dtype=np.float64)
        if np.any(stress_flat <= 0.0):
            out["stress_flat_norm"] = stress_flat.astype(np.float32, copy=False)
            out["stress_flat_norm_note"] = "raw_copy_due_to_nonpositive_values"
        else:
            stress_flat_norm = apply_log_then_gaussian(
                stress_flat,
                eps=float(s_stats["eps"]),
                mean=np.asarray(s_stats["log_mean"], dtype=np.float64),
                std=np.asarray(s_stats["log_std"], dtype=np.float64),
            ).astype(np.float32, copy=False)
            out["stress_flat_norm"] = stress_flat_norm

    return out

def sample_to_common_fields(
    sample: Dict[str, np.ndarray],
    sample_path: Path,
    normalization_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    pos = np.asarray(sample["Vertices"], dtype=np.float32)
    u = np.asarray(sample["u"], dtype=np.float32)
    stress = np.asarray(sample["StressTensor"], dtype=np.float32)
    von_mises = np.asarray(sample["VonMises"], dtype=np.float32)
    fixed_facet = np.asarray(sample["Fixed_Facet"], dtype=np.float32)
    normals = np.asarray(sample["Normals"], dtype=np.float32)
    boundary_distance = np.asarray(sample["BoundaryDistance"], dtype=np.float32)
    boundary_node_mask = np.asarray(sample["BoundaryNodeMask"], dtype=np.float32)
    cell_faces = np.asarray(sample["Cell_Faces"], dtype=np.int64)
    facets = np.asarray(sample["Facets"], dtype=np.int64)

    load_class = decode_load_class(sample["Load_Class"])
    load_class_idx = LOAD_CLASS_MAP[load_class]
    load_class_oh = one_hot_load_class(load_class_idx)

    n = pos.shape[0]
    load_class_nodes = np.repeat(load_class_oh[None, :], repeats=n, axis=0).astype(np.float32, copy=False)

    fixed_facet_any = derive_fixed_facet_any(fixed_facet)
    boundary_or_fixed_mask = derive_boundary_or_fixed_mask(boundary_node_mask, fixed_facet)

    node_x = np.concatenate(
        [
            pos,
            boundary_distance,
            normals,
            fixed_facet,
            load_class_nodes,
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    if node_x.shape[1] != 12:
        raise SFEMDataError(f"Expected GNN node feature dim 12, got {node_x.shape}")

    edge_index = make_undirected_edge_index_from_triangles(cell_faces, n)
    edge_attr = make_gnn_edge_attr(pos, boundary_distance, normals, edge_index)
    stress_flat = stress.reshape(n, 9).astype(np.float32, copy=False)

    fields = {
        "sample_path": str(sample_path),
        "n_nodes": n,
        "load_class": load_class,
        "load_class_idx": np.int64(load_class_idx),
        "load_class_onehot": load_class_oh.astype(np.float32, copy=False),
        "pos": pos,
        "u": u,
        "stress_tensor": stress,
        "stress_flat": stress_flat,
        "von_mises": von_mises,
        "fixed_facet": fixed_facet,
        "fixed_facet_any": fixed_facet_any,
        "normals": normals,
        "boundary_distance": boundary_distance,
        "boundary_node_mask": boundary_node_mask,
        "boundary_or_fixed_mask": boundary_or_fixed_mask,
        "cell_faces": cell_faces,
        "facets": facets,
        "x": node_x,
        "edge_index": edge_index,
        "edge_attr": edge_attr,
    }

    fields = attach_normalized_targets(fields, normalization_stats=normalization_stats)
    return fields


def common_fields_to_pyg_data(fields: Dict[str, Any]) -> Data:
    payload = dict(
        x=torch.from_numpy(fields["x"]),
        pos=torch.from_numpy(fields["pos"]),
        edge_index=torch.from_numpy(fields["edge_index"]),
        edge_attr=torch.from_numpy(fields["edge_attr"]),
        u=torch.from_numpy(fields["u"]),
        stress_tensor=torch.from_numpy(fields["stress_tensor"]),
        stress_flat=torch.from_numpy(fields["stress_flat"]),
        von_mises=torch.from_numpy(fields["von_mises"]),
        fixed_facet=torch.from_numpy(fields["fixed_facet"]),
        fixed_facet_any=torch.from_numpy(fields["fixed_facet_any"]),
        normals=torch.from_numpy(fields["normals"]),
        boundary_distance=torch.from_numpy(fields["boundary_distance"]),
        boundary_node_mask=torch.from_numpy(fields["boundary_node_mask"]),
        boundary_or_fixed_mask=torch.from_numpy(fields["boundary_or_fixed_mask"]),
        cell_faces=torch.from_numpy(fields["cell_faces"]),
        facets=torch.from_numpy(fields["facets"]),
        load_class_idx=torch.tensor([int(fields["load_class_idx"])], dtype=torch.long),
        load_class_onehot=torch.from_numpy(fields["load_class_onehot"]).view(1, 3),
        sample_path=fields["sample_path"],
    )

    if "von_mises_norm" in fields:
        payload["von_mises_norm"] = torch.from_numpy(fields["von_mises_norm"])

    if "stress_flat_norm" in fields and isinstance(fields["stress_flat_norm"], np.ndarray):
        payload["stress_flat_norm"] = torch.from_numpy(fields["stress_flat_norm"])

    return Data(**payload)


class AugmentedSFEMDataset(Dataset):
    def __init__(self, paths: Sequence[Path], mode: str, verify_on_load: bool = False) -> None:
        if mode not in {"gnn", "pinn"}:
            raise ValueError(f"Unsupported mode={mode!r}")
        self.paths = [Path(p) for p in paths]
        self.mode = mode
        self.verify_on_load = verify_on_load

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Any:
        path = self.paths[idx]
        sample = load_h5_sample(path, verify=self.verify_on_load)
        fields = sample_to_common_fields(sample, path)
        if self.mode == "gnn":
            return common_fields_to_pyg_data(fields)
        return fields

class CachedGNNPTDataset(Dataset):
    def __init__(
        self,
        paths: Sequence[Path],
        normalization_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.normalization_stats = normalization_stats

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Data:
        path = self.paths[idx]
        obj = load_cached_pt_sample(path, normalization_stats=self.normalization_stats)

        payload = dict(
            x=obj["x"],
            pos=obj["pos"],
            edge_index=obj["edge_index"],
            edge_attr=obj["edge_attr"],
            u=obj["u"],
            stress_tensor=obj["stress_tensor"],
            stress_flat=obj["stress_flat"],
            von_mises=obj["von_mises"],
            fixed_facet=obj["fixed_facet"],
            fixed_facet_any=obj["fixed_facet_any"],
            normals=obj["normals"],
            boundary_distance=obj["boundary_distance"],
            boundary_node_mask=obj["boundary_node_mask"],
            boundary_or_fixed_mask=obj["boundary_or_fixed_mask"],
            cell_faces=obj["cell_faces"],
            facets=obj["facets"],
            load_class_idx=obj["load_class_idx"],
            load_class_onehot=obj["load_class_onehot"],
            sample_path=obj["sample_path"],
        )

        if "von_mises_norm" not in obj:
            raise SFEMDataError(
                f"Cached GNN sample is missing 'von_mises_norm' even after backfill attempt: {path}"
            )
        payload["von_mises_norm"] = obj["von_mises_norm"]

        if "stress_flat_norm" in obj and isinstance(obj["stress_flat_norm"], torch.Tensor):
            payload["stress_flat_norm"] = obj["stress_flat_norm"]

        return Data(**payload)


class CachedPINNPTDataset(Dataset):
    def __init__(
        self,
        paths: Sequence[Path],
        normalization_stats: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        self.paths = [Path(p) for p in paths]
        self.normalization_stats = normalization_stats

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return load_cached_pt_sample(
            self.paths[idx],
            normalization_stats=self.normalization_stats,
        )

def collate_pinn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if len(batch) == 0:
        raise SFEMDataError("Empty PINN batch received in collate_pinn")

    def _as_cpu_tensor(x: Any) -> torch.Tensor:
        if isinstance(x, torch.Tensor):
            return x.detach().cpu()
        return torch.as_tensor(x)

    node_keys = [
        "pos",
        "u",
        "stress_tensor",
        "stress_flat",
        "von_mises",
        "fixed_facet",
        "fixed_facet_any",
        "normals",
        "boundary_distance",
        "boundary_node_mask",
        "boundary_or_fixed_mask",
        "x",
    ]

    optional_node_keys = [
        "von_mises_norm",
        "stress_flat_norm",
    ]

    n_nodes_per_sample = []
    for item in batch:
        if "n_nodes" in item:
            n_nodes_per_sample.append(int(item["n_nodes"]))
        else:
            n_nodes_per_sample.append(int(_as_cpu_tensor(item["pos"]).shape[0]))

    ptr = [0]
    for n in n_nodes_per_sample:
        ptr.append(ptr[-1] + n)

    out: Dict[str, Any] = {}

    for key in node_keys:
        out[key] = torch.cat([_as_cpu_tensor(item[key]) for item in batch], dim=0)

    for key in optional_node_keys:
        if all(key in item for item in batch):
            tensors = [_as_cpu_tensor(item[key]) for item in batch]
            if all(isinstance(t, torch.Tensor) for t in tensors):
                out[key] = torch.cat(tensors, dim=0)

    out["load_class_idx"] = torch.cat(
        [_as_cpu_tensor(item["load_class_idx"]).view(-1).long() for item in batch],
        dim=0,
    )
    out["load_class_onehot"] = torch.cat(
        [_as_cpu_tensor(item["load_class_onehot"]).view(-1, 3).float() for item in batch],
        dim=0,
    )

    sample_paths = []
    for item in batch:
        sp = item["sample_path"]
        if isinstance(sp, list):
            sample_paths.extend([str(x) for x in sp])
        else:
            sample_paths.append(str(sp))
    out["sample_path"] = sample_paths

    out["batch"] = torch.cat(
        [torch.full((n,), fill_value=i, dtype=torch.long) for i, n in enumerate(n_nodes_per_sample)],
        dim=0,
    )
    out["ptr"] = torch.tensor(ptr, dtype=torch.long)

    cell_faces_list = []
    facets_list = []
    edge_index_list = []
    for offset, item in zip(ptr[:-1], batch):
        cell_faces_list.append(_as_cpu_tensor(item["cell_faces"]).long() + offset)
        facets_list.append(_as_cpu_tensor(item["facets"]).long() + offset)
        edge_index_list.append(_as_cpu_tensor(item["edge_index"]).long() + offset)

    out["cell_faces"] = torch.cat(cell_faces_list, dim=0)
    out["facets"] = torch.cat(facets_list, dim=0)
    out["edge_index"] = torch.cat(edge_index_list, dim=1) if len(edge_index_list) > 0 else torch.zeros((2, 0), dtype=torch.long)

    if any("edge_attr" in item for item in batch):
        edge_attr_list = [_as_cpu_tensor(item["edge_attr"]).float() for item in batch if "edge_attr" in item]
        if len(edge_attr_list) > 0:
            out["edge_attr"] = torch.cat(edge_attr_list, dim=0)

    return out


def deterministic_split(
    paths: Sequence[Path],
    train_ratio: float = 0.60,
    test_ratio: float = 0.20,
    val_ratio: float = 0.20,
    seed: int = 42,
) -> Dict[str, List[Path]]:
    total = train_ratio + test_ratio + val_ratio
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError(f"Split ratios must sum to 1.0, got {total}")

    paths = [Path(p) for p in paths]
    rng = random.Random(seed)
    shuffled = paths[:]
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = int(round(n * train_ratio))
    n_test = int(round(n * test_ratio))
    n_val = n - n_train - n_test

    if n_train < 1 or n_test < 1 or n_val < 1:
        raise SFEMDataError(
            f"Split produced too-small partition sizes: train={n_train}, test={n_test}, val={n_val}"
        )

    train_paths = shuffled[:n_train]
    test_paths = shuffled[n_train:n_train + n_test]
    val_paths = shuffled[n_train + n_test:]

    if len(train_paths) + len(test_paths) + len(val_paths) != n:
        raise SFEMDataError("Deterministic split lost samples")

    return {"train": train_paths, "test": test_paths, "val": val_paths}

def split_augmented_train_pool_for_cache_stats(
    train_paths_all: Sequence[Path],
    train_ratio: float,
    test_ratio: float,
    val_ratio: float,
    seed: int,
) -> Dict[str, List[Path]]:
    """
    Use the exact same deterministic split logic as prepare_sfem_batches()
    so cache-time normalization can be computed from the true inner train split only.
    """
    return deterministic_split(
        train_paths_all,
        train_ratio=train_ratio,
        test_ratio=test_ratio,
        val_ratio=val_ratio,
        seed=seed,
    )

def verify_augmented_dir_schema(paths: Sequence[Path], split_name: str, max_files: Optional[int] = None) -> Dict[str, Any]:
    paths = list(paths)
    if max_files is not None:
        paths = paths[:max_files]
    if len(paths) == 0:
        raise SFEMDataError(f"{split_name}: no files found to verify")

    node_count_min: Optional[int] = None
    node_count_max: Optional[int] = None
    unique_key_sets = set()
    unique_load_classes = set()

    t0 = time.perf_counter()
    for i, path in enumerate(paths, start=1):
        sample = load_h5_sample(path, verify=True)
        keys_tuple = tuple(sorted(sample.keys()))
        unique_key_sets.add(keys_tuple)
        load_class = decode_load_class(sample["Load_Class"])
        unique_load_classes.add(load_class)
        n = int(np.asarray(sample["Vertices"]).shape[0])

        node_count_min = n if node_count_min is None else min(node_count_min, n)
        node_count_max = n if node_count_max is None else max(node_count_max, n)

        if i % 1000 == 0 or i == len(paths):
            print(f"[VERIFY] {split_name}: checked {i}/{len(paths)} augmented h5 files")

    return {
        "split_name": split_name,
        "checked_files": len(paths),
        "node_count_min": node_count_min,
        "node_count_max": node_count_max,
        "unique_key_sets": [list(x) for x in sorted(unique_key_sets)],
        "unique_load_classes": sorted(unique_load_classes),
        "elapsed_sec": time.perf_counter() - t0,
    }


def summarize_gnn_batch(batch: Batch) -> Dict[str, Any]:
    return {
        "batch_type": type(batch).__name__,
        "x": tuple(batch.x.shape),
        "pos": tuple(batch.pos.shape),
        "edge_index": tuple(batch.edge_index.shape),
        "edge_attr": tuple(batch.edge_attr.shape),
        "u": tuple(batch.u.shape),
        "stress_tensor": tuple(batch.stress_tensor.shape),
        "von_mises": tuple(batch.von_mises.shape),
        "fixed_facet": tuple(batch.fixed_facet.shape),
        "samples_in_batch": int(batch.num_graphs),
        "total_nodes": int(batch.x.shape[0]),
    }


def summarize_pinn_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "batch_type": type(batch).__name__,
        "x": tuple(batch["x"].shape),
        "pos": tuple(batch["pos"].shape),
        "edge_index": tuple(batch["edge_index"].shape),
        "u": tuple(batch["u"].shape),
        "stress_tensor": tuple(batch["stress_tensor"].shape),
        "von_mises": tuple(batch["von_mises"].shape),
        "fixed_facet": tuple(batch["fixed_facet"].shape),
        "samples_in_batch": int(batch["load_class_idx"].shape[0]),
        "total_nodes": int(batch["x"].shape[0]),
    }


def collect_h5_paths(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Augmented data root does not exist: {root}")
    paths = sorted(root.glob("*.h5"))
    if len(paths) == 0:
        raise SFEMDataError(f"No .h5 files found under: {root}")
    return paths

def collect_pt_paths(root: Path) -> List[Path]:
    if not root.exists():
        raise FileNotFoundError(f"Cache root does not exist: {root}")
    paths = sorted(root.glob("*.pt"))
    if len(paths) == 0:
        raise SFEMDataError(f"No .pt files found under: {root}")
    return paths


def load_cached_pt_sample(
    path: Path,
    normalization_stats: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict):
        raise SFEMDataError(f"Cached PT sample must be a dict, got {type(obj)} from {path}")

    cache_version = obj.get("cache_format_version", None)
    if cache_version is None:
        raise SFEMDataError(
            f"Cached PT sample has no cache_format_version: {path}. "
            "Delete and rebuild the cache."
        )

    if "fixed_facet_any" not in obj:
        fixed_facet_np = _as_numpy_array(obj["fixed_facet"])
        obj["fixed_facet_any"] = torch.from_numpy(derive_fixed_facet_any(fixed_facet_np))

    if "boundary_or_fixed_mask" not in obj:
        boundary_mask_np = _as_numpy_array(obj["boundary_node_mask"])
        fixed_facet_np = _as_numpy_array(obj["fixed_facet"])
        obj["boundary_or_fixed_mask"] = torch.from_numpy(
            derive_boundary_or_fixed_mask(boundary_mask_np, fixed_facet_np)
        )

    if "von_mises_norm" not in obj and normalization_stats is not None:
        vm_stats = normalization_stats.get("von_mises", None)
        if isinstance(vm_stats, dict) and vm_stats.get("transform") == "log_then_gaussian":
            vm_raw = _as_numpy_array(obj["von_mises"]).astype(np.float64, copy=False)
            vm_norm = apply_log_then_gaussian(
                vm_raw,
                eps=float(vm_stats["eps"]),
                mean=np.asarray(vm_stats["log_mean"], dtype=np.float64),
                std=np.asarray(vm_stats["log_std"], dtype=np.float64),
            ).astype(np.float32, copy=False)
            obj["von_mises_norm"] = torch.from_numpy(vm_norm)

    return obj

def prepare_sfem_batches(
    augmented_train_dir: str | Path = "./sfem_dataset_augmented/train",
    augmented_val_dir: str | Path = "./sfem_dataset_augmented/val",
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    verify_consistency: bool = True,
    verify_all_files: bool = False,
    seed: int = 42,
    train_ratio: float = 0.60,
    test_ratio: float = 0.20,
    val_ratio: float = 0.20,
    shuffle_train: bool = True,
    source_mode: str = "augmented_h5",
    cache_root: str | Path = "./sfem_cache",
    gnn_batch_size: Optional[int] = None,
    pinn_batch_size: Optional[int] = None,
    gnn_num_workers: Optional[int] = None,
    pinn_num_workers: Optional[int] = None,
    gnn_pin_memory: Optional[bool] = None,
    pinn_pin_memory: Optional[bool] = None,
    persistent_workers: bool = False,
    prefetch_factor: Optional[int] = None,
) -> Dict[str, Any]:
    t_total_0 = time.perf_counter()

    augmented_train_dir = Path(augmented_train_dir).expanduser().resolve()
    augmented_val_dir = Path(augmented_val_dir).expanduser().resolve()
    cache_root = Path(cache_root).expanduser().resolve()

    source_mode = str(source_mode).lower()
    if source_mode not in {"augmented_h5", "cached_pt"}:
        raise SFEMDataError(f"Unsupported source_mode={source_mode!r}")

    print(f"[INFO] source_mode={source_mode}")
    print(f"[INFO] augmented_train_dir={augmented_train_dir}")
    print(f"[INFO] augmented_val_dir={augmented_val_dir}")
    print(f"[INFO] cache_root={cache_root}")

    gnn_batch_size = int(batch_size if gnn_batch_size is None else gnn_batch_size)
    pinn_batch_size = int(batch_size if pinn_batch_size is None else pinn_batch_size)
    gnn_num_workers = int(num_workers if gnn_num_workers is None else gnn_num_workers)
    pinn_num_workers = int(num_workers if pinn_num_workers is None else pinn_num_workers)
    gnn_pin_memory = bool(pin_memory if gnn_pin_memory is None else gnn_pin_memory)
    pinn_pin_memory = bool(pin_memory if pinn_pin_memory is None else pinn_pin_memory)

    schema_summaries = {}
    normalization_stats = None
    if source_mode == "augmented_h5":
        train_paths_all = collect_h5_paths(augmented_train_dir)
        report_holdout_paths = collect_h5_paths(augmented_val_dir)

        if verify_consistency:
            schema_summaries["augmented_train"] = verify_augmented_dir_schema(
                train_paths_all,
                split_name="augmented_train",
                max_files=None if verify_all_files else 1000,
            )
            schema_summaries["report_holdout"] = verify_augmented_dir_schema(
                report_holdout_paths,
                split_name="report_holdout",
                max_files=None if verify_all_files else 1000,
            )

        split_paths = deterministic_split(
            train_paths_all,
            train_ratio=train_ratio,
            test_ratio=test_ratio,
            val_ratio=val_ratio,
            seed=seed,
        )
        split_paths["report_holdout"] = report_holdout_paths

        gnn_datasets = {
            split_name: AugmentedSFEMDataset(paths, mode="gnn", verify_on_load=False)
            for split_name, paths in split_paths.items()
        }
        pinn_datasets = {
            split_name: AugmentedSFEMDataset(paths, mode="pinn", verify_on_load=False)
            for split_name, paths in split_paths.items()
        }


    else:
        gnn_manifest = load_yaml_file(cache_root / "manifest_gnn.yaml")
        pinn_manifest = load_yaml_file(cache_root / "manifest_pinn.yaml")
        gnn_norm_stats = gnn_manifest.get("normalization_stats", None)
        pinn_norm_stats = pinn_manifest.get("normalization_stats", None)
        if gnn_norm_stats != pinn_norm_stats:
            raise SFEMDataError(
                "Cached GNN and PINN manifests have different normalization_stats. "
                "They must match."
            )
        normalization_stats = gnn_norm_stats
        gnn_split_paths = {
            "train": collect_pt_paths(cache_root / "gnn" / "train"),
            "test": collect_pt_paths(cache_root / "gnn" / "test"),
            "val": collect_pt_paths(cache_root / "gnn" / "val"),
            "report_holdout": collect_pt_paths(cache_root / "gnn" / "report_holdout"),
        }
        pinn_split_paths = {
            "train": collect_pt_paths(cache_root / "pinn" / "train"),
            "test": collect_pt_paths(cache_root / "pinn" / "test"),
            "val": collect_pt_paths(cache_root / "pinn" / "val"),
            "report_holdout": collect_pt_paths(cache_root / "pinn" / "report_holdout"),
        }
        split_paths = gnn_split_paths
        train_ref_norm = None
        if isinstance(normalization_stats, dict):
            train_ref_norm = normalization_stats.get("train_reference", None)

        gnn_datasets = {
            split_name: CachedGNNPTDataset(paths, normalization_stats=train_ref_norm)
            for split_name, paths in gnn_split_paths.items()
        }
        pinn_datasets = {
            split_name: CachedPINNPTDataset(paths, normalization_stats=train_ref_norm)
            for split_name, paths in pinn_split_paths.items()
        }

    split_summaries = {
        name: SplitSummary(name=name, count=len(paths))
        for name, paths in split_paths.items()
    }

    target_stats = {
        "train": compute_dataset_target_stats(pinn_datasets["train"]),
        "test": compute_dataset_target_stats(pinn_datasets["test"]),
        "val": compute_dataset_target_stats(pinn_datasets["val"]),
    }

    loader_kwargs_gnn = {
        "batch_size": gnn_batch_size,
        "num_workers": gnn_num_workers,
        "pin_memory": gnn_pin_memory,
        "persistent_workers": bool(persistent_workers and gnn_num_workers > 0),
    }
    if gnn_num_workers > 0 and prefetch_factor is not None:
        loader_kwargs_gnn["prefetch_factor"] = int(prefetch_factor)

    loader_kwargs_pinn = {
        "batch_size": pinn_batch_size,
        "num_workers": pinn_num_workers,
        "pin_memory": pinn_pin_memory,
        "persistent_workers": bool(persistent_workers and pinn_num_workers > 0),
        "collate_fn": collate_pinn,
    }
    if pinn_num_workers > 0 and prefetch_factor is not None:
        loader_kwargs_pinn["prefetch_factor"] = int(prefetch_factor)

    t_gnn_0 = time.perf_counter()
    gnn_loaders = {
        split_name: PyGDataLoader(
            dataset,
            shuffle=(shuffle_train if split_name == "train" else False),
            **loader_kwargs_gnn,
        )
        for split_name, dataset in gnn_datasets.items()
    }
    gnn_loader_setup_sec = time.perf_counter() - t_gnn_0

    t_pinn_0 = time.perf_counter()
    pinn_loaders = {
        split_name: DataLoader(
            dataset,
            shuffle=(shuffle_train if split_name == "train" else False),
            **loader_kwargs_pinn,
        )
        for split_name, dataset in pinn_datasets.items()
    }
    pinn_loader_setup_sec = time.perf_counter() - t_pinn_0

    gnn_train_batch = next(iter(gnn_loaders["train"]))
    pinn_train_batch = next(iter(pinn_loaders["train"]))

    total_prepare_sec = time.perf_counter() - t_total_0

    return {
        "config": {
            "augmented_train_dir": str(augmented_train_dir),
            "augmented_val_dir": str(augmented_val_dir),
            "cache_root": str(cache_root),
            "source_mode": source_mode,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "verify_consistency": verify_consistency,
            "verify_all_files": verify_all_files,
            "seed": seed,
            "train_ratio": train_ratio,
            "test_ratio": test_ratio,
            "val_ratio": val_ratio,
            "shuffle_train": shuffle_train,
            "gnn_batch_size": gnn_batch_size,
            "pinn_batch_size": pinn_batch_size,
            "gnn_num_workers": gnn_num_workers,
            "pinn_num_workers": pinn_num_workers,
            "gnn_pin_memory": gnn_pin_memory,
            "pinn_pin_memory": pinn_pin_memory,
            "persistent_workers": persistent_workers,
            "prefetch_factor": prefetch_factor,
        },
        "splits": {
            name: {
                "count": summary.count,
                "paths": [str(p) for p in split_paths[name]],
            }
            for name, summary in split_summaries.items()
        },
                "schema_summaries": schema_summaries,
        "target_stats": target_stats,
        "normalization_stats": normalization_stats,
        "gnn": {
            "datasets": gnn_datasets,
            "loaders": gnn_loaders,
            "train_batch_example": gnn_train_batch,
            "train_batch_summary": summarize_gnn_batch(gnn_train_batch),
            "node_feature_layout": [
                "pos_x", "pos_y", "pos_z",
                "boundary_distance",
                "normal_x", "normal_y", "normal_z",
                "fixed_facet_col0", "fixed_facet_col1",
                "load_small", "load_medium", "load_large",
            ],
            "edge_feature_layout": [
                "rel_pos_x", "rel_pos_y", "rel_pos_z",
                "src_boundary_distance", "dst_boundary_distance",
                "src_normal_x", "src_normal_y", "src_normal_z",
                "dst_normal_x", "dst_normal_y", "dst_normal_z",
            ],
            "loader_setup_sec": gnn_loader_setup_sec,
        },
        "pinn": {
            "datasets": pinn_datasets,
            "loaders": pinn_loaders,
            "train_batch_example": pinn_train_batch,
            "train_batch_summary": summarize_pinn_batch(pinn_train_batch),
            "loader_setup_sec": pinn_loader_setup_sec,
        },
        "timing": {
            "gnn_loader_setup_sec": gnn_loader_setup_sec,
            "pinn_loader_setup_sec": pinn_loader_setup_sec,
            "total_prepare_sec": total_prepare_sec,
        },
    }


def _print_schema_summary(name: str, summary: Dict[str, Any]) -> None:
    print(f"\n[SCHEMA SUMMARY] {name}")
    print(f"  checked_files={summary['checked_files']}")
    print(f"  node_count_min={summary['node_count_min']} node_count_max={summary['node_count_max']}")
    print(f"  unique_key_sets={summary['unique_key_sets']}")
    print(f"  unique_load_classes={summary['unique_load_classes']}")
    print(f"  elapsed_sec={summary['elapsed_sec']:.2f}")


def _print_split_summary(split_info: Dict[str, Any]) -> None:
    print("\n[SPLIT SUMMARY]")
    for split_name in ("train", "test", "val", "report_holdout"):
        print(f"  {split_name}_samples={split_info[split_name]['count']}")


def _print_batch_summary(title: str, summary: Dict[str, Any]) -> None:
    print(f"\n[BATCH SUMMARY] {title}")
    for key, value in summary.items():
        print(f"  {key}={value}")


def main() -> None:
    script_dir = set_cwd_to_script_dir()
    print(f"[INFO] cwd={Path.cwd()}")
    print(f"[INFO] script_dir={script_dir}")

    results = prepare_sfem_batches(
        augmented_train_dir="./sfem_dataset_augmented/train",
        augmented_val_dir="./sfem_dataset_augmented/val",
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        verify_consistency=True,
        verify_all_files=False,
        seed=42,
        train_ratio=0.60,
        test_ratio=0.20,
        val_ratio=0.20,
        shuffle_train=True,
    )

    _print_split_summary(results["splits"])

    for name, summary in results["schema_summaries"].items():
        _print_schema_summary(name, summary)

    _print_batch_summary("gnn/train", results["gnn"]["train_batch_summary"])
    _print_batch_summary("pinn/train", results["pinn"]["train_batch_summary"])

    print("\n[FEATURE LAYOUT] gnn/node")
    for i, name in enumerate(results["gnn"]["node_feature_layout"]):
        print(f"  {i}: {name}")

    print("\n[FEATURE LAYOUT] gnn/edge")
    for i, name in enumerate(results["gnn"]["edge_feature_layout"]):
        print(f"  {i}: {name}")

    print("\n[TIMING]")
    print(f"  gnn_loader_setup_sec={results['timing']['gnn_loader_setup_sec']:.4f}")
    print(f"  pinn_loader_setup_sec={results['timing']['pinn_loader_setup_sec']:.4f}")
    print(f"  total_prepare_sec={results['timing']['total_prepare_sec']:.2f}")

    print("\n[DONE] Augmented SFEM data preparation test finished.")


if __name__ == "__main__":
    main()
