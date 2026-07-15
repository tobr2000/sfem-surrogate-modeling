#!/usr/bin/env python3
"""
build_sfem_cache.py

Packet-cache builder for the SFEM dataset.

This version is intentionally NOT backward compatible with the old
one-file-per-sample cache format.

Main changes vs. the earlier builder
------------------------------------
- Builds packet files instead of one .pt per sample.
- Writes split sidecars:
    * gnn/train_index.yaml
    * gnn/val_index.yaml
    * gnn/report_holdout_index.yaml
    * pinn/train_index.yaml
    * ...
- Builds GNN and PINN payloads from the same raw sample in a single pass.
- Supports multiprocessing over packet tasks.
- Optionally extracts target raw H5 files to local scratch first.
- Keeps the per-sample payload structure unchanged so downstream
  train/eval/model code does not need to care.

Expected cache structure
------------------------
cache_root/
    manifest_gnn.yaml
    manifest_pinn.yaml
    gnn/
        train/
            packet_000000.pt
            ...
        train_index.yaml
        val/
            packet_000000.pt
            ...
        val_index.yaml
        report_holdout/
            ...
        report_holdout_index.yaml
    pinn/
        train/
            packet_000000.pt
            ...
        train_index.yaml
        ...

Each packet file is:
{
    "cache_format_version": 4,
    "model_name": "gnn" or "pinn",
    "split_name": "train" / "val" / "report_holdout",
    "packet_index": int,
    "samples": [sample_dict_0, sample_dict_1, ...],
}

Each split sidecar is:
{
    "split_name": "...",
    "model_name": "...",
    "num_samples": int,
    "packet_files": ["packet_000000.pt", ...],
    "entries": [
        {
            "packet_file": "packet_000000.pt",
            "local_index": 0,
            "sample_path": "raw/train/xxxx.h5",
        },
        ...
    ],
}
"""

from __future__ import annotations

import copy
import io
import math
import os
import random
import shutil
import tarfile
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import h5py
import numpy as np
import torch
import yaml


class CacheBuildError(RuntimeError):
    pass


CACHE_FORMAT_VERSION = 4
EPS = 1e-12


# =============================================================================
# BASIC HELPERS
# =============================================================================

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
        raise CacheBuildError("sfem_config.yaml must load to a dict")
    return cfg


def deep_get(cfg: Dict[str, Any], path: Sequence[str], default: Any = None) -> Any:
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


def atomic_torch_save(obj: Any, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(out_path)


def atomic_write_yaml(obj: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)
    tmp_path.replace(out_path)


def normalize_member_name_for_compare(x: str) -> str:
    s = str(x).replace("\\", "/")
    return s.split("/")[-1]


def to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, np.ndarray):
        return x
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def as_float32(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.float32)


def as_int64(x: Any) -> np.ndarray:
    return np.asarray(x, dtype=np.int64)


def sanitize_model_selection(
    build_gnn: bool,
    build_pinn: bool,
) -> Tuple[bool, bool]:
    if not build_gnn and not build_pinn:
        raise CacheBuildError("At least one of build_gnn_cache / build_pinn_cache must be True")
    return build_gnn, build_pinn

def apply_overwrite_policy(
    cache_root: Path,
    overwrite: bool,
    build_gnn: bool,
    build_pinn: bool,
) -> Tuple[bool, bool]:
    """
    If overwrite_existing is true, force a fully clean rebuild.

    Policy:
    - delete the entire cache_root directory if it already exists
    - recreate it empty
    - force both build_gnn and build_pinn to True
    """
    if overwrite:
        if cache_root.exists():
            print(f"[INFO] overwrite_existing=True -> deleting existing cache_root: {cache_root}")
            shutil.rmtree(cache_root)
        cache_root.mkdir(parents=True, exist_ok=True)

        if not build_gnn or not build_pinn:
            print("[INFO] overwrite_existing=True -> forcing build_gnn_cache=True and build_pinn_cache=True")

        build_gnn = True
        build_pinn = True
    else:
        cache_root.mkdir(parents=True, exist_ok=True)

    return build_gnn, build_pinn

# =============================================================================
# PROCESSED PT HELPERS
# =============================================================================

def load_processed_pt(pt_path: Path) -> Tuple[Any, Dict[str, Any]]:
    obj = torch.load(pt_path, map_location="cpu", weights_only=False)
    if isinstance(obj, tuple) and len(obj) == 2:
        data, slices = obj
        return data, slices
    raise CacheBuildError(f"Unexpected processed pt structure in {pt_path}: {type(obj)}")


def get_data_keys(data: Any) -> List[str]:
    if hasattr(data, "keys"):
        keys = data.keys
        if callable(keys):
            return list(keys())
        return list(keys)
    if isinstance(data, dict):
        return list(data.keys())
    raise CacheBuildError(f"Could not determine keys for processed data type: {type(data)}")


def get_attr(data: Any, key: str) -> Any:
    if isinstance(data, dict):
        return data[key]
    return getattr(data, key)


def extract_processed_sample(data: Any, slices: Dict[str, Any], idx: int) -> Dict[str, Any]:
    keys = get_data_keys(data)
    sample: Dict[str, Any] = {}

    node_start = None
    if "pos" in slices:
        node_start = int(slices["pos"][idx].item())

    for key in keys:
        value = get_attr(data, key)

        if not torch.is_tensor(value):
            if isinstance(value, (list, tuple)) and idx < len(value):
                sample[key] = value[idx]
            continue

        if key not in slices:
            continue

        start = int(slices[key][idx].item())
        end = int(slices[key][idx + 1].item())

        cat_dim = 0
        if key in {"edge_index", "face"}:
            cat_dim = 1

        if value.ndim == 0:
            item = value
        elif value.ndim == 1:
            item = value[start:end]
        else:
            index = [slice(None)] * value.ndim
            index[cat_dim] = slice(start, end)
            item = value[tuple(index)]

        if key in {"edge_index", "face"} and node_start is not None:
            item = item - node_start

        sample[key] = item

    return sample


def _extract_processed_file_path_value(x: Any) -> Optional[str]:
    if x is None:
        return None
    if isinstance(x, bytes):
        return x.decode("utf-8")
    if isinstance(x, str):
        return x
    if torch.is_tensor(x):
        if x.ndim == 0:
            return str(x.item())
        return None
    if isinstance(x, np.ndarray):
        if x.ndim == 0:
            return str(x.item())
        return None
    return str(x)


def build_processed_sdf_map(pt_path: Path) -> Dict[str, Dict[str, Any]]:
    """
    Build basename -> processed metadata mapping.

    We only need SDF and optionally original file-path metadata.
    """
    t0 = time.perf_counter()
    data, slices = load_processed_pt(pt_path)

    keys = get_data_keys(data)
    required_candidates = ["sdf", "file_path", "path", "name"]
    found = {k for k in required_candidates if k in keys}

    if "sdf" not in found:
        raise CacheBuildError(f"Processed PT {pt_path} does not expose 'sdf'")

    n_items = None
    for key, sl in slices.items():
        if torch.is_tensor(sl):
            n_items = int(sl.numel()) - 1
            break
    if n_items is None:
        raise CacheBuildError(f"Could not infer sample count from slices in {pt_path}")

    out: Dict[str, Dict[str, Any]] = {}

    for idx in range(n_items):
        sample = extract_processed_sample(data, slices, idx)

        file_path_raw = None
        for candidate in ("file_path", "path", "name"):
            if candidate in sample:
                file_path_raw = _extract_processed_file_path_value(sample[candidate])
                if file_path_raw:
                    break

        if file_path_raw is None:
            raise CacheBuildError(
                f"Processed PT sample idx={idx} in {pt_path} does not contain file_path/path/name"
            )

        basename = normalize_member_name_for_compare(file_path_raw)
        sdf = to_numpy(sample["sdf"]).astype(np.float32)

        out[basename] = {
            "file_path": str(file_path_raw),
            "basename": basename,
            "sdf": sdf,
        }

    elapsed = time.perf_counter() - t0
    print(f"[INFO] processed_sdf_map built from {pt_path.name}: n={len(out)} elapsed_sec={elapsed:.2f}")
    return out


# =============================================================================
# GEOMETRY / FEATURE BUILDING
# =============================================================================

def _find_first_present(
    raw_sample: Dict[str, np.ndarray],
    candidates: Sequence[str],
    sample_name: Optional[str] = None,
    field_label: Optional[str] = None,
) -> np.ndarray:
    for key in candidates:
        if key in raw_sample:
            return np.asarray(raw_sample[key])

    available_keys = sorted(raw_sample.keys())
    extra = ""
    if field_label is not None:
        extra += f" field={field_label!r}"
    if sample_name is not None:
        extra += f" sample={sample_name!r}"

    raise CacheBuildError(
        f"Missing required raw key.{extra} "
        f"Tried: {list(candidates)}. "
        f"Available keys: {available_keys}"
    )


def _ensure_2d(x: np.ndarray, cols: Optional[int] = None, name: str = "array") -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.ndim != 2:
        raise CacheBuildError(f"{name} must be 2D, got shape={arr.shape}")
    if cols is not None and arr.shape[1] != cols:
        raise CacheBuildError(f"{name} must have {cols} columns, got shape={arr.shape}")
    return arr


def interpret_faces(arr: np.ndarray) -> np.ndarray:
    """
    Return [F, K] where K is usually 3 or 4.
    """
    arr = np.asarray(arr)
    if arr.ndim != 2:
        raise CacheBuildError(f"Expected 2D face-like array, got shape {arr.shape}")

    if arr.shape[1] in (3, 4):
        return arr.astype(np.int64, copy=False)
    if arr.shape[0] in (3, 4):
        return arr.T.astype(np.int64, copy=False)

    raise CacheBuildError(f"Could not interpret face-like array shape: {arr.shape}")


def triangulate_faces(faces: np.ndarray) -> np.ndarray:
    faces = interpret_faces(faces)

    if faces.shape[1] == 3:
        return faces.astype(np.int64, copy=False)

    if faces.shape[1] == 4:
        tris = []
        for a, b, c, d in faces:
            tris.append([a, b, c])
            tris.append([a, c, d])
        return np.asarray(tris, dtype=np.int64)

    raise CacheBuildError(f"Unsupported face width: {faces.shape[1]}")


def _normalize_positions_to_m33(pos: np.ndarray) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float32)
    pos_min = pos.min(axis=0, keepdims=True)
    pos_max = pos.max(axis=0, keepdims=True)
    center = 0.5 * (pos_min + pos_max)
    extent = pos_max - pos_min
    scale = float(np.max(extent))
    if scale < EPS:
        return np.zeros_like(pos, dtype=np.float32)
    return ((pos - center) / scale) * 6.0


def _normalize_vecs(v: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(v, axis=1, keepdims=True)
    norms = np.maximum(norms, EPS)
    return v / norms


def compute_vertex_normals_unit_face_weighted(vertices: np.ndarray, tri_faces: np.ndarray) -> np.ndarray:
    """
    Verified winner from your earlier reverse-engineering:
    normals from Cell_Faces with unit-face weighting.
    """
    vertices = np.asarray(vertices, dtype=np.float64)
    tri_faces = np.asarray(tri_faces, dtype=np.int64)

    normals = np.zeros_like(vertices, dtype=np.float64)

    for a, b, c in tri_faces:
        va, vb, vc = vertices[a], vertices[b], vertices[c]
        n = np.cross(vb - va, vc - va)
        norm = np.linalg.norm(n)
        if norm > EPS:
            n = n / norm

        normals[a] += n
        normals[b] += n
        normals[c] += n

    normals = _normalize_vecs(normals.astype(np.float32))
    return normals.astype(np.float32)


def make_undirected_edge_index_from_triangles(tri_faces: np.ndarray, num_nodes: int) -> np.ndarray:
    edges = []
    for a, b, c in tri_faces:
        edges.extend([
            (a, b), (b, a),
            (b, c), (c, b),
            (c, a), (a, c),
        ])

    if len(edges) == 0:
        return np.zeros((2, 0), dtype=np.int64)

    edge_arr = np.asarray(edges, dtype=np.int64)
    valid = (
        (edge_arr[:, 0] >= 0) & (edge_arr[:, 0] < num_nodes) &
        (edge_arr[:, 1] >= 0) & (edge_arr[:, 1] < num_nodes)
    )
    edge_arr = edge_arr[valid]

    edge_arr = np.unique(edge_arr, axis=0)
    return edge_arr.T.astype(np.int64)

def _compute_cell_centers(vertices: np.ndarray, tri_faces: np.ndarray) -> np.ndarray:
    """
    Cell centers for triangulated cells/faces.
    Returns shape (F, 3).
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    tri_faces = np.asarray(tri_faces, dtype=np.int64)

    if tri_faces.ndim != 2 or tri_faces.shape[1] != 3:
        raise CacheBuildError(f"tri_faces must have shape (F, 3), got {tri_faces.shape}")

    return vertices[tri_faces].mean(axis=1).astype(np.float32, copy=False)


def _compute_facet_centers(vertices: np.ndarray, facets: np.ndarray) -> np.ndarray:
    """
    Facet centers for facet array of shape (F, K), usually K in {3, 4}.
    Returns shape (F, 3).
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    facets = np.asarray(facets, dtype=np.int64)

    if facets.ndim != 2:
        raise CacheBuildError(f"facets must be 2D, got {facets.shape}")

    return vertices[facets].mean(axis=1).astype(np.float32, copy=False)


def _compute_facet_normals(vertices: np.ndarray, facets: np.ndarray) -> np.ndarray:
    """
    Compute one normal per facet using the first three vertices of each facet.
    Output shape: (F, 3)
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    facets = np.asarray(facets, dtype=np.int64)

    if facets.ndim != 2 or facets.shape[1] < 3:
        raise CacheBuildError(f"facets must have shape (F, K>=3), got {facets.shape}")

    v0 = vertices[facets[:, 0]]
    v1 = vertices[facets[:, 1]]
    v2 = vertices[facets[:, 2]]

    normals = np.cross(v1 - v0, v2 - v0)
    return _normalize_vecs(normals.astype(np.float32))


def _build_node_to_cell_adj_list(tri_faces: np.ndarray, n_nodes: int) -> List[List[int]]:
    """
    Build adjacency list: node index -> list of cell indices.
    """
    tri_faces = np.asarray(tri_faces, dtype=np.int64)
    out: List[List[int]] = [[] for _ in range(n_nodes)]

    for cell_idx, face in enumerate(tri_faces):
        for node_idx in face.tolist():
            if 0 <= node_idx < n_nodes:
                out[node_idx].append(cell_idx)

    return out


def _pack_node_to_cell_adj(node_to_cell: List[List[int]]) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pack ragged node->cell adjacency into CSR-like arrays.

    Returns:
        node_to_cell_ptr: shape (N+1,)
        node_to_cell_index: shape (total_links,)
    """
    ptr = [0]
    flat: List[int] = []

    for neighbors in node_to_cell:
        flat.extend(int(x) for x in neighbors)
        ptr.append(len(flat))

    return (
        np.asarray(ptr, dtype=np.int64),
        np.asarray(flat, dtype=np.int64),
    )


def _build_boundary_facet_mask(fixed_facet_any: np.ndarray, facets: np.ndarray) -> np.ndarray:
    """
    Mark facets as boundary/fixed-associated if any vertex of the facet is fixed.
    Output shape: (F, 1)
    """
    fixed_facet_any = np.asarray(fixed_facet_any, dtype=np.float32).reshape(-1)
    facets = np.asarray(facets, dtype=np.int64)

    mask = np.zeros((facets.shape[0], 1), dtype=np.float32)
    for i, facet in enumerate(facets):
        valid_nodes = facet[(facet >= 0) & (facet < fixed_facet_any.shape[0])]
        if valid_nodes.size == 0:
            continue
        if np.max(fixed_facet_any[valid_nodes]) > 0:
            mask[i, 0] = 1.0
    return mask

def _build_edge_attr(pos: np.ndarray, sdf: np.ndarray, normals: np.ndarray, edge_index: np.ndarray) -> np.ndarray:
    if edge_index.size == 0:
        return np.zeros((0, 11), dtype=np.float32)

    src = edge_index[0]
    dst = edge_index[1]

    rel_pos = pos[dst] - pos[src]                # 3
    src_sdf = sdf[src]                           # 1
    dst_sdf = sdf[dst]                           # 1
    src_norm = normals[src]                      # 3
    dst_norm = normals[dst]                      # 3

    edge_attr = np.concatenate(
        [rel_pos, src_sdf, dst_sdf, src_norm, dst_norm],
        axis=1,
    )
    return edge_attr.astype(np.float32, copy=False)


def _onehot3(idx: int) -> np.ndarray:
    out = np.zeros((3,), dtype=np.float32)
    if 0 <= idx < 3:
        out[idx] = 1.0
    return out


def _parse_load_class(load_value: Any) -> Tuple[int, np.ndarray]:
    """
    small_Load -> 0
    medium_Load -> 1
    large_Load -> 2
    """
    if isinstance(load_value, np.ndarray):
        if load_value.ndim == 0:
            load_value = load_value.item()
        elif load_value.size == 1:
            load_value = load_value.reshape(-1)[0]
    if isinstance(load_value, bytes):
        load_value = load_value.decode("utf-8")
    text = str(load_value).strip().lower()

    if "small" in text:
        idx = 0
    elif "medium" in text:
        idx = 1
    elif "large" in text:
        idx = 2
    else:
        raise CacheBuildError(f"Could not parse load class from value={load_value!r}")

    return idx, _onehot3(idx)


def _ensure_nodewise_mask(x: np.ndarray, n_nodes: int) -> np.ndarray:
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if arr.shape[0] != n_nodes:
        raise CacheBuildError(
            f"Boundary/fixed mask row count mismatch: expected {n_nodes}, got shape={arr.shape}"
        )
    return arr.astype(np.float32, copy=False)


def _log_gaussian_normalize_vm(von_mises: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    vm = np.asarray(von_mises, dtype=np.float32)
    vm_log = np.log(np.maximum(vm, 0.0) + 1.0e-8)
    mean = float(vm_log.mean())
    std = float(vm_log.std())
    if std < 1.0e-8:
        std = 1.0
    vm_norm = (vm_log - mean) / std
    meta = {
        "eps": 1.0e-8,
        "mean": mean,
        "std": std,
    }
    return vm_norm.astype(np.float32, copy=False), meta


def build_common_fields_from_raw_and_processed_sdf(
    raw_sample: Dict[str, np.ndarray],
    raw_member_name: str,
    processed_sdf_map_entry: Dict[str, Any],
) -> Dict[str, Any]:
    pos = _ensure_2d(
        _find_first_present(
            raw_sample,
            ["Vertices", "vertices", "pos", "POS"],
            sample_name=raw_member_name,
            field_label="Vertices",
        ),
        cols=3,
        name="Vertices",
    ).astype(np.float32, copy=False)

    n_nodes = int(pos.shape[0])

    u = _ensure_2d(
        _find_first_present(
            raw_sample,
            ["u", "Displacement", "displacement", "U"],
            sample_name=raw_member_name,
            field_label="Displacement/u",
        ),
        cols=3,
        name="Displacement",
    ).astype(np.float32, copy=False)

    stress_tensor = to_numpy(
        _find_first_present(
            raw_sample,
            ["StressTensor", "Stress_Tensor", "stress_tensor", "Stress", "sigma"],
            sample_name=raw_member_name,
            field_label="StressTensor",
        )
    )
    stress_tensor = np.asarray(stress_tensor, dtype=np.float32)
    if stress_tensor.ndim == 3 and stress_tensor.shape[-2:] == (3, 3):
        pass
    elif stress_tensor.ndim == 2 and stress_tensor.shape[1] == 9:
        stress_tensor = stress_tensor.reshape(-1, 3, 3)
    else:
        raise CacheBuildError(
            f"Stress tensor has unsupported shape={stress_tensor.shape} "
            f"in sample={raw_member_name!r}"
        )

    if stress_tensor.shape[0] != n_nodes:
        raise CacheBuildError(
            f"Stress tensor node count mismatch for {raw_member_name}: "
            f"n_nodes={n_nodes}, stress_shape={stress_tensor.shape}"
        )

    stress_flat = stress_tensor.reshape(n_nodes, 9).astype(np.float32, copy=False)

    von_mises = _ensure_2d(
        _find_first_present(
            raw_sample,
            ["VonMises", "Von_Mises_Stress", "von_mises_stress", "von_mises", "VM"],
            sample_name=raw_member_name,
            field_label="VonMises",
        ),
        cols=1,
        name="VonMises",
    ).astype(np.float32, copy=False)

    if von_mises.shape[0] != n_nodes:
        raise CacheBuildError(
            f"von_mises node count mismatch for {raw_member_name}: "
            f"n_nodes={n_nodes}, shape={von_mises.shape}"
        )

    vm_norm, vm_meta = _log_gaussian_normalize_vm(von_mises)

    fixed_facet = _ensure_nodewise_mask(
        _find_first_present(
            raw_sample,
            ["Fixed_Facet", "fixed_facet", "fixed_facet_mask"],
            sample_name=raw_member_name,
            field_label="Fixed_Facet",
        ),
        n_nodes=n_nodes,
    )
    # keep exactly two columns if possible because the current feature layout mentions two cols
    if fixed_facet.shape[1] == 1:
        fixed_facet = np.concatenate([fixed_facet, fixed_facet], axis=1)
    elif fixed_facet.shape[1] >= 2:
        fixed_facet = fixed_facet[:, :2]
    else:
        raise CacheBuildError(f"Fixed_Facet has invalid shape={fixed_facet.shape}")

    fixed_facet_any = (np.max(fixed_facet, axis=1, keepdims=True) > 0).astype(np.float32)
    boundary_node_mask = fixed_facet_any.copy()
    boundary_or_fixed_mask = fixed_facet_any.copy()

    cell_faces_raw = _find_first_present(
        raw_sample,
        ["Cell_Faces", "cell_faces", "Faces", "faces"],
        sample_name=raw_member_name,
        field_label="Cell_Faces",
    )
    cell_faces = triangulate_faces(cell_faces_raw)

    if any(k in raw_sample for k in ["Facets", "facets"]):
        facets_raw = _find_first_present(
            raw_sample,
            ["Facets", "facets"],
            sample_name=raw_member_name,
            field_label="Facets",
        )
        facets = interpret_faces(facets_raw)
    else:
        # fallback: if no explicit Facets exist, store the triangle faces
        facets = cell_faces.copy()

    # Verified earlier: node normals should come from Cell_Faces using unit-face weighting
    normals = compute_vertex_normals_unit_face_weighted(pos, cell_faces)

    # Additional geometry for stronger PINN batches
    cell_centers = _compute_cell_centers(pos, cell_faces)
    facet_centers = _compute_facet_centers(pos, facets)
    facet_normals = _compute_facet_normals(pos, facets)

    node_to_cell_adj = _build_node_to_cell_adj_list(cell_faces, n_nodes)
    node_to_cell_ptr, node_to_cell_index = _pack_node_to_cell_adj(node_to_cell_adj)

    boundary_facet_mask = _build_boundary_facet_mask(fixed_facet_any, facets)

    # Edge graph is triangle-based
    edge_index = make_undirected_edge_index_from_triangles(cell_faces, n_nodes)

    sdf = np.asarray(processed_sdf_map_entry["sdf"], dtype=np.float32)
    if sdf.ndim == 1:
        sdf = sdf.reshape(-1, 1)
    if sdf.shape[0] != n_nodes:
        raise CacheBuildError(
            f"SDF node count mismatch for {raw_member_name}: "
            f"n_nodes={n_nodes}, sdf_shape={sdf.shape}"
        )

    boundary_distance = sdf.copy()
    pos_m33 = _normalize_positions_to_m33(pos)

    try:
        load_value = _find_first_present(
            raw_sample,
            ["Load_Classes", "load_class", "Load_Class", "load_classes"],
            sample_name=raw_member_name,
            field_label="load_class",
        )
        load_class_idx, load_class_onehot = _parse_load_class(load_value)
    except CacheBuildError:
        # Fallback to the old behavior: infer load class from the raw member name/path
        load_class_idx, load_class_onehot = _parse_load_class(raw_member_name)

    x = np.concatenate(
        [
            pos,                   # 3
            sdf,                   # 1
            normals,               # 3
            fixed_facet[:, :2],    # 2
            np.repeat(load_class_onehot.reshape(1, 3), n_nodes, axis=0),  # 3
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    if x.shape[1] != 12:
        raise CacheBuildError(f"Node feature dim must be 12, got {x.shape[1]} for {raw_member_name}")

    edge_attr = _build_edge_attr(pos=pos, sdf=sdf, normals=normals, edge_index=edge_index)
    if edge_attr.shape[1] != 11:
        raise CacheBuildError(f"Edge feature dim must be 11, got {edge_attr.shape[1]} for {raw_member_name}")

    return {
        "sample_path": raw_member_name,
        "n_nodes": n_nodes,
        "x": x,
        "pos": pos.astype(np.float32, copy=False),
        "pos_m33": pos_m33.astype(np.float32, copy=False),
        "edge_index": edge_index.astype(np.int64, copy=False),
        "edge_attr": edge_attr.astype(np.float32, copy=False),
        "u": u.astype(np.float32, copy=False),
        "stress_tensor": stress_tensor.astype(np.float32, copy=False),
        "stress_flat": stress_flat.astype(np.float32, copy=False),
        "von_mises": von_mises.astype(np.float32, copy=False),
        "von_mises_norm": vm_norm.astype(np.float32, copy=False),
        "von_mises_norm_meta": copy.deepcopy(vm_meta),
        "sdf": sdf.astype(np.float32, copy=False),
        "boundary_distance": boundary_distance.astype(np.float32, copy=False),
        "fixed_facet": fixed_facet.astype(np.float32, copy=False),
        "fixed_facet_any": fixed_facet_any.astype(np.float32, copy=False),
        "boundary_node_mask": boundary_node_mask.astype(np.float32, copy=False),
        "boundary_or_fixed_mask": boundary_or_fixed_mask.astype(np.float32, copy=False),
        "normals": normals.astype(np.float32, copy=False),
        "cell_faces": cell_faces.astype(np.int64, copy=False),
        "facets": facets.astype(np.int64, copy=False),

        # stronger PINN geometry support
        "cell_centers": cell_centers.astype(np.float32, copy=False),
        "facet_centers": facet_centers.astype(np.float32, copy=False),
        "facet_normals": facet_normals.astype(np.float32, copy=False),
        "boundary_facet_mask": boundary_facet_mask.astype(np.float32, copy=False),
        "node_to_cell_ptr": node_to_cell_ptr.astype(np.int64, copy=False),
        "node_to_cell_index": node_to_cell_index.astype(np.int64, copy=False),

        "load_class_idx": int(load_class_idx),
        "load_class_onehot": load_class_onehot.astype(np.float32, copy=False),
    }


# =============================================================================
# PAYLOAD BUILDERS
# =============================================================================

def build_gnn_payload(common_fields: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "sample_path": common_fields["sample_path"],
        "n_nodes": int(common_fields["n_nodes"]),

        "x": torch.from_numpy(common_fields["x"]).cpu(),
        "pos": torch.from_numpy(common_fields["pos"]).cpu(),
        "pos_m33": torch.from_numpy(common_fields["pos_m33"]).cpu(),

        "edge_index": torch.from_numpy(common_fields["edge_index"]).cpu(),
        "edge_attr": torch.from_numpy(common_fields["edge_attr"]).cpu(),

        "u": torch.from_numpy(common_fields["u"]).cpu(),
        "stress_tensor": torch.from_numpy(common_fields["stress_tensor"]).cpu(),
        "stress_flat": torch.from_numpy(common_fields["stress_flat"]).cpu(),
        "von_mises": torch.from_numpy(common_fields["von_mises"]).cpu(),
        "von_mises_norm": torch.from_numpy(common_fields["von_mises_norm"]).cpu(),

        "sdf": torch.from_numpy(common_fields["sdf"]).cpu(),
        "boundary_distance": torch.from_numpy(common_fields["boundary_distance"]).cpu(),

        "fixed_facet": torch.from_numpy(common_fields["fixed_facet"]).cpu(),
        "fixed_facet_any": torch.from_numpy(common_fields["fixed_facet_any"]).cpu(),
        "boundary_node_mask": torch.from_numpy(common_fields["boundary_node_mask"]).cpu(),
        "boundary_or_fixed_mask": torch.from_numpy(common_fields["boundary_or_fixed_mask"]).cpu(),

        "normals": torch.from_numpy(common_fields["normals"]).cpu(),
        "cell_faces": torch.from_numpy(common_fields["cell_faces"]).cpu(),
        "facets": torch.from_numpy(common_fields["facets"]).cpu(),

        "load_class_idx": torch.tensor([int(common_fields["load_class_idx"])], dtype=torch.long),
        "load_class_onehot": torch.from_numpy(common_fields["load_class_onehot"]).view(1, 3).cpu(),

        "von_mises_norm_meta": copy.deepcopy(common_fields["von_mises_norm_meta"]),
    }


def build_pinn_payload(common_fields: Dict[str, Any]) -> Dict[str, Any]:
    """
    PINN payload is intentionally richer than the GNN payload.

    We keep backward-compatible shared fields, but add stronger geometry support
    for mechanics-informed modeling.
    """
    return {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "sample_path": common_fields["sample_path"],
        "n_nodes": int(common_fields["n_nodes"]),

        # shared node-wise fields
        "x": torch.from_numpy(common_fields["x"]).cpu(),
        "pos": torch.from_numpy(common_fields["pos"]).cpu(),
        "pos_m33": torch.from_numpy(common_fields["pos_m33"]).cpu(),

        "edge_index": torch.from_numpy(common_fields["edge_index"]).cpu(),
        "edge_attr": torch.from_numpy(common_fields["edge_attr"]).cpu(),

        "u": torch.from_numpy(common_fields["u"]).cpu(),
        "stress_tensor": torch.from_numpy(common_fields["stress_tensor"]).cpu(),
        "stress_flat": torch.from_numpy(common_fields["stress_flat"]).cpu(),
        "von_mises": torch.from_numpy(common_fields["von_mises"]).cpu(),
        "von_mises_norm": torch.from_numpy(common_fields["von_mises_norm"]).cpu(),

        "sdf": torch.from_numpy(common_fields["sdf"]).cpu(),
        "boundary_distance": torch.from_numpy(common_fields["boundary_distance"]).cpu(),

        "fixed_facet": torch.from_numpy(common_fields["fixed_facet"]).cpu(),
        "fixed_facet_any": torch.from_numpy(common_fields["fixed_facet_any"]).cpu(),
        "boundary_node_mask": torch.from_numpy(common_fields["boundary_node_mask"]).cpu(),
        "boundary_or_fixed_mask": torch.from_numpy(common_fields["boundary_or_fixed_mask"]).cpu(),

        "normals": torch.from_numpy(common_fields["normals"]).cpu(),
        "cell_faces": torch.from_numpy(common_fields["cell_faces"]).cpu(),
        "facets": torch.from_numpy(common_fields["facets"]).cpu(),

        # PINN-specific richer geometry
        "cell_centers": torch.from_numpy(common_fields["cell_centers"]).cpu(),
        "facet_centers": torch.from_numpy(common_fields["facet_centers"]).cpu(),
        "facet_normals": torch.from_numpy(common_fields["facet_normals"]).cpu(),
        "boundary_facet_mask": torch.from_numpy(common_fields["boundary_facet_mask"]).cpu(),
        "node_to_cell_ptr": torch.from_numpy(common_fields["node_to_cell_ptr"]).cpu(),
        "node_to_cell_index": torch.from_numpy(common_fields["node_to_cell_index"]).cpu(),

        "load_class_idx": torch.tensor([int(common_fields["load_class_idx"])], dtype=torch.long),
        "load_class_onehot": torch.from_numpy(common_fields["load_class_onehot"]).view(1, 3).cpu(),

        "von_mises_norm_meta": copy.deepcopy(common_fields["von_mises_norm_meta"]),
    }


# =============================================================================
# SPLITS / TASKS / SCRATCH EXTRACTION
# =============================================================================

def split_train_member_names_85_15(
    raw_train_member_names: List[str],
    seed: int,
) -> Dict[str, List[str]]:
    names = sorted(raw_train_member_names)
    rng = random.Random(seed)
    rng.shuffle(names)

    n_total = len(names)
    n_train = int(round(0.85 * n_total))
    n_train = min(max(n_train, 1), max(n_total - 1, 1)) if n_total > 1 else n_total

    train_names = sorted(names[:n_train])
    val_names = sorted(names[n_train:])

    return {
        "train": train_names,
        "val": val_names,
    }


def chunk_list(seq: Sequence[Any], chunk_size: int) -> List[List[Any]]:
    if chunk_size <= 0:
        raise CacheBuildError(f"chunk_size must be > 0, got {chunk_size}")
    return [list(seq[i:i + chunk_size]) for i in range(0, len(seq), chunk_size)]


def build_sample_plan(
    processed_train_sdf_map: Dict[str, Dict[str, Any]],
    processed_val_sdf_map: Dict[str, Dict[str, Any]],
    split_seed: int,
) -> Dict[str, Dict[str, Any]]:
    raw_train_member_names = [f"raw/train/{basename}" for basename in sorted(processed_train_sdf_map.keys())]
    raw_val_member_names = [f"raw/val/{basename}" for basename in sorted(processed_val_sdf_map.keys())]

    split_train_val = split_train_member_names_85_15(raw_train_member_names, split_seed)

    plan: Dict[str, Dict[str, Any]] = {}

    for member_name in split_train_val["train"]:
        basename = normalize_member_name_for_compare(member_name)
        plan[member_name] = {
            "split_name": "train",
            "basename": basename,
            "processed_sdf": processed_train_sdf_map[basename],
            "tar_group": "official_train",
        }

    for member_name in split_train_val["val"]:
        basename = normalize_member_name_for_compare(member_name)
        plan[member_name] = {
            "split_name": "val",
            "basename": basename,
            "processed_sdf": processed_train_sdf_map[basename],
            "tar_group": "official_train",
        }

    for member_name in raw_val_member_names:
        basename = normalize_member_name_for_compare(member_name)
        plan[member_name] = {
            "split_name": "report_holdout",
            "basename": basename,
            "processed_sdf": processed_val_sdf_map[basename],
            "tar_group": "official_val",
        }

    return plan


def extract_target_members_to_scratch(
    tar_path: Path,
    target_member_names: Sequence[str],
    scratch_split_root: Path,
    progress_every: int,
) -> Dict[str, Path]:
    """
    Extract only the targeted .h5 members to local scratch.

    Returns:
        member_name -> extracted local h5 path
    """
    target_set = set(target_member_names)
    out: Dict[str, Path] = {}
    extracted = 0

    scratch_split_root.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:gz") as tar:
        members = [m for m in tar.getmembers() if m.isfile() and m.name.endswith(".h5")]

        for member in members:
            if member.name not in target_set:
                continue

            basename = normalize_member_name_for_compare(member.name)
            out_path = scratch_split_root / basename

            if not out_path.exists():
                f = tar.extractfile(member)
                if f is None:
                    raise CacheBuildError(f"Could not extract member from tar: {member.name}")
                with out_path.open("wb") as g:
                    shutil.copyfileobj(f, g)

            out[member.name] = out_path
            extracted += 1

            if progress_every > 0 and extracted % progress_every == 0:
                print(
                    f"[EXTRACT] tar={tar_path.name} extracted={extracted}/{len(target_set)} "
                    f"to={scratch_split_root}"
                )

    missing = sorted(target_set.difference(out.keys()))
    if missing:
        raise CacheBuildError(
            f"Failed to extract all targeted members from {tar_path}. Missing count={len(missing)}"
        )

    return out


def build_tasks_for_split(
    split_name: str,
    member_names: Sequence[str],
    member_local_map: Dict[str, Path],
    packet_size: int,
    build_gnn: bool,
    build_pinn: bool,
    cache_root: Path,
    overwrite: bool,
) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    chunks = chunk_list(list(member_names), packet_size)

    model_roots: List[Tuple[str, Path]] = []
    if build_gnn:
        model_roots.append(("gnn", cache_root / "gnn" / split_name))
    if build_pinn:
        model_roots.append(("pinn", cache_root / "pinn" / split_name))

    for packet_index, packet_member_names in enumerate(chunks):
        should_skip = (not overwrite)
        packet_files = {}

        for model_name, split_root in model_roots:
            packet_filename = f"packet_{packet_index:06d}.pt"
            out_path = split_root / packet_filename
            packet_files[model_name] = str(out_path)
            if overwrite:
                should_skip = False
            else:
                should_skip = should_skip and out_path.exists()

        tasks.append(
            {
                "split_name": split_name,
                "packet_index": packet_index,
                "member_names": list(packet_member_names),
                "local_h5_paths": [str(member_local_map[m]) for m in packet_member_names],
                "packet_files": packet_files,
                "skip_task": bool(should_skip),
            }
        )

    return tasks


# =============================================================================
# WORKER LOGIC
# =============================================================================

def _load_h5_to_raw_sample(local_h5_path: Path) -> Dict[str, np.ndarray]:
    raw_sample: Dict[str, np.ndarray] = {}
    with h5py.File(local_h5_path, "r") as h5f:
        for key in h5f.keys():
            raw_sample[key] = np.array(h5f[key])
    return raw_sample


def _process_packet_task_worker(
    task: Dict[str, Any],
    sample_plan_subset: Dict[str, Dict[str, Any]],
    build_gnn: bool,
    build_pinn: bool,
    verify_payload_keys: bool,
) -> Dict[str, Any]:
    split_name = str(task["split_name"])
    packet_index = int(task["packet_index"])
    member_names: List[str] = list(task["member_names"])
    local_h5_paths: List[str] = list(task["local_h5_paths"])
    packet_files: Dict[str, str] = dict(task["packet_files"])
    skip_task = bool(task["skip_task"])

    if skip_task:
        return {
            "split_name": split_name,
            "packet_index": packet_index,
            "count_samples": len(member_names),
            "skipped": True,
            "gnn_packet_file": packet_files.get("gnn"),
            "pinn_packet_file": packet_files.get("pinn"),
            "index_entries_gnn": [
                {
                    "packet_file": Path(packet_files["gnn"]).name,
                    "local_index": i,
                    "sample_path": member_names[i],
                }
                for i in range(len(member_names))
            ] if build_gnn else [],
            "index_entries_pinn": [
                {
                    "packet_file": Path(packet_files["pinn"]).name,
                    "local_index": i,
                    "sample_path": member_names[i],
                }
                for i in range(len(member_names))
            ] if build_pinn else [],
        }

    gnn_samples: List[Dict[str, Any]] = []
    pinn_samples: List[Dict[str, Any]] = []

    for member_name, local_h5_path_str in zip(member_names, local_h5_paths):
        local_h5_path = Path(local_h5_path_str)
        if member_name not in sample_plan_subset:
            raise CacheBuildError(f"Worker packet task missing sample plan for member={member_name}")

        raw_sample = _load_h5_to_raw_sample(local_h5_path)
        common_fields = build_common_fields_from_raw_and_processed_sdf(
            raw_sample=raw_sample,
            raw_member_name=member_name,
            processed_sdf_map_entry=sample_plan_subset[member_name]["processed_sdf"],
        )

        if build_gnn:
            gnn_payload = build_gnn_payload(common_fields)
            if verify_payload_keys and "sample_path" not in gnn_payload:
                raise CacheBuildError(f"Invalid GNN payload for {member_name}")
            gnn_samples.append(gnn_payload)

        if build_pinn:
            pinn_payload = build_pinn_payload(common_fields)
            if verify_payload_keys and "sample_path" not in pinn_payload:
                raise CacheBuildError(f"Invalid PINN payload for {member_name}")
            pinn_samples.append(pinn_payload)

    if build_gnn:
        gnn_packet_obj = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "model_name": "gnn",
            "split_name": split_name,
            "packet_index": packet_index,
            "samples": gnn_samples,
        }
        atomic_torch_save(gnn_packet_obj, Path(packet_files["gnn"]))

    if build_pinn:
        pinn_packet_obj = {
            "cache_format_version": CACHE_FORMAT_VERSION,
            "model_name": "pinn",
            "split_name": split_name,
            "packet_index": packet_index,
            "samples": pinn_samples,
        }
        atomic_torch_save(pinn_packet_obj, Path(packet_files["pinn"]))

    return {
        "split_name": split_name,
        "packet_index": packet_index,
        "count_samples": len(member_names),
        "skipped": False,
        "gnn_packet_file": packet_files.get("gnn"),
        "pinn_packet_file": packet_files.get("pinn"),
        "index_entries_gnn": [
            {
                "packet_file": Path(packet_files["gnn"]).name,
                "local_index": i,
                "sample_path": member_names[i],
            }
            for i in range(len(member_names))
        ] if build_gnn else [],
        "index_entries_pinn": [
            {
                "packet_file": Path(packet_files["pinn"]).name,
                "local_index": i,
                "sample_path": member_names[i],
            }
            for i in range(len(member_names))
        ] if build_pinn else [],
    }


# =============================================================================
# SIDECAR / MANIFEST WRITING
# =============================================================================

def write_split_index_sidecar(
    cache_root: Path,
    model_name: str,
    split_name: str,
    index_entries: List[Dict[str, Any]],
) -> Path:
    packet_files = sorted({entry["packet_file"] for entry in index_entries})
    out_path = cache_root / model_name / f"{split_name}_index.yaml"
    payload = {
        "split_name": split_name,
        "model_name": model_name,
        "num_samples": len(index_entries),
        "packet_files": packet_files,
        "entries": index_entries,
    }
    atomic_write_yaml(payload, out_path)
    return out_path


def write_manifest(cache_root: Path, manifest_name: str, payload: Dict[str, Any]) -> Path:
    out_path = cache_root / manifest_name
    atomic_write_yaml(payload, out_path)
    return out_path


# =============================================================================
# MAIN BUILD
# =============================================================================

def main() -> None:
    script_dir = set_cwd_to_script_dir()
    config_path = script_dir / "sfem_config.yaml"
    cfg = load_config(config_path)

    data_cfg = deep_get(cfg, ["data"], {})
    cache_cfg = deep_get(cfg, ["cache"], {})

    raw_train_tar = Path(
        data_cfg.get("raw_train_tar", "./sfem_dataset/Pytorch_Geometric_Files/raw_train_data.tar.gz")
    ).expanduser().resolve()

    raw_val_tar = Path(
        data_cfg.get("raw_val_tar", "./sfem_dataset/Pytorch_Geometric_Files/raw_val_data.tar.gz")
    ).expanduser().resolve()

    processed_train_pt = Path(
        data_cfg.get("processed_train_pt", "./sfem_dataset/Pytorch_Geometric_Files/processed/train_data.pt")
    ).expanduser().resolve()

    processed_val_pt = Path(
        data_cfg.get("processed_val_pt", "./sfem_dataset/Pytorch_Geometric_Files/processed/val_data.pt")
    ).expanduser().resolve()

    cache_root_cfg = cache_cfg.get("cache_root", data_cfg.get("cache_root", "./sfem_cache"))
    cache_root = Path(cache_root_cfg).expanduser().resolve()

    overwrite = bool(cache_cfg.get("overwrite_existing", True))
    verify_payload_keys = bool(cache_cfg.get("verify_during_cache_build", True))
    progress_every = int(cache_cfg.get("progress_every", 250))
    build_gnn = bool(cache_cfg.get("build_gnn_cache", True))
    build_pinn = bool(cache_cfg.get("build_pinn_cache", True))

    build_gnn, build_pinn = apply_overwrite_policy(
        cache_root=cache_root,
        overwrite=overwrite,
        build_gnn=build_gnn,
        build_pinn=build_pinn,
    )
    build_gnn, build_pinn = sanitize_model_selection(build_gnn, build_pinn)

    split_seed = int(data_cfg.get("split_seed", 42))

    packet_size = int(cache_cfg.get("packet_size", 250))
    num_workers = int(cache_cfg.get("num_workers", max(1, min(24, (os.cpu_count() or 1) - 1))))
    use_local_scratch = bool(cache_cfg.get("use_local_scratch", True))
    scratch_root_cfg = cache_cfg.get("scratch_root", None)
    cleanup_scratch = bool(cache_cfg.get("cleanup_scratch", True))

    print(f"[INFO] cwd={Path.cwd()}")
    print(f"[INFO] script_dir={script_dir}")
    print(f"[INFO] config_path={config_path}")
    print(f"[INFO] raw_train_tar={raw_train_tar}")
    print(f"[INFO] raw_val_tar={raw_val_tar}")
    print(f"[INFO] processed_train_pt={processed_train_pt}")
    print(f"[INFO] processed_val_pt={processed_val_pt}")
    print(f"[INFO] cache_root={cache_root}")
    print(f"[INFO] overwrite={overwrite}")
    print(f"[INFO] build_gnn={build_gnn}")
    print(f"[INFO] build_pinn={build_pinn}")
    print(f"[INFO] packet_size={packet_size}")
    print(f"[INFO] num_workers={num_workers}")
    print(f"[INFO] use_local_scratch={use_local_scratch}")

    for p in (raw_train_tar, raw_val_tar, processed_train_pt, processed_val_pt):
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    total_t0 = time.perf_counter()

    # -------------------------------------------------------------------------
    # Build processed SDF maps
    # -------------------------------------------------------------------------
    t_sdf_0 = time.perf_counter()
    print("[INFO] Building processed SDF maps ...")
    processed_train_sdf_map = build_processed_sdf_map(processed_train_pt)
    processed_val_sdf_map = build_processed_sdf_map(processed_val_pt)
    sdf_build_sec = time.perf_counter() - t_sdf_0

    # -------------------------------------------------------------------------
    # Build split/sample plan
    # -------------------------------------------------------------------------
    sample_plan = build_sample_plan(
        processed_train_sdf_map=processed_train_sdf_map,
        processed_val_sdf_map=processed_val_sdf_map,
        split_seed=split_seed,
    )

    split_to_member_names: Dict[str, List[str]] = {
        "train": sorted([m for m, info in sample_plan.items() if info["split_name"] == "train"]),
        "val": sorted([m for m, info in sample_plan.items() if info["split_name"] == "val"]),
        "report_holdout": sorted([m for m, info in sample_plan.items() if info["split_name"] == "report_holdout"]),
    }

    print(
        "[INFO] split sizes: "
        f"train={len(split_to_member_names['train'])} "
        f"val={len(split_to_member_names['val'])} "
        f"report_holdout={len(split_to_member_names['report_holdout'])}"
    )

    # -------------------------------------------------------------------------
    # Prepare scratch
    # -------------------------------------------------------------------------
    if use_local_scratch:
        if scratch_root_cfg is not None:
            scratch_root = ensure_dir(scratch_root_cfg)
        else:
            env_tmp = os.environ.get("TMPDIR", None)
            if env_tmp:
                scratch_root = ensure_dir(Path(env_tmp) / "sfem_cache_build")
            else:
                scratch_root = ensure_dir(Path(tempfile.gettempdir()) / "sfem_cache_build")
    else:
        scratch_root = ensure_dir(cache_root / "_scratch_local")

    run_scratch = ensure_dir(scratch_root / f"cache_build_{int(time.time())}")
    raw_scratch_train = run_scratch / "raw_train"
    raw_scratch_val = run_scratch / "raw_val"

    print(f"[INFO] scratch_root={run_scratch}")

    # -------------------------------------------------------------------------
    # Extract targeted H5 files once
    # -------------------------------------------------------------------------
    t_extract_0 = time.perf_counter()

    official_train_targets = sorted(
        [m for m, info in sample_plan.items() if info["tar_group"] == "official_train"]
    )
    official_val_targets = sorted(
        [m for m, info in sample_plan.items() if info["tar_group"] == "official_val"]
    )

    member_local_map_train = extract_target_members_to_scratch(
        tar_path=raw_train_tar,
        target_member_names=official_train_targets,
        scratch_split_root=raw_scratch_train,
        progress_every=progress_every,
    )
    member_local_map_val = extract_target_members_to_scratch(
        tar_path=raw_val_tar,
        target_member_names=official_val_targets,
        scratch_split_root=raw_scratch_val,
        progress_every=progress_every,
    )

    member_local_map = {}
    member_local_map.update(member_local_map_train)
    member_local_map.update(member_local_map_val)

    extract_sec = time.perf_counter() - t_extract_0

    # -------------------------------------------------------------------------
    # Build packet tasks
    # -------------------------------------------------------------------------
    tasks: List[Dict[str, Any]] = []

    for split_name in ("train", "val", "report_holdout"):
        tasks.extend(
            build_tasks_for_split(
                split_name=split_name,
                member_names=split_to_member_names[split_name],
                member_local_map=member_local_map,
                packet_size=packet_size,
                build_gnn=build_gnn,
                build_pinn=build_pinn,
                cache_root=cache_root,
                overwrite=overwrite,
            )
        )

    print(f"[INFO] total_packet_tasks={len(tasks)}")

    # ensure model split dirs exist
    if build_gnn:
        for split_name in ("train", "val", "report_holdout"):
            ensure_dir(cache_root / "gnn" / split_name)
    if build_pinn:
        for split_name in ("train", "val", "report_holdout"):
            ensure_dir(cache_root / "pinn" / split_name)

    # -------------------------------------------------------------------------
    # Run packet workers
    # -------------------------------------------------------------------------
    t_build_0 = time.perf_counter()

    split_index_entries_gnn: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "report_holdout": [],
    }
    split_index_entries_pinn: Dict[str, List[Dict[str, Any]]] = {
        "train": [],
        "val": [],
        "report_holdout": [],
    }

    processed_packets = 0
    skipped_packets = 0

    if num_workers <= 1:
        for task in tasks:
            sample_plan_subset = {m: sample_plan[m] for m in task["member_names"]}
            result = _process_packet_task_worker(
                task=task,
                sample_plan_subset=sample_plan_subset,
                build_gnn=build_gnn,
                build_pinn=build_pinn,
                verify_payload_keys=verify_payload_keys,
            )

            processed_packets += 1
            if result["skipped"]:
                skipped_packets += 1

            split_name = result["split_name"]
            if build_gnn:
                split_index_entries_gnn[split_name].extend(result["index_entries_gnn"])
            if build_pinn:
                split_index_entries_pinn[split_name].extend(result["index_entries_pinn"])

            if progress_every > 0 and processed_packets % max(1, progress_every // max(1, packet_size)) == 0:
                print(
                    f"[PACKETS] processed={processed_packets}/{len(tasks)} skipped={skipped_packets}"
                )
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            future_to_task = {}
            for task in tasks:
                sample_plan_subset = {m: sample_plan[m] for m in task["member_names"]}
                fut = ex.submit(
                    _process_packet_task_worker,
                    task,
                    sample_plan_subset,
                    build_gnn,
                    build_pinn,
                    verify_payload_keys,
                )
                future_to_task[fut] = task

            for fut in as_completed(future_to_task):
                result = fut.result()
                processed_packets += 1
                if result["skipped"]:
                    skipped_packets += 1

                split_name = result["split_name"]
                if build_gnn:
                    split_index_entries_gnn[split_name].extend(result["index_entries_gnn"])
                if build_pinn:
                    split_index_entries_pinn[split_name].extend(result["index_entries_pinn"])

                if progress_every > 0 and processed_packets % max(1, progress_every // max(1, packet_size)) == 0:
                    print(
                        f"[PACKETS] processed={processed_packets}/{len(tasks)} skipped={skipped_packets}"
                    )

    packet_build_sec = time.perf_counter() - t_build_0

    # Keep split sidecar entries deterministic
    for split_name in split_index_entries_gnn:
        split_index_entries_gnn[split_name] = sorted(
            split_index_entries_gnn[split_name],
            key=lambda x: (x["packet_file"], int(x["local_index"])),
        )
    for split_name in split_index_entries_pinn:
        split_index_entries_pinn[split_name] = sorted(
            split_index_entries_pinn[split_name],
            key=lambda x: (x["packet_file"], int(x["local_index"])),
        )

    # -------------------------------------------------------------------------
    # Write split sidecars
    # -------------------------------------------------------------------------
    if build_gnn:
        for split_name in ("train", "val", "report_holdout"):
            write_split_index_sidecar(
                cache_root=cache_root,
                model_name="gnn",
                split_name=split_name,
                index_entries=split_index_entries_gnn[split_name],
            )

    if build_pinn:
        for split_name in ("train", "val", "report_holdout"):
            write_split_index_sidecar(
                cache_root=cache_root,
                model_name="pinn",
                split_name=split_name,
                index_entries=split_index_entries_pinn[split_name],
            )

    # -------------------------------------------------------------------------
    # Write manifests
    # -------------------------------------------------------------------------
    total_elapsed = time.perf_counter() - total_t0

    summaries: List[Dict[str, Any]] = []

    if build_gnn:
        for split_name in ("train", "val", "report_holdout"):
            packet_files = sorted({e["packet_file"] for e in split_index_entries_gnn[split_name]})
            summaries.append(
                {
                    "model_name": "gnn",
                    "split_name": split_name,
                    "packet_count": len(packet_files),
                    "sample_count": len(split_index_entries_gnn[split_name]),
                }
            )

    if build_pinn:
        for split_name in ("train", "val", "report_holdout"):
            packet_files = sorted({e["packet_file"] for e in split_index_entries_pinn[split_name]})
            summaries.append(
                {
                    "model_name": "pinn",
                    "split_name": split_name,
                    "packet_count": len(packet_files),
                    "sample_count": len(split_index_entries_pinn[split_name]),
                }
            )

    manifest_common = {
        "cache_format_version": CACHE_FORMAT_VERSION,
        "created_from_config": str(config_path),
        "cache_root": str(cache_root),

        "raw_train_tar": str(raw_train_tar),
        "raw_val_tar": str(raw_val_tar),
        "processed_train_pt": str(processed_train_pt),
        "processed_val_pt": str(processed_val_pt),

        "split_protocol": {
            "official_train_archive_used_as_pool": True,
            "official_val_archive_used_as_report_holdout": True,
            "train_fraction": 0.85,
            "val_fraction": 0.15,
            "test_split_built": False,
            "split_seed": split_seed,
        },

        "preprocessing_protocol": {
            "pos_stored": "raw_vertices",
            "pos_m33_stored_auxiliary": True,
            "face_source": "Cell_Faces",
            "normal_source": "Cell_Faces_unit_face_weighted",
            "sdf_source": "exact_processed_pt_via_file_path_mapping",
            "bc_source": "raw_Fixed_Facet",
            "von_mises_normalization": "per_sample_log_gaussian",
            "packet_cache_format": True,
            "packet_size": packet_size,
            "single_pass_joint_gnn_pinn_build": bool(build_gnn and build_pinn),
        },

        "builder_runtime": {
            "num_workers": num_workers,
            "use_local_scratch": use_local_scratch,
            "scratch_root": str(run_scratch),
            "overwrite_existing": overwrite,
            "verify_during_cache_build": verify_payload_keys,
        },

        "timing": {
            "processed_sdf_map_build_sec": sdf_build_sec,
            "raw_extract_sec": extract_sec,
            "packet_build_sec": packet_build_sec,
            "total_elapsed_sec": total_elapsed,
        },

        "summaries": summaries,
    }

    if build_gnn:
        write_manifest(
            cache_root,
            "manifest_gnn.yaml",
            {
                **copy.deepcopy(manifest_common),
                "model_name": "gnn",
                "stored_fields": [
                    "sample_path",
                    "n_nodes",
                    "x",
                    "pos",
                    "pos_m33",
                    "edge_index",
                    "edge_attr",
                    "u",
                    "stress_tensor",
                    "stress_flat",
                    "von_mises",
                    "von_mises_norm",
                    "von_mises_norm_meta",
                    "sdf",
                    "boundary_distance",
                    "fixed_facet",
                    "fixed_facet_any",
                    "boundary_node_mask",
                    "boundary_or_fixed_mask",
                    "normals",
                    "cell_faces",
                    "facets",
                    "load_class_idx",
                    "load_class_onehot",
                ],
                "node_feature_layout": [
                    "pos_x", "pos_y", "pos_z",
                    "sdf_exact_processed",
                    "normal_x", "normal_y", "normal_z",
                    "fixed_facet_col0", "fixed_facet_col1",
                    "load_small", "load_medium", "load_large",
                ],
                "edge_feature_layout": [
                    "rel_pos_x", "rel_pos_y", "rel_pos_z",
                    "src_sdf", "dst_sdf",
                    "src_normal_x", "src_normal_y", "src_normal_z",
                    "dst_normal_x", "dst_normal_y", "dst_normal_z",
                ],
                "notes": [
                    "Packet-cache format only.",
                    "SDF is imported from the released processed PT files via file-path mapping.",
                    "boundary_distance is retained as alias to sdf.",
                    "GNN and PINN payloads can be built from the same raw sample in one pass.",
                ],
            },
        )

    if build_pinn:
        write_manifest(
            cache_root,
            "manifest_pinn.yaml",
            {
                **copy.deepcopy(manifest_common),
                "model_name": "pinn",
                "stored_fields": [
                    "sample_path",
                    "n_nodes",
                    "x",
                    "pos",
                    "pos_m33",
                    "edge_index",
                    "edge_attr",
                    "u",
                    "stress_tensor",
                    "stress_flat",
                    "von_mises",
                    "von_mises_norm",
                    "von_mises_norm_meta",
                    "sdf",
                    "boundary_distance",
                    "fixed_facet",
                    "fixed_facet_any",
                    "boundary_node_mask",
                    "boundary_or_fixed_mask",
                    "normals",
                    "cell_faces",
                    "facets",
                    "cell_centers",
                    "facet_centers",
                    "facet_normals",
                    "boundary_facet_mask",
                    "node_to_cell_ptr",
                    "node_to_cell_index",
                    "load_class_idx",
                    "load_class_onehot",
                ],
                "notes": [
                    "Packet-cache format only.",
                    "SDF is imported from the released processed PT files via file-path mapping.",
                    "boundary_distance is retained as alias to sdf.",
                    "PINN payload includes stronger geometry support: cell centers, facet centers, facet normals, boundary facet mask, and node-to-cell adjacency.",
                    "GNN and PINN payloads can be built from the same raw sample in one pass.",
                ],
            },
        )

    # -------------------------------------------------------------------------
    # Cleanup scratch
    # -------------------------------------------------------------------------
    if cleanup_scratch:
        try:
            shutil.rmtree(run_scratch)
        except Exception as exc:
            print(f"[WARN] Failed to delete scratch dir {run_scratch}: {exc}")

    # -------------------------------------------------------------------------
    # Final summary
    # -------------------------------------------------------------------------
    print("\n[SUMMARY]")
    print(f"  packet_tasks_total={len(tasks)}")
    print(f"  packet_tasks_processed={processed_packets}")
    print(f"  packet_tasks_skipped={skipped_packets}")

    if build_gnn:
        for split_name in ("train", "val", "report_holdout"):
            packet_files = sorted({e['packet_file'] for e in split_index_entries_gnn[split_name]})
            print(
                f"  gnn/{split_name}: samples={len(split_index_entries_gnn[split_name])} "
                f"packets={len(packet_files)}"
            )

    if build_pinn:
        for split_name in ("train", "val", "report_holdout"):
            packet_files = sorted({e['packet_file'] for e in split_index_entries_pinn[split_name]})
            print(
                f"  pinn/{split_name}: samples={len(split_index_entries_pinn[split_name])} "
                f"packets={len(packet_files)}"
            )

    print("\n[TIMING]")
    print(f"  processed_sdf_map_build_sec={sdf_build_sec:.2f}")
    print(f"  raw_extract_sec={extract_sec:.2f}")
    print(f"  packet_build_sec={packet_build_sec:.2f}")
    print(f"  total_elapsed_sec={total_elapsed:.2f}")

    print("[DONE] Packet cache build finished.")


if __name__ == "__main__":
    main()