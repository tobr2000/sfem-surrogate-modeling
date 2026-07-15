#!/usr/bin/env python3
"""
sfem_data.py

Packet-cache-only SFEM data loader / handler.

Design goals
------------
- No dependency on augment_sfem_raw_dataset.py
- No augmented loose-H5 runtime path
- No runtime preprocessing
- Only loads packet caches created by build_sfem_cache.py
- Supports:
    * GNN / GNO path via PyG Data objects
    * PINN path via dict batches
- Supports splits:
    * train
    * val
    * report_holdout
    * optional test (if present in cache)
- Exposes per-sample von-Mises normalization metadata from cache

Expected cache structure
------------------------
cache_root/
    manifest_gnn.yaml
    manifest_pinn.yaml
    gnn/
        train/
            packet_000000.pt
            packet_000001.pt
            ...
        train_index.yaml
        val/
            packet_000000.pt
            ...
        val_index.yaml
        report_holdout/
            ...
        report_holdout_index.yaml
        test/
            ...
        test_index.yaml
    pinn/
        train/
            packet_000000.pt
            ...
        train_index.yaml
        ...

Each packet file is expected to be:
{
    "cache_format_version": int,
    "model_name": "gnn" or "pinn",
    "split_name": str,
    "packet_index": int,
    "samples": [sample_dict_0, sample_dict_1, ...]
}

Each split index sidecar is expected to be:
{
    "split_name": "train",
    "model_name": "gnn",
    "num_samples": 123,
    "packet_files": ["packet_000000.pt", ...],
    "entries": [
        {"packet_file": "packet_000000.pt", "local_index": 0, "sample_path": "..."},
        ...
    ]
}
"""

from __future__ import annotations

import math
import os
import random
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset, DataLoader, Sampler

try:
    import yaml
except Exception as exc:
    raise RuntimeError("PyYAML is required for sfem_data.py") from exc

try:
    from torch_geometric.data import Data, Batch
    from torch_geometric.loader import DataLoader as PyGDataLoader
except Exception as exc:
    raise RuntimeError("torch_geometric is required for the GNN/GNO batching path.") from exc


class SFEMDataError(RuntimeError):
    pass


REQUIRED_CACHE_KEYS = {
    "cache_format_version",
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
}
REQUIRED_PINN_EXTRA_KEYS = {
    "cell_centers",
    "facet_centers",
    "facet_normals",
    "boundary_facet_mask",
    "node_to_cell_ptr",
    "node_to_cell_index",
}

@dataclass
class SplitSummary:
    name: str
    count: int


@dataclass(frozen=True)
class PacketSampleRef:
    packet_path: Path
    local_index: int
    sample_path: str

class PacketAwareBatchSampler(Sampler[List[int]]):
    """
    Train-time batch sampler that shuffles at the packet level and then drains
    one packet before moving to the next packet.

    Effect:
    - packet order is randomized each epoch
    - sample order inside each packet is randomized each epoch
    - batches stay packet-local, so workers reuse already-loaded packet payloads
    """

    def __init__(
        self,
        refs: Sequence[PacketSampleRef],
        batch_size: int,
        shuffle_packets: bool = True,
        shuffle_within_packet: bool = True,
        drop_last: bool = False,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size}")

        self.batch_size = int(batch_size)
        self.shuffle_packets = bool(shuffle_packets)
        self.shuffle_within_packet = bool(shuffle_within_packet)
        self.drop_last = bool(drop_last)

        packet_to_indices: "OrderedDict[str, List[int]]" = OrderedDict()
        for idx, ref in enumerate(refs):
            key = str(ref.packet_path)
            if key not in packet_to_indices:
                packet_to_indices[key] = []
            packet_to_indices[key].append(idx)

        self._packet_to_indices = packet_to_indices

    def __iter__(self):
        packet_keys = list(self._packet_to_indices.keys())
        if self.shuffle_packets:
            random.shuffle(packet_keys)

        for packet_key in packet_keys:
            indices = list(self._packet_to_indices[packet_key])
            if self.shuffle_within_packet:
                random.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                if len(batch) < self.batch_size and self.drop_last:
                    continue
                yield batch

    def __len__(self) -> int:
        total = 0
        for indices in self._packet_to_indices.values():
            if self.drop_last:
                total += len(indices) // self.batch_size
            else:
                total += math.ceil(len(indices) / self.batch_size)
        return total

def set_cwd_to_script_dir() -> Path:
    script_dir = Path(__file__).resolve().parent
    os.chdir(script_dir)
    return script_dir


def load_yaml_file(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"YAML file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = yaml.safe_load(f)
    if not isinstance(obj, dict):
        raise SFEMDataError(f"Expected YAML mapping in {path}, got {type(obj)}")
    return obj


def _as_cpu_tensor(x: Any) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu()
    return torch.as_tensor(x)


def _validate_cached_sample(obj: Dict[str, Any], context: str) -> None:
    if not isinstance(obj, dict):
        raise SFEMDataError(f"Cached sample must be a dict, got {type(obj)} in {context}")

    missing = REQUIRED_CACHE_KEYS.difference(obj.keys())
    if missing:
        raise SFEMDataError(
            f"Cached sample is missing required keys in {context}: {sorted(missing)}"
        )

def _validate_cached_pinn_sample(obj: Dict[str, Any], context: str) -> None:
    _validate_cached_sample(obj, context)

    missing = REQUIRED_PINN_EXTRA_KEYS.difference(obj.keys())
    if missing:
        raise SFEMDataError(
            f"Cached PINN sample is missing required extra keys in {context}: {sorted(missing)}"
        )

def _validate_packet_obj(packet_obj: Dict[str, Any], packet_path: Path) -> List[Dict[str, Any]]:
    if not isinstance(packet_obj, dict):
        raise SFEMDataError(
            f"Packet file must contain a dict, got {type(packet_obj)} from {packet_path}"
        )

    if "samples" not in packet_obj:
        raise SFEMDataError(f"Packet file missing 'samples' key: {packet_path}")

    model_name = str(packet_obj.get("model_name", "")).strip().lower()

    samples = packet_obj["samples"]
    if not isinstance(samples, list):
        raise SFEMDataError(
            f"Packet 'samples' must be a list, got {type(samples)} in {packet_path}"
        )

    for i, sample in enumerate(samples):
        if model_name == "pinn":
            _validate_cached_pinn_sample(sample, context=f"{packet_path}[samples][{i}]")
        else:
            _validate_cached_sample(sample, context=f"{packet_path}[samples][{i}]")

    return samples


def _vm_norm_meta_to_tensors(meta: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    if not isinstance(meta, dict):
        raise SFEMDataError(f"von_mises_norm_meta must be dict, got {type(meta)}")

    for key in ("eps", "mean", "std"):
        if key not in meta:
            raise SFEMDataError(f"von_mises_norm_meta missing key={key!r}")

    return {
        "vm_norm_eps": torch.tensor([float(meta["eps"])], dtype=torch.float32),
        "vm_norm_mean": torch.tensor([float(meta["mean"])], dtype=torch.float32),
        "vm_norm_std": torch.tensor([float(meta["std"])], dtype=torch.float32),
    }


def load_packet_index(split_index_path: Path, split_dir: Path) -> List[PacketSampleRef]:
    sidecar = load_yaml_file(split_index_path)

    entries = sidecar.get("entries", None)
    if not isinstance(entries, list):
        raise SFEMDataError(
            f"Split index must contain a list under 'entries': {split_index_path}"
        )

    refs: List[PacketSampleRef] = []
    for i, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise SFEMDataError(
                f"Split index entry {i} must be dict, got {type(entry)} in {split_index_path}"
            )

        if "packet_file" not in entry:
            raise SFEMDataError(
                f"Split index entry {i} missing 'packet_file' in {split_index_path}"
            )
        if "local_index" not in entry:
            raise SFEMDataError(
                f"Split index entry {i} missing 'local_index' in {split_index_path}"
            )
        if "sample_path" not in entry:
            raise SFEMDataError(
                f"Split index entry {i} missing 'sample_path' in {split_index_path}"
            )

        packet_path = (split_dir / str(entry["packet_file"])).resolve()
        if not packet_path.exists():
            raise FileNotFoundError(
                f"Packet file referenced by index does not exist: {packet_path}"
            )

        refs.append(
            PacketSampleRef(
                packet_path=packet_path,
                local_index=int(entry["local_index"]),
                sample_path=str(entry["sample_path"]),
            )
        )

    declared_num_samples = sidecar.get("num_samples", None)
    if declared_num_samples is not None and int(declared_num_samples) != len(refs):
        raise SFEMDataError(
            f"Split index num_samples mismatch in {split_index_path}: "
            f"declared={declared_num_samples}, actual={len(refs)}"
        )

    return refs


class PacketCacheMixin:
    """
    Worker-local packet cache.

    Each DataLoader worker gets its own dataset instance, so keeping a small
    in-memory LRU cache of packet payloads here is safe and avoids re-loading
    packet files when the sampler stays packet-local.
    """

    def __init__(self, packet_cache_size: int = 1) -> None:
        self._packet_cache_size = max(1, int(packet_cache_size))
        self._packet_cache: "OrderedDict[Path, List[Dict[str, Any]]]" = OrderedDict()

    def _load_packet_samples(self, packet_path: Path) -> List[Dict[str, Any]]:
        cached = self._packet_cache.get(packet_path, None)
        if cached is not None:
            self._packet_cache.move_to_end(packet_path)
            return cached

        packet_obj = torch.load(packet_path, map_location="cpu", weights_only=False)
        samples = _validate_packet_obj(packet_obj, packet_path)

        self._packet_cache[packet_path] = samples
        self._packet_cache.move_to_end(packet_path)

        while len(self._packet_cache) > self._packet_cache_size:
            self._packet_cache.popitem(last=False)

        return samples

    def _load_sample_from_ref(self, ref: PacketSampleRef) -> Dict[str, Any]:
        samples = self._load_packet_samples(ref.packet_path)

        if ref.local_index < 0 or ref.local_index >= len(samples):
            raise SFEMDataError(
                f"Packet local_index out of range: packet={ref.packet_path}, "
                f"local_index={ref.local_index}, packet_len={len(samples)}"
            )

        obj = samples[ref.local_index]
        _validate_cached_sample(
            obj,
            context=f"{ref.packet_path}[samples][{ref.local_index}]"
        )
        return obj


class CachedGNNPacketDataset(PacketCacheMixin, Dataset):
    def __init__(self, refs: Sequence[PacketSampleRef], packet_cache_size: int = 1) -> None:
        super().__init__(packet_cache_size=packet_cache_size)
        self.refs = list(refs)

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Data:
        ref = self.refs[idx]
        obj = self._load_sample_from_ref(ref)
        vm_meta = _vm_norm_meta_to_tensors(obj["von_mises_norm_meta"])

        payload = dict(
            x=obj["x"],
            pos=obj["pos"],
            pos_m33=obj["pos_m33"],
            edge_index=obj["edge_index"],
            edge_attr=obj["edge_attr"],
            u=obj["u"],
            stress_tensor=obj["stress_tensor"],
            stress_flat=obj["stress_flat"],
            von_mises=obj["von_mises"],
            von_mises_norm=obj["von_mises_norm"],
            sdf=obj["sdf"],
            boundary_distance=obj["boundary_distance"],
            fixed_facet=obj["fixed_facet"],
            fixed_facet_any=obj["fixed_facet_any"],
            boundary_node_mask=obj["boundary_node_mask"],
            boundary_or_fixed_mask=obj["boundary_or_fixed_mask"],
            normals=obj["normals"],
            cell_faces=obj["cell_faces"],
            facets=obj["facets"],
            load_class_idx=obj["load_class_idx"],
            load_class_onehot=obj["load_class_onehot"],
            sample_path=obj["sample_path"],
            n_nodes=torch.tensor([int(obj["n_nodes"])], dtype=torch.long),
            **vm_meta,
        )

        return Data(**payload)


class CachedPINNPacketDataset(PacketCacheMixin, Dataset):
    def __init__(self, refs: Sequence[PacketSampleRef], packet_cache_size: int = 1) -> None:
        super().__init__(packet_cache_size=packet_cache_size)
        self.refs = list(refs)

    def __len__(self) -> int:
        return len(self.refs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ref = self.refs[idx]
        obj = self._load_sample_from_ref(ref)
        _validate_cached_pinn_sample(obj, context=f"{ref.packet_path}[samples][{ref.local_index}]")
        vm_meta = _vm_norm_meta_to_tensors(obj["von_mises_norm_meta"])

        out = dict(obj)
        out.update(vm_meta)
        return out


def collate_pinn(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    if len(batch) == 0:
        raise SFEMDataError("Empty PINN batch received in collate_pinn")


    node_keys = [
        "pos",
        "pos_m33",
        "u",
        "stress_tensor",
        "stress_flat",
        "von_mises",
        "von_mises_norm",
        "fixed_facet",
        "fixed_facet_any",
        "normals",
        "sdf",
        "boundary_distance",
        "boundary_node_mask",
        "boundary_or_fixed_mask",
        "x",
    ]

    n_nodes_per_sample = [int(item["n_nodes"]) for item in batch]

    ptr = [0]
    for n in n_nodes_per_sample:
        ptr.append(ptr[-1] + n)

    out: Dict[str, Any] = {}

    for key in node_keys:
        out[key] = torch.cat([_as_cpu_tensor(item[key]) for item in batch], dim=0)
    out["load_class_idx"] = torch.cat(
        [_as_cpu_tensor(item["load_class_idx"]).view(-1).long() for item in batch],
        dim=0,
    )
    out["load_class_onehot"] = torch.cat(
        [_as_cpu_tensor(item["load_class_onehot"]).view(-1, 3).float() for item in batch],
        dim=0,
    )

    out["vm_norm_eps"] = torch.cat(
        [_as_cpu_tensor(item["vm_norm_eps"]).view(-1) for item in batch],
        dim=0,
    )
    out["vm_norm_mean"] = torch.cat(
        [_as_cpu_tensor(item["vm_norm_mean"]).view(-1) for item in batch],
        dim=0,
    )
    out["vm_norm_std"] = torch.cat(
        [_as_cpu_tensor(item["vm_norm_std"]).view(-1) for item in batch],
        dim=0,
    )

    sample_paths: List[str] = []
    for item in batch:
        sp = item["sample_path"]
        if isinstance(sp, list):
            sample_paths.extend([str(x) for x in sp])
        else:
            sample_paths.append(str(sp))
    out["sample_path"] = sample_paths

    out["n_nodes"] = torch.tensor(n_nodes_per_sample, dtype=torch.long)
    out["batch"] = torch.cat(
        [torch.full((n,), fill_value=i, dtype=torch.long) for i, n in enumerate(n_nodes_per_sample)],
        dim=0,
    )
    out["ptr"] = torch.tensor(ptr, dtype=torch.long)
    # Collate richer PINN geometry fields
    cell_centers_list = []
    facet_centers_list = []
    facet_normals_list = []
    boundary_facet_mask_list = []

    node_to_cell_ptr_list = []
    node_to_cell_index_list = []

    cell_offset = 0
    for item in batch:
        cell_centers = _as_cpu_tensor(item["cell_centers"]).float()
        facet_centers = _as_cpu_tensor(item["facet_centers"]).float()
        facet_normals = _as_cpu_tensor(item["facet_normals"]).float()
        boundary_facet_mask = _as_cpu_tensor(item["boundary_facet_mask"]).float()

        node_to_cell_ptr = _as_cpu_tensor(item["node_to_cell_ptr"]).long()
        node_to_cell_index = _as_cpu_tensor(item["node_to_cell_index"]).long()

        cell_centers_list.append(cell_centers)
        facet_centers_list.append(facet_centers)
        facet_normals_list.append(facet_normals)
        boundary_facet_mask_list.append(boundary_facet_mask)

        # CSR-like packing with cell-index offset
        if len(node_to_cell_ptr_list) == 0:
            node_to_cell_ptr_list.append(node_to_cell_ptr)
        else:
            prev_last = int(node_to_cell_ptr_list[-1][-1].item())
            shifted_ptr = node_to_cell_ptr[1:] + prev_last
            node_to_cell_ptr_list.append(shifted_ptr)

        node_to_cell_index_list.append(node_to_cell_index + cell_offset)
        cell_offset += int(cell_centers.shape[0])

    out["cell_centers"] = torch.cat(cell_centers_list, dim=0)
    out["facet_centers"] = torch.cat(facet_centers_list, dim=0)
    out["facet_normals"] = torch.cat(facet_normals_list, dim=0)
    out["boundary_facet_mask"] = torch.cat(boundary_facet_mask_list, dim=0)

    out["node_to_cell_ptr"] = torch.cat(node_to_cell_ptr_list, dim=0)
    out["node_to_cell_index"] = torch.cat(node_to_cell_index_list, dim=0)
    out["n_cells"] = torch.tensor(
        [int(_as_cpu_tensor(item["cell_centers"]).shape[0]) for item in batch],
        dtype=torch.long,
    )
    out["n_facets"] = torch.tensor(
        [int(_as_cpu_tensor(item["facet_centers"]).shape[0]) for item in batch],
        dtype=torch.long,
    )

    cell_faces_list = []
    facets_list = []
    edge_index_list = []
    edge_attr_list = []

    for offset, item in zip(ptr[:-1], batch):
        cell_faces_list.append(_as_cpu_tensor(item["cell_faces"]).long() + offset)
        facets_list.append(_as_cpu_tensor(item["facets"]).long() + offset)
        edge_index_list.append(_as_cpu_tensor(item["edge_index"]).long() + offset)
        edge_attr_list.append(_as_cpu_tensor(item["edge_attr"]).float())

    out["cell_faces"] = torch.cat(cell_faces_list, dim=0)
    out["facets"] = torch.cat(facets_list, dim=0)
    out["edge_index"] = (
        torch.cat(edge_index_list, dim=1)
        if len(edge_index_list) > 0
        else torch.zeros((2, 0), dtype=torch.long)
    )
    out["edge_attr"] = (
        torch.cat(edge_attr_list, dim=0)
        if len(edge_attr_list) > 0
        else torch.zeros((0, 11), dtype=torch.float32)
    )

    return out


def summarize_gnn_batch(batch: Batch) -> Dict[str, Any]:
    summary = {
        "batch_type": type(batch).__name__,
        "x": tuple(batch.x.shape),
        "pos": tuple(batch.pos.shape),
        "pos_m33": tuple(batch.pos_m33.shape),
        "edge_index": tuple(batch.edge_index.shape),
        "edge_attr": tuple(batch.edge_attr.shape),
        "u": tuple(batch.u.shape),
        "stress_tensor": tuple(batch.stress_tensor.shape),
        "von_mises": tuple(batch.von_mises.shape),
        "von_mises_norm": tuple(batch.von_mises_norm.shape),
        "sdf": tuple(batch.sdf.shape),
        "fixed_facet": tuple(batch.fixed_facet.shape),
        "samples_in_batch": int(batch.num_graphs),
        "total_nodes": int(batch.x.shape[0]),
    }
    if hasattr(batch, "vm_norm_mean"):
        summary["vm_norm_mean"] = tuple(batch.vm_norm_mean.shape)
        summary["vm_norm_std"] = tuple(batch.vm_norm_std.shape)
        summary["vm_norm_eps"] = tuple(batch.vm_norm_eps.shape)
    return summary


def summarize_pinn_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "batch_type": type(batch).__name__,
        "x": tuple(batch["x"].shape),
        "pos": tuple(batch["pos"].shape),
        "pos_m33": tuple(batch["pos_m33"].shape),
        "edge_index": tuple(batch["edge_index"].shape),
        "edge_attr": tuple(batch["edge_attr"].shape),
        "u": tuple(batch["u"].shape),
        "stress_tensor": tuple(batch["stress_tensor"].shape),
        "von_mises": tuple(batch["von_mises"].shape),
        "von_mises_norm": tuple(batch["von_mises_norm"].shape),
        "sdf": tuple(batch["sdf"].shape),
        "fixed_facet": tuple(batch["fixed_facet"].shape),
        "cell_centers": tuple(batch["cell_centers"].shape),
        "facet_centers": tuple(batch["facet_centers"].shape),
        "facet_normals": tuple(batch["facet_normals"].shape),
        "boundary_facet_mask": tuple(batch["boundary_facet_mask"].shape),
        "node_to_cell_ptr": tuple(batch["node_to_cell_ptr"].shape),
        "node_to_cell_index": tuple(batch["node_to_cell_index"].shape),
        "samples_in_batch": int(batch["load_class_idx"].shape[0]),
        "total_nodes": int(batch["x"].shape[0]),
        "total_cells": int(batch["cell_centers"].shape[0]),
        "total_facets": int(batch["facet_centers"].shape[0]),
        "vm_norm_mean": tuple(batch["vm_norm_mean"].shape),
        "vm_norm_std": tuple(batch["vm_norm_std"].shape),
        "vm_norm_eps": tuple(batch["vm_norm_eps"].shape),
    }


def _load_split_refs_for_model(
    cache_root: Path,
    model_name: str,
    split_order: Sequence[str],
) -> Dict[str, List[PacketSampleRef]]:
    model_root = cache_root / model_name
    if not model_root.exists():
        raise FileNotFoundError(f"Model cache root does not exist: {model_root}")

    out: Dict[str, List[PacketSampleRef]] = {}
    for split_name in split_order:
        split_dir = model_root / split_name
        split_index_path = model_root / f"{split_name}_index.yaml"

        if split_dir.exists() and split_index_path.exists():
            refs = load_packet_index(split_index_path, split_dir)
            out[split_name] = refs
        else:
            out[split_name] = []

    return out


def prepare_sfem_batches(
    cache_root: str | Path = "./sfem_cache",
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = False,
    shuffle_train: bool = True,
    gnn_batch_size: Optional[int] = None,
    pinn_batch_size: Optional[int] = None,
    gnn_num_workers: Optional[int] = None,
    pinn_num_workers: Optional[int] = None,
    gnn_pin_memory: Optional[bool] = None,
    pinn_pin_memory: Optional[bool] = None,
    persistent_workers: bool = False,
    prefetch_factor: Optional[int] = None,
    packet_aware_shuffle_train: bool = True,
    packet_cache_size: int = 4,
    source_mode: str = "cached_pt",
    **_: Any,
) -> Dict[str, Any]:
    """
    Packet-cache-only loader.

    Extra kwargs are accepted and ignored intentionally so older call sites
    do not crash immediately while the rest of the pipeline is being patched.
    """
    t_total_0 = time.perf_counter()

    source_mode = str(source_mode).lower()
    if source_mode != "cached_pt":
        raise SFEMDataError(
            f"sfem_data.py is now cache-only. Expected source_mode='cached_pt', got {source_mode!r}"
        )

    cache_root = Path(cache_root).expanduser().resolve()
    if not cache_root.exists():
        raise FileNotFoundError(f"Cache root does not exist: {cache_root}")

    print(f"[INFO] source_mode={source_mode}")
    print(f"[INFO] cache_root={cache_root}")

    gnn_manifest = load_yaml_file(cache_root / "manifest_gnn.yaml")
    pinn_manifest = load_yaml_file(cache_root / "manifest_pinn.yaml")

    gnn_batch_size = int(batch_size if gnn_batch_size is None else gnn_batch_size)
    pinn_batch_size = int(batch_size if pinn_batch_size is None else pinn_batch_size)
    gnn_num_workers = int(num_workers if gnn_num_workers is None else gnn_num_workers)
    pinn_num_workers = int(num_workers if pinn_num_workers is None else pinn_num_workers)
    gnn_pin_memory = bool(pin_memory if gnn_pin_memory is None else gnn_pin_memory)
    pinn_pin_memory = bool(pin_memory if pinn_pin_memory is None else pinn_pin_memory)

    split_order = ["train", "val", "report_holdout", "test"]

    gnn_split_refs = _load_split_refs_for_model(cache_root, "gnn", split_order)
    pinn_split_refs = _load_split_refs_for_model(cache_root, "pinn", split_order)

    active_splits = [
        split_name
        for split_name in split_order
        if len(gnn_split_refs[split_name]) > 0 and len(pinn_split_refs[split_name]) > 0
    ]

    if "train" not in active_splits or "val" not in active_splits:
        raise SFEMDataError(
            f"Cache must contain at least train and val splits. Active splits={active_splits}"
        )

    gnn_datasets = {
        split_name: CachedGNNPacketDataset(
            gnn_split_refs[split_name],
            packet_cache_size=packet_cache_size,
        )
        for split_name in active_splits
    }
    pinn_datasets = {
        split_name: CachedPINNPacketDataset(
            pinn_split_refs[split_name],
            packet_cache_size=packet_cache_size,
        )
        for split_name in active_splits
    }

    split_summaries = {
        name: SplitSummary(name=name, count=len(gnn_split_refs[name]))
        for name in active_splits
    }

    loader_kwargs_gnn = {
        "num_workers": gnn_num_workers,
        "pin_memory": gnn_pin_memory,
        "persistent_workers": bool(persistent_workers and gnn_num_workers > 0),
    }
    if gnn_num_workers > 0 and prefetch_factor is not None:
        loader_kwargs_gnn["prefetch_factor"] = int(prefetch_factor)

    loader_kwargs_pinn = {
        "num_workers": pinn_num_workers,
        "pin_memory": pinn_pin_memory,
        "persistent_workers": bool(persistent_workers and pinn_num_workers > 0),
        "collate_fn": collate_pinn,
    }
    if pinn_num_workers > 0 and prefetch_factor is not None:
        loader_kwargs_pinn["prefetch_factor"] = int(prefetch_factor)

    def _make_gnn_loader(split_name: str) -> PyGDataLoader:
        if split_name == "train" and shuffle_train and packet_aware_shuffle_train:
            batch_sampler = PacketAwareBatchSampler(
                refs=gnn_split_refs[split_name],
                batch_size=gnn_batch_size,
                shuffle_packets=True,
                shuffle_within_packet=True,
                drop_last=False,
            )
            return PyGDataLoader(
                gnn_datasets[split_name],
                batch_sampler=batch_sampler,
                **loader_kwargs_gnn,
            )

        return PyGDataLoader(
            gnn_datasets[split_name],
            batch_size=gnn_batch_size,
            shuffle=(shuffle_train if split_name == "train" else False),
            **loader_kwargs_gnn,
        )

    def _make_pinn_loader(split_name: str) -> DataLoader:
        if split_name == "train" and shuffle_train and packet_aware_shuffle_train:
            batch_sampler = PacketAwareBatchSampler(
                refs=pinn_split_refs[split_name],
                batch_size=pinn_batch_size,
                shuffle_packets=True,
                shuffle_within_packet=True,
                drop_last=False,
            )
            return DataLoader(
                pinn_datasets[split_name],
                batch_sampler=batch_sampler,
                **loader_kwargs_pinn,
            )

        return DataLoader(
            pinn_datasets[split_name],
            batch_size=pinn_batch_size,
            shuffle=(shuffle_train if split_name == "train" else False),
            **loader_kwargs_pinn,
        )

    t_gnn_0 = time.perf_counter()
    gnn_loaders = {
        split_name: _make_gnn_loader(split_name)
        for split_name in active_splits
    }
    gnn_loader_setup_sec = time.perf_counter() - t_gnn_0

    t_pinn_0 = time.perf_counter()
    pinn_loaders = {
        split_name: _make_pinn_loader(split_name)
        for split_name in active_splits
    }
    pinn_loader_setup_sec = time.perf_counter() - t_pinn_0

    gnn_train_batch = next(iter(gnn_loaders["train"]))
    pinn_train_batch = next(iter(pinn_loaders["train"]))

    total_prepare_sec = time.perf_counter() - t_total_0

    return {
        "config": {
            "cache_root": str(cache_root),
            "source_mode": source_mode,
            "batch_size": batch_size,
            "num_workers": num_workers,
            "pin_memory": pin_memory,
            "shuffle_train": shuffle_train,
            "gnn_batch_size": gnn_batch_size,
            "pinn_batch_size": pinn_batch_size,
            "gnn_num_workers": gnn_num_workers,
            "pinn_num_workers": pinn_num_workers,
            "gnn_pin_memory": gnn_pin_memory,
            "pinn_pin_memory": pinn_pin_memory,
            "persistent_workers": persistent_workers,
            "prefetch_factor": prefetch_factor,
            "packet_aware_shuffle_train": packet_aware_shuffle_train,
            "packet_cache_size": packet_cache_size,
        },
        "splits": {
            name: {
                "count": split_summaries[name].count,
                "packet_refs": [
                    {
                        "packet_path": str(ref.packet_path),
                        "local_index": ref.local_index,
                        "sample_path": ref.sample_path,
                    }
                    for ref in gnn_split_refs[name]
                ],
            }
            for name in active_splits
        },
        "schema_summaries": {},
        "target_stats": {},
        "normalization_stats": {
            "mode": "per_sample_log_gaussian",
            "from_manifest_gnn": gnn_manifest.get("preprocessing_protocol", {}),
            "from_manifest_pinn": pinn_manifest.get("preprocessing_protocol", {}),
        },
        "gnn": {
            "datasets": gnn_datasets,
            "loaders": gnn_loaders,
            "train_batch_example": gnn_train_batch,
            "train_batch_summary": summarize_gnn_batch(gnn_train_batch),
            "node_feature_layout": gnn_manifest.get("node_feature_layout", []),
            "edge_feature_layout": gnn_manifest.get("edge_feature_layout", []),
            "loader_setup_sec": gnn_loader_setup_sec,
            "manifest": gnn_manifest,
        },
        "pinn": {
            "datasets": pinn_datasets,
            "loaders": pinn_loaders,
            "train_batch_example": pinn_train_batch,
            "train_batch_summary": summarize_pinn_batch(pinn_train_batch),
            "pinn_extra_geometry_fields": [
                "cell_centers",
                "facet_centers",
                "facet_normals",
                "boundary_facet_mask",
                "node_to_cell_ptr",
                "node_to_cell_index",
            ],
            "loader_setup_sec": pinn_loader_setup_sec,
            "manifest": pinn_manifest,
        },
        "timing": {
            "gnn_loader_setup_sec": gnn_loader_setup_sec,
            "pinn_loader_setup_sec": pinn_loader_setup_sec,
            "total_prepare_sec": total_prepare_sec,
        },
    }


def _print_split_summary(split_info: Dict[str, Any]) -> None:
    print("\n[SPLIT SUMMARY]")
    for split_name, info in split_info.items():
        print(f"  {split_name}_samples={info['count']}")


def _print_batch_summary(title: str, summary: Dict[str, Any]) -> None:
    print(f"\n[BATCH SUMMARY] {title}")
    for key, value in summary.items():
        print(f"  {key}={value}")


def main() -> None:
    script_dir = set_cwd_to_script_dir()
    print(f"[INFO] cwd={Path.cwd()}")
    print(f"[INFO] script_dir={script_dir}")

    results = prepare_sfem_batches(
        cache_root="./sfem_cache",
        batch_size=4,
        num_workers=0,
        pin_memory=False,
        shuffle_train=True,
        source_mode="cached_pt",
    )

    _print_split_summary(results["splits"])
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

    print("\n[DONE] Cached SFEM data preparation test finished.")


if __name__ == "__main__":
    main()