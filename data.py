# -*- coding: utf-8 -*-
# data.py

import os
import json
import hashlib
import warnings
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch_geometric.data import Data, Dataset
from typing import Optional, Tuple
from Bio.PDB import PDBParser
from config import Config

# ==========================================
# 1. 全局常量与初始化
# ==========================================
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_pdb_parser = PDBParser(QUIET=True)
GRAPH_EDGE_FAILURES = {}
PT_TENSOR_CACHE = {}
GRAPH_EDGE_CACHE = {}
SAMPLE_DATA_CACHE = {}
ENABLE_RUNTIME_DATA_CACHE = os.environ.get("ACP_DISABLE_DATA_CACHE", "0") != "1"
ENABLE_GRAPH_EDGE_DISK_CACHE = os.environ.get("ACP_DISABLE_GRAPH_EDGE_DISK_CACHE", "0") != "1"
ENABLE_SAMPLE_DATA_CACHE = os.environ.get("ACP_DISABLE_SAMPLE_DATA_CACHE", "0") != "1"
PRELOAD_SAMPLE_DATA_CACHE = os.environ.get("ACP_PRELOAD_SAMPLE_DATA_CACHE", "0") == "1"
GRAPH_EDGE_DISK_CACHE_DIRNAME = os.environ.get("ACP_GRAPH_EDGE_CACHE_DIRNAME", "_graph_edge_cache")
GRAPH_EDGE_DISK_CACHE_ROOT = os.environ.get("ACP_GRAPH_EDGE_CACHE_ROOT", "").strip() or None


def _record_graph_edge_failure(pdb_path: str, reason: str, detail: str = ""):
    key = (str(pdb_path), str(reason), str(detail))
    entry = GRAPH_EDGE_FAILURES.setdefault(
        key,
        {
            "pdb_path": str(pdb_path),
            "reason": str(reason),
            "detail": str(detail),
            "count": 0,
        },
    )
    entry["count"] += 1


def clear_graph_edge_failures():
    GRAPH_EDGE_FAILURES.clear()


def clear_runtime_data_caches():
    PT_TENSOR_CACHE.clear()
    GRAPH_EDGE_CACHE.clear()
    SAMPLE_DATA_CACHE.clear()


def get_graph_edge_failures():
    return sorted(GRAPH_EDGE_FAILURES.values(), key=lambda item: (item["pdb_path"], item["reason"]))


def write_graph_edge_failure_report(path: str):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    failures = get_graph_edge_failures()
    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_unique_failures": len(failures),
                "failures": failures,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    return path


def _file_cache_fingerprint(path: str):
    resolved = str(Path(path).expanduser().resolve())
    stat = os.stat(resolved)
    return resolved, int(stat.st_mtime_ns), int(stat.st_size)


def _sample_label_tensor(row: pd.Series) -> torch.Tensor:
    return torch.tensor(
        np.array(json.loads(row["y_multi"]), dtype=np.float32),
        dtype=torch.float,
    ).unsqueeze(0)


def _sample_data_cache_key(
    *,
    pt_path: str,
    pdb_path: str,
    threshold: float,
    num_rbf: int,
    add_sequence_edges: bool,
    add_self_loops: bool,
    use_edge_type: bool,
    y_multi: str,
) -> str:
    payload = {
        "pt": _file_cache_fingerprint(pt_path),
        "pdb": _file_cache_fingerprint(pdb_path),
        "threshold": float(threshold),
        "num_rbf": int(num_rbf),
        "add_sequence_edges": bool(add_sequence_edges),
        "add_self_loops": bool(add_self_loops),
        "use_edge_type": bool(use_edge_type),
        "y_multi": str(y_multi),
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _graph_edge_cache_key(
    pdb_path: str,
    threshold: float,
    num_rbf: int,
    add_sequence_edges: bool,
    add_self_loops: bool,
    use_edge_type: bool,
) -> str:
    fingerprint = _file_cache_fingerprint(pdb_path)
    payload = {
        "pdb_path": fingerprint[0],
        "mtime_ns": fingerprint[1],
        "size": fingerprint[2],
        "threshold": float(threshold),
        "num_rbf": int(num_rbf),
        "add_sequence_edges": bool(add_sequence_edges),
        "add_self_loops": bool(add_self_loops),
        "use_edge_type": bool(use_edge_type),
    }
    digest = hashlib.sha1(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return digest


def _resolve_graph_edge_cache_root(cache_root: Optional[str], pdb_path: str) -> Path:
    if cache_root:
        return Path(cache_root).expanduser().resolve()
    if GRAPH_EDGE_DISK_CACHE_ROOT:
        return Path(GRAPH_EDGE_DISK_CACHE_ROOT).expanduser().resolve()
    return Path(pdb_path).expanduser().resolve().parent / GRAPH_EDGE_DISK_CACHE_DIRNAME


def _graph_edge_disk_cache_path(
    pdb_path: str,
    threshold: float,
    num_rbf: int,
    add_sequence_edges: bool,
    add_self_loops: bool,
    use_edge_type: bool,
    cache_root: Optional[str],
) -> Path:
    cache_dir = _resolve_graph_edge_cache_root(cache_root, pdb_path)
    cache_key = _graph_edge_cache_key(
        pdb_path,
        threshold=threshold,
        num_rbf=num_rbf,
        add_sequence_edges=add_sequence_edges,
        add_self_loops=add_self_loops,
        use_edge_type=use_edge_type,
    )
    return cache_dir / f"{cache_key}.pt"


def _load_graph_edge_disk_cache(cache_path: Path, edge_dim: int):
    if not cache_path.exists():
        return None
    try:
        payload = _safe_torch_load_allow_objects(str(cache_path), map_location="cpu")
        edge_index = payload.get("edge_index")
        edge_attr = payload.get("edge_attr")
        if not isinstance(edge_index, torch.Tensor) or not isinstance(edge_attr, torch.Tensor):
            return None
        if edge_index.ndim != 2 or edge_index.shape[0] != 2:
            return None
        if edge_attr.ndim != 2 or edge_attr.shape[1] != edge_dim:
            return None
        return edge_index.contiguous(), edge_attr.contiguous()
    except Exception:
        return None


def _save_graph_edge_disk_cache(cache_path: Path, edge_index: torch.Tensor, edge_attr: torch.Tensor):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".tmp.{os.getpid()}.pt")
    payload = {
        "edge_index": edge_index.cpu().contiguous(),
        "edge_attr": edge_attr.cpu().contiguous(),
    }
    torch.save(payload, tmp_path)
    os.replace(tmp_path, cache_path)


def resolve_data_path(path_value: str) -> str:
    """Resolve dataset paths after moving the repository to another machine."""
    raw_path = str(path_value).strip()
    if not raw_path:
        return raw_path

    candidates = [raw_path]
    normalized = raw_path.replace("\\", "/")

    if not os.path.isabs(raw_path):
        candidates.append(os.path.join(os.getcwd(), raw_path))
        candidates.append(os.path.join(_THIS_DIR, raw_path))

    if normalized.startswith("datasets/"):
        candidates.append(os.path.join(_THIS_DIR, *normalized.split("/")))

    marker = "/datasets/"
    if marker in normalized:
        suffix = normalized.split(marker, 1)[1]
        candidates.append(os.path.join(_THIS_DIR, "datasets", *suffix.split("/")))

    seen = set()
    for candidate in candidates:
        candidate = os.path.normpath(candidate)
        if candidate in seen:
            continue
        seen.add(candidate)
        if os.path.exists(candidate):
            return candidate
    return raw_path


def _row_value(row: pd.Series, key: str) -> str:
    if key in row.index and pd.notna(row[key]):
        return str(row[key]).strip()
    return ""


def _dataset_base_dir(dataset_root: Optional[str]) -> Optional[Path]:
    if not dataset_root:
        return None
    root = Path(dataset_root).expanduser()
    if root.name.endswith("-10fold"):
        return root.parent
    if (root / "sequence_embeddings").exists() or (root / "structure_versions").exists():
        return root
    if (root.parent / "sequence_embeddings").exists() or (root.parent / "structure_versions").exists():
        return root.parent
    return root


def _dedupe_paths(paths):
    seen = set()
    ordered = []
    for item in paths:
        if item is None:
            continue
        resolved = str(Path(item))
        if resolved in seen:
            continue
        seen.add(resolved)
        ordered.append(Path(item))
    return ordered


def resolve_feature_path_from_row(
    row: pd.Series,
    *,
    dataset_root: Optional[str] = None,
    pt_root: Optional[str] = None,
) -> str:
    sample_id = _row_value(row, "id")

    base_dir = _dataset_base_dir(dataset_root)
    candidate_roots = []
    if pt_root:
        candidate_roots.append(Path(pt_root).expanduser())
    if base_dir:
        seq_root = base_dir / "sequence_embeddings"
        candidate_roots.extend(
            seq_root / slug
            for slug in [
                "esm2_t6",
                "esmc_600m",
                "esm2_t12",
                "esm2_t30",
                "esm2_t33",
                "esm2_t36",
                "esm3",
                "esmc_300m",
            ]
        )
        if seq_root.exists():
            candidate_roots.extend(child for child in sorted(seq_root.iterdir()) if child.is_dir())
    for root in _dedupe_paths(candidate_roots):
        if not sample_id:
            continue
        candidate = root / f"{sample_id}.pt"
        resolved = resolve_data_path(str(candidate))
        if os.path.exists(resolved):
            return resolved
    raise FileNotFoundError(
        f"Cannot resolve PT feature path for id={sample_id or '<missing>'}; "
        f"dataset_root={dataset_root or '<none>'}, pt_root={pt_root or '<none>'}."
    )


def resolve_structure_path_from_row(
    row: pd.Series,
    *,
    pdb_root: Optional[str] = None,
    dataset_root: Optional[str] = None,
) -> str:
    sample_id = _row_value(row, "id")

    if pdb_root and sample_id:
        candidate = os.path.join(str(pdb_root), f"{sample_id}.pdb")
        resolved = resolve_data_path(candidate)
        if os.path.exists(resolved):
            return resolved

    base_dir = _dataset_base_dir(dataset_root)
    if base_dir and sample_id:
        candidate_roots = [
            base_dir / "structure_versions" / "colabfold_af2_ptm" / "pdb",
            base_dir / "structure_versions" / "pdb",
        ]
        structure_root = base_dir / "structure_versions"
        if structure_root.exists():
            candidate_roots.extend(sorted(structure_root.glob("*/pdb")))
            candidate_roots.extend(sorted(structure_root.glob("*/*/pdb")))
        for root in _dedupe_paths(candidate_roots):
            candidate = root / f"{sample_id}.pdb"
            resolved = resolve_data_path(str(candidate))
            if os.path.exists(resolved):
                return resolved
    if pdb_root and sample_id:
        raise FileNotFoundError(
            f"Cannot resolve PDB path for id={sample_id or '<missing>'} "
            f"from pdb_root={pdb_root}"
        )
    raise FileNotFoundError(
        f"Cannot resolve PDB path for id={sample_id or '<missing>'}; "
        f"set pdb_root or dataset_root to a directory containing structure_versions."
    )


def infer_structure_format_from_path(path: str) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".npz":
        return "npz"
    return "pdb"


def resolve_structure_source_from_row(
    row: pd.Series,
    *,
    pdb_root: Optional[str] = None,
    dataset_root: Optional[str] = None,
    structure_format: str = "auto",
) -> Tuple[str, str]:
    requested = str(structure_format or "auto").strip().lower()
    if requested not in {"auto", "pdb", "npz"}:
        raise ValueError(f"Unsupported structure_format: {structure_format}")

    sample_id = _row_value(row, "id")
    base_dir = _dataset_base_dir(dataset_root)

    if requested in {"auto", "pdb"}:
        try:
            path = resolve_structure_path_from_row(
                row,
                pdb_root=pdb_root,
                dataset_root=dataset_root,
            )
            return path, "pdb"
        except FileNotFoundError:
            if requested == "pdb":
                raise

    candidate_roots = []
    if pdb_root:
        candidate_roots.append(Path(pdb_root).expanduser())
    if base_dir:
        structure_root = base_dir / "structure_versions"
        candidate_roots.extend(
            [
                structure_root / "npz_no_hhm",
                structure_root / "trrosetta" / "npz_no_hhm",
            ]
        )
        if structure_root.exists():
            candidate_roots.extend(sorted(structure_root.glob("*/npz_no_hhm")))
            candidate_roots.extend(sorted(structure_root.glob("*/*/npz_no_hhm")))

    for root in _dedupe_paths(candidate_roots):
        if not sample_id:
            continue
        candidate = root / f"{sample_id}.npz"
        resolved = resolve_data_path(str(candidate))
        if os.path.exists(resolved):
            return resolved, "npz"

    if requested == "auto":
        raise FileNotFoundError(
            f"Cannot resolve structure path for id={sample_id or '<missing>'}; "
            f"tried both PDB and NPZ under pdb_root={pdb_root or '<none>'}, dataset_root={dataset_root or '<none>'}."
        )
    raise FileNotFoundError(
        f"Cannot resolve {requested.upper()} structure path for id={sample_id or '<missing>'}; "
        f"pdb_root={pdb_root or '<none>'}, dataset_root={dataset_root or '<none>'}."
    )


def _safe_torch_load_allow_objects(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _dist_bin_centers_from_npz(num_bins: int) -> np.ndarray:
    if num_bins <= 1:
        return np.array([0.0], dtype=np.float32)
    contact_bins = max(num_bins - 1, 1)
    centers = 2.25 + 0.5 * np.arange(contact_bins, dtype=np.float32)
    non_contact = np.array([centers[-1] + 0.5], dtype=np.float32)
    return np.concatenate([centers, non_contact], axis=0)


def load_pt_embedding_tensor(pt_path: str) -> torch.Tensor:
    """Load one precomputed protein embedding tensor from a .pt file."""
    resolved_path = resolve_data_path(pt_path)
    if not os.path.exists(resolved_path):
        raise FileNotFoundError(f"PT feature file not found: {resolved_path}")

    cache_key = None
    if ENABLE_RUNTIME_DATA_CACHE:
        cache_key = _file_cache_fingerprint(resolved_path)
        cached = PT_TENSOR_CACHE.get(cache_key)
        if cached is not None:
            return cached

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        esm = _safe_torch_load_allow_objects(resolved_path, map_location="cpu")

    x = esm["embedding"] if isinstance(esm, dict) and "embedding" in esm else esm
    if not isinstance(x, torch.Tensor):
        x = torch.as_tensor(x)
    if x.ndim != 2:
        raise ValueError(
            f"Expected a 2D residue embedding tensor in {resolved_path}, got shape {tuple(x.shape)}"
        )
    x = x.float().contiguous()
    if cache_key is not None:
        PT_TENSOR_CACHE[cache_key] = x
    return x


def infer_pt_feature_dim(pt_path: str) -> int:
    return int(load_pt_embedding_tensor(pt_path).shape[-1])


def infer_input_dim_from_dataframe(
    dataframe: pd.DataFrame,
    dataset_root: Optional[str] = None,
    pt_root: Optional[str] = None,
) -> int:
    """Infer the residue embedding width from the first valid .pt path in a dataframe."""
    if dataframe is None or dataframe.empty:
        raise ValueError("Cannot infer input_dim from an empty dataframe.")
    for _, row in dataframe.iterrows():
        try:
            pt_path = resolve_feature_path_from_row(
                row,
                dataset_root=dataset_root,
                pt_root=pt_root,
            )
        except FileNotFoundError:
            continue
        if pt_path:
            return infer_pt_feature_dim(pt_path)
    raise ValueError(
        f"Cannot infer input_dim with dataset_root={dataset_root or '<none>'} and pt_root={pt_root or '<none>'}."
    )

def get_protein_graph_edges(
    pdb_path: str,
    threshold: float = 8.0,
    num_rbf: int = 16,
    add_sequence_edges: bool = True,
    add_self_loops: bool = False,
    use_edge_type: bool = False,
    cache_root: Optional[str] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """提取 PDB 空间图及 RBF 距离编码边特征"""
    edge_dim = num_rbf + (3 if use_edge_type else 0)
    if not os.path.exists(pdb_path):
        _record_graph_edge_failure(pdb_path, "missing_pdb")
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, edge_dim), dtype=torch.float)

    cache_key = None
    if ENABLE_RUNTIME_DATA_CACHE:
        cache_key = (
            *_file_cache_fingerprint(pdb_path),
            float(threshold),
            int(num_rbf),
            bool(add_sequence_edges),
            bool(add_self_loops),
            bool(use_edge_type),
        )
        cached = GRAPH_EDGE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    disk_cache_path = None
    if ENABLE_GRAPH_EDGE_DISK_CACHE:
        disk_cache_path = _graph_edge_disk_cache_path(
            pdb_path,
            threshold=threshold,
            num_rbf=num_rbf,
            add_sequence_edges=add_sequence_edges,
            add_self_loops=add_self_loops,
            use_edge_type=use_edge_type,
            cache_root=cache_root,
        )
        cached_disk = _load_graph_edge_disk_cache(disk_cache_path, edge_dim=edge_dim)
        if cached_disk is not None:
            if cache_key is not None:
                GRAPH_EDGE_CACHE[cache_key] = cached_disk
            return cached_disk

    try:
        structure = _pdb_parser.get_structure("protein", pdb_path)
        coords = [residue["CA"].get_coord() for chain in structure[0] for residue in chain if "CA" in residue]
        num_nodes = len(coords)
        
        if num_nodes == 0:
            _record_graph_edge_failure(pdb_path, "no_ca_atoms")
            return torch.empty((2, 0), dtype=torch.long), torch.empty((0, edge_dim), dtype=torch.float)

        coords = np.asarray(coords, dtype=np.float32)
        dist_matrix = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)

        spatial_mask = (dist_matrix < threshold) & (dist_matrix > 0)
        sequence_mask = np.zeros_like(spatial_mask, dtype=bool)
        if add_sequence_edges and num_nodes > 1:
            indices = np.arange(num_nodes)
            sequence_mask = np.abs(indices[:, None] - indices[None, :]) == 1
        self_loop_mask = np.eye(num_nodes, dtype=bool) if add_self_loops else np.zeros_like(spatial_mask, dtype=bool)
        combined_mask = spatial_mask | sequence_mask | self_loop_mask

        src, dst = np.where(combined_mask)
        edge_index = torch.tensor(np.array([src, dst]), dtype=torch.long)
        dist_vals = torch.tensor(dist_matrix[src, dst], dtype=torch.float)

        mu = torch.linspace(0, threshold, num_rbf)
        gamma = 1.0 / (mu[1] - mu[0]) 
        edge_attr = torch.exp(-gamma * (dist_vals.unsqueeze(-1) - mu)**2)
        if use_edge_type:
            edge_type = torch.tensor(
                np.stack(
                    [
                        spatial_mask[src, dst].astype(np.float32),
                        sequence_mask[src, dst].astype(np.float32),
                        self_loop_mask[src, dst].astype(np.float32),
                    ],
                    axis=1,
                ),
                dtype=torch.float,
            )
            edge_attr = torch.cat([edge_attr, edge_type], dim=1)
        edge_index = edge_index.contiguous()
        edge_attr = edge_attr.contiguous()
        if cache_key is not None:
            GRAPH_EDGE_CACHE[cache_key] = (edge_index, edge_attr)
        if disk_cache_path is not None:
            _save_graph_edge_disk_cache(disk_cache_path, edge_index, edge_attr)
        return edge_index, edge_attr
    except Exception as exc:
        _record_graph_edge_failure(pdb_path, type(exc).__name__, str(exc))
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, edge_dim), dtype=torch.float)


def get_npz_graph_edges(
    npz_path: str,
    threshold: float = 8.0,
    add_sequence_edges: bool = True,
    add_self_loops: bool = False,
    use_edge_type: bool = False,
    num_rbf: int = 16,
    cache_root: Optional[str] = None,
):
    edge_dim = int(num_rbf) + (3 if use_edge_type else 0)
    npz_path = resolve_data_path(npz_path)
    if not os.path.exists(npz_path):
        _record_graph_edge_failure(npz_path, "missing_file")
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, edge_dim), dtype=torch.float)

    cache_key = None
    if ENABLE_RUNTIME_DATA_CACHE:
        cache_key = (
            *_file_cache_fingerprint(npz_path),
            float(threshold),
            int(num_rbf),
            bool(add_sequence_edges),
            bool(add_self_loops),
            bool(use_edge_type),
            "npz",
        )
        cached = GRAPH_EDGE_CACHE.get(cache_key)
        if cached is not None:
            return cached

    disk_cache_path = None
    if ENABLE_GRAPH_EDGE_DISK_CACHE:
        disk_cache_path = _graph_edge_disk_cache_path(
            npz_path,
            threshold=threshold,
            num_rbf=num_rbf,
            add_sequence_edges=add_sequence_edges,
            add_self_loops=add_self_loops,
            use_edge_type=use_edge_type,
            cache_root=cache_root,
        )
        cached_disk = _load_graph_edge_disk_cache(disk_cache_path, edge_dim=edge_dim)
        if cached_disk is not None:
            if cache_key is not None:
                GRAPH_EDGE_CACHE[cache_key] = cached_disk
            return cached_disk

    try:
        payload = np.load(npz_path)
        if "dist" not in payload:
            raise KeyError("dist")
        dist_prob = np.asarray(payload["dist"], dtype=np.float32)
        if dist_prob.ndim != 3:
            raise ValueError(f"dist must be 3D, got shape={dist_prob.shape}")
        num_nodes = int(dist_prob.shape[0])
        if num_nodes == 0 or dist_prob.shape[1] != num_nodes:
            raise ValueError(f"dist must be square on first two dims, got shape={dist_prob.shape}")

        bin_centers = _dist_bin_centers_from_npz(int(dist_prob.shape[2]))
        expected_dist = np.tensordot(dist_prob, bin_centers, axes=([2], [0]))
        argmax_bins = np.argmax(dist_prob, axis=2)
        non_contact_bin = int(dist_prob.shape[2] - 1)
        spatial_mask = (expected_dist < float(threshold)) & (argmax_bins != non_contact_bin)
        np.fill_diagonal(spatial_mask, False)

        sequence_mask = np.zeros_like(spatial_mask, dtype=bool)
        if add_sequence_edges and num_nodes > 1:
            indices = np.arange(num_nodes)
            sequence_mask = np.abs(indices[:, None] - indices[None, :]) == 1
        self_loop_mask = np.eye(num_nodes, dtype=bool) if add_self_loops else np.zeros_like(spatial_mask, dtype=bool)
        combined_mask = spatial_mask | sequence_mask | self_loop_mask

        src, dst = np.where(combined_mask)
        edge_index = torch.tensor(np.array([src, dst]), dtype=torch.long)
        dist_vals = torch.tensor(expected_dist[src, dst], dtype=torch.float32)

        mu = torch.linspace(0, float(threshold), int(num_rbf))
        gamma = 1.0 / (mu[1] - mu[0])
        edge_attr = torch.exp(-gamma * (dist_vals.unsqueeze(-1) - mu) ** 2)
        if use_edge_type:
            edge_type = torch.tensor(
                np.stack(
                    [
                        spatial_mask[src, dst].astype(np.float32),
                        sequence_mask[src, dst].astype(np.float32),
                        self_loop_mask[src, dst].astype(np.float32),
                    ],
                    axis=1,
                ),
                dtype=torch.float32,
            )
            edge_attr = torch.cat([edge_attr, edge_type], dim=1)
        edge_index = edge_index.contiguous()
        edge_attr = edge_attr.contiguous()
        if cache_key is not None:
            GRAPH_EDGE_CACHE[cache_key] = (edge_index, edge_attr)
        if disk_cache_path is not None:
            _save_graph_edge_disk_cache(disk_cache_path, edge_index, edge_attr)
        return edge_index, edge_attr
    except Exception as exc:
        _record_graph_edge_failure(npz_path, type(exc).__name__, str(exc))
        return torch.empty((2, 0), dtype=torch.long), torch.empty((0, edge_dim), dtype=torch.float)


def get_structure_graph_edges(
    structure_path: str,
    *,
    structure_format: str = "auto",
    threshold: float = 8.0,
    add_sequence_edges: bool = True,
    add_self_loops: bool = False,
    use_edge_type: bool = False,
    num_rbf: int = 16,
    cache_root: Optional[str] = None,
):
    fmt = str(structure_format or "auto").strip().lower()
    if fmt == "auto":
        fmt = infer_structure_format_from_path(structure_path)
    if fmt == "npz":
        return get_npz_graph_edges(
            structure_path,
            threshold=threshold,
            add_sequence_edges=add_sequence_edges,
            add_self_loops=add_self_loops,
            use_edge_type=use_edge_type,
            num_rbf=num_rbf,
            cache_root=cache_root,
        )
    return get_protein_graph_edges(
        structure_path,
        threshold=threshold,
        add_sequence_edges=add_sequence_edges,
        add_self_loops=add_self_loops,
        use_edge_type=use_edge_type,
        num_rbf=num_rbf,
        cache_root=cache_root,
    )

class ACPGraphDatasetMultiLabel(Dataset):
    def __init__(
        self,
        cfg: Config,
        dataframe: pd.DataFrame,
        pt_root: Optional[str] = None,
        pdb_root: Optional[str] = None,
        dataset_root: Optional[str] = None,
        structure_format: str = "auto",
    ):
        # 调用父类初始化，root="." 表示数据存储的根目录
        super().__init__(root=".")
        self.cfg = cfg
        self.pt_root = str(pt_root) if pt_root else None
        self.pdb_root = str(pdb_root) if pdb_root else None
        self.dataset_root = str(dataset_root) if dataset_root else None
        self.structure_format = str(structure_format or "auto").strip().lower()
        self.graph_cache_root = str(Path(self.pdb_root).expanduser().resolve() / GRAPH_EDGE_DISK_CACHE_DIRNAME) if self.pdb_root else None
        # 重置索引，确保 get(idx) 时索引从 0 开始连续，防止数据读取错误
        self.df = dataframe.reset_index(drop=True)
        self.records = [self._build_record(self.df.iloc[idx]) for idx in range(len(self.df))]
        if PRELOAD_SAMPLE_DATA_CACHE:
            for idx in range(len(self.records)):
                self.get(idx)

    def len(self) -> int:
        # 返回数据集的总条目数
        return len(self.records)

    def _build_record(self, row: pd.Series) -> dict:
        pt_path = resolve_feature_path_from_row(
            row,
            dataset_root=self.dataset_root,
            pt_root=self.pt_root,
        )
        structure_path, resolved_structure_format = resolve_structure_source_from_row(
            row,
            pdb_root=self.pdb_root,
            dataset_root=self.dataset_root,
            structure_format=self.structure_format,
        )
        return {
            "id": _row_value(row, "id"),
            "pt_path": pt_path,
            "pdb_path": structure_path,
            "structure_path": structure_path,
            "structure_format": resolved_structure_format,
            "y": _sample_label_tensor(row),
            "cache_key": _sample_data_cache_key(
                pt_path=pt_path,
                pdb_path=structure_path,
                threshold=float(self.cfg.graph_distance_threshold),
                num_rbf=int(self.cfg.num_rbf),
                add_sequence_edges=bool(self.cfg.graph_add_sequence_edges),
                add_self_loops=bool(self.cfg.graph_add_self_loops),
                use_edge_type=bool(self.cfg.graph_use_edge_type),
                y_multi=str(row["y_multi"]),
            ),
        }

    def get(self, idx: int) -> Data:
        record = self.records[idx]
        if ENABLE_SAMPLE_DATA_CACHE:
            cached = SAMPLE_DATA_CACHE.get(record["cache_key"])
            if cached is not None:
                return cached

        # 1. 节点特征处理：读取预计算的残基级 embedding，形状为 [L, D]
        x = load_pt_embedding_tensor(record["pt_path"])
        num_nodes_feat = x.shape[0]  # 节点数量（即蛋白质残基数量）

        # 2. 构图逻辑 (这是图神经网络的关键)
        # 根据 PDB 结构文件生成残基间的连接关系 (edge_index) 和边的距离/属性 (edge_attr)
        edge_index, edge_attr = get_structure_graph_edges(
            record["structure_path"],
            structure_format=record["structure_format"],
            threshold=float(self.cfg.graph_distance_threshold),
            add_sequence_edges=bool(self.cfg.graph_add_sequence_edges),
            add_self_loops=bool(self.cfg.graph_add_self_loops),
            use_edge_type=bool(self.cfg.graph_use_edge_type),
            num_rbf=self.cfg.num_rbf,
            cache_root=self.graph_cache_root,
        )
        
        # 如果生成了边，进行有效性过滤，确保边连接的节点索引不超过实际节点数
        if edge_index.numel() > 0:
            mask = (edge_index[0] < num_nodes_feat) & (edge_index[1] < num_nodes_feat)
            edge_index, edge_attr = edge_index[:, mask], edge_attr[mask]
        else:
            # 否则创建空的边属性矩阵，确保维度与模型定义对齐，防止报错
            edge_dim = self.cfg.num_rbf + (3 if self.cfg.graph_use_edge_type else 0)
            edge_attr = torch.empty((0, edge_dim), dtype=torch.float)

        # 返回 PyG 的 Data 对象，包含所有必要的图结构信息
        data = Data(
            x=x, edge_index=edge_index, edge_attr=edge_attr, y=record["y"],
            pdb_path=record["structure_path"],
            structure_path=record["structure_path"],
            structure_format=record["structure_format"],
        )
        if ENABLE_SAMPLE_DATA_CACHE:
            SAMPLE_DATA_CACHE[record["cache_key"]] = data
        return data
