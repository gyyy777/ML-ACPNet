#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from data import get_structure_graph_edges, load_pt_embedding_tensor
from model import AblationACPGNN, ProposedACPGNN


REPO_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict class probabilities with a released ACP-GNN checkpoint.",
    )
    source_group = parser.add_mutually_exclusive_group(required=True)
    source_group.add_argument(
        "--run_dir",
        type=Path,
        help="Released run directory such as output/acp_mlc_best.",
    )
    source_group.add_argument(
        "--checkpoint",
        type=Path,
        help="Explicit checkpoint path to best_model.pth.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        help="Fold index used together with --run_dir.",
    )
    parser.add_argument(
        "--config_json",
        type=Path,
        help="Model config JSON. Required when --checkpoint is used directly.",
    )
    parser.add_argument(
        "--graph_distance_threshold",
        type=float,
        help="Structure graph threshold in Angstrom. Required when --checkpoint is used directly unless --config_snapshot is also given.",
    )
    parser.add_argument(
        "--config_snapshot",
        type=Path,
        help="Optional config_snapshot.json used to recover class names and graph threshold.",
    )
    parser.add_argument(
        "--input_csv",
        type=Path,
        required=True,
        help="CSV with columns id, pt_path, structure_path and optional structure_format.",
    )
    parser.add_argument(
        "--output_csv",
        type=Path,
        required=True,
        help="Output CSV path for predicted probabilities.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=8,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device, for example cpu or cuda.",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def safe_torch_load(path: Path, map_location: str | torch.device = "cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def resolve_existing_path(path_value: str | Path, base_dir: Path | None = None) -> Path:
    raw = Path(str(path_value))
    candidates = []
    if raw.is_absolute():
        candidates.append(raw)
    else:
        if base_dir is not None:
            candidates.append((base_dir / raw).resolve())
        candidates.append((Path.cwd() / raw).resolve())
        candidates.append((REPO_ROOT / raw).resolve())
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0] if candidates else raw


def derive_runtime_paths(args: argparse.Namespace) -> tuple[Path, Path, Path | None, float]:
    config_snapshot_path = args.config_snapshot
    if args.run_dir is not None:
        if args.fold is None:
            raise ValueError("--fold is required when --run_dir is used.")
        run_dir = resolve_existing_path(args.run_dir)
        checkpoint_path = run_dir / "ours_protocol" / f"Fold_{args.fold}" / "checkpoints" / "best_model.pth"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        snapshot_candidate = run_dir / "config_snapshot.json"
        if config_snapshot_path is None and snapshot_candidate.exists():
            config_snapshot_path = snapshot_candidate
    else:
        checkpoint_path = resolve_existing_path(args.checkpoint)

    snapshot = load_json(resolve_existing_path(config_snapshot_path)) if config_snapshot_path else None
    config_json_path = args.config_json
    if config_json_path is None and snapshot is not None:
        baseline_path = snapshot.get("experiment_overrides", {}).get("args", {}).get("ours_baseline_json")
        if baseline_path:
            baseline_name = Path(str(baseline_path)).name
            config_json_path = REPO_ROOT / "configs" / baseline_name
    if config_json_path is None:
        raise ValueError("A config JSON is required. Pass --config_json or use --run_dir with a usable config_snapshot.json.")
    config_json_path = resolve_existing_path(config_json_path)
    if not config_json_path.exists():
        raise FileNotFoundError(f"Config JSON not found: {config_json_path}")

    threshold = args.graph_distance_threshold
    if threshold is None and snapshot is not None:
        threshold = snapshot.get("experiment_overrides", {}).get("args", {}).get("graph_distance_threshold")
    if threshold is None:
        raise ValueError("graph_distance_threshold is required. Pass --graph_distance_threshold or provide a config_snapshot.json with that value.")

    return checkpoint_path, config_json_path, resolve_existing_path(config_snapshot_path) if config_snapshot_path else None, float(threshold)


def infer_class_names(snapshot: dict | None, num_classes: int) -> list[str]:
    if snapshot is not None:
        classes = snapshot.get("experiment_overrides", {}).get("classes")
        if isinstance(classes, list) and len(classes) == num_classes:
            return [str(item) for item in classes]
    return [f"class_{idx + 1}" for idx in range(num_classes)]


def build_model_from_checkpoint(config_json: dict, checkpoint_path: Path) -> torch.nn.Module:
    state_dict = safe_torch_load(checkpoint_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise ValueError(f"Unexpected checkpoint payload type: {type(state_dict)}")

    input_dim = int(state_dict["input_proj.weight"].shape[1])
    hidden_dim = int(state_dict["input_proj.weight"].shape[0])
    classifier_hidden_dim = int(state_dict["classifier.0.weight"].shape[0])
    num_classes = int(state_dict["classifier.4.weight"].shape[0])
    heads = int(state_dict["conv1.att"].shape[1])

    num_rbf = int(config_json.get("num_rbf", 16))
    use_edge_type = bool(config_json.get("graph_use_edge_type", False))
    edge_dim = num_rbf + (3 if use_edge_type else 0)
    model_kwargs = dict(config_json.get("model_kwargs", {}))

    if "node_att_layer.0.weight" in state_dict:
        model = ProposedACPGNN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            classifier_hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
            heads=heads,
            dropout_rate=float(model_kwargs.get("dropout_rate", 0.1)),
            edge_dim=edge_dim,
        )
    else:
        model = AblationACPGNN(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            classifier_hidden_dim=classifier_hidden_dim,
            num_classes=num_classes,
            heads=heads,
            dropout_rate=float(model_kwargs.get("dropout_rate", 0.1)),
            edge_dim=edge_dim,
            gnn_type=str(model_kwargs.get("gnn_type", "gatv2")),
            use_rbf=bool(model_kwargs.get("use_rbf", True)),
            use_residual=bool(model_kwargs.get("use_residual", True)),
            pool_type=str(model_kwargs.get("pool_type", "max")),
        )

    model.load_state_dict(state_dict)
    model.eval()
    return model


def load_manifest(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required = {"pt_path"}
    if "structure_path" not in df.columns and "pdb_path" not in df.columns:
        raise ValueError("The manifest must contain either structure_path or pdb_path.")
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required manifest columns: {sorted(missing)}")
    if "id" not in df.columns:
        df["id"] = [f"sample_{idx + 1}" for idx in range(len(df))]
    return df


def build_graph_samples(
    df: pd.DataFrame,
    *,
    graph_distance_threshold: float,
    num_rbf: int,
    add_sequence_edges: bool,
    add_self_loops: bool,
    use_edge_type: bool,
) -> tuple[list[Data], list[str]]:
    data_list: list[Data] = []
    sample_ids: list[str] = []

    for _, row in df.iterrows():
        sample_id = str(row["id"])
        pt_path = resolve_existing_path(row["pt_path"], base_dir=REPO_ROOT)
        structure_value = row["structure_path"] if "structure_path" in row and pd.notna(row["structure_path"]) else row.get("pdb_path")
        structure_path = resolve_existing_path(structure_value, base_dir=REPO_ROOT)
        structure_format = str(row.get("structure_format", "auto")).strip().lower()
        if structure_format in {"", "nan", "none"}:
            structure_format = "auto"

        x = load_pt_embedding_tensor(str(pt_path))
        edge_index, edge_attr = get_structure_graph_edges(
            str(structure_path),
            structure_format=structure_format,
            threshold=float(graph_distance_threshold),
            add_sequence_edges=bool(add_sequence_edges),
            add_self_loops=bool(add_self_loops),
            use_edge_type=bool(use_edge_type),
            num_rbf=int(num_rbf),
            cache_root=None,
        )

        if edge_index.numel() > 0:
            mask = (edge_index[0] < x.shape[0]) & (edge_index[1] < x.shape[0])
            edge_index = edge_index[:, mask]
            edge_attr = edge_attr[mask]
        else:
            edge_dim = int(num_rbf) + (3 if use_edge_type else 0)
            edge_attr = torch.empty((0, edge_dim), dtype=torch.float32)

        data_list.append(
            Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
            )
        )
        sample_ids.append(sample_id)

    return data_list, sample_ids


def batched(iterable: Iterable, batch_size: int):
    chunk = []
    for item in iterable:
        chunk.append(item)
        if len(chunk) == batch_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


def main() -> None:
    args = parse_args()
    checkpoint_path, config_json_path, config_snapshot_path, graph_distance_threshold = derive_runtime_paths(args)
    config_json = load_json(config_json_path)
    snapshot = load_json(config_snapshot_path) if config_snapshot_path else None

    model = build_model_from_checkpoint(config_json, checkpoint_path)
    device = torch.device(args.device)
    model.to(device)

    manifest = load_manifest(resolve_existing_path(args.input_csv))
    data_list, sample_ids = build_graph_samples(
        manifest,
        graph_distance_threshold=graph_distance_threshold,
        num_rbf=int(config_json.get("num_rbf", 16)),
        add_sequence_edges=bool(config_json.get("graph_add_sequence_edges", True)),
        add_self_loops=bool(config_json.get("graph_add_self_loops", False)),
        use_edge_type=bool(config_json.get("graph_use_edge_type", False)),
    )

    loader = DataLoader(data_list, batch_size=args.batch_size, shuffle=False)
    probability_rows = []
    cursor = 0
    class_names = infer_class_names(snapshot, model.classifier[-1].out_features)

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            probs = torch.sigmoid(model(batch)).detach().cpu()
            for row in probs:
                probability_rows.append((sample_ids[cursor], row.tolist()))
                cursor += 1

    output_rows = []
    for sample_id, probs in probability_rows:
        row = {"id": sample_id}
        for class_name, prob in zip(class_names, probs):
            row[class_name] = float(prob)
        output_rows.append(row)

    output_path = resolve_existing_path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(output_path, index=False)
    print(f"Saved probabilities to {output_path}")


if __name__ == "__main__":
    main()
