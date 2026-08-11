# -*- coding: utf-8 -*-
"""Generate dataset PDB files with a local AlphaFold-compatible backend.

Use this script in the `colabfold` environment when you want to build the
AlphaFold/ColabFold structure features used by the project.

Examples
--------
ACP-MLC with ColabFold:
  conda activate colabfold
  python datasets/generate_alphafold_pdbs.py \
    --datasets ACP-MLC \
    --backend colabfold \
    --structure-version colabfold_af2_ptm \
    --update-csv

DivACP-ML with ColabFold:
  conda activate colabfold
  python datasets/generate_alphafold_pdbs.py \
    --datasets DivACP-ML \
    --backend colabfold \
    --structure-version colabfold_af2_ptm \
    --update-csv

Custom subset root with ColabFold:
  conda activate colabfold
  python datasets/generate_alphafold_pdbs.py \
    --dataset-fold-root datasets/DivACP-ML/min_count_gt_30_standard_only_feature_stage \
    --dataset-root datasets/DivACP-ML \
    --dataset-name DivACP-ML_subset \
    --backend colabfold \
    --structure-version colabfold_af2_ptm

ACP-MLC with an official AlphaFold command template:
  conda activate colabfold
  python datasets/generate_alphafold_pdbs.py \
    --datasets ACP-MLC \
    --backend alphafold \
    --structure-version alphafold2 \
    --alphafold-command-template 'python run_alphafold.py --fasta_paths={fasta} --output_dir={output_dir}' \
    --update-csv

Supported backends:
- ColabFold batch command (`colabfold_batch`) [recommended for short peptides]
- AlphaFold command (`run_alphafold.py`) with a user-provided template command

The script does not download model weights or databases. It prepares FASTA
inputs, runs the selected local backend, copies the best predicted PDB into the
dataset's standard structure directory, validates CA counts, and optionally
updates fold CSV `pdb_abs` columns.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version as package_version
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

import pandas as pd
from Bio.PDB import PDBParser


REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    dataset_root: Path
    fold_root: Path
    id_style: str


DATASETS = {
    "ACP-MLC": DatasetSpec(
        name="ACP-MLC",
        dataset_root=REPO / "datasets" / "ACP-MLC",
        fold_root=REPO / "datasets" / "ACP-MLC" / "ACP-MLC-10fold",
        id_style="as_is",
    ),
    "DivACP-ML": DatasetSpec(
        name="DivACP-ML",
        dataset_root=REPO / "datasets" / "DivACP-ML",
        fold_root=REPO / "datasets" / "DivACP-ML" / "DivACP-ML-10fold",
        id_style="numeric_offset",
    ),
}

VALID_AA = set("ACDEFGHIKLMNPQRSTVWY")


def parse_version_tuple(text: str) -> tuple[int, ...]:
    match = re.match(r"^(\d+(?:\.\d+)*)", str(text).strip())
    if not match:
        return tuple()
    return tuple(int(part) for part in match.group(1).split("."))


def format_version_map(versions: Dict[str, str]) -> str:
    return ", ".join(f"{name}={value}" for name, value in versions.items())


def validate_colabfold_environment() -> None:
    try:
        versions = {
            "colabfold": package_version("colabfold"),
            "jax": package_version("jax"),
            "jaxlib": package_version("jaxlib"),
            "dm-haiku": package_version("dm-haiku"),
            "numpy": package_version("numpy"),
        }
    except PackageNotFoundError as exc:
        raise RuntimeError(
            "Missing Python package in the active environment. Run this script from the intended "
            f"`colabfold` environment. Details: {exc}"
        ) from exc

    colabfold_v = parse_version_tuple(versions["colabfold"])
    jax_v = parse_version_tuple(versions["jax"])
    haiku_v = parse_version_tuple(versions["dm-haiku"])
    numpy_v = parse_version_tuple(versions["numpy"])

    # ColabFold 1.6.x requires the newer JAX/NumPy 2 stack.
    if colabfold_v >= (1, 6, 0):
        problems = []
        if jax_v < (0, 5, 2) or jax_v >= (0, 6, 0):
            problems.append("`jax` must be >=0.5.2,<0.6.0")
        if haiku_v < (0, 0, 16) or haiku_v >= (0, 0, 17):
            problems.append("`dm-haiku` must be >=0.0.16,<0.0.17")
        if numpy_v < (2, 0, 2) or numpy_v >= (3, 0, 0):
            problems.append("`numpy` must be >=2.0.2,<3.0.0")
        if problems:
            installed = format_version_map(versions)
            raise RuntimeError(
                "Incompatible ColabFold environment detected for ColabFold 1.6.x.\n"
                f"Installed versions: {installed}\n"
                f"Expected: {'; '.join(problems)}\n\n"
                "This usually happens when `colabfold` was upgraded without upgrading the JAX stack.\n"
                "Repair options:\n"
                "1. Recreate a clean current environment, then reinstall `colabfold[alphafold]` and the matching CUDA JAX wheel.\n"
                "2. Or downgrade to the older compatible stack:\n"
                '   pip install --upgrade --force-reinstall "colabfold[alphafold]==1.5.5" "dm-haiku==0.0.10" "numpy<2"\n'
            )

    # ColabFold 1.5.5 used the older JAX/NumPy 1 stack.
    if colabfold_v == (1, 5, 5):
        problems = []
        if jax_v < (0, 4, 20) or jax_v >= (0, 5, 0):
            problems.append("`jax` must be >=0.4.20,<0.5.0")
        if haiku_v != (0, 0, 10):
            problems.append("`dm-haiku` must be ==0.0.10")
        if numpy_v >= (2, 0, 0):
            problems.append("`numpy` must be <2.0.0")
        if problems:
            installed = format_version_map(versions)
            raise RuntimeError(
                "Incompatible ColabFold environment detected for ColabFold 1.5.5.\n"
                f"Installed versions: {installed}\n"
                f"Expected: {'; '.join(problems)}\n\n"
                "Repair command:\n"
                'pip install --upgrade --force-reinstall "colabfold[alphafold]==1.5.5" "dm-haiku==0.0.10" "numpy<2"\n'
            )


def default_structure_version(backend: str) -> str:
    return "colabfold_af2_ptm" if backend == "colabfold" else "alphafold2"


def resolve_pdb_dir(spec: DatasetSpec, structure_version: str) -> Path:
    return spec.dataset_root / "structure_versions" / structure_version / "pdb"


def read_master_dataframe(spec: DatasetSpec) -> pd.DataFrame:
    master = spec.fold_root / "combined_multilabel_full.csv"
    if master.exists():
        return pd.read_csv(master)

    frames = []
    for fold_idx in range(1, 11):
        for split in ("train", "test"):
            path = spec.fold_root / f"{split}_{fold_idx}.csv"
            if path.exists():
                frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(f"No CSV files found under {spec.fold_root}")
    df = pd.concat(frames, ignore_index=True)
    subset = ["id"] if "id" in df.columns else ["seq"]
    return df.drop_duplicates(subset=subset).reset_index(drop=True)


def extract_preferred_id_from_pdb_abs(value: object) -> Optional[str]:
    if value is None or pd.isna(value):
        return None
    raw = str(value).strip()
    if not raw or raw.lower() in {"nan", "none", "null"}:
        return None
    stem = Path(raw.replace("\\", "/")).stem
    return stem or None


def output_stem(row: pd.Series, spec: DatasetSpec) -> str:
    if spec.id_style == "numeric_offset":
        preferred = extract_preferred_id_from_pdb_abs(row.get("pdb_abs"))
        if preferred:
            return preferred
    return str(row["id"])


def sanitize_fasta_id(value: object) -> str:
    text = str(value).strip()
    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    return text or "sequence"


def validate_sequence(seq: str, seq_id: str) -> str:
    sequence = str(seq).strip().upper()
    if not sequence:
        raise ValueError(f"Empty sequence for {seq_id}")
    bad = sorted(set(sequence) - VALID_AA)
    if bad:
        raise ValueError(f"Invalid amino acid(s) for {seq_id}: {bad}")
    return sequence


def ca_count(pdb_path: Path) -> int:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("protein", str(pdb_path))
    return sum(1 for residue in structure.get_residues() if "CA" in residue)


def resolve_existing_path(value: object) -> Optional[Path]:
    raw = str(value).strip()
    if not raw or raw.lower() == "nan":
        return None
    normalized = raw.replace("\\", "/")
    candidates = [Path(raw), REPO / raw, REPO / normalized]
    marker = "/datasets/"
    if marker in normalized:
        candidates.append(REPO / "datasets" / normalized.split(marker, 1)[1])
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return None


def collect_records(spec: DatasetSpec, pdb_dir: Path, force: bool, limit: int = 0) -> pd.DataFrame:
    df = read_master_dataframe(spec).copy()
    rows = []
    for _, row in df.iterrows():
        stem = output_stem(row, spec)
        target_pdb = pdb_dir / f"{stem}.pdb"
        existing = resolve_existing_path(row.get("pdb_abs")) or (target_pdb if target_pdb.exists() else None)
        if existing is not None and existing.exists() and not force:
            status = "skip_existing"
        else:
            status = "pending"
        rows.append(
            {
                "dataset": spec.name,
                "id": row["id"],
                "stem": stem,
                "seq": validate_sequence(row["seq"], row["id"]),
                "seq_len": len(str(row["seq"]).strip()),
                "target_pdb": str(target_pdb),
                "existing_pdb": str(existing) if existing is not None and existing.exists() else "",
                "status": status,
            }
        )
    records = pd.DataFrame(rows)
    pending = records[records["status"] == "pending"].copy()
    if limit and limit > 0:
        keep_keys = set(pending.head(limit)["stem"])
        records.loc[(records["status"] == "pending") & (~records["stem"].isin(keep_keys)), "status"] = "limited_out"
    return records


def write_fasta_files(records: pd.DataFrame, fasta_dir: Path, mode: str) -> List[Path]:
    fasta_dir.mkdir(parents=True, exist_ok=True)
    pending = records[records["status"] == "pending"].copy()
    if pending.empty:
        return []

    if mode == "single":
        paths = []
        for row in pending.itertuples(index=False):
            path = fasta_dir / f"{sanitize_fasta_id(row.stem)}.fasta"
            path.write_text(f">{sanitize_fasta_id(row.stem)}\n{row.seq}\n", encoding="utf-8")
            paths.append(path)
        return paths

    path = fasta_dir / "all_pending.fasta"
    with open(path, "w", encoding="utf-8") as handle:
        for row in pending.itertuples(index=False):
            handle.write(f">{sanitize_fasta_id(row.stem)}\n{row.seq}\n")
    return [path]


def run_command(command: Sequence[str], dry_run: bool, cwd: Optional[Path] = None) -> None:
    print("+", " ".join(shlex.quote(str(part)) for part in command))
    if dry_run:
        return
    subprocess.run(command, cwd=str(cwd) if cwd else None, check=True)


def run_colabfold(
    fasta_paths: Sequence[Path],
    predict_dir: Path,
    colabfold_bin: str,
    dry_run: bool,
    extra_args: Sequence[str],
) -> None:
    predict_dir.mkdir(parents=True, exist_ok=True)
    for fasta_path in fasta_paths:
        command = [colabfold_bin, str(fasta_path), str(predict_dir), *extra_args]
        run_command(command, dry_run=dry_run)


def run_alphafold_template(
    fasta_paths: Sequence[Path],
    predict_dir: Path,
    command_template: str,
    dry_run: bool,
) -> None:
    predict_dir.mkdir(parents=True, exist_ok=True)
    for fasta_path in fasta_paths:
        per_fasta_out = predict_dir / fasta_path.stem
        per_fasta_out.mkdir(parents=True, exist_ok=True)
        command_str = command_template.format(
            fasta=str(fasta_path),
            output_dir=str(per_fasta_out),
            fasta_stem=fasta_path.stem,
        )
        run_command(shlex.split(command_str), dry_run=dry_run)


def find_best_pdb_for_stem(predict_dir: Path, stem: str) -> Optional[Path]:
    safe_stem = sanitize_fasta_id(stem)
    patterns = [
        f"{safe_stem}*rank*_*.pdb",
        f"{safe_stem}*rank*.pdb",
        f"{safe_stem}*_relaxed*.pdb",
        f"{safe_stem}*_unrelaxed*.pdb",
        f"{safe_stem}.pdb",
        f"**/{safe_stem}*rank*_*.pdb",
        f"**/{safe_stem}*rank*.pdb",
        f"**/{safe_stem}*_relaxed*.pdb",
        f"**/{safe_stem}*_unrelaxed*.pdb",
        f"**/{safe_stem}.pdb",
        f"**/ranked_0.pdb",
    ]
    candidates: List[Path] = []
    for pattern in patterns:
        candidates.extend(path for path in predict_dir.glob(pattern) if path.is_file())
    if not candidates:
        return None

    def score(path: Path) -> tuple:
        name = path.name.lower()
        rank_score = 0 if "rank_001" in name or "ranked_0" in name else 1
        relaxed_score = 0 if "relaxed" in name and "unrelaxed" not in name else 1
        return rank_score, relaxed_score, len(str(path))

    return sorted(set(candidates), key=score)[0]


def collect_predicted_pdbs(records: pd.DataFrame, predict_dir: Path, force: bool) -> pd.DataFrame:
    updated_rows = []
    for row in records.itertuples(index=False):
        row_dict = row._asdict()
        target = Path(row.target_pdb)
        existing_pdb = Path(row.existing_pdb) if str(getattr(row, "existing_pdb", "")).strip() else None
        if row.status != "pending":
            if row.status == "skip_existing":
                source_pdb = target if target.exists() else existing_pdb
                final_status = "skip_existing"
                if source_pdb is not None and source_pdb.exists() and not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source_pdb, target)
                    final_status = "copied_existing"
                parse_target = target if target.exists() else source_pdb
                try:
                    n_ca = ca_count(parse_target) if parse_target is not None else ""
                    length_match = (n_ca == int(row.seq_len)) if parse_target is not None else ""
                except Exception as exc:  # noqa: BLE001
                    n_ca = ""
                    length_match = f"parse_error: {type(exc).__name__}: {exc}"
                row_dict.update(
                    {
                        "predicted_pdb": str(source_pdb) if source_pdb is not None else "",
                        "final_status": final_status,
                        "ca_atoms": n_ca,
                        "length_match": length_match,
                    }
                )
            else:
                row_dict.update({"predicted_pdb": "", "final_status": row.status, "ca_atoms": "", "length_match": ""})
            updated_rows.append(row_dict)
            continue
        predicted = find_best_pdb_for_stem(predict_dir, row.stem)
        if predicted is None:
            row_dict.update({"predicted_pdb": "", "final_status": "prediction_missing", "ca_atoms": "", "length_match": ""})
            updated_rows.append(row_dict)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if force or not target.exists():
            shutil.copy2(predicted, target)
            final_status = "copied_prediction"
        else:
            final_status = "target_exists_not_overwritten"
        try:
            n_ca = ca_count(target)
            length_match = n_ca == int(row.seq_len)
        except Exception as exc:  # noqa: BLE001
            n_ca = ""
            length_match = f"parse_error: {type(exc).__name__}: {exc}"
        row_dict.update(
            {
                "predicted_pdb": str(predicted),
                "final_status": final_status,
                "ca_atoms": n_ca,
                "length_match": length_match,
            }
        )
        updated_rows.append(row_dict)
    return pd.DataFrame(updated_rows)


def rewrite_fold_csvs(spec: DatasetSpec, records: pd.DataFrame) -> None:
    finished = records[
        records["final_status"].isin(
            ["copied_prediction", "copied_existing", "skip_existing", "target_exists_not_overwritten"]
        )
    ]
    path_by_id = {
        str(row.id): str(Path(row.target_pdb).resolve().relative_to(REPO))
        for row in finished.itertuples(index=False)
        if Path(row.target_pdb).exists()
    }
    csv_paths = sorted(spec.fold_root.glob("train_*.csv")) + sorted(spec.fold_root.glob("test_*.csv"))
    master = spec.fold_root / "combined_multilabel_full.csv"
    if master.exists():
        csv_paths.append(master)
    for csv_path in csv_paths:
        df = pd.read_csv(csv_path)
        if "id" not in df.columns:
            continue
        backup = csv_path.with_suffix(csv_path.suffix + ".bak_alphafold_pdb")
        if not backup.exists():
            shutil.copy2(csv_path, backup)
        existing = df["pdb_abs"] if "pdb_abs" in df.columns else ""
        df["pdb_abs"] = df["id"].astype(str).map(path_by_id).fillna(existing)
        df.to_csv(csv_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_MINIMAL)


def parse_dataset_names(values: Sequence[str]) -> List[str]:
    if not values or "all" in values:
        return list(DATASETS)
    unknown = [name for name in values if name not in DATASETS]
    if unknown:
        raise ValueError(f"Unknown dataset(s): {unknown}. Available: {list(DATASETS)}")
    return list(values)


def parse_extra_args(values: Optional[Sequence[str]]) -> List[str]:
    if not values:
        return []
    if len(values) == 1:
        return shlex.split(values[0])
    return list(values)


def build_custom_spec(
    *,
    dataset_name: str,
    dataset_root: Path,
    fold_root: Path,
    id_style: str,
) -> DatasetSpec:
    return DatasetSpec(
        name=str(dataset_name),
        dataset_root=Path(dataset_root).resolve(),
        fold_root=Path(fold_root).resolve(),
        id_style=str(id_style),
    )


def write_summary(report_dir: Path, all_reports: Iterable[pd.DataFrame]) -> None:
    rows = []
    for report in all_reports:
        if report.empty:
            continue
        dataset = str(report["dataset"].iloc[0])
        rows.append(
            {
                "dataset": dataset,
                "total": len(report),
                "pending_requested": int((report["status"] == "pending").sum()),
                "copied_prediction": int((report.get("final_status") == "copied_prediction").sum()),
                "copied_existing": int((report.get("final_status") == "copied_existing").sum()),
                "skip_existing": int((report.get("final_status") == "skip_existing").sum()),
                "prediction_missing": int((report.get("final_status") == "prediction_missing").sum()),
                "length_mismatches": int((report.get("length_match") == False).sum()),  # noqa: E712
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(report_dir / "alphafold_generation_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate dataset PDB files using local AlphaFold/ColabFold.")
    parser.add_argument("--datasets", nargs="*", default=["all"], help="Datasets: ACP-MLC DivACP-ML all")
    parser.add_argument(
        "--dataset-fold-root",
        default="",
        help="Custom fold root containing combined_multilabel_full.csv or train_*.csv/test_*.csv.",
    )
    parser.add_argument(
        "--dataset-root",
        default="",
        help="Custom dataset root used to place structure_versions/<version>/pdb. Defaults to parent of --dataset-fold-root.",
    )
    parser.add_argument(
        "--dataset-name",
        default="CustomDataset",
        help="Display name used in reports when --dataset-fold-root is provided.",
    )
    parser.add_argument(
        "--id-style",
        choices=["as_is", "numeric_offset"],
        default="as_is",
        help="ID naming strategy for custom roots. Built-in datasets ignore this flag.",
    )
    parser.add_argument("--backend", choices=["colabfold", "alphafold"], default="colabfold")
    parser.add_argument("--work-dir", default="output/alphafold_pdb_generation", help="Working directory for FASTA, predictions, and reports.")
    parser.add_argument(
        "--structure-version",
        default="",
        help="Structure version folder name under datasets/<dataset>/structure_versions/. Defaults to a backend-specific name.",
    )
    parser.add_argument("--force", action="store_true", help="Regenerate/copy even when target PDB exists.")
    parser.add_argument("--limit", type=int, default=0, help="Limit pending sequences per dataset for testing.")
    parser.add_argument("--fasta-mode", choices=["single", "multi"], default="single", help="Write one FASTA per sequence or a multi-FASTA file.")
    parser.add_argument("--dry-run", action="store_true", help="Prepare FASTA and print commands without running prediction.")
    parser.add_argument("--collect-only", action="store_true", help="Skip prediction and only collect existing backend outputs.")
    parser.add_argument("--update-csv", action="store_true", help="Rewrite pdb_abs columns to target local relative PDB paths.")
    parser.add_argument("--colabfold-bin", default="colabfold_batch", help="Path/name of colabfold_batch executable.")
    parser.add_argument("--colabfold-extra", nargs="*", default=[], help="Extra arguments passed to colabfold_batch.")
    parser.add_argument(
        "--alphafold-command-template",
        default="",
        help=(
            "Command template for AlphaFold. Use {fasta}, {output_dir}, {fasta_stem}. "
            "Example: 'python run_alphafold.py --fasta_paths={fasta} --output_dir={output_dir} ...'"
        ),
    )
    args = parser.parse_args()

    work_dir = REPO / args.work_dir
    report_dir = work_dir / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)
    all_reports = []

    specs: List[DatasetSpec]
    if args.dataset_fold_root:
        fold_root = Path(args.dataset_fold_root)
        dataset_root = Path(args.dataset_root) if args.dataset_root else fold_root.resolve().parent
        specs = [
            build_custom_spec(
                dataset_name=args.dataset_name,
                dataset_root=dataset_root,
                fold_root=fold_root,
                id_style=args.id_style,
            )
        ]
    else:
        specs = [DATASETS[name] for name in parse_dataset_names(args.datasets)]

    for spec in specs:
        structure_version = args.structure_version or default_structure_version(args.backend)
        pdb_dir = resolve_pdb_dir(spec, structure_version)
        records = collect_records(spec, pdb_dir=pdb_dir, force=args.force, limit=args.limit)
        dataset_work = work_dir / spec.name
        fasta_dir = dataset_work / "fasta"
        predict_dir = dataset_work / "predictions"
        fasta_paths = write_fasta_files(records, fasta_dir=fasta_dir, mode=args.fasta_mode)
        records.to_csv(report_dir / f"{spec.name}_alphafold_request.csv", index=False, encoding="utf-8-sig")

        if records[records["status"] == "pending"].empty:
            report = collect_predicted_pdbs(records, predict_dir=predict_dir, force=args.force)
            report.to_csv(report_dir / f"{spec.name}_alphafold_report.csv", index=False, encoding="utf-8-sig")
            if args.update_csv and not args.dry_run:
                rewrite_fold_csvs(spec, report)
            all_reports.append(report)
            print(f"[{spec.name}] No pending sequences. Use --force to regenerate existing PDBs.")
            continue

        if not args.collect_only:
            if args.backend == "colabfold":
                if not args.dry_run:
                    validate_colabfold_environment()
                run_colabfold(
                    fasta_paths=fasta_paths,
                    predict_dir=predict_dir,
                    colabfold_bin=args.colabfold_bin,
                    dry_run=args.dry_run,
                    extra_args=parse_extra_args(args.colabfold_extra),
                )
            else:
                if not args.alphafold_command_template:
                    raise ValueError("--alphafold-command-template is required when --backend alphafold")
                run_alphafold_template(
                    fasta_paths=fasta_paths,
                    predict_dir=predict_dir,
                    command_template=args.alphafold_command_template,
                    dry_run=args.dry_run,
                )

        report = collect_predicted_pdbs(records, predict_dir=predict_dir, force=args.force)
        report.to_csv(report_dir / f"{spec.name}_alphafold_report.csv", index=False, encoding="utf-8-sig")
        if args.update_csv and not args.dry_run:
            rewrite_fold_csvs(spec, report)
        all_reports.append(report)

    write_summary(report_dir, all_reports)
    manifest = {
        "backend": args.backend,
        "work_dir": str(work_dir.relative_to(REPO)),
        "datasets": [spec.name for spec in specs],
        "force": args.force,
        "limit": args.limit,
        "fasta_mode": args.fasta_mode,
        "dry_run": args.dry_run,
        "collect_only": args.collect_only,
        "update_csv": args.update_csv,
    }
    (report_dir / "alphafold_generation_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Reports saved under: {report_dir.relative_to(REPO)}")


if __name__ == "__main__":
    main()
