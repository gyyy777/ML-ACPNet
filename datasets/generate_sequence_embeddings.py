# -*- coding: utf-8 -*-
"""Precompute residue-level sequence embeddings for ACP-GNN experiments.

This single script covers both ESMC and non-ESMC sequence encoders, but they
should be run in different environments in this repo:

- `conda activate ESM` for ESM2 / ESM3 / ProtT5 / ProteinBERT
- `conda activate ESMC` for ESMC_300M / ESMC_600M

Examples
--------
ACP-MLC with ESM2:
  conda activate ESM
  CUDA_VISIBLE_DEVICES=0 python datasets/generate_sequence_embeddings.py \
    --dataset_fold_root datasets/ACP-MLC/ACP-MLC-10fold \
    --models ESM2_t6 ESM2_t12 ESM2_t30 ESM2_t33 ESM2_t36 \
    --device cuda

DivACP-ML with ESM2:
  conda activate ESM
  CUDA_VISIBLE_DEVICES=0 python datasets/generate_sequence_embeddings.py \
    --dataset_fold_root datasets/DivACP-ML/DivACP-ML-10fold \
    --models ESM2_t6 ESM2_t12 ESM2_t30 ESM2_t33 ESM2_t36  \
    --device cuda

    
ACP-MLC with ESMC、ESM3:
  conda activate ESMC
  CUDA_VISIBLE_DEVICES=0 python datasets/generate_sequence_embeddings.py \
    --dataset_fold_root datasets/ACP-MLC/ACP-MLC-10fold \
    --models ESMC_300M ESMC_600M ESM3 \
    --device cuda

DivACP-ML with ESMC、ESM3:

  conda activate ESMC
  CUDA_VISIBLE_DEVICES=0 python datasets/generate_sequence_embeddings.py \
    --dataset_fold_root datasets/DivACP-ML/DivACP-ML-10fold \
    --models ESMC_300M ESMC_600M ESM3\
    --device cuda
The training code expects each sequence feature file to be a `.pt` file
containing a 2D tensor with shape `[sequence_length, embedding_dim]`. This
script generates that format for multiple protein language models and writes
CSV copies with extra feature columns such as `pt_esm2_t33`.
"""

import argparse
import gc
import hashlib
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent


MODEL_REGISTRY: Dict[str, Dict[str, object]] = {
    "ProtT5-XL-U50": {
        "backend": "prott5",
        "model_id": "Rostlab/prot_t5_xl_uniref50",
        "slug": "prott5_xl_u50",
    },
    "ProtT5-XL-BFD": {
        "backend": "prott5",
        "model_id": "Rostlab/prot_t5_xl_bfd",
        "slug": "prott5_xl_bfd",
    },
    "ProteinBERT": {
        "backend": "proteinbert",
        "slug": "proteinbert",
    },
    "ESM3": {
        "backend": "esm_sdk",
        "model_id": "esm3-open",
        "slug": "esm3",
    },
    "ESMC_300M": {
        "backend": "esm_sdk",
        "model_id": "esmc_300m",
        "slug": "esmc_300m",
        "local_repo_dir": "esmc-300m-2024-12",
    },
    "ESMC_600M": {
        "backend": "esm_sdk",
        "model_id": "esmc_600m",
        "slug": "esmc_600m",
        "local_repo_dir": "esmc-600m-2024-12",
    },
    "ESM2_t6": {
        "backend": "auto_esm2",
        "model_id": "facebook/esm2_t6_8M_UR50D",
        "factory": "esm2_t6_8M_UR50D",
        "repr_layer": 6,
        "slug": "esm2_t6",
    },
    "ESM2_t12": {
        "backend": "auto_esm2",
        "model_id": "facebook/esm2_t12_35M_UR50D",
        "factory": "esm2_t12_35M_UR50D",
        "repr_layer": 12,
        "slug": "esm2_t12",
    },
    "ESM2_t30": {
        "backend": "auto_esm2",
        "model_id": "facebook/esm2_t30_150M_UR50D",
        "factory": "esm2_t30_150M_UR50D",
        "repr_layer": 30,
        "slug": "esm2_t30",
    },
    "ESM2_t33": {
        "backend": "auto_esm2",
        "model_id": "facebook/esm2_t33_650M_UR50D",
        "factory": "esm2_t33_650M_UR50D",
        "repr_layer": 33,
        "slug": "esm2_t33",
    },
    "ESM2_t36": {
        "backend": "auto_esm2",
        "model_id": "facebook/esm2_t36_3B_UR50D",
        "factory": "esm2_t36_3B_UR50D",
        "repr_layer": 36,
        "slug": "esm2_t36",
    },
}


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


MODEL_ALIASES = {
    key.lower(): key for key in MODEL_REGISTRY
}
MODEL_ALIASES.update({
    str(spec["slug"]).lower(): key for key, spec in MODEL_REGISTRY.items()
})


def normalize_model_names(values: Sequence[str]) -> List[str]:
    if any(value.lower() == "all" for value in values):
        return list(MODEL_REGISTRY)
    names = []
    for value in values:
        key = MODEL_ALIASES.get(value.lower())
        if key is None:
            choices = ", ".join(MODEL_REGISTRY)
            raise ValueError(f"Unknown model '{value}'. Choices: {choices}, all")
        if key not in names:
            names.append(key)
    return names


def discover_csv_files(dataset_fold_root: Path, folds: Optional[Sequence[int]]) -> List[Path]:
    if folds:
        csv_files = []
        for fold in folds:
            for split in ("train", "test"):
                path = dataset_fold_root / f"{split}_{fold}.csv"
                if not path.exists():
                    raise FileNotFoundError(f"Missing CSV: {path}")
                csv_files.append(path)
        return csv_files
    return sorted(dataset_fold_root.glob("train_*.csv")) + sorted(dataset_fold_root.glob("test_*.csv"))


def infer_default_feature_root(dataset_fold_root: Path) -> Path:
    dataset_fold_root = Path(dataset_fold_root).resolve()
    parent = dataset_fold_root.parent
    # Prefer a dataset-level cache root such as datasets/ACP-MLC/sequence_embeddings.
    if dataset_fold_root.name.endswith("-10fold"):
        return parent / "sequence_embeddings"
    return dataset_fold_root / "sequence_embeddings"


def infer_default_csv_output_root(dataset_fold_root: Path) -> Path:
    dataset_fold_root = Path(dataset_fold_root).resolve()
    # Write CSV files back into the fold root by default instead of creating
    # a nested with_sequence_embeddings directory.
    return dataset_fold_root


def to_repo_relative(path: Path) -> str:
    path = Path(path).resolve()
    try:
        return str(path.relative_to(_REPO_ROOT))
    except ValueError:
        return str(path)


def resolve_local_model_repo_path(repo_dir_name: str) -> Optional[Path]:
    candidates = [
        _THIS_DIR / repo_dir_name,
        _REPO_ROOT / repo_dir_name,
        Path.cwd() / repo_dir_name,
    ]
    for path in candidates:
        if path.exists():
            return path.resolve()
    return None


def sequence_records(csv_files: Sequence[Path], id_column: str, seq_column: str) -> List[Tuple[str, str]]:
    records: Dict[str, str] = {}
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        if seq_column not in df.columns:
            raise KeyError(f"{csv_path} is missing required sequence column '{seq_column}'")
        for idx, row in df.iterrows():
            seq = str(row[seq_column]).strip().upper()
            if not seq:
                continue
            if id_column in df.columns and str(row[id_column]).strip():
                record_id = str(row[id_column]).strip()
            else:
                digest = hashlib.sha1(seq.encode("utf-8")).hexdigest()[:12]
                record_id = f"seq_{digest}"
            if record_id in records and records[record_id] != seq:
                digest = hashlib.sha1(seq.encode("utf-8")).hexdigest()[:12]
                record_id = f"{record_id}_{digest}"
            records[record_id] = seq
    return sorted(records.items())


def sanitize_sequence_for_prott5(sequence: str) -> str:
    sequence = re.sub(r"[UZOB]", "X", sequence.upper())
    return " ".join(sequence)


def trim_embedding(embedding: torch.Tensor, sequence_length: int) -> torch.Tensor:
    if embedding.ndim == 3 and embedding.shape[0] == 1:
        embedding = embedding[0]
    if embedding.ndim != 2:
        raise ValueError(f"Expected a 2D residue embedding, got shape {tuple(embedding.shape)}")
    if embedding.shape[0] == sequence_length:
        return embedding
    if embedding.shape[0] >= sequence_length + 2:
        return embedding[1:sequence_length + 1]
    if embedding.shape[0] >= sequence_length + 1:
        return embedding[:sequence_length]
    raise ValueError(
        f"Cannot trim embedding of shape {tuple(embedding.shape)} to sequence length {sequence_length}"
    )


def batched(records: Sequence[Tuple[str, str]], batch_size: int) -> Iterable[List[Tuple[str, str]]]:
    for start in range(0, len(records), batch_size):
        yield list(records[start:start + batch_size])


class HfESM2Encoder:
    def __init__(self, model_id: str, device: str, use_fp16: bool):
        from transformers import AutoModel, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id)
        if use_fp16 and device.startswith("cuda"):
            self.model = self.model.half()
        self.model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def encode_batch(self, records: Sequence[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        sequences = [sequence for _, sequence in records]
        encoded = self.tokenizer(sequences, add_special_tokens=True, padding=True, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        outputs = self.model(**encoded)
        representations = outputs.last_hidden_state.detach().cpu()
        return {
            record_id: trim_embedding(representations[i], len(sequence)).float()
            for i, (record_id, sequence) in enumerate(records)
        }


class FairESM2Encoder:
    def __init__(self, factory: str, repr_layer: int, device: str):
        import esm

        factory_fn = getattr(esm.pretrained, factory)
        self.model, alphabet = factory_fn()
        self.model.eval().to(device)
        self.batch_converter = alphabet.get_batch_converter()
        self.repr_layer = int(repr_layer)
        self.device = device

    @torch.no_grad()
    def encode_batch(self, records: Sequence[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        _, _, tokens = self.batch_converter(records)
        tokens = tokens.to(self.device)
        outputs = self.model(tokens, repr_layers=[self.repr_layer], return_contacts=False)
        representations = outputs["representations"][self.repr_layer].detach().cpu()
        return {
            record_id: trim_embedding(representations[i], len(sequence)).float()
            for i, (record_id, sequence) in enumerate(records)
        }


def build_local_esmc_model(model_id: str, local_repo_path: Path, device: str):
    from esm.models.esmc import ESMC
    from esm.tokenization import get_esmc_model_tokenizers

    model_specs = {
        "esmc_300m": {
            "weight_name": "esmc_300m_2024_12_v0.pth",
            "d_model": 960,
            "n_heads": 15,
            "n_layers": 30,
        },
        "esmc_600m": {
            "weight_name": "esmc_600m_2024_12_v0.pth",
            "d_model": 1152,
            "n_heads": 18,
            "n_layers": 36,
        },
    }
    if model_id not in model_specs:
        raise ValueError(f"Unsupported local ESMC model_id: {model_id}")

    spec = model_specs[model_id]
    weight_path = local_repo_path / "data" / "weights" / str(spec["weight_name"])
    if not weight_path.exists():
        raise FileNotFoundError(
            f"Local ESMC repository found at {local_repo_path}, but weights are missing: {weight_path}"
        )

    with torch.device(device):
        model = ESMC(
            d_model=int(spec["d_model"]),
            n_heads=int(spec["n_heads"]),
            n_layers=int(spec["n_layers"]),
            tokenizer=get_esmc_model_tokenizers(),
            use_flash_attn=True,
        ).eval()
    state_dict = torch.load(weight_path, map_location=device)
    model.load_state_dict(state_dict)
    if str(device).startswith("cuda"):
        model = model.to(torch.bfloat16)
    return model


class ProtT5Encoder:
    def __init__(self, model_id: str, device: str, use_fp16: bool):
        from transformers import T5EncoderModel, T5Tokenizer

        self.tokenizer = T5Tokenizer.from_pretrained(model_id, do_lower_case=False)
        self.model = T5EncoderModel.from_pretrained(model_id)
        if use_fp16 and device.startswith("cuda"):
            self.model = self.model.half()
        self.model.eval().to(device)
        self.device = device

    @torch.no_grad()
    def encode_batch(self, records: Sequence[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        sequences = [sanitize_sequence_for_prott5(sequence) for _, sequence in records]
        encoded = self.tokenizer(sequences, add_special_tokens=True, padding=True, return_tensors="pt")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        outputs = self.model(**encoded)
        hidden = outputs.last_hidden_state.detach().cpu()
        return {
            record_id: trim_embedding(hidden[i], len(sequence)).float()
            for i, (record_id, sequence) in enumerate(records)
        }


class ESMSDKEncoder:
    def __init__(self, model_id: str, device: str, local_repo_dir: Optional[str] = None):
        from esm.models.esm3 import ESM3
        from esm.models.esmc import ESMC

        if str(model_id).startswith("esm3"):
            try:
                self.model = ESM3.from_pretrained(model_id)
            except Exception:
                self.model = ESM3.from_pretrained("esm3_sm_open_v1")
        else:
            local_repo_path = resolve_local_model_repo_path(local_repo_dir) if local_repo_dir else None
            if local_repo_path is not None:
                print(f"[EncoderBackend] {model_id}: using local ESMC repository {local_repo_path}")
                self.model = build_local_esmc_model(model_id, local_repo_path, device)
            else:
                print(f"[EncoderBackend] {model_id}: local repository not found, using SDK pretrained lookup")
                self.model = ESMC.from_pretrained(model_id)
        self.model = self.model.to(device)
        self.device = device

    @torch.no_grad()
    def encode_batch(self, records: Sequence[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        from esm.sdk.api import ESMProtein, LogitsConfig

        outputs = {}
        for record_id, sequence in records:
            protein = ESMProtein(sequence=sequence)
            protein_tensor = self.model.encode(protein)
            logits = self.model.logits(
                protein_tensor,
                LogitsConfig(sequence=True, return_embeddings=True),
            )
            embedding = logits.embeddings
            if not isinstance(embedding, torch.Tensor):
                embedding = torch.as_tensor(embedding)
            outputs[record_id] = trim_embedding(embedding.detach().cpu(), len(sequence)).float()
        return outputs


class ProteinBERTEncoder:
    def __init__(self, max_sequence_length: int, batch_size: int):
        from proteinbert import load_pretrained_model
        from proteinbert.conv_and_global_attention_model import get_model_with_hidden_layers_as_outputs

        self.pretrained_model_generator, self.input_encoder = load_pretrained_model()
        self.model = get_model_with_hidden_layers_as_outputs(
            self.pretrained_model_generator.create_model(max_sequence_length)
        )
        self.max_sequence_length = max_sequence_length
        self.batch_size = batch_size

    def encode_batch(self, records: Sequence[Tuple[str, str]]) -> Dict[str, torch.Tensor]:
        sequences = [sequence for _, sequence in records]
        encoded = self.input_encoder.encode_X(sequences, self.max_sequence_length)
        predictions = self.model.predict(encoded, batch_size=self.batch_size, verbose=0)
        local_representations = predictions[0] if isinstance(predictions, (list, tuple)) else predictions
        return {
            record_id: trim_embedding(torch.as_tensor(local_representations[i]), len(sequence)).float()
            for i, (record_id, sequence) in enumerate(records)
        }


def build_encoder(model_name: str, device: str, batch_size: int, use_fp16: bool, max_len: int):
    spec = MODEL_REGISTRY[model_name]
    backend = str(spec["backend"])
    if backend == "auto_esm2":
        import esm
        if hasattr(esm, "pretrained") and hasattr(esm.pretrained, str(spec["factory"])):
            print(f"[EncoderBackend] {model_name}: using fair-esm backend")
            try:
                return FairESM2Encoder(str(spec["factory"]), int(spec["repr_layer"]), device)
            except Exception as exc:
                raise RuntimeError(
                    f"fair-esm backend initialization failed for {model_name} ({spec['factory']})."
                ) from exc
        print(f"[EncoderBackend] {model_name}: fair-esm backend unavailable, falling back to HuggingFace backend")
        return HfESM2Encoder(str(spec["model_id"]), device, use_fp16=use_fp16)
    if backend == "hf_esm2":
        return HfESM2Encoder(str(spec["model_id"]), device, use_fp16=use_fp16)
    if backend == "fair_esm2":
        return FairESM2Encoder(str(spec["factory"]), int(spec["repr_layer"]), device)
    if backend == "prott5":
        return ProtT5Encoder(str(spec["model_id"]), device, use_fp16=use_fp16)
    if backend == "esm_sdk":
        return ESMSDKEncoder(
            str(spec["model_id"]),
            device,
            local_repo_dir=str(spec.get("local_repo_dir")) if spec.get("local_repo_dir") else None,
        )
    if backend == "proteinbert":
        return ProteinBERTEncoder(max_sequence_length=max_len + 2, batch_size=batch_size)
    raise ValueError(f"Unsupported backend: {backend}")


def save_embeddings(
    model_name: str,
    encoder,
    records: Sequence[Tuple[str, str]],
    output_dir: Path,
    batch_size: int,
    overwrite: bool,
) -> Dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    pending = []
    for record_id, sequence in records:
        path = output_dir / f"{slugify(record_id)}.pt"
        paths[record_id] = to_repo_relative(path)
        if overwrite or not path.exists():
            pending.append((record_id, sequence))

    try:
        from tqdm import tqdm
        iterator = tqdm(list(batched(pending, batch_size)), desc=model_name)
    except Exception:
        iterator = batched(pending, batch_size)

    for batch_records in iterator:
        encoded = encoder.encode_batch(batch_records)
        for record_id, sequence in batch_records:
            embedding = encoded[record_id]
            if embedding.shape[0] != len(sequence):
                raise ValueError(
                    f"{model_name} produced length {embedding.shape[0]} for {record_id}, expected {len(sequence)}"
                )
            torch.save(
                {
                    "embedding": embedding,
                    "sequence": sequence,
                    "model_name": model_name,
                    "embedding_dim": int(embedding.shape[-1]),
                },
                paths[record_id],
            )
    return paths


def write_csv_copies(
    csv_files: Sequence[Path],
    csv_output_root: Path,
    feature_columns: Dict[str, Dict[str, str]],
    id_column: str,
    seq_column: str,
):
    csv_output_root.mkdir(parents=True, exist_ok=True)
    for csv_path in csv_files:
        df = pd.read_csv(csv_path)
        for column_name, path_map in feature_columns.items():
            values = []
            for _, row in df.iterrows():
                if id_column in df.columns and str(row[id_column]).strip():
                    record_id = str(row[id_column]).strip()
                else:
                    seq = str(row[seq_column]).strip().upper()
                    record_id = f"seq_{hashlib.sha1(seq.encode('utf-8')).hexdigest()[:12]}"
                values.append(path_map[record_id])
            df[column_name] = values
        df.to_csv(csv_output_root / csv_path.name, index=False)

    for fasta_path in sorted(csv_files[0].parent.glob("*.fasta")):
        dst = csv_output_root / fasta_path.name
        if fasta_path.resolve() != dst.resolve():
            shutil.copy2(fasta_path, dst)
    label_classes_path = csv_files[0].parent / "label_classes.json"
    if label_classes_path.exists():
        dst = csv_output_root / label_classes_path.name
        if label_classes_path.resolve() != dst.resolve():
            shutil.copy2(label_classes_path, dst)


def prepare_sequence_feature_cache(
    dataset_fold_root: Path,
    models: Sequence[str],
    folds: Optional[Sequence[int]] = None,
    id_column: str = "id",
    seq_column: str = "seq",
    feature_root: Optional[Path] = None,
    csv_output_root: Optional[Path] = None,
    batch_size: int = 1,
    device: Optional[str] = None,
    use_fp16: bool = False,
    overwrite: bool = False,
    write_csv: bool = True,
) -> Tuple[Path, Dict[str, str]]:
    """Ensure feature .pt files exist and optionally write CSV copies.

    Returns the CSV root to use for training and a mapping of model name to CSV
    feature column. Existing .pt files are reused unless ``overwrite`` is true.
    """
    dataset_fold_root = Path(dataset_fold_root).resolve()
    feature_root = (feature_root or infer_default_feature_root(dataset_fold_root)).resolve()
    csv_output_root = (csv_output_root or infer_default_csv_output_root(dataset_fold_root)).resolve()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model_names = normalize_model_names(models)

    csv_files = discover_csv_files(dataset_fold_root, folds)
    if not csv_files:
        raise FileNotFoundError(f"No train_*.csv or test_*.csv files found in {dataset_fold_root}")
    records = sequence_records(csv_files, id_column, seq_column)
    if not records:
        raise ValueError(f"No valid sequences found in {dataset_fold_root}")
    max_len = max(len(sequence) for _, sequence in records)
    print(f"Sequence feature cache: {len(records)} unique sequences, max_len={max_len}")

    feature_columns: Dict[str, Dict[str, str]] = {}
    model_to_column: Dict[str, str] = {}
    for model_name in model_names:
        spec = MODEL_REGISTRY[model_name]
        slug = str(spec["slug"])
        column_name = f"pt_{slug}"
        output_dir = feature_root / slug
        missing = []
        for record_id, _ in records:
            path = output_dir / f"{slugify(record_id)}.pt"
            if overwrite or not path.exists():
                missing.append(record_id)

        if missing:
            print(f"[FeatureCache] {model_name}: generating {len(missing)}/{len(records)} missing files -> {output_dir}")
            encoder = build_encoder(
                model_name=model_name,
                device=device,
                batch_size=batch_size,
                use_fp16=use_fp16,
                max_len=max_len,
            )
            feature_columns[column_name] = save_embeddings(
                model_name=model_name,
                encoder=encoder,
                records=records,
                output_dir=output_dir,
                batch_size=batch_size,
                overwrite=overwrite,
            )
            del encoder
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        else:
            print(f"[FeatureCache] {model_name}: all {len(records)} files exist, reusing {output_dir}")
            feature_columns[column_name] = {
                record_id: to_repo_relative(output_dir / f"{slugify(record_id)}.pt")
                for record_id, _ in records
            }
        model_to_column[model_name] = column_name

    if write_csv:
        write_csv_copies(
            csv_files=csv_files,
            csv_output_root=csv_output_root,
            feature_columns=feature_columns,
            id_column=id_column,
            seq_column=seq_column,
        )
        print(f"[FeatureCache] CSV files ready: {csv_output_root}")
        return csv_output_root, model_to_column
    return dataset_fold_root, model_to_column


def parse_args():
    parser = argparse.ArgumentParser(description="Generate residue-level sequence embedding .pt files.")
    parser.add_argument("--dataset_fold_root", type=Path, default=Path("datasets/ACP-MLC/ACP-MLC-10fold"))
    parser.add_argument("--models", nargs="+", required=True, help="Model names, slugs, or 'all'.")
    parser.add_argument("--folds", type=int, nargs="+", default=None)
    parser.add_argument("--id_column", default="id")
    parser.add_argument("--seq_column", default="seq")
    parser.add_argument("--feature_root", type=Path, default=None)
    parser.add_argument("--csv_output_root", type=Path, default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--fp16", action="store_true", help="Use fp16 for ProtT5 on CUDA.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip_csv", action="store_true", help="Only write .pt files; do not write CSV copies.")
    return parser.parse_args()


def main():
    args = parse_args()
    prepare_sequence_feature_cache(
        dataset_fold_root=args.dataset_fold_root,
        models=args.models,
        folds=args.folds,
        id_column=args.id_column,
        seq_column=args.seq_column,
        feature_root=args.feature_root,
        csv_output_root=args.csv_output_root,
        batch_size=args.batch_size,
        device=args.device,
        use_fp16=args.fp16,
        overwrite=args.overwrite,
        write_csv=not args.skip_csv,
    )
    print("Done.")


if __name__ == "__main__":
    main()
