# ML-ACPNet

ML-ACPNet is a graph neural network package for multi-label anticancer peptide
classification. This release keeps the core model code, public datasets,
released 10-fold checkpoints, archived predictions, and scripts for result
verification and checkpoint-based inference.

The recommended entry point is
`ML_ACPNet_reproduce_and_train.ipynb`, which walks through feature generation,
released-checkpoint evaluation, archived-result verification, and fold-level
training.

## Repository Layout

```text
.
├── config.py                         # default experiment configuration
├── data.py                           # peptide feature and structure graph loading
├── model.py                          # ML-ACPNet model definitions
├── runner.py                         # training/evaluation utilities
├── metric.py                         # multi-label evaluation metrics
├── util.py                           # losses and common helpers
├── predict_public.py                 # inference with released checkpoints
├── verify_results_public.py          # recompute metrics from saved predictions
├── integrated_gradients.py           # reusable graph Integrated Gradients utilities
├── ML_ACPNet_reproduce_and_train.ipynb
├── configs/
│   ├── acp_mlc_final_baseline.json
│   └── divacp_ml.json
├── acp_clean_cuda121_pyg.yml         # reference conda environment
├── datasets/
│   ├── ACP-MLC/datamlc.csv
│   ├── ACP-MLC/ACP-MLC-10fold/
│   ├── DivACP-ML/datadivacp.csv
│   ├── DivACP-ML/DivACP-ML-10fold/
│   ├── generate_sequence_embeddings.py
│   └── generate_alphafold_pdbs.py
└── output/
    ├── acp_mlc_best/
    └── divacp_ml_best/
```

The public package is focused on reproducibility and inference. It includes the
fold CSV files needed to pair released checkpoints with their original test
splits. Large generated ESM `.pt` files and AlphaFold/ColabFold `.pdb` files
are not included; generate them locally before checkpoint evaluation or
training.

## Environment

The reference environment uses Python 3.8, PyTorch 2.4.1 with CUDA 12.1, and
PyTorch Geometric 2.6.1.

```bash
conda env create -f acp_clean_cuda121_pyg.yml
conda activate acp_clean
```

Use a CUDA/PyTorch/PyG combination compatible with your local GPU driver if the
exact CUDA 12.1 environment is not available.

## Notebook Workflow

Open the reproducibility notebook from the repository root:

```bash
jupyter notebook ML_ACPNet_reproduce_and_train.ipynb
```

The notebook covers:

- selecting `ACP-MLC` or `DivACP-ML`
- checking the released 10-fold split files
- generating ESM2_t6 residue embeddings
- generating ColabFold/AlphaFold PDB structures
- evaluating released fold checkpoints from generated inputs
- verifying archived `predictions.pkl` results
- training one fold, then extending to all 10 folds

## Data And Features

Included dataset CSV files:

- `datasets/ACP-MLC/datamlc.csv`: columns include `id`, `seq`, `cancertype`.
- `datasets/DivACP-ML/datadivacp.csv`: columns include `Representative_ID`,
  `Cluster_ID`, `Sequence`, `Length`, `Labels`.
- `datasets/ACP-MLC/ACP-MLC-10fold/`: released fold split files.
- `datasets/DivACP-ML/DivACP-ML-10fold/`: released fold split files.

The model consumes residue-level sequence embeddings and structure-derived graph
edges. Raw peptide sequences must be converted before inference.

Useful feature-generation entry points:

```bash
python datasets/generate_sequence_embeddings.py --help
python datasets/generate_alphafold_pdbs.py --help
```

Minimal generation commands for one dataset are shown in the notebook. The
released checkpoints use ESM2_t6 embeddings and ColabFold/AlphaFold-style PDB
structures with an 8 Angstrom graph threshold.

## Released Results

Two preserved 10-fold runs are provided:

- `output/acp_mlc_best`
- `output/divacp_ml_best`

Each run contains fold checkpoints, saved test predictions, fold reports, and
summary tables:

```text
output/<run>/
├── config_snapshot.json
├── metrics/
│   ├── paper_table.csv
│   ├── final_summary_standard.csv
│   ├── all_fold_metrics_ours.csv
│   ├── recomputed_summary_from_predictions.csv
│   └── verification_from_predictions.json
└── ours_protocol/Fold_*/
    ├── checkpoints/best_model.pth
    ├── predictions/predictions.pkl
    └── reports/test_report.json
```

Compact reported performance from `paper_table.csv`:

| Dataset | AUC | AUPRC_micro | F1-Score | MCC | ACC |
| --- | --- | --- | --- | --- | --- |
| ACP-MLC | 0.9307 +/- 0.0263 | 0.9273 +/- 0.0337 | 0.8643 +/- 0.0295 | 0.7389 +/- 0.0566 | 0.8679 +/- 0.0284 |
| DivACP-ML | 0.9139 +/- 0.0252 | 0.8029 +/- 0.0506 | 0.7243 +/- 0.0490 | 0.6699 +/- 0.0540 | 0.9005 +/- 0.0149 |

Full fold-level and mean/std results are in the corresponding `metrics/`
directories.

## Verify Archived Predictions

The repository includes archived verification outputs and the config snapshots
needed to rerun verification:

- `output/acp_mlc_best/metrics/verification_from_predictions.json`
- `output/divacp_ml_best/metrics/verification_from_predictions.json`

Those reports show that metrics recomputed from `predictions.pkl` matched the
saved fold reports at threshold `0.5`.

```bash
python verify_results_public.py --run_dir output/acp_mlc_best
python verify_results_public.py --run_dir output/divacp_ml_best
```

## Predict With A Released Checkpoint

Prepare a manifest CSV with one row per sample. Required columns:

- `pt_path`: residue-level embedding `.pt`
- `structure_path` or `pdb_path`: PDB or NPZ structure source

Optional columns:

- `id`: sample identifier; generated automatically if omitted
- `structure_format`: `auto`, `pdb`, or `npz`

Example:

```csv
id,pt_path,structure_path
sample_001,/abs/path/sample_001.pt,/abs/path/sample_001.pdb
sample_002,/abs/path/sample_002.pt,/abs/path/sample_002.pdb
```

Run inference with an explicit checkpoint and config JSON:

```bash
python predict_public.py \
  --checkpoint output/acp_mlc_best/ours_protocol/Fold_1/checkpoints/best_model.pth \
  --config_json configs/acp_mlc_final_baseline.json \
  --graph_distance_threshold 8.0 \
  --input_csv /abs/path/predict_manifest.csv \
  --output_csv /abs/path/predicted_probabilities.csv
```

The config JSON should provide the graph/model options consumed by
`predict_public.py`, for example:

```json
{
  "num_rbf": 16,
  "graph_add_sequence_edges": true,
  "graph_add_self_loops": false,
  "graph_use_edge_type": false,
  "model_kwargs": {
    "dropout_rate": 0.0,
    "gnn_type": "gatv2",
    "use_rbf": true,
    "use_residual": true,
    "pool_type": "max"
  }
}
```

Inference can also be launched by run directory and fold:

```bash
python predict_public.py \
  --run_dir output/acp_mlc_best \
  --fold 1 \
  --input_csv /abs/path/predict_manifest.csv \
  --output_csv /abs/path/predicted_probabilities.csv
```

The output CSV contains one probability column per class. If no snapshot with
class names is provided, columns are named `class_1`, `class_2`, ...

## Train From Generated Features

After generating `sequence_embeddings/esm2_t6/*.pt` and
`structure_versions/colabfold_af2_ptm/pdb/*.pdb`, use the notebook training
section. It constructs `ACPGraphDatasetMultiLabel`, builds `ProposedACPGNN`,
and calls `train_pipeline` from `runner.py`.

The released training settings are stored in:

- `configs/acp_mlc_final_baseline.json`
- `configs/divacp_ml.json`

`train_pipeline` currently runs up to 300 epochs with early stopping patience
40. Start with one fold before launching all 10 folds.

## Integrated Gradients

`integrated_gradients.py` provides project-agnostic node and edge attribution
utilities for PyTorch/PyG graph models:

- `integrated_gradients_nodes`
- `integrated_gradients_edges`
- `mean_node_baseline`
- `mean_edge_baseline`
- `collapse_feature_attribution`

The module expects graph objects with `x` node features and, for edge
attribution, `edge_attr` edge features.

## Notes

- `predictions.pkl` stores saved probabilities and labels for each fold.
- Released checkpoints are fold-specific; use an ensemble or train/export a
  dedicated model if a single deployment checkpoint is required.
- Some archived JSON files contain absolute paths from the original machine;
  public scripts use basenames and local paths where needed.
- Large generated feature files and structure predictions are not included in
  this code package unless explicitly added before release.
