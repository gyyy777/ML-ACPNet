# 10-fold stratified split

Source CSV: `datasets/ACP-MLC/datamlc.csv`
Selected seed: `65`
Labels: `Colon, Breast, Skin, Cervix, Blood, Lung, Prostate`
Max per-label test-ratio deviation: `6.23%`

Generated files:
- `combined_multilabel_full.csv`
- `train_*.csv` / `test_*.csv`
- `train_*.fasta` / `test_*.fasta`
- `split_metrics_stratified.csv`
- `split_summary.json`
- `fold_assignments.csv`
