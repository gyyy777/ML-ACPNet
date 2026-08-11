# 10-fold stratified split

Source CSV: `/mnt/18T/pengxun_data/train5.23/datasets/DivACP-ML/dataset.csv`
Selected seed: `18`
Labels: `Lung, Brain, Blood, Breast, Colon, Other, Prostate, Skin, Cervix, Liver, Gastric`
Max per-label test-ratio deviation: `2.79%`

Generated files:
- `combined_multilabel_full.csv`
- `train_*.csv` / `test_*.csv`
- `train_*.fasta` / `test_*.fasta`
- `split_metrics_stratified.csv`
- `split_summary.json`
- `fold_assignments.csv`
