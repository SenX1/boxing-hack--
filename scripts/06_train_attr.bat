@echo off

call .venv\Scripts\activate

python src/train_attribute_classifier.py ^
  --features-dir data_outputs/features ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --val-fold 0 ^
  --out data_outputs/models/attr_mlp.pt ^
  --epochs 20

pause