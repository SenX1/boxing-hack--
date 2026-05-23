@echo off

call .venv\Scripts\activate

python src/train_event_detector.py ^
  --features-dir data_outputs/features ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --val-fold 0 ^
  --out data_outputs/models/event_tcn.pt ^
  --epochs 12 ^
  --batch-size 16

pause