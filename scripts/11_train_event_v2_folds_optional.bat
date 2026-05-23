@echo off

call .venv\Scripts\activate

echo Training optional v2 fold 0...
python src/train_event_detector.py ^
  --features-dir data_outputs/features_v2 ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --val-fold 0 ^
  --dataset-types tournament_1,tournament_2 ^
  --out data_outputs/models/event_tcn_v2_fold0.pt ^
  --seq-len 128 ^
  --stride 16 ^
  --epochs 12 ^
  --batch-size 16 ^
  --lr 0.001 ^
  --hidden 192 ^
  --layers 5 ^
  --dropout 0.15 ^
  --sigma 3.0 ^
  --radius 10 ^
  --positive-window-duplicates 1 ^
  --pos-weight-cap 35 ^
  --amp

echo Training optional v2 fold 1...
python src/train_event_detector.py ^
  --features-dir data_outputs/features_v2 ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --val-fold 1 ^
  --dataset-types tournament_1,tournament_2 ^
  --out data_outputs/models/event_tcn_v2_fold1.pt ^
  --seq-len 128 ^
  --stride 16 ^
  --epochs 12 ^
  --batch-size 16 ^
  --lr 0.001 ^
  --hidden 192 ^
  --layers 5 ^
  --dropout 0.15 ^
  --sigma 3.0 ^
  --radius 10 ^
  --positive-window-duplicates 1 ^
  --pos-weight-cap 35 ^
  --amp

echo Training optional v2 fold 2...
python src/train_event_detector.py ^
  --features-dir data_outputs/features_v2 ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --val-fold 2 ^
  --dataset-types tournament_1,tournament_2 ^
  --out data_outputs/models/event_tcn_v2_fold2.pt ^
  --seq-len 128 ^
  --stride 16 ^
  --epochs 12 ^
  --batch-size 16 ^
  --lr 0.001 ^
  --hidden 192 ^
  --layers 5 ^
  --dropout 0.15 ^
  --sigma 3.0 ^
  --radius 10 ^
  --positive-window-duplicates 1 ^
  --pos-weight-cap 35 ^
  --amp

pause
