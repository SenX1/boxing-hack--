@echo off

call .venv\Scripts\activate

python src/train_event_detector.py ^
  --features-dir data_outputs/features_v2 ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --train-all ^
  --dataset-types tournament_1,tournament_2 ^
  --out data_outputs/models/event_tcn_v2_all.pt ^
  --seq-len 128 ^
  --stride 16 ^
  --epochs 18 ^
  --batch-size 16 ^
  --lr 0.001 ^
  --hidden 192 ^
  --layers 5 ^
  --dropout 0.15 ^
  --sigma 3.0 ^
  --radius 10 ^
  --positive-window-duplicates 2 ^
  --pos-weight-cap 35 ^
  --amp

pause
