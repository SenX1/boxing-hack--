@echo off

call .venv\Scripts\activate

python src/train_attribute_classifier.py ^
  --features-dir data_outputs/features_v2 ^
  --punches-csv ../train/punches.csv ^
  --folds-csv ../reports/cv_splits/video_folds.csv ^
  --train-all ^
  --dataset-types tournament_1,tournament_2 ^
  --out data_outputs/models/attr_mlp_v2_all.pt ^
  --offsets=-18,-12,-6,-3,0,3,6,12,18 ^
  --label-frame-jitter=-3,0,3 ^
  --epochs 24 ^
  --batch-size 256 ^
  --hidden 512 ^
  --dropout 0.25 ^
  --class-weights none

pause
