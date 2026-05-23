@echo off

call .venv\Scripts\activate

echo Step 1/4: rebuild v2 train features...
python src/build_features.py ^
  --videos-csv ../train/videos.csv ^
  --roles-dir data_outputs/roles ^
  --out-dir data_outputs/features_v2 ^
  --interpolate-limit 15

echo Step 1/4: rebuild v2 test features...
python src/build_features.py ^
  --videos-csv ../test/videos.csv ^
  --roles-dir data_outputs/roles_test ^
  --out-dir data_outputs/features_test_v2 ^
  --interpolate-limit 15

echo Step 2/4: train event_tcn_v2_all...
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

echo Step 3/4: train attr_mlp_v2_all...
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

echo Step 4/4: infer v2 single...
python src/infer_event_detector.py ^
  --features-dir data_outputs/features_test_v2 ^
  --videos-csv ../test/videos.csv ^
  --checkpoint data_outputs/models/event_tcn_v2_all.pt ^
  --out data_outputs/predictions/test_event_scores_v2_all.csv ^
  --amp

python src/infer_attribute_classifier.py ^
  --candidates data_outputs/predictions/test_event_scores_v2_all.csv ^
  --features-dir data_outputs/features_test_v2 ^
  --checkpoint data_outputs/models/attr_mlp_v2_all.pt ^
  --out data_outputs/predictions/test_candidates_attr_mlp_v2_all.csv ^
  --threshold 0.10

echo Done: data_outputs\predictions\test_candidates_attr_mlp_v2_all.csv
pause
