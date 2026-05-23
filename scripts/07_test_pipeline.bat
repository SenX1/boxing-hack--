@echo off

call .venv\Scripts\activate

python src/extract_pose_tracks.py ^
  --videos-csv ../test/videos.csv ^
  --video-root .. ^
  --out-dir data_outputs/tracks_test ^
  --model yolo11m-pose.pt ^
  --tracker botsort.yaml ^
  --device 0 ^
  --imgsz 960 ^
  --half

python src/assign_roles.py ^
  --videos-csv ../test/videos.csv ^
  --video-root .. ^
  --tracks-dir data_outputs/tracks_test ^
  --out-dir data_outputs/roles_test

python src/build_features.py ^
  --videos-csv ../test/videos.csv ^
  --roles-dir data_outputs/roles_test ^
  --out-dir data_outputs/features_test

python src/infer_event_detector.py ^
  --features-dir data_outputs/features_test ^
  --videos-csv ../test/videos.csv ^
  --checkpoint data_outputs/models/event_tcn.pt ^
  --out data_outputs/predictions/test_event_scores.csv

pause