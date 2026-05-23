@echo off

call .venv\Scripts\activate

python src/extract_pose_tracks.py ^
  --videos-csv ../train/videos.csv ^
  --video-root .. ^
  --out-dir data_outputs/tracks ^
  --model yolo11m-pose.pt ^
  --tracker botsort.yaml ^
  --device 0 ^
  --imgsz 960 ^
  --half

pause