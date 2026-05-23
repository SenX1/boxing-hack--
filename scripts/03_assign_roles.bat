@echo off

call .venv\Scripts\activate

python src/assign_roles.py ^
  --videos-csv ../train/videos.csv ^
  --video-root .. ^
  --tracks-dir data_outputs/tracks ^
  --out-dir data_outputs/roles

pause