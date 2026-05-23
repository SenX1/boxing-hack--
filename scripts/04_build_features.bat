@echo off

call .venv\Scripts\activate

python src/build_features.py ^
  --videos-csv ../train/videos.csv ^
  --roles-dir data_outputs/roles ^
  --out-dir data_outputs/features

pause