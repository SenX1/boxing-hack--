@echo off

call .venv\Scripts\activate

echo Building v2 train features...
python src/build_features.py ^
  --videos-csv ../train/videos.csv ^
  --roles-dir data_outputs/roles ^
  --out-dir data_outputs/features_v2 ^
  --interpolate-limit 15

echo Building v2 test features...
python src/build_features.py ^
  --videos-csv ../test/videos.csv ^
  --roles-dir data_outputs/roles_test ^
  --out-dir data_outputs/features_test_v2 ^
  --interpolate-limit 15

pause
