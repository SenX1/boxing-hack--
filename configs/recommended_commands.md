# Recommended Commands

Запускать из папки `colleague_gpu_pipeline/`.

## 1. Проверка CUDA

```bash
nvidia-smi
python - <<'PY'
import torch
print(torch.__version__)
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')
PY
```

## 2. Pose/tracking на train

```bash
python src/extract_pose_tracks.py \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --out-dir data_outputs/tracks \
  --model yolo11m-pose.pt \
  --tracker botsort.yaml \
  --device 0 \
  --imgsz 960 \
  --half
```

Если RTX 4060 держит скорость/VRAM, попробовать `--model yolo11x-pose.pt`.

## 3. Red/blue/referee assignment на train

```bash
python src/assign_roles.py \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --tracks-dir data_outputs/tracks \
  --out-dir data_outputs/roles
```

## 4. Debug video для проверки ролей

```bash
python src/render_debug_video.py \
  --roles-csv data_outputs/roles/agn_014.csv \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --start-frame 0 \
  --max-frames 900
```

## 5. Features на train

```bash
python src/build_features.py \
  --videos-csv ../train/videos.csv \
  --roles-dir data_outputs/roles \
  --out-dir data_outputs/features
```

## 6. Event detector

```bash
python src/train_event_detector.py \
  --features-dir data_outputs/features \
  --punches-csv ../train/punches.csv \
  --folds-csv ../reports/cv_splits/video_folds.csv \
  --val-fold 0 \
  --out data_outputs/models/event_tcn.pt \
  --epochs 12 \
  --batch-size 16
```

## 7. Attribute classifier

```bash
python src/train_attribute_classifier.py \
  --features-dir data_outputs/features \
  --punches-csv ../train/punches.csv \
  --folds-csv ../reports/cv_splits/video_folds.csv \
  --val-fold 0 \
  --out data_outputs/models/attr_mlp.pt \
  --epochs 20
```

## 8. Test pipeline

```bash
python src/extract_pose_tracks.py \
  --videos-csv ../test/videos.csv \
  --video-root .. \
  --out-dir data_outputs/tracks_test \
  --model yolo11m-pose.pt \
  --tracker botsort.yaml \
  --device 0 \
  --imgsz 960 \
  --half

python src/assign_roles.py \
  --videos-csv ../test/videos.csv \
  --video-root .. \
  --tracks-dir data_outputs/tracks_test \
  --out-dir data_outputs/roles_test

python src/build_features.py \
  --videos-csv ../test/videos.csv \
  --roles-dir data_outputs/roles_test \
  --out-dir data_outputs/features_test

python src/infer_event_detector.py \
  --features-dir data_outputs/features_test \
  --videos-csv ../test/videos.csv \
  --checkpoint data_outputs/models/event_tcn.pt \
  --out data_outputs/predictions/test_event_scores.csv
```

## 9. Атрибуты для test

Вариант A, обученная MLP:

```bash
python src/infer_attribute_classifier.py \
  --candidates data_outputs/predictions/test_event_scores.csv \
  --features-dir data_outputs/features_test \
  --checkpoint data_outputs/models/attr_mlp.pt \
  --out data_outputs/predictions/test_candidates_attr_mlp.csv \
  --threshold 0.20
```

Вариант B, геометрическая эвристика:

```bash
python src/attribute_geometry_baseline.py \
  --event-scores data_outputs/predictions/test_event_scores.csv \
  --features-dir data_outputs/features_test \
  --out data_outputs/predictions/test_candidates_geometry.csv \
  --threshold 0.20
```

Файл `test_candidates_attr_mlp.csv` или `test_candidates_geometry.csv` передать на MacBook для `src/postprocess.py`.
