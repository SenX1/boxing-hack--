# Colleague GPU Pipeline

Эта папка предназначена для ноутбука с NVIDIA RTX 4060 8GB. Она не смешивается с MacBook-скриптами и отвечает за тяжелую часть:

1. YOLO-pose + tracking.
2. Назначение ролей `red` / `blue` / `referee`.
3. Построение покадровых keypoint/features.
4. Обучение temporal event detector.
5. Обучение attribute classifier.
6. Inference на 9 test-видео.
7. Выдача `test_candidates_*.csv`, который затем обрабатывается на MacBook через `src/postprocess.py`.

Запускать команды нужно из папки `colleague_gpu_pipeline/`.

## 1. Окружение

Лучший вариант: Ubuntu 22.04/24.04 или Windows + WSL2 Ubuntu.

Проверить драйвер:

```bash
nvidia-smi
```

Создать окружение:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip wheel setuptools
```

Сначала установить PyTorch с CUDA по официальному селектору:

```text
https://pytorch.org/get-started/locally/
```

Потом:

```bash
pip install -r requirements_gpu.txt
```

Проверка:

```bash
python - <<'PY'
import torch
print(torch.__version__)
print('cuda:', torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')
PY
```

## 2. Данные

Видео нужно скачать по ссылкам из `../README.txt` и разложить так, чтобы пути из `../train/videos.csv` и `../test/videos.csv` реально открывались относительно корня проекта.

Пример:

```text
boxing-action-recognition-challenge/
  train/videos.csv
  test/videos.csv
  Турнир Бокс/...
  Турнир Бокс 2/...
  бокс/...
  colleague_gpu_pipeline/
```

## 3. Быстрый smoke-test

Перед полным прогоном проверить 1 видео:

```bash
python src/extract_pose_tracks.py \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --out-dir data_outputs/tracks \
  --video-ids agn_014 \
  --model yolo11m-pose.pt \
  --device 0 \
  --imgsz 960 \
  --half \
  --max-frames 900 \
  --overwrite

python src/assign_roles.py \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --tracks-dir data_outputs/tracks \
  --out-dir data_outputs/roles \
  --video-keys agn_014

python src/render_debug_video.py \
  --roles-csv data_outputs/roles/agn_014.csv \
  --videos-csv ../train/videos.csv \
  --video-root .. \
  --max-frames 900
```

После этого открыть `data_outputs/debug/videos/agn_014_debug.mp4` и проверить, что `red` и `blue` не перепутаны.

## 4. Полный порядок работ

Подробные команды лежат здесь:

```text
configs/recommended_commands.md
```

Коротко:

1. `extract_pose_tracks.py` на train.
2. `assign_roles.py` на train.
3. `build_features.py` на train.
4. `train_event_detector.py`.
5. `train_attribute_classifier.py`.
6. Повторить `extract_pose_tracks.py`, `assign_roles.py`, `build_features.py` на test.
7. `infer_event_detector.py` на test.
8. `infer_attribute_classifier.py` или `attribute_geometry_baseline.py`.
9. Передать на MacBook один из файлов:

```text
data_outputs/predictions/test_candidates_attr_mlp.csv
data_outputs/predictions/test_candidates_geometry.csv
```

## 5. Формат candidate CSV для MacBook

Файл должен содержать:

```text
video_id,agn_index,video_key,frame,fighter,score_event,punch_type,hand,target,effectiveness
```

MacBook-скрипт `src/postprocess.py` дальше сделает:

- threshold;
- NMS;
- заполнение `sample_submission.csv`;
- `clear=false` для лишних строк.

## 6. Важные настройки

Стартовые параметры для RTX 4060 8GB:

```text
YOLO model: yolo11m-pose.pt
imgsz: 960
tracker: botsort.yaml
half: true
event seq_len: 96
event batch_size: 16
event hidden: 128
```

Если хватает VRAM и времени, сравнить:

```text
yolo11x-pose.pt
yolov8x-pose.pt
bytetrack.yaml вместо botsort.yaml
imgsz 1280 вместо 960
```

## 7. Что проверять глазами

Минимально:

- 1-2 train-видео из `tournament_1`;
- 1-2 train-видео из `tournament_2`;
- все 9 test-видео хотя бы коротким debug-фрагментом.

Самая дорогая ошибка для метрики после frame detection - перепутать `red` и `blue`.

## 8. Что не делать

- Не сохранять все кадры как картинки.
- Не обучать тяжелый VideoMAE/SlowFast первым делом.
- Не делать случайный split по событиям.
- Не отправлять на MacBook сырые per-frame scores без атрибутов, если уже можно прогнать `infer_attribute_classifier.py`.
