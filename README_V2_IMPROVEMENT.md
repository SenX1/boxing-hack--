# V2 Improvement Plan

Цель этой ветки: за оставшиеся часы получить новые `test_candidates_attr_mlp_*.csv`, которые потенциально дадут больший score после MacBook postprocessing.

Что изменено относительно старой ветки:

- `build_features.py`: добавлены body/arm kinematic features:
  - elbow/shoulder angles;
  - wrist position relative to torso;
  - wrist-to-own-center distances;
  - wrist-to-opponent-guard distances.
- `train_event_detector.py`:
  - можно обучать финальную модель на всех train-видео через `--train-all`;
  - можно фильтровать домен: `--dataset-types tournament_1,tournament_2`;
  - oversampling окон вокруг реальных ударов: `--positive-window-duplicates`;
  - более длинное окно `seq_len=128`;
  - AMP для RTX.
- `infer_event_detector.py`:
  - поддерживает ensemble: несколько checkpoints через запятую.
- `train_attribute_classifier.py`:
  - `--train-all`;
  - tournament-only training;
  - jitter вокруг GT frame для устойчивости;
  - можно отключить class weights, чтобы меньше overpredict редкие `uppercut/blocked/body`.

## Быстрый путь, запускать первым

Если `data_outputs/roles/` и `data_outputs/roles_test/` уже есть, запускать из папки
`colleague_gpu_pipeline`:

```bat
scripts\run_v2_fast_no_pause.bat
```

Это выполнит:

1. `09_rebuild_features_v2.bat`
2. `10_train_event_v2_all.bat`
3. `12_train_attr_v2_all.bat`
4. `13_infer_v2_single.bat`

На выходе:

```text
data_outputs\predictions\test_candidates_attr_mlp_v2_all.csv
```

Этот файл отправить на MacBook и прогнать через postprocessing.

## Если есть время на ensemble

После `run_v2_fast.bat` можно дополнительно запустить:

```bat
scripts\11_train_event_v2_folds_optional.bat
scripts\14_infer_v2_ensemble_optional.bat
```

На выходе:

```text
data_outputs\predictions\test_candidates_attr_mlp_v2_ensemble.csv
```

Ensemble может быть лучше, но занимает заметно больше времени.

## Что запускать на MacBook после получения v2 candidates

Начать с тех postprocessing настроек, которые уже дали лучший score:

```bash
python3 src/make_corrected_submission.py \
  --candidates test_candidates_attr_mlp_v2_all.csv \
  --prefilter-threshold 0.10 \
  --nms-frames 10 \
  --top-k 1594 \
  --target-body-to-head-conf 0.58 \
  --out submission_v2_nms10_target58.csv
```

Если v2 model calibration отличается, сделать sweep:

```text
nms: 8, 10, 12, 14
top-k: 1562, 1580, 1594
target correction threshold: 0.55, 0.58, 0.60, 0.62, 0.65
frame shift: -5, +5
```

## Приоритет по времени

1. Сначала `run_v2_fast.bat`.
2. Сразу прислать `test_candidates_attr_mlp_v2_all.csv` на MacBook.
3. Пока MacBook крутит postprocessing, если есть время, запустить optional folds.
4. Если ensemble успел обучиться, прислать `test_candidates_attr_mlp_v2_ensemble.csv`.

## Важно

Не удалять старые:

```text
data_outputs\features
data_outputs\models\event_tcn.pt
data_outputs\models\attr_mlp.pt
data_outputs\predictions\test_candidates_attr_mlp.csv
```

Новая ветка пишет в:

```text
features_v2
features_test_v2
event_tcn_v2_*.pt
attr_mlp_v2_all.pt
test_candidates_attr_mlp_v2_*.csv
```
