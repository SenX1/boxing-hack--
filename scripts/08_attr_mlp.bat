@echo off

call .venv\Scripts\activate

python src/infer_attribute_classifier.py ^
  --candidates data_outputs/predictions/test_event_scores.csv ^
  --features-dir data_outputs/features_test ^
  --checkpoint data_outputs/models/attr_mlp.pt ^
  --out data_outputs/predictions/test_candidates_attr_mlp.csv ^
  --threshold 0.20

pause