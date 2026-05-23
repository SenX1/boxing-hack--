@echo off

call .venv\Scripts\activate

python src/infer_event_detector.py ^
  --features-dir data_outputs/features_test_v2 ^
  --videos-csv ../test/videos.csv ^
  --checkpoint data_outputs/models/event_tcn_v2_all.pt,data_outputs/models/event_tcn_v2_fold0.pt,data_outputs/models/event_tcn_v2_fold1.pt,data_outputs/models/event_tcn_v2_fold2.pt ^
  --out data_outputs/predictions/test_event_scores_v2_ensemble.csv ^
  --amp

python src/infer_attribute_classifier.py ^
  --candidates data_outputs/predictions/test_event_scores_v2_ensemble.csv ^
  --features-dir data_outputs/features_test_v2 ^
  --checkpoint data_outputs/models/attr_mlp_v2_all.pt ^
  --out data_outputs/predictions/test_candidates_attr_mlp_v2_ensemble.csv ^
  --threshold 0.10

pause
