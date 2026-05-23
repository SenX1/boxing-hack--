@echo off
echo ===================================================================
echo  Boxing Action Recognition - Reproduce
echo ===================================================================

echo [1/3] Running Ensemble Event Detector...
python src\infer_event_detector.py ^
  --features-dir data_outputs\features_test_v2 ^
  --videos-csv ..\test\videos.csv ^
  --checkpoint data_outputs\models\event_tcn_v2_all.pt,data_outputs\models\event_tcn_v2_fold0.pt,data_outputs\models\event_tcn_v2_fold1.pt,data_outputs\models\event_tcn_v2_fold2.pt ^
  --out data_outputs\predictions\test_event_scores_v2_ensemble.csv

echo.
echo [2/3] Running Attribute Classifier...
python src\infer_attribute_classifier.py ^
  --candidates data_outputs\predictions\test_event_scores_v2_ensemble.csv ^
  --features-dir data_outputs\features_test_v2 ^
  --checkpoint data_outputs\models\attr_mlp_v2_all.pt ^
  --out data_outputs\predictions\test_candidates_attr_mlp_v2_ensemble.csv ^
  --threshold 0.10

echo.
echo [3/3] Postprocessing and NMS...
python src\make_corrected_submission.py ^
  --candidates data_outputs\predictions\test_candidates_attr_mlp_v2_ensemble.csv ^
  --test-videos ..\test\videos.csv ^
  --sample sample_submission.csv ^
  --prefilter-threshold 0.10 ^
  --nms-frames 8 ^
  --top-k 1594 ^
  --target-body-to-head-conf 0.58 ^
  --out submission_v2_ensemble_nms8_target58.csv

echo.
echo DONE! Output saved as: submission_v2_ensemble_nms8_target58.csv
pause