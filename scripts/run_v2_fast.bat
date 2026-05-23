@echo off
set SCRIPT_DIR=scripts

echo Step 09: rebuild v2 features from existing roles...
call %SCRIPT_DIR%\09_rebuild_features_v2.bat

echo Step 10: train v2 all-data event detector...
call %SCRIPT_DIR%\10_train_event_v2_all.bat

echo Step 12: train v2 all-data attribute classifier...
call %SCRIPT_DIR%\12_train_attr_v2_all.bat

echo Step 13: infer v2 single model...
call %SCRIPT_DIR%\13_infer_v2_single.bat

echo Done. Send data_outputs\predictions\test_candidates_attr_mlp_v2_all.csv to MacBook postprocessing.
pause
