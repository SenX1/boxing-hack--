# Boxing Action Recognition

*Team Dudonya — 4th place in the competition*

A multi-stage computer vision pipeline for detecting boxing actions in high-resolution video and classifying punch attributes.

## Pipeline

1. **Pose Extraction & Tracking**  
   YOLOv11 Pose + BotSort are used to extract body keypoints and maintain fighter tracks.

2. **Fighter Role Assignment**  
   Red/blue fighter roles are determined using HSV color analysis of detection crops with temporal aggregation.

3. **Feature Engineering**  
   The pipeline computes motion and geometry features including joint angles, wrist velocities, and distances to opponent target zones.

4. **Event Detection**  
   An ensemble of Temporal Convolutional Networks (TCN) predicts punch events for each fighter.

5. **Attribute Classification**  
   A multi-head MLP predicts:
   - hand
   - target
   - punch type
   - effectiveness

6. **Postprocessing**  
   Confidence filtering and Non-Maximum Suppression (NMS) are applied to remove duplicate detections.

## Reproducing the Submission

Install dependencies:

```bash
pip install -r requirements_gpu.txt
```

Download the pretrained weights and cached test features from the provided Google Drive archive and extract them into:

```text
data_outputs/
├── models/
└── features_test_v2/
```

Run:

```bash
chmod +x reproduce.sh
./reproduce.sh
```

On Windows:

```cmd
reproduce.bat
```

The final submission will be written to:

```text
submission_v2_ensemble_nms8_target58.csv
```

## Training From Scratch

Training the full pipeline requires the original competition videos and annotations.

Main stages:

```text
02_extract_train.bat
03_assign_roles.bat
09_rebuild_features_v2.bat
10_train_event_v2_all.bat
11_train_event_v2_folds_optional.bat
12_train_attr_v2_all.bat
14_infer_v2_ensemble_optional.bat
```

Full pose extraction and feature generation can take several hours depending on GPU performance.

## Tech Stack

Python · PyTorch · YOLOv11 Pose · BotSort · OpenCV · TCN · MLP
