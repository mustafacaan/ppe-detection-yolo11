# Model Evaluation Report – YOLO11n fine-tuned on Construction-PPE

Mustafa Can (UID 53622), Deep Learning L4 – Lab Assignment 2

## 1. Setup

- **Dataset:** Ultralytics Construction-PPE (https://docs.ultralytics.com/datasets/detect/construction-ppe/), CC BY 4.0.
  12 classes, 1,000 images. The download has no test split, so I moved 100 random training images (seed 42)
  into a held-out test split: **700 train / 200 val / 100 test**. No file is in two splits.
- **Pretrained model:** YOLO11n (`yolo11n.pt`, COCO, Ultralytics – https://docs.ultralytics.com/models/yolo11/).
- **Fine-tuning:** 30 epochs, imgsz 640, batch 8 (4 GB GPU), optimizer `auto`, seed 42, default YOLO augmentation.
  11.8 minutes on an NVIDIA GTX 1650 Ti. `best.pt` = epoch 29 (best val mAP@0.5:0.95).
- **Model selection** used only the val split. The test split was used once, at the end.

## 2. Overall results (`best.pt`)

| split | precision | recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| val (200 images) | 0.830 | 0.694 | 0.756 | 0.748 | 0.526 |
| test (100 unseen images) | 0.851 | 0.660 | 0.743 | 0.723 | 0.519 |

F1 = 2·P·R / (P + R). Test and val are close, so the model generalises to images it has not seen.

**Inference time** (imgsz 640): about 7 ms per image for the network on the GPU (34 ms in total including
reading the JPEG and pre/post-processing) and about 53 ms per image on the CPU.

## 3. Per-class results (test set)

| class | test boxes | precision | recall | F1 | AP@0.5 | AP@0.5:0.95 |
|---|---|---|---|---|---|---|
| helmet | 174 | 0.919 | 0.828 | 0.871 | 0.863 | 0.666 |
| gloves | 169 | 0.901 | 0.722 | 0.802 | 0.795 | 0.611 |
| vest | 206 | 0.944 | 0.850 | 0.894 | 0.899 | 0.705 |
| boots | 281 | 0.878 | 0.639 | 0.740 | 0.742 | 0.525 |
| goggles | 66 | 0.873 | 0.909 | 0.890 | 0.922 | 0.607 |
| Person | 260 | 0.919 | 0.877 | 0.897 | 0.912 | 0.758 |
| no_helmet | 74 | 0.912 | 0.422 | 0.577 | 0.494 | 0.293 |
| no_goggle | 24 | 0.322 | 0.125 | 0.180 | 0.306 | 0.086 |
| no_gloves | 130 | 0.931 | 0.518 | 0.666 | 0.606 | 0.371 |
| no_boots | 65 | 0.817 | 0.754 | 0.784 | 0.799 | 0.639 |
| forklift | 29 | 0.905 | 0.793 | 0.845 | 0.826 | 0.596 |
| no_vest | 44 | 0.889 | 0.477 | 0.621 | 0.509 | 0.364 |

The normal PPE classes and `Person` are detected well. The "missing PPE" classes (`no_goggle`, `no_helmet`,
`no_vest`, `no_gloves`) have high precision but low recall: they are rarer in the training data and harder,
because the model has to decide that something is missing.

## 4. Pretrained vs fine-tuned (same 100 test images)

Simple matching: same class and IoU ≥ 0.5, confidence 0.25. COCO `person` is mapped to `Person`; the pretrained
model has no class for the other 11 PPE classes.

| model | Person P | Person R | Person F1 | all classes P | all classes R | all classes F1 |
|---|---|---|---|---|---|---|
| pretrained yolo11n.pt (COCO) | 0.955 | 0.812 | 0.877 | 0.955 | 0.139 | 0.242 |
| fine-tuned best.pt | 0.920 | 0.885 | 0.902 | 0.894 | 0.740 | 0.810 |

Before fine-tuning the model only finds people (plus wrong COCO guesses like `bench`, `surfboard`, `truck`).
After fine-tuning it finds all 12 classes and also finds more of the people.

## 5. Unseen images and the deployed app

The notebook shows the fine-tuned model on 10 test images (`results/test_predictions.png`).

I also tested the deployed app (https://ppe-detection-mcan.streamlit.app) in the browser, with the default
settings (confidence 0.25, NMS IoU 0.7). None of these images were used for training or model selection.

| # | input | how | objects | persons | missing PPE shown |
|---|---|---|---|---|---|
| 1 | test_01.jpg | test image list | 26 | 5 | no_gloves × 3 |
| 2 | test_02.jpg | test image list | 17 | 3 | none |
| 3 | test_04.jpg | test image list | 19 | 3 | no_gloves × 5, no_boots × 1 |
| 4 | test_05.jpg | test image list | 8 | 1 | no_gloves × 2, no_goggle × 2, no_vest × 1 |
| 5 | test_06.jpg | file upload | 14 | 5 | none |
| 6 | test_08.jpg | file upload | 9 | 2 | none |
| 7 | street photo with a bus (`bus.jpg` from the Ultralytics repo) | file upload | 18 | 4 | no_helmet × 4, no_boots × 4, no_vest × 2, no_gloves × 2 |
| 8 | chest X-ray | file upload | 0 | 0 | "No person was detected" warning |
| 9 | bar chart (PNG) | file upload | 0 | 0 | "No person was detected" warning |

The people on the street (7) wear no PPE, so the `no_*` boxes there are mostly correct. Wrong inputs are handled
too: a `.txt` file is rejected by the uploader, a broken `.jpg` gives a "could not be read" message and a
10×10 px image gives a "too small" message. On the free CPU server one image takes about 50–130 ms (the model is
warmed up once when the app starts, so the first image is not slower). Screenshots are in `screenshots/`.

## 6. Limitations

- Small and imbalanced dataset (700 training images, only 241 `no_goggle` boxes).
- Small objects (gloves, goggles) lose detail when 2048 px photos are resized to 640 px.
- Trained only on construction-site photos, so results on other kinds of images are not meaningful.
- Possible improvements: more epochs, YOLO11s, imgsz 960, more examples of the rare classes.
