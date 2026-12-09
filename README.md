# Construction PPE Detection with a fine-tuned YOLO11n

Deep Learning L4 – Lab Assignment 2 (Mustafa Can, UID 53622)

A pretrained **YOLO11n** model (COCO, Ultralytics) is fine-tuned on the **Ultralytics Construction-PPE**
dataset and used in a **Streamlit** web app that finds workers and their protective equipment in a photo.

- **Live app:** https://ppe-detection-mcan.streamlit.app
- **Notebook:** [`ppe_yolo11n_finetuning.ipynb`](ppe_yolo11n_finetuning.ipynb) (dataset exploration, pretrained model, fine-tuning, evaluation)
- **Evaluation report:** [`EVALUATION_REPORT.md`](EVALUATION_REPORT.md)
- **Fine-tuned weights:** [`weights/best.pt`](weights/best.pt) (about 5 MB, used by the app)

## Dataset

- **Ultralytics Construction-PPE** – https://docs.ultralytics.com/datasets/detect/construction-ppe/
- 1,000 images, 12 classes, 14,863 boxes in YOLO format, licence **CC BY 4.0** (Ultralytics team, November 2026).
- Classes: `helmet, gloves, vest, boots, goggles, Person, no_helmet, no_goggle, no_gloves, no_boots, forklift, no_vest`
- The download has only train (800) and val (200). I moved 100 random training images (seed 42) into a
  **held-out test split**, so the final split is **700 train / 200 val / 100 test**. The test images are not
  used for training or for choosing the best epoch.

## Pretrained model

- **YOLO11 Nano (`yolo11n.pt`)**, pretrained on COCO (80 classes) – https://docs.ultralytics.com/models/yolo11/ ,
  https://github.com/ultralytics/ultralytics . It is downloaded automatically by `YOLO("yolo11n.pt")`.
- It is only the starting checkpoint. The app uses the fine-tuned `weights/best.pt`.

## Training

| Setting | Value |
|---|---|
| model | yolo11n.pt |
| epochs | 30 |
| image size | 640 |
| batch | 8 (4 GB GPU, the suggested 16 did not fit) |
| optimizer | Ultralytics `auto` |
| seed | 42 |
| hardware | laptop GPU, NVIDIA GTX 1650 Ti (4 GB) |
| training time | 11.8 min |

## Results

Fine-tuned `best.pt` (best epoch 29 of 30):

| split | precision | recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|
| val (200 images) | 0.830 | 0.694 | 0.756 | 0.748 | 0.526 |
| test (100 unseen images) | 0.851 | 0.660 | 0.743 | 0.723 | 0.519 |

- Inference time: about 7 ms per image for the network on the GPU (34 ms in total with loading the image), about 53 ms per image on the CPU.
- Best classes on the test set: `goggles` (AP@0.5 0.92), `Person` (0.91), `vest` (0.90), `helmet` (0.86). Weakest: `no_goggle` (0.31), `no_helmet` (0.49), `no_vest` (0.51) – rare classes and hard to learn.
- **Pretrained vs fine-tuned** on the same 100 test images (IoU 0.5, conf 0.25): the COCO model can only detect `person`.
  For `Person` F1 goes from 0.877 to 0.902; over all 12 classes recall goes from 0.139 to 0.740 and F1 from 0.242 to 0.810.

The full evaluation (per-class table, confusion matrix, comparison images) is in the notebook.

Training curves:

![training curves](results/training_curves.png)

Fine-tuned model on 10 unseen test images:

![test predictions](results/test_predictions.png)

More plots are in [`results/`](results) (class distribution, ground-truth samples, pretrained vs fine-tuned).
The training settings (`args.yaml`), the loss and metric values per epoch (`results.csv`), the PR curve and the
confusion matrix are in [`results/training/`](results/training). The full evaluation is in
[`EVALUATION_REPORT.md`](EVALUATION_REPORT.md).

## Web app

`app.py` (Streamlit):

1. upload a JPG/JPEG/PNG image (or pick one of the held-out test images in `samples/`)
2. shows the original image
3. runs the fine-tuned YOLO11n (`weights/best.pt`)
4. draws the boxes with class labels and confidence scores
5. shows the total number of detected objects, a table of all detections and the count per class
6. the result image can be downloaded as PNG

There are also confidence and NMS IoU sliders, a warning when missing-PPE classes (`no_helmet`, `no_vest`, ...) are found,
and a warning when no person is detected (the model only knows construction-site photos).

Screenshots of the deployed app (more in [`screenshots/`](screenshots)):

![deployed app with a test image](screenshots/01_test_image_detection.png)

![detections table, missing PPE warning and download button](screenshots/02_detections_table_and_download.png)

## How to run

```bash
git clone https://github.com/mustafacaan/ppe-detection-yolo11.git
cd ppe-detection-yolo11
pip install -r requirements.txt
streamlit run app.py
```

To repeat the training, open the notebook in Jupyter or Google Colab (GPU runtime) and run all cells.
The first cell downloads the dataset into `datasets/` and the pretrained weights automatically.
On a GPU machine install the CUDA build of PyTorch first (https://pytorch.org/get-started/locally/).

## Deployment

Deployed on **Streamlit Community Cloud** (free): the app is connected to this GitHub repository, main file
`app.py`, Python 3.12. `requirements.txt` installs the CPU build of PyTorch and `packages.txt` adds the system
libraries that OpenCV needs. `best.pt` is small (about 5 MB), so it is kept in the repository and no secrets are needed.

## Credits and licences

- Dataset: Ultralytics Construction-PPE, CC BY 4.0. In this project the original train split was changed
  (100 images moved to a test split).
- Pretrained weights and the `ultralytics` library: Ultralytics YOLO11, AGPL-3.0
  (https://github.com/ultralytics/ultralytics/blob/main/LICENSE). Because of this, the code in this repository
  is also shared under AGPL-3.0.
- Other libraries: PyTorch, Streamlit, pandas, Matplotlib, Pillow.
