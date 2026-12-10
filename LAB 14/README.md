# Multi-Scale Ulcer Localization and Detection Under Specular Reflections

**Computer Vision — Final Lab Assessment**
Haider · FA23-BAI-015 · BS Artificial Intelligence, COMSATS University Islamabad, Wah Campus

A comparative object-detection study of three paradigms on a single-class ulcer dataset:

| # | Paradigm | Implementation |
|---|----------|----------------|
| 1 | Classical ML | Multi-scale sliding window + HOG / LBP / colour histogram features + linear SVM, greedy NMS, one round of Hard Negative Mining |
| 2 | Deep CNN detector | YOLOv8 (Ultralytics) with Mosaic, MixUp, scale and brightness augmentation |
| 3 | Vision Transformer detector | RT-DETR-L (Ultralytics), NMS-free set prediction |

Plus a hand-calculated IoU / GIoU / NMS verification (Stage 4) and written answers to the three analytical questions.

---

## Files

| File | Description |
|------|-------------|
| `Ulcer_Detection_Final_Lab.ipynb` | The complete Colab notebook (code, plots, benchmark table, hand-calculation check, written answers) |
| `README.md` | This file |

Everything is in the notebook. Running it also creates a `ulcer_runs/` folder (on Google Drive by default) containing trained weights, training curves and the result tables.

---

## Dataset

The notebook is pre-configured for the Roboflow Universe dataset **"new diabetic foot ulcer"**:

- Workspace: `my-datasets-g2gqc`
- Project: `new-diabetic-foot-ulcer`
- Version: `5` (YOLOv8 format, 416×416, about 5,576 images: 4,407 train / 757 valid / 412 test)

Notes:
- Roboflow only augments the training split, so the test images are unaugmented originals.
- Version 5 converts about 25 % of training images to grayscale, which weakens colour cues. Mention this as a limitation.
- All labels are converted to one class, `ulcer`, and polygon labels (if any) are converted to boxes.
- Any other YOLO-format ulcer dataset (for example endoscopic ulcers) also works. Use `DATA_SOURCE = "drive_zip"` or `"local_folder"` in the config cell.

---

## How to run (Google Colab)

1. Open the notebook in Colab and set **Runtime → Change runtime type → T4 GPU**.
2. Get a free Roboflow API key: log in at roboflow.com, open **Settings → Roboflow Keys**, copy the **Private API Key**.
3. In the **CONFIG** cell, paste the key into `RF_API_KEY`. Keep the key private and do not share the notebook with it filled in.
4. Run all cells (**Runtime → Run all**).

If you do not want to grant Google Drive access, set `SAVE_TO_DRIVE = False`. Results are then saved to `/content/runs`, which is deleted when the session ends, so download them before closing Colab.

### Key settings (CONFIG cell)

| Setting | Default | Meaning |
|---------|---------|---------|
| `DATA_SOURCE` | `"roboflow"` | `"roboflow"`, `"drive_zip"` or `"local_folder"` |
| `SAVE_TO_DRIVE` | `True` | Save checkpoints and tables to Google Drive so a disconnect does not lose training |
| `REUSE_TRAINED` | `True` | Skip training if `best.pt` already exists |
| `EPOCHS` | `30` | Epochs for both YOLOv8 and RT-DETR |
| `IMGSZ` | `416` | Training/inference size. Use 640 for slightly better tiny-ulcer recall (much slower) |
| `YOLO_WEIGHTS` | `yolov8s.pt` | Any Ultralytics YOLO weights |
| `USE_P2_HEAD` | `False` | Add a stride-4 head for sub-32 px objects |
| `RTDETR_WEIGHTS` | `rtdetr-l.pt` | RT-DETR checkpoint |
| `N_TRAIN_CLASSICAL` / `N_HNM_IMAGES` / `N_EVAL_CLASSICAL` | 400 / 150 / 60 | Image budgets for the slow classical detector |
| `SVM_THR` / `CONF_OP` | 0.0 / 0.25 | Operating points used for false positives per image |

### Approximate runtime on a free T4

These are rough estimates. They depend on the dataset size and Colab load.

- Classical pipeline: several minutes
- YOLOv8s: tens of minutes to a couple of hours
- RT-DETR-L: a few hours

Lower `EPOCHS` or use a smaller model if you are short on time.

---

## Notebook structure

| Section | Content |
|---------|---------|
| 0. Setup | Installs, config, dataset download and conversion, shared utilities |
| 1. Dataset analysis | Share of tiny ulcers (< 32×32), multi-ulcer images, glare statistics, selection of challenging test images |
| 2. Stage 1 | HOG + LBP + colour features, SVM, image pyramid, NMS, glare false-positive count, Hard Negative Mining before/after |
| 3. Stage 2 | YOLOv8 training, overall metrics, `AP_small` vs `AP_large` |
| 4. Stage 3 | RT-DETR training and evaluation |
| 5. Comparison | Loss curves, convergence and box-loss stability, side-by-side predictions, failure summary, benchmark table |
| 6. Stage 4 | Worked IoU / GIoU / NMS example, step-by-step derivation on real predictions, verification against torchvision |
| 7. Questions | Written answers to Q1 (NMS vs Hungarian matching), Q2 (image pyramid vs FPN), Q3 (clinical FP/FN trade-off) |

---

## Evaluation protocol

All three detectors are scored by the same from-scratch, COCO-style evaluator (101-point AP):

- `mAP@0.50` and `mAP@0.50:0.95`
- `AP_small`: ground-truth area < 32², `AP_large`: area ≥ 96², averaged over IoU 0.50:0.95
- **False positives per image** at an operating point (SVM score ≥ `SVM_THR`, confidence ≥ `CONF_OP`), IoU 0.5
- **Glare false positive**: a false positive with at least 5 % of its pixels inside the specular-glare mask (V ≥ 235 and S ≤ 60, slightly dilated). This is a reproducible heuristic, not a clinical definition.
- **Clustered ulcer**: a ground-truth box that touches another ground-truth box after each is enlarged by 25 % per side.
- **FPS**: measured end to end (pre-process, inference, post-process, batch size 1) on the Colab hardware used.

The classical detector is slow, so it is evaluated on a 60-image test subset. The benchmark table has an "Eval images" column, and a separate table compares all three detectors on that same subset.

---

## Outputs

Saved in `ulcer_runs/report_outputs/`:

- `benchmark_table.csv`: the table required by the lab
- `hard_negative_mining.csv`: before/after comparison of Stage 1
- `failure_summary.csv`: false positives, glare false positives, false negatives and missed clustered ulcers per detector
- `all_results.json`: all metrics

Trained weights and Ultralytics training plots are in `ulcer_runs/yolo/` and `ulcer_runs/rtdetr/`.

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| `RoboflowError ... API key does not exist` | The placeholder key is still in `RF_API_KEY`, or the key has extra spaces or quotes. Paste your real private key |
| Colab disconnects during training | Re-run the setup cells. With `SAVE_TO_DRIVE = True` and `REUSE_TRAINED = True`, finished models are reused |
| Out-of-memory error on the GPU | Lower the `batch` value in the training cells, or use a smaller model (`yolov8n.pt`) |
| Dataset not found after download | The notebook looks for `train`, `valid` (or `val`) and `test` folders with `images` and `labels`. Check the unzipped layout |
| Very few tiny ulcers in the analysis | Report the measured percentage. Do not claim 25 % unless the data shows it |

---

## Limitations

- The default dataset is diabetic foot ulcers, not endoscopy. The lab allows either.
- Classical window shapes are square and fixed, so elongated ulcers are localized less precisely.
- Copy-Paste augmentation needs segmentation masks and is inactive with box-only labels. Mosaic, MixUp and scale jitter are used instead.
- The glare mask is a simple brightness/saturation heuristic. Pale ulcer tissue can also fall in it.
- The Stage 4 hand calculation must be done on paper by you. The notebook only checks the result.

---

## Requirements

Installed automatically by the first cell: `ultralytics`, `roboflow`, `scikit-image`, `opencv-python-headless`, `scikit-learn`, `pandas`, `matplotlib`, `tqdm`, `tabulate`. PyTorch and torchvision come pre-installed on Colab.
