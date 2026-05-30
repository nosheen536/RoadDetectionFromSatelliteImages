#  Road Detection from Satellite Imagery

A complete end-to-end pipeline for **automated road segmentation** from satellite images, combining classical Digital Image Processing (DIP) techniques with a custom deep learning model. The project benchmarks every technique quantitatively and demonstrates significant accuracy gains from deep learning over traditional methods.

---

##  Table of Contents

- [Overview](#overview)
- [Key Features](#key-features)
- [Architecture](#architecture)
- [Datasets](#datasets)
- [Results](#results)
- [Project Structure](#project-structure)
- [How to Run on Kaggle](#how-to-run-on-kaggle)
- [How to Run Locally](#how-to-run-locally)
- [Dependencies](#dependencies)
- [Output Files](#output-files)

---

## Overview

This project tackles binary semantic segmentation — identifying every road pixel in a satellite image. It is structured as a rigorous academic comparison between two paradigms:

1. **Classical DIP Pipeline** — A hand-crafted sequence of traditional computer vision techniques serving as a reproducible baseline.
2. **Improved Attention U-Net** — A custom deep learning model with SE blocks, attention gates, deep supervision, and test-time augmentation (TTA).

Both pipelines are evaluated on the same test set using IoU, F1, Precision, and Recall, and the deep learning model's performance gain is measured directly.

---

## Key Features

###  Section 1 — Dataset Loading & EDA
- Loads and merges two satellite road datasets: **DeepGlobe** and **Massachusetts Roads**
- Robust auto-detection of image/mask directory pairs across dataset structures
- Visual side-by-side comparison of both datasets
- Class imbalance analysis: quantifies the ~5% road pixel coverage that justifies Dice loss over plain BCE

###  Section 2 — Comprehensive DIP Pipeline (10 subsections)
Every technique is applied to the same image and evaluated against ground truth:

| Subsection | Technique | Key Finding |
|---|---|---|
| 2.1 | Grayscale Conversion | Luminance-weighted (0.299R+0.587G+0.114B) best preserves road contrast |
| 2.2 | Noise Removal | Bilateral filter (edge-preserving) outperforms Gaussian/Median |
| 2.3 | Image Enhancement | CLAHE 8×8 tiles selected over global histogram equalization |
| 2.4 | Color Space Analysis | Roads are spectrally gray: low HSV saturation, balanced R=G=B |
| 2.5 | Edge Detection | All major operators compared: Sobel, Prewitt, Scharr, LoG, Canny, Frangi |
| 2.6 | Morphological Ops | Closing → blob removal → skeletonization for road centerlines |
| 2.7 | Hough Transform | Effective for straight roads/grids; fails on curved rural roads |
| 2.8 | Frequency Domain (FFT) | Low-pass smooths, high-pass extracts edges, band-pass captures road-width structures |
| 2.9 | Full Classical Pipeline | Assembled best methods: Bilateral → CLAHE → Canny → Closing → Blob clean |
| 2.10 | DIP Summary Chart | All methods ranked by IoU and F1 in a comparative bar chart |

###  Section 3 — Deep Learning Data Pipeline
- 70/15/15% train/val/test split
- 11-step **albumentations** augmentation: flips, rotation, brightness, hue-shift, grid distortion, Gaussian noise, coarse dropout, CLAHE
- Custom `RoadDataset` class compatible with both DeepGlobe and Massachusetts conventions
- ImageNet normalization for pretrained encoder compatibility

###  Section 4 — Improved Attention U-Net Model
Custom architecture with 5 key improvements over a plain U-Net:

- **SE Blocks (Squeeze-and-Excitation)** — Channel attention on encoder outputs; learns which feature channels matter most
- **Attention Gates** — Spatial attention on every skip connection (Oktay et al. 2018); suppresses irrelevant background features
- **Decoder Dropout** — Regularization at 10% (deep) and 5% (shallow) rates
- **Auxiliary Deep Supervision Head** — Extra gradient signal from an intermediate decoder stage
- **Differential Learning Rates** — Encoder (pretrained) at 5e-5, decoder at 1e-4 via AdamW

Encoder: **ResNet-34** with ImageNet pretrained weights (~21M parameters total)

### Section 5 — Training
- **70 epochs**, AdamW optimizer, Cosine Annealing LR schedule (T_max=70, eta_min=1e-6)
- Combined loss: `0.5 × BCE + 0.5 × Dice + 0.3 × AuxLoss`
- Gradient clipping (max norm=1.0)
- Best model checkpoint saved by validation IoU

### Section 6 — Evaluation
- **Threshold tuning** on validation set (scans 0.20–0.80 in steps of 0.05)
- **4-fold Test-Time Augmentation (TTA)**: original + H-flip + V-flip + HV-flip, averaged before thresholding
- **Morphological post-processing** on U-Net output: closes gaps, removes small false-positive blobs
- Full comparison table: Classical DIP vs. Attention U-Net across all metrics

### Section 7 — Visualizations
- 6-image 4-column comparison grid (input → ground truth → classical → deep learning)
- Attention gate heatmaps overlaid on satellite images (3 spatial scales)
- Error analysis maps: **Green = TP, Red = FP (false road), Blue = FN (missed road)**
- Final three-way IoU bar chart

---

## Architecture

```
Input (3×512×512)
        │
   ResNet-34 Encoder (pretrained)
   ├── enc0: stem 256×256, 64ch
   ├── enc1: layer1 128×128, 64ch  → SE Block
   ├── enc2: layer2 64×64, 128ch   → SE Block
   ├── enc3: layer3 32×32, 256ch   → SE Block
   └── enc4: layer4 16×16, 512ch (bottleneck)
        │
   Decoder with Attention Gates
   ├── dec4: 256ch  (Attention Gate ag4 on enc3 skip)
   ├── dec3: 128ch  (Attention Gate ag3 on enc2 skip)
   ├── dec2: 64ch   (Attention Gate ag2 on enc1 skip)
   └── dec1: 32ch   (Attention Gate ag1 on enc0 skip)
        │
   Segmentation Head (upsample → conv → sigmoid)
        │
   Output (1×512×512) — road probability map
```

Auxiliary head branches from `dec4` and is used only during training for deep supervision.

---

## Datasets

| Dataset | Images | Resolution | Source |
|---|---|---|---|
| DeepGlobe Road Extraction | ~6,226 train images | 1024×1024 px | Kaggle: `balraj98/deepglobe-road-extraction-dataset` |
| Massachusetts Roads | ~1,108 images | 1500×1500 px | Kaggle: `balraj98/massachusetts-roads-dataset` |

Both use **white = road (255), black = background (0)** mask convention. Combined, they provide geographic diversity (urban grids, rural curves, mixed terrain).

**Class imbalance**: road pixels comprise ~5% of total pixels on average — this is why Dice loss is included in the combined loss function.

---

## Results

| Method | IoU | F1 | Precision | Recall |
|---|---|---|---|---|
| Classical DIP Pipeline | ~0.25–0.30 | ~0.35–0.42 | — | — |
| Attention U-Net (no TTA) | Best val IoU saved | — | — | — |
| **Attention U-Net + TTA + Post-proc** | **Best result** | **Best result** | — | — |

> Exact numbers will vary depending on dataset availability and GPU. The notebook prints a full comparison table at the end of Section 6.

---

## Project Structure

```
roaddetection.ipynb          # Complete project notebook
│
├── Section 0  — Installs & imports
├── Section 1  — Dataset loading & merging (DeepGlobe + Massachusetts)
├── Section 2  — Comprehensive DIP pipeline (10 subsections)
├── Section 3  — Deep learning data pipeline & augmentation
├── Section 4  — Improved Attention U-Net model definition
├── Section 5  — Training (70 epochs)
├── Section 6  — Evaluation (threshold tuning, TTA, metrics)
├── Section 7  — Visualizations (comparison grid, attention maps, error analysis)
└── Section 8  — Final summary printout
```


---

## How to Run on Kaggle

### Step 1 — Create a new notebook
Go to [kaggle.com/code](https://www.kaggle.com/code) and click **+ New Notebook**.

### Step 2 — Add datasets
In the right panel under **Data**, click **+ Add Data** and search for:
- `balraj98/deepglobe-road-extraction-dataset`
- `balraj98/massachusetts-roads-dataset`

Add both. They will be mounted automatically under `/kaggle/input/datasets/`.

### Step 3 — Enable GPU
Go to **Settings → Accelerator → GPU T4 x2** (or any available GPU).  
Without a GPU the notebook will warn you and training will be extremely slow.

### Step 4 — Upload and run the notebook
- Click **File → Import Notebook** and upload `roaddetectionv2.ipynb`
- Click **Run All** or run cells sequentially

### Step 5 — View outputs
All plots and the trained model will be saved to `/kaggle/working/`. They are accessible in the **Output** tab after the run completes.

> **Estimated runtime**: ~3–5 hours on T4 GPU for 70 epochs with both datasets. With DeepGlobe only: ~2–3 hours.

---

## How to Run Locally

### Prerequisites
- Python 3.9+
- NVIDIA GPU with CUDA (strongly recommended; CPU is feasible but very slow)
- ~20 GB disk space for both datasets

### Step 1 — Clone / download the notebook
```bash
# Place the notebook in your working directory
mkdir road-detection && cd road-detection
# Copy roaddetectionv2.ipynb here
```

### Step 2 — Download the datasets
Download from Kaggle using the Kaggle CLI:
```bash
pip install kaggle
# Place your kaggle.json API token in ~/.kaggle/
kaggle datasets download balraj98/deepglobe-road-extraction-dataset -p ./data/deepglobe --unzip
kaggle datasets download balraj98/massachusetts-roads-dataset       -p ./data/massachusetts --unzip
```

### Step 3 — Update dataset paths
Open the notebook and in **Section 0**, update these two lines to point to your local directories:

```python
DEEPGLOBE_DIR = './data/deepglobe/'
MASS_DIR      = './data/massachusetts/'
```

Also update the output directory:
```python
OUTPUT_DIR = './outputs/'
```

### Step 4 — Install dependencies
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install segmentation-models-pytorch albumentations opencv-python scikit-image scikit-learn pandas matplotlib tqdm
```

### Step 5 — Launch Jupyter and run
```bash
pip install jupyter
jupyter notebook roaddetectionv2.ipynb
```

Run all cells (Cell → Run All), or step through sections manually.

### Step 6 — Monitor training
Training progress is printed to the cell output in a table format:
```
  Ep    TrLoss    VaLoss   TrIoU   VaIoU          LR
   1    0.4821    0.4590  0.2314  0.2501   1.00e-04 <- saved
  ...
  70    0.1923    0.2104  0.5812  0.5670   1.00e-06
```
The best checkpoint is saved automatically as `best_model.pth`.

---

## Dependencies

| Package | Purpose |
|---|---|
| `torch` / `torchvision` | Deep learning framework |
| `segmentation-models-pytorch` | Dice loss implementation |
| `albumentations` | GPU-accelerated image augmentation |
| `opencv-python` | Classical DIP (blur, CLAHE, Canny, morphology, Hough) |
| `scikit-image` | Skeletonization, Frangi filter, connected components |
| `scikit-learn` | IoU, F1, Precision, Recall metrics; train/test split |
| `numpy` / `pandas` | Array operations and results logging |
| `matplotlib` | All visualizations |
| `tqdm` | Progress bars |

---

## Output Files

| File | Description |
|---|---|
| `best_model.pth` | Best model checkpoint (state dict + epoch + val IoU) |
| `final_results.csv` | Per-image test set metrics (IoU, F1, Precision, Recall) |
| `baseline_metrics.csv` | Per-image classical pipeline metrics |
| `training_curves.png` | Loss, IoU, and LR over 70 epochs |
| `comparison_grid.png` | Side-by-side: input / GT / classical / deep learning |
| `attention_maps.png` | Spatial attention weights overlaid on satellite image |
| `error_analysis.png` | TP/FP/FN error map (green/red/blue) |
| `final_method_comparison.png` | Three-way IoU bar chart |
| `dip_*.png` | Individual DIP technique visualizations |

---

## Notes

- If only the **DeepGlobe** dataset is available, the notebook degrades gracefully and trains on DeepGlobe alone (Massachusetts is optional).
- The Massachusetts dataset directory structure is auto-detected — no manual path configuration needed beyond `MASS_DIR`.
- GeoTIFF metadata warnings from OpenCV are suppressed at the OS level and do not affect results.
- All random seeds are fixed (42) for reproducibility.
