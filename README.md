# Road Detection v2 - Deep Learning Road Segmentation

## 📋 Project Overview

**Road Detection v2** is a comprehensive machine learning project for **automatic road extraction from satellite imagery** using advanced Deep Learning techniques. This notebook combines both classical Digital Image Processing (DIP) methods and state-of-the-art deep learning models to detect and segment roads in satellite images.

### Key Features:
- 🛰️ **Multi-Dataset Training**: Integrates DeepGlobe Road Extraction Dataset and Massachusetts Roads Dataset
- 🔬 **Comprehensive DIP Analysis**: Compares 25+ classical image processing techniques (Sobel, Canny, Morphology, FFT, Hough Transform)
- 🧠 **Deep Learning Models**: Uses segmentation_models_pytorch (UNet, FPN, PSPNet with multiple backbones)
- 📊 **Quantitative Evaluation**: Metrics include IoU (Intersection over Union), F1-Score, Precision, and Recall
- 🎨 **Data Augmentation**: Advanced augmentation pipeline using Albumentations library
- 🐍 **Production-Ready**: GPU-optimized with CUDA support

---

## 📦 Requirements & Dependencies

### System Requirements:
- **Python**: 3.8+
- **GPU**: NVIDIA GPU with CUDA support (optional but recommended for faster training)
  - CUDA 11.x or later for GPU acceleration
  - ~4-6GB VRAM minimum for model training
- **RAM**: 8GB+ recommended
- **Storage**: 5-10GB for datasets

### Python Libraries:

| Library | Version | Purpose |
|---------|---------|---------|
| `torch` | 2.0+ | Deep learning framework |
| `torchvision` | 0.15+ | PyTorch computer vision utilities |
| `segmentation-models-pytorch` | Latest | Pre-built segmentation architectures |
| `opencv-python` | 4.8+ | Image processing and I/O |
| `numpy` | 1.24+ | Numerical computations |
| `pandas` | 2.0+ | Data manipulation and analysis |
| `matplotlib` | 3.8+ | Visualization and plotting |
| `scikit-learn` | 1.3+ | Metrics (IoU, F1-score, Precision, Recall) |
| `scikit-image` | 0.21+ | Image morphology and filtering |
| `albumentations` | 1.3+ | Advanced image augmentation |
| `tqdm` | 4.66+ | Progress bars |

### Installation:

**Option 1: Using pip (Recommended)**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install segmentation-models-pytorch opencv-python numpy pandas matplotlib scikit-learn scikit-image albumentations tqdm
```

**Option 2: Using conda (For GPU support)**
```bash
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia
conda install segmentation-models-pytorch opencv numpy pandas matplotlib scikit-learn scikit-image albumentations tqdm -c conda-forge
```

**Option 3: From requirements file**
```bash
pip install -r requirements.txt
```

---

## 🎯 Project Structure & Sections

### **Section 0: Installation & Imports**
- Auto-installs missing dependencies
- Configures GPU/CPU device
- Sets random seeds for reproducibility
- Initializes output directory

### **Section 1: Dataset Loading & Merging**
- Loads **DeepGlobe Road Extraction Dataset**
- Loads **Massachusetts Roads Dataset** (if available)
- Performs dataset merge and validation
- Analyzes class imbalance (roads ~5% of pixels)
- Visualizes dataset samples and distributions

### **Section 2: Comprehensive DIP Pipeline Comparison**
Tests 25+ classical image processing techniques:

**Color Space Methods:**
- Grayscale conversion (ITU-R BT.601 luminance weighting)
- HSV/HLS decomposition

**Enhancement Techniques:**
- Histogram equalization
- CLAHE (Contrast Limited Adaptive Histogram Equalization)
- Bilateral filtering

**Edge Detection:**
- Sobel, Prewitt, Scharr operators
- Canny edge detection (multiple thresholds)
- Laplacian of Gaussian (LoG)
- Frangi vesselness filter

**Morphological Operations:**
- Dilation, Erosion
- Opening, Closing
- Gradient, Top-hat, Black-hat
- Blob removal and skeletonization

**Advanced Techniques:**
- Hough Transform (line detection)
- FFT-based frequency domain filtering

**Output:** Baseline classical pipeline achieving ~0.30-0.40 IoU

### **Section 3: Deep Learning Data Pipeline**
- **80/10/10 split**: 80% train, 10% validation, 10% test
- **Data augmentation** with Albumentations:
  - Random flips, rotations
  - Grid distortion, elastic transforms
  - Lighting adjustments
- **Normalization**: ImageNet statistics (mean/std)
- **Custom PyTorch Dataset & DataLoader**

### **Section 4: Model Architecture & Training**
- **Encoder-Decoder Models**: UNet, FPN, PSPNet
- **Backbone Networks**: ResNet18/34/50, EfficientNet, MobileNet
- **Loss Functions**: Dice Loss, Focal Loss (handles class imbalance)
- **Optimizer**: Adam with scheduler
- **Training**: Epoch-based with validation monitoring
- **Early stopping** and best model checkpointing

### **Section 5: Model Evaluation**
- **Metrics**: IoU, F1-score, Precision, Recall
- **Per-class analysis** on test set
- **Visualization**: Predictions vs ground truth

### **Section 6: Post-Processing & Refinement**
- Morphological post-processing
- Skeleton extraction for centerline detection
- Uncertainty maps and confidence scores

### **Section 7: Model Deployment & Inference**
- Load best-trained model
- Batch inference on test set
- Export predictions and visualizations
- Performance benchmarking

### **Section 8: Results Summary & Export**
- Comprehensive metrics summary
- Export model weights
- Save visualizations and reports

---

## 🚀 How to Run

### **Quick Start (Kaggle Notebook)**
If running on Kaggle with datasets already available:

1. Open the notebook in Kaggle
2. **Section 0** will auto-detect GPU and install missing packages
3. Run all cells sequentially (⏩ Run All)
4. Check `/kaggle/working/` for outputs

### **Local Machine Setup**

**Step 1: Install Dependencies**
```bash
# Clone or download the project
git clone <repo-url>
cd road-detection-v2

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

**Step 2: Prepare Datasets**
```bash
# Create data directory
mkdir -p datasets

# Download datasets:
# 1. DeepGlobe: https://www.kaggle.com/balraj98/deepglobe-road-extraction-dataset
# 2. Massachusetts: https://www.kaggle.com/balraj98/massachusetts-roads-dataset

# Extract to datasets/ folder:
# datasets/
#   ├── deepglobe-road-extraction-dataset/
#   │   ├── train/
#   │   └── metadata.csv
#   └── massachusetts-roads-dataset/
#       ├── training/
#       └── roads/
```

**Step 3: Update Paths in Notebook**
Edit the notebook and update these paths:
```python
OUTPUT_DIR    = './output/'          # Where to save results
DEEPGLOBE_DIR = './datasets/deepglobe/'
MASS_DIR      = './datasets/massachusetts/'
```

**Step 4: Run the Notebook**
```bash
# Using Jupyter
jupyter notebook roaddetectionv2.ipynb

# Or using VS Code with Jupyter extension
# Open the .ipynb file and run cells
```

---

## ⚙️ Optimal Configuration & Best Practices

### **For GPU Training (Recommended)**
```python
# Verify GPU availability
import torch
print(torch.cuda.is_available())  # Should return True
print(torch.cuda.get_device_name(0))
print(torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")
```

**Recommended GPU Specifications:**
- **NVIDIA RTX 3060+**: 12GB VRAM (1-2 hours training)
- **NVIDIA RTX 4090**: 24GB VRAM (30 mins training)
- **Google Colab GPU**: Free T4 GPU (2-3 hours training)

### **Performance Tuning**

| Parameter | Value | Effect |
|-----------|-------|--------|
| Batch Size | 8-16 | GPU vRAM trade-off (lower = less memory) |
| Image Size | 512x512 | Balance between accuracy and speed |
| Epochs | 50-100 | More epochs = better accuracy (with validation) |
| Learning Rate | 1e-3 | Start high, decay with scheduler |
| Augmentation | Heavy | Improves generalization |

### **CPU-Only Training**
```python
# Manually set device
DEVICE = 'cpu'  # Not recommended - very slow

# Or let it auto-detect:
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
```

### **Memory Optimization**
If running out of GPU memory:
1. Reduce batch size (8 → 4 or 2)
2. Reduce image size (512 → 256)
3. Use smaller backbone (ResNet18 vs ResNet50)
4. Enable mixed precision training (fp16)

---

## 📊 Expected Output & Results

### **Visualizations Generated:**
- `dataset_comparison.png` - DeepGlobe vs Massachusetts samples
- `eda_imbalance_combined.png` - Class distribution analysis
- `dip_*.png` - DIP technique comparisons (9 files)
- `dip_10_summary_bar.png` - Method performance comparison
- `training_history.png` - Loss & metric curves
- `predictions_*.png` - Sample predictions
- `confusion_matrix.png` - Pixel-level classification matrix

### **Metrics Files:**
- `baseline_metrics.csv` - Classical pipeline results
- `model_metrics.csv` - Deep learning model results
- `best_model.pt` - Trained model weights

### **Expected Performance:**

| Method | IoU | F1-Score | Precision | Recall |
|--------|-----|----------|-----------|--------|
| Classical DIP | 0.30-0.40 | 0.42-0.55 | 0.50-0.65 | 0.40-0.55 |
| UNet + ResNet50 | 0.70-0.85 | 0.80-0.90 | 0.82-0.92 | 0.78-0.88 |
| FPN + EfficientNet | 0.75-0.88 | 0.83-0.92 | 0.85-0.93 | 0.81-0.91 |

---

## 🔧 Troubleshooting

### **CUDA/GPU Issues**
```bash
# Check CUDA installation
nvidia-smi

# If CUDA not found, install:
# https://developer.nvidia.com/cuda-downloads

# Verify PyTorch CUDA support
python -c "import torch; print(torch.cuda.is_available())"
```

### **Out of Memory (OOM) Errors**
```python
# Reduce batch size in Section 3
BS = 4  # Instead of 8 or 16

# Or reduce image size
RESIZE = 256  # Instead of 512

# Clear cache between epochs
if torch.cuda.is_available():
    torch.cuda.empty_cache()
```

### **Dataset Path Issues**
```bash
# Verify dataset structure
ls -la datasets/deepglobe/
ls -la datasets/massachusetts/

# Check if metadata.csv exists
file datasets/deepglobe/metadata.csv
```

### **Missing Dependencies**
```bash
# Install missing package
pip install segmentation-models-pytorch

# Upgrade pip
pip install --upgrade pip setuptools wheel
```

---

## 📚 References & Citation

**Datasets Used:**
- DeepGlobe Road Extraction Dataset: [Kaggle Link](https://www.kaggle.com/balraj98/deepglobe-road-extraction-dataset)
- Massachusetts Roads Dataset: [Kaggle Link](https://www.kaggle.com/balraj98/massachusetts-roads-dataset)

**Libraries & Papers:**
- PyTorch: https://pytorch.org/
- Segmentation Models PyTorch: https://github.com/qubvel/segmentation_models.pytorch
- Albumentations: https://albumentations.ai/
- UNet: Ronneberger et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation"
- FPN: Lin et al., "Feature Pyramid Networks for Object Detection"

---

## 📝 License & Usage

This project is provided for **educational and research purposes**. 

**Attribution:**
- Datasets sourced from Kaggle
- segmentation_models_pytorch by Pavel Ilyushin

---

## 💡 Tips for Best Results

1. **Start with small subset**: Test with 100 images first before full training
2. **Monitor GPU usage**: Use `nvidia-smi -l 1` to watch VRAM during training
3. **Save checkpoints**: The notebook automatically saves the best model
4. **Visualize predictions**: Always inspect sample predictions during training
5. **Use validation early stopping**: Prevents overfitting
6. **Augment aggressively**: Roads are geometrically constrained, heavy augmentation helps
7. **Post-process outputs**: Morphological operations can improve results
8. **Ensemble models**: Train multiple models, average predictions for better performance

---

## 🤝 Support & Questions

For issues or questions:
1. Check the **Troubleshooting** section above
2. Review dataset paths and dependencies
3. Check GPU/CUDA status
4. Enable debug mode (print more outputs)

---

**Happy road detecting! 🛣️**

Last Updated: May 2026
Version: 2.0 (Deep Learning Enhanced)
