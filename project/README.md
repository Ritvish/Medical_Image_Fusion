# CT-MRI Medical Image Fusion Model

A deep learning implementation for fusing CT and MRI medical images using a dual-encoder CNN with attention-based fusion mechanism.

## Overview

This project implements an image fusion model that combines complementary information from CT and MRI scans to create enhanced fused images. The model uses:

- **Dual-Encoder Architecture**: Separate CNNs for CT and MRI feature extraction
- **Attention Fusion**: Learnable attention weights for combining features
- **Multi-Loss Training**: Intensity + Gradient + SSIM losses for comprehensive optimization

## Dataset

- **Source**: Harvard Medical Image Dataset
- **Location**: `CT-MRI/CT/` and `CT-MRI/MRI/`
- **Total Images**: 250 matching CT-MRI pairs (2004.png to 2253.png)
- **Data Split**: 
  - Train: 212 images (85%)
  - Validation: 19 images (7.5%)
  - Test: 19 images (7.5%)

## Model Architecture

### Dual-Encoder CNN with Attention Fusion

```
Encoder (CT & MRI):
Input: 256×256×1
→ Conv2D(1→64, k=3, p=1) + BatchNorm + ReLU + MaxPool(2)    # 128×128
→ Conv2D(64→128, k=3, p=1) + BatchNorm + ReLU + MaxPool(2)   # 64×64
→ Conv2D(128→256, k=3, p=1) + BatchNorm + ReLU + MaxPool(2)  # 32×32
→ Conv2D(256→512, k=3, p=1) + BatchNorm + ReLU              # 32×32
Output: 512×32×32

Attention Fusion:
Concat [CT_feat, MRI_feat] → 1024 channels
→ Conv2D(1024→512, k=1) + ReLU
→ Conv2D(512→2, k=1) + Softmax
→ fused = attention[0] * CT_feat + attention[1] * MRI_feat

Decoder:
Input: 512×32×32
→ ConvTranspose2D(512→256, k=2, s=2) + BatchNorm + ReLU     # 64×64
→ ConvTranspose2D(256→128, k=2, s=2) + BatchNorm + ReLU     # 128×128
→ ConvTranspose2D(128→64, k=2, s=2) + BatchNorm + ReLU      # 256×256
→ Conv2D(64→1, k=1) + Sigmoid
Output: 1×256×256
```

## Loss Functions

### Combined Loss (Total = Intensity + Gradient + SSIM)

1. **Intensity Loss** (weight=1.0):
   ```python
   max_intensity = torch.max(CT, MRI)
   loss_intensity = F.l1_loss(fused, max_intensity)
   ```

2. **Gradient Loss** (weight=10.0):
   ```python
   # Sobel gradient computation
   grad_fused = sobel(fused)
   grad_ct = sobel(CT)
   grad_mri = sobel(MRI)
   max_grad = torch.max(grad_ct, grad_mri)
   loss_gradient = F.l1_loss(grad_fused, max_grad)
   ```

3. **SSIM Loss** (weight=100.0):
   ```python
   ssim_ct = compute_ssim(fused, CT)
   ssim_mri = compute_ssim(fused, MRI)
   loss_ssim = 2 - (ssim_ct + ssim_mri)
   ```

## Installation

1. **Clone and setup environment**:
   ```bash
   cd /Users/ritvish/Desktop/Major1New/project
   pip install -r requirements.txt
   ```

2. **Verify dataset structure**:
   ```
   CT-MRI/
   ├── CT/
   │   ├── 2004.png
   │   ├── 2005.png
   │   └── ... (250 images total)
   └── MRI/
       ├── 2004.png
       ├── 2005.png
       └── ... (250 images total)
   ```

## Usage

### 1. Training

```bash
python train.py
```

**Training Configuration**:
- Optimizer: Adam(lr=1e-4, weight_decay=1e-5)
- Batch size: 8 (reduce to 4 if GPU memory issues)
- Epochs: 50 (with early stopping, patience=15)
- Scheduler: ReduceLROnPlateau(patience=5, factor=0.5)
- Model checkpointing based on validation loss

**Training Features**:
- Visual alignment check on first 3 image pairs
- Sample fusion images saved every 10 epochs
- Training curves and metrics logging
- Best model saved automatically

### 2. Testing

```bash
python test.py
```

**Testing Process**:
- Loads best trained model
- Generates fused images for all 19 test samples
- Calculates comprehensive evaluation metrics
- Creates visual comparison grids

## Evaluation Metrics

### Quantitative Metrics

1. **Mutual Information (MI)**:
   - MI(fused, CT) and MI(fused, MRI)
   - Target: Average > 0.70

2. **Structural Similarity (SSIM)**:
   - SSIM(fused, CT) and SSIM(fused, MRI)
   - Target: Average > 0.80

3. **Edge Preservation**:
   - Correlation between fused edges and max(CT_edges, MRI_edges)
   - Target: > 0.85

4. **Standard Deviation**:
   - Measures contrast and detail preservation
   - Higher values indicate better detail retention

5. **Entropy**:
   - Measures information content
   - Target: > 6.5

### Visual Quality Assessment

- Side-by-side comparisons: [CT | MRI | Fused]
- Best 5 examples based on combined MI+SSIM scores
- Alignment verification plots

## File Structure

```
project/
├── model.py              # Model architecture
├── train.py              # Training script
├── test.py               # Testing and evaluation
├── utils.py              # Loss functions and metrics
├── requirements.txt      # Dependencies
├── checkpoints/          # Saved models
│   ├── best_model.pth
│   └── training_history.npy
└── results/
    ├── fused_images/     # Test fusion outputs
    ├── samples/          # Training samples
    ├── metrics.csv       # Quantitative results
    ├── training_curves.png
    ├── alignment_check.png
    └── sample_comparisons.png
```

## Expected Results

### Performance Targets:
- **MI_avg**: > 0.70 (Information transfer quality)
- **SSIM_avg**: > 0.80 (Structural similarity)
- **Edge_Preservation**: > 0.85 (Detail preservation)
- **Entropy**: > 6.5 (Information content)

### Training Time:
- ~2-3 hours on GPU (RTX 3080/4080)
- ~8-12 hours on CPU (not recommended)

## Model Details

- **Total Parameters**: ~15M parameters
- **Input Size**: 256×256×1 (grayscale)
- **Output Size**: 256×256×1 (grayscale)
- **Memory Usage**: ~4GB GPU memory (batch_size=8)

## Preprocessing Pipeline

1. **Alignment Check**: Visual verification of CT-MRI pair alignment
2. **Resizing**: Bilinear interpolation to 256×256
3. **Normalization**: Pixel values scaled to [0,1] by dividing by 255
4. **Format**: Grayscale PNG → Float32 tensors

## Troubleshooting

### GPU Memory Issues:
```python
# In train.py, reduce batch size
batch_size = 4  # Instead of 8
```

### CUDA Availability:
```python
# Check GPU availability
python -c "import torch; print(f'CUDA: {torch.cuda.is_available()}')"
```

### Missing Dependencies:
```bash
# Install missing packages
pip install torch torchvision scikit-image opencv-python
```

## References

- **Dual-Stream Architecture**: Based on complementary feature extraction
- **Attention Mechanism**: Learnable fusion weights for adaptive combination
- **Multi-Loss Training**: Comprehensive optimization for medical image fusion

## License

This project is for educational and research purposes.
