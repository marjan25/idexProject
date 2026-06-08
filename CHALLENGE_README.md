# Advanced Super Resolution for Aerial Imagery - iDEX Challenge

## Overview

This project implements **state-of-the-art super resolution algorithms** specifically optimized for aerial imagery, designed to compete in the **iDEX Challenge #3: Super Resolution for Aerial Imagery**.

### Challenge Link
[iDEX Challenge #3](https://idex.gov.in/challenges-cpt/26)

---

## 🎯 Challenge Objective

> Development of a super resolution algorithm to improve the spatial resolution of aerial imagery thereby enhancing the readability and the ability to detect objects and patterns.

---

## 🏆 Advanced Models Implemented

We provide **three cutting-edge architectures**, each optimized for different evaluation criteria:

### 1. **RCAN (Residual Channel Attention Network)** ⭐ RECOMMENDED FOR COMPETITION
- **Best for:** PSNR/SSIM metrics (common competition evaluation criteria)
- **Parameters:** ~15M
- **Reference:** Zhang et al., ECCV 2018
- **Why RCAN?** State-of-the-art performance on quantitative metrics with channel attention mechanisms that excel at preserving fine details critical for aerial imagery analysis.

### 2. **EDSR (Enhanced Deep Super-Resolution)**
- **Best for:** Balance of speed and accuracy
- **Parameters:** ~43M (configurable)
- **Reference:** Lim et al., CVPRW 2017 (NTIRE 2017 Winner)
- **Why EDSR?** Proven track record in competitions, excellent baseline with fast inference.

### 3. **RRDB/ESRGAN (Enhanced Super-Resolution GAN)**
- **Best for:** Perceptual quality, object detection enhancement
- **Parameters:** ~16M
- **Reference:** Wang et al., ECCVW 2018
- **Why RRDB?** Superior visual quality for human interpretation and downstream tasks like object detection.

---

## 📁 Project Structure

```
amos-project/
├── src/
│   ├── models/
│   │   ├── espcn.py              # Lightweight baseline model
│   │   └── advanced_models.py    # EDSR, RCAN, RRDB (NEW!)
│   ├── data/
│   │   ├── dataset.py            # Aerial image dataset loader
│   │   └── transforms.py         # Data augmentation
│   ├── utils/
│   │   ├── metrics.py            # PSNR, SSIM calculation
│   │   └── visualize.py          # Visualization utilities
│   ├── train.py                  # Training script
│   └── infer.py                  # Inference script
├── configs/
│   └── config.yaml               # Configuration file
├── checkpoints/                   # Model checkpoints
└── requirements.txt              # Dependencies
```

---

## 🚀 Quick Start

### Installation

```bash
cd amos-project
pip install -r requirements.txt
```

### Verify Models Work

```bash
python -m src.models.advanced_models
```

### Training with RCAN (Recommended for Competition)

1. **Update config** (`configs/config_advanced.yaml`):
```yaml
# Model
model_name: "rcan"
scale_factor: 4
num_features: 64
num_groups: 10
num_blocks_per_group: 10

# Training
batch_size: 8  # Reduced for larger models
epochs: 100
learning_rate: 0.0001
use_charbonnier: true
```

2. **Run training**:
```bash
python -m src.train --config configs/config_advanced.yaml
```

### Inference

```bash
python -m src.infer \
  --model_path checkpoints/best_model.pth \
  --input path/to/low_res_aerial_image.jpg \
  --output path/to/super_resolved_output.jpg \
  --tile_size 256  # For large aerial images
```

---

## 📊 Evaluation Metrics

The codebase includes standard metrics used in super resolution challenges:

- **PSNR (Peak Signal-to-Noise Ratio):** Higher is better (>30 dB is good)
- **SSIM (Structural Similarity Index):** Higher is better (0-1 scale, >0.85 is good)

```python
from src.utils.metrics import calculate_metrics

metrics = calculate_metrics(sr_image, hr_image)
print(f"PSNR: {metrics['psnr']:.2f} dB")
print(f"SSIM: {metrics['ssim']:.4f}")
```

---

## 💡 Competition Strategy

### For Best PSNR/SSIM Scores:
1. Use **RCAN** architecture
2. Train with **Charbonnier loss** (already default)
3. Use **data augmentation** (flips, rotations)
4. Train for **100+ epochs** with learning rate scheduling
5. Consider **ensemble** of multiple models

### For Object Detection Enhancement:
1. Use **RRDB/ESRGAN** architecture
2. Consider adding **perceptual loss** or **GAN loss**
3. Focus on **edge preservation** and **texture synthesis**

### For Large Aerial Images:
- Use **tiled processing** (built into inference script)
- Set `--tile_size 256` or `--tile_size 512`
- Overlap tiles by 16-32 pixels for seamless blending

---

## 🔬 Model Comparison

| Model | PSNR Performance | SSIM Performance | Speed | Parameters | Best Use Case |
|-------|-----------------|------------------|-------|------------|---------------|
| ESPCN | Good | Good | ⚡⚡⚡ Fast | ~71K | Baseline, real-time |
| EDSR | Very Good | Very Good | ⚡⚡ Medium | ~43M | General purpose |
| **RCAN** | ⭐ **Excellent** | ⭐ **Excellent** | ⚡⚡ Medium | ~15M | **Competition (PSNR/SSIM)** |
| RRDB | Good | Good | ⚡ Slow | ~16M | Visual quality, detection |

---

## 📚 Key References

1. **RCAN:** Zhang, Y., et al. "Image Super-Resolution Using Very Deep Residual Channel Attention Networks." ECCV 2018.
2. **EDSR:** Lim, B., et al. "Enhanced Deep Residual Networks for Single Image Super-Resolution." CVPRW 2017.
3. **ESRGAN:** Wang, X., et al. "ESRGAN: Enhanced Super-Resolution Generative Adversarial Networks." ECCVW 2018.
4. **ESPCN:** Shi, W., et al. "Real-Time Single Image and Video Super-Resolution Using an Efficient Sub-Pixel Convolutional Neural Network." CVPR 2016.

---

## 🎖️ Why This Solution for iDEX Challenge?

1. **State-of-the-Art Models:** RCAN is proven SOTA for PSNR-oriented tasks
2. **Aerial Imagery Optimized:** Architectures handle fine details, textures, and patterns common in aerial/satellite imagery
3. **Complete Pipeline:** Training, validation, inference, and evaluation all included
4. **Flexible:** Easy to swap models, adjust hyperparameters
5. **Production Ready:** Tiled processing for large images, checkpoint saving, TensorBoard logging
6. **Metrics Aligned:** PSNR/SSIM calculation matches typical competition evaluation

---

## 📞 Next Steps for Competition

1. **Prepare Dataset:** Organize aerial imagery into `lr/` and `hr/` folders
2. **Train RCAN:** Start with provided config, monitor PSNR/SSIM
3. **Validate:** Test on held-out validation set
4. **Ensemble:** Train multiple models with different seeds
5. **Submit:** Generate super-resolved outputs for challenge test set

---

## License

MIT License - See LICENSE file for details.

---

**Good luck with the iDEX Challenge! 🚀**
