# 🛰️ Super Resolution UI for Aerial Imagery

Interactive web interface for the iDEX Challenge #3 - Super Resolution for Aerial Imagery.

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install streamlit
```

### 2. Launch the UI
```bash
cd /workspace/amos-project
streamlit run src/ui.py --server.port 8501 --server.address 0.0.0.0
```

### 3. Access the Application
Open your browser and navigate to:
- **Local**: http://localhost:8501
- **Network**: http://YOUR_IP:8501

## ✨ Features

- **🎯 Three Advanced Models**: RCAN, EDSR, RRDB (ESRGAN)
- **📐 Multiple Scale Factors**: 2x, 3x, 4x upscaling
- **🖼️ Drag & Drop Interface**: Easy image upload
- **📊 Side-by-Side Comparison**: Before/After visualization
- **⬇️ Download Results**: Save high-resolution outputs
- **🔧 Configurable Settings**: Adjust tile size for memory efficiency

## 🎮 How to Use

1. **Select Model**: Choose RCAN (recommended for competitions), EDSR, or RRDB
2. **Set Scale Factor**: Select 2x, 3x, or 4x upscaling
3. **Upload Image**: Drag and drop or click to upload low-resolution aerial imagery
4. **Generate**: Click "Generate Super Resolution" button
5. **Download**: Save the enhanced image for further analysis

## 🏆 Competition Mode

For the iDEX Challenge:
- Use **RCAN** model for best PSNR/SSIM scores
- Train on the provided dataset first: `python -m src.train --config configs/config_advanced.yaml`
- The UI will automatically load trained checkpoints from `outputs/rcan_challenge/checkpoints/`

## 📸 Supported Formats

- JPEG (.jpg, .jpeg)
- PNG (.png)
- TIFF (.tif)

## 💡 Tips

- **Large Images**: Reduce tile size if you encounter memory issues
- **Best Results**: Ensure input images are properly aligned and not severely degraded
- **GPU Acceleration**: The UI automatically uses CUDA if available

---
**Built for iDEX Challenge #3** | Super Resolution for Enhanced Aerial Imagery Analysis
