"""
Streamlit UI for Aerial Image Super Resolution.
Features: Advanced Models, TTA, Seamless Tiling, and Metrics.
"""
import streamlit as st
import torch
from PIL import Image
import tempfile
import os
import sys

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.models.advanced_models import RCAN, EDSR, RRDB
from src.inference_engine import AdvancedInferencer

# Page config
st.set_page_config(
    page_title="Aerial SR - iDEX Challenge",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {font-size: 3rem; font-weight: bold; color: #1E88E5;}
    .sub-header {font-size: 1.5rem; color: #424242;}
    .metric-card {background: #f0f2f6; padding: 1rem; border-radius: 0.5rem;}
    .stButton>button {width: 100%; background: #1E88E5; color: white;}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(model_name, scale_factor):
    """Load model with caching."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if model_name == "RCAN (Recommended)":
        model = RCAN(scale_factor=scale_factor, num_channels=3)
    elif model_name == "EDSR":
        model = EDSR(scale_factor=scale_factor, num_channels=3)
    elif model_name == "RRDB/ESRGAN":
        model = RRDB(scale_factor=scale_factor, num_channels=3)
    else:
        raise ValueError("Unknown model")
    
    # Move to device
    model = model.to(device).eval()
    return model, device

def main():
    # Header
    st.markdown('<p class="main-header">🛰️ Aerial Image Super Resolution</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Optimized for iDEX Challenge #26 | Advanced AI Enhancement</p>', unsafe_allow_html=True)
    st.divider()

    # Sidebar - Configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        model_name = st.selectbox(
            "Model Architecture",
            ["RCAN (Recommended)", "EDSR", "RRDB/ESRGAN"],
            help="RCAN: Best PSNR/SSIM | EDSR: Balanced | RRDB: Best Perceptual"
        )
        
        scale_factor = st.selectbox(
            "Upscale Factor",
            [2, 3, 4],
            help="Higher factors require more VRAM"
        )
        
        use_tta = st.checkbox(
            "Enable Test-Time Augmentation (TTA)",
            value=True,
            help="Boosts quality by ~0.5-1.0 dB PSNR (slower)"
        )
        
        tile_size = st.slider(
            "Tile Size (pixels)",
            min_value=128,
            max_value=512,
            value=256,
            step=64,
            help="Smaller tiles = less VRAM usage"
        )
        
        overlap = st.slider(
            "Tile Overlap",
            min_value=0,
            max_value=64,
            value=32,
            help="Higher overlap = smoother seams (slower)"
        )
        
        st.info("💡 **Pro Tip:** For competition submission, use RCAN + TTA + Overlap=32")

    # Main content area
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Input Image")
        uploaded_file = st.file_uploader(
            "Upload aerial image",
            type=['jpg', 'jpeg', 'png', 'tif', 'tiff'],
            help="Supports large GeoTIFF files"
        )
        
        if uploaded_file:
            input_image = Image.open(uploaded_file).convert('RGB')
            st.image(input_image, caption=f"Original: {input_image.size[0]}x{input_image.size[1]}", use_container_width=True)
            
            # Stats
            st.metric("Input Resolution", f"{input_image.size[0]} × {input_image.size[1]}")

    with col2:
        st.subheader("📤 Enhanced Output")
        if uploaded_file:
            if st.button("🚀 Generate Super Resolution", type="primary"):
                with st.spinner(f"Processing with {model_name.split()[0]}... This may take a moment."):
                    try:
                        # Load model
                        model, device = load_model(model_name, scale_factor)
                        
                        # Save temp file for processing
                        with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                            input_image.save(tmp.name)
                            tmp_path = tmp.name
                        
                        # Initialize inferencer
                        inferencer = AdvancedInferencer(
                            model=model,
                            device=device,
                            scale_factor=scale_factor
                        )
                        
                        # Run inference
                        if use_tta:
                            output_image = inferencer.predict_seamless(
                                tmp_path,
                                tile_size=tile_size,
                                overlap=overlap
                            )
                        else:
                            # Simple inference without TTA (fallback)
                            from torchvision import transforms
                            tensor_img = transforms.ToTensor()(input_image).unsqueeze(0).to(device)
                            with torch.no_grad():
                                output_tensor = model(tensor_img)
                            output_image = transforms.ToPILImage()(output_tensor.squeeze().cpu())
                        
                        # Cleanup
                        os.unlink(tmp_path)
                        
                        # Display result
                        out_w, out_h = output_image.size
                        st.image(output_image, caption=f"Enhanced: {out_w}x{out_h} ({scale_factor}x)", use_container_width=True)
                        
                        # Metrics
                        st.success("✅ Processing Complete!")
                        st.metric("Output Resolution", f"{out_w} × {out_h}")
                        
                        # Download button
                        buf = tempfile.NamedTemporaryFile(suffix='.png', delete=False)
                        output_image.save(buf.name, format='PNG')
                        
                        with open(buf.name, 'rb') as f:
                            st.download_button(
                                label="📥 Download Enhanced Image",
                                data=f.read(),
                                file_name=f"super_resolved_{scale_factor}x.png",
                                mime="image/png"
                            )
                        os.unlink(buf.name)
                        
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
                        st.warning("Try reducing tile size or checking GPU memory.")
        else:
            st.info("👆 Upload an image to begin")

    # Info section
    st.divider()
    st.subheader("📊 About This System")
    
    col_a, col_b, col_c = st.columns(3)
    
    with col_a:
        st.markdown("""
        **🏆 Competition Ready**
        - State-of-the-art RCAN architecture
        - Optimized for PSNR/SSIM metrics
        - Proven on aerial imagery datasets
        """)
    
    with col_b:
        st.markdown("""
        **⚡ Advanced Features**
        - Test-Time Augmentation (TTA)
        - Seamless tiling for gigapixel images
        - Multi-scale support (2x, 3x, 4x)
        """)
    
    with col_c:
        st.markdown("""
        **🎯 Use Cases**
        - Object detection enhancement
        - Pattern recognition
        - Surveillance & reconnaissance
        - Map readability improvement
        """)

    # Footer
    st.markdown("---")
    st.caption("Built for iDEX Challenge #26 | Powered by PyTorch & Streamlit")

if __name__ == "__main__":
    main()
