import streamlit as st
import cv2
import numpy as np
from scipy import ndimage
import matplotlib.pyplot as plt
from PIL import Image
import io

def preprocess_image(image, gaussian_blur=True, blur_kernel=5):
    """Preprocess the image for watershed segmentation"""
    # Convert to grayscale if it's a color image
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    # Apply Gaussian blur to reduce noise
    if gaussian_blur:
        gray = cv2.GaussianBlur(gray, (blur_kernel, blur_kernel), 0)
    
    return gray

def create_binary_mask(image, method='otsu', threshold_value=127):
    """Create binary mask using different thresholding methods"""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image
    
    if method == 'otsu':
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == 'adaptive':
        binary = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                     cv2.THRESH_BINARY, 11, 2)
    else:  # manual threshold
        _, binary = cv2.threshold(gray, threshold_value, 255, cv2.THRESH_BINARY)
    
    return binary

def find_markers_opencv(dist_transform, min_distance=10, threshold_abs=None):
    """Find markers using OpenCV operations"""
    if threshold_abs is None:
        threshold_abs = 0.3 * dist_transform.max()
    
    # Threshold the distance transform
    _, sure_fg = cv2.threshold(dist_transform, threshold_abs * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    
    # Find connected components (markers)
    _, markers = cv2.connectedComponents(sure_fg)
    
    return markers, sure_fg

def watershed_segmentation_opencv(image, method='distance_transform', **kwargs):
    """Complete watershed segmentation using OpenCV"""
    results = {}
    
    # Step 1: Preprocess
    processed = preprocess_image(image, 
                               gaussian_blur=kwargs.get('gaussian_blur', True),
                               blur_kernel=kwargs.get('blur_kernel', 5))
    results['preprocessed'] = processed
    
    if method == 'distance_transform':
        # Step 2: Create binary mask
        binary = create_binary_mask(processed, 
                                  method=kwargs.get('threshold_method', 'otsu'),
                                  threshold_value=kwargs.get('threshold_value', 127))
        results['binary'] = binary
        
        # Step 3: Distance transform
        dist_transform = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
        results['distance_transform'] = dist_transform
        
        # Step 4: Find markers
        markers, sure_fg = find_markers_opencv(dist_transform,
                                             min_distance=kwargs.get('min_distance', 10),
                                             threshold_abs=kwargs.get('threshold_abs', 0.3))
        results['markers'] = markers
        results['sure_foreground'] = sure_fg
        
        # Step 5: Find unknown region
        kernel = np.ones((3,3), np.uint8)
        sure_bg = cv2.dilate(binary, kernel, iterations=3)
        unknown = cv2.subtract(sure_bg, sure_fg)
        results['unknown'] = unknown
        
        # Step 6: Add 1 to all labels so that sure background is not 0, but 1
        markers = markers + 1
        # Mark the region of unknown with zero
        markers[unknown == 255] = 0
        
        # Convert original image for watershed
        if len(image.shape) == 2:
            img_for_watershed = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_for_watershed = image.copy()
        
        # Apply watershed
        markers = cv2.watershed(img_for_watershed, markers)
        
        # Create labeled image
        labels = markers
        
    else:  # gradient method
        # Apply morphological gradient
        kernel = np.ones((3,3), np.uint8)
        gradient = cv2.morphologyEx(processed, cv2.MORPH_GRADIENT, kernel)
        results['gradient'] = gradient
        
        # Threshold to get markers
        _, markers = cv2.threshold(gradient, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Noise removal
        kernel = np.ones((3,3), np.uint8)
        opening = cv2.morphologyEx(markers, cv2.MORPH_OPENING, kernel, iterations=2)
        
        # Sure background area
        sure_bg = cv2.dilate(opening, kernel, iterations=3)
        
        # Finding sure foreground area
        dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
        _, sure_fg = cv2.threshold(dist_transform, 0.7 * dist_transform.max(), 255, 0)
        
        # Finding unknown region
        sure_fg = np.uint8(sure_fg)
        unknown = cv2.subtract(sure_bg, sure_fg)
        
        # Marker labelling
        _, markers = cv2.connectedComponents(sure_fg)
        
        # Add one to all labels so that sure background is not 0, but 1
        markers = markers + 1
        
        # Mark the region of unknown with zero
        markers[unknown == 255] = 0
        
        # Convert for watershed
        if len(image.shape) == 2:
            img_for_watershed = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            img_for_watershed = image.copy()
        
        markers = cv2.watershed(img_for_watershed, markers)
        labels = markers
        
        results['markers'] = markers
        results['sure_foreground'] = sure_fg
        results['unknown'] = unknown
    
    results['labels'] = labels
    results['num_segments'] = len(np.unique(labels)) - 2  # -2 to exclude background and boundaries
    
    return results

def visualize_results_opencv(original_image, results, method='distance_transform'):
    """Create visualization of watershed results"""
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.ravel()
    
    # Original image
    axes[0].imshow(original_image, cmap='gray' if len(original_image.shape) == 2 else None)
    axes[0].set_title('Original Image')
    axes[0].axis('off')
    
    # Preprocessed
    axes[1].imshow(results['preprocessed'], cmap='gray')
    axes[1].set_title('Preprocessed')
    axes[1].axis('off')
    
    if method == 'distance_transform':
        # Binary mask
        axes[2].imshow(results['binary'], cmap='gray')
        axes[2].set_title('Binary Mask')
        axes[2].axis('off')
        
        # Distance transform
        axes[3].imshow(results['distance_transform'], cmap='hot')
        axes[3].set_title('Distance Transform')
        axes[3].axis('off')
        
        # Sure foreground (markers)
        axes[4].imshow(results['sure_foreground'], cmap='gray')
        axes[4].set_title(f'Sure Foreground')
        axes[4].axis('off')
    else:
        # Gradient
        axes[2].imshow(results.get('gradient', results['preprocessed']), cmap='gray')
        axes[2].set_title('Gradient')
        axes[2].axis('off')
        
        # Sure foreground
        axes[3].imshow(results['sure_foreground'], cmap='gray')
        axes[3].set_title('Sure Foreground')
        axes[3].axis('off')
        
        # Unknown region
        axes[4].imshow(results['unknown'], cmap='gray')
        axes[4].set_title('Unknown Region')
        axes[4].axis('off')
    
    # Final segmentation
    # Create a colored version of the labels
    labels_colored = results['labels'].copy()
    labels_colored[labels_colored == -1] = 0  # Boundaries to black
    
    axes[5].imshow(labels_colored, cmap='nipy_spectral')
    axes[5].set_title(f'Watershed Segmentation\n({max(0, results["num_segments"])} segments)')
    axes[5].axis('off')
    
    plt.tight_layout()
    return fig

# Streamlit App
def main():
    st.set_page_config(page_title="Watershed Detection App", layout="wide")
    
    st.title("🌊 Watershed Detection & Segmentation")
    st.write("Upload an image to perform watershed segmentation for object detection and separation.")
    
    # Sidebar for parameters
    st.sidebar.header("Parameters")
    
    # Method selection
    method = st.sidebar.selectbox(
        "Segmentation Method",
        ["distance_transform", "gradient"],
        help="Distance transform works better for separated objects, gradient for edge-based segmentation"
    )
    
    # Preprocessing parameters
    st.sidebar.subheader("Preprocessing")
    gaussian_blur = st.sidebar.checkbox("Apply Gaussian Blur", value=True)
    blur_kernel = st.sidebar.slider("Blur Kernel Size", 3, 15, 5, step=2)
    
    if method == "distance_transform":
        # Thresholding parameters
        st.sidebar.subheader("Thresholding")
        threshold_method = st.sidebar.selectbox(
            "Threshold Method",
            ["otsu", "adaptive", "manual"]
        )
        
        if threshold_method == "manual":
            threshold_value = st.sidebar.slider("Threshold Value", 0, 255, 127)
        else:
            threshold_value = 127
        
        # Marker detection parameters
        st.sidebar.subheader("Marker Detection")
        min_distance = st.sidebar.slider("Minimum Distance Between Peaks", 5, 50, 10)
        threshold_abs = st.sidebar.slider("Peak Threshold (% of max)", 0.1, 1.0, 0.3, 0.1)
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=['png', 'jpg', 'jpeg', 'bmp', 'tiff'],
        help="Upload an image for watershed segmentation"
    )
    
    if uploaded_file is not None:
        # Load image
        image = Image.open(uploaded_file)
        image_array = np.array(image)
        
        # Display original image
        col1, col2 = st.columns([1, 2])
        
        with col1:
            st.subheader("Original Image")
            st.image(image, caption=f"Size: {image_array.shape}", use_container_width=True)
        
        with col2:
            st.subheader("Image Info")
            st.write(f"**Dimensions:** {image_array.shape}")
            st.write(f"**Data type:** {image_array.dtype}")
            if len(image_array.shape) == 3:
                st.write(f"**Channels:** {image_array.shape[2]}")
            st.write(f"**Size:** {image_array.nbytes / 1024:.1f} KB")
        
        # Process image button
        if st.button("🔍 Apply Watershed Segmentation", type="primary"):
            with st.spinner("Processing image..."):
                # Prepare parameters
                params = {
                    'gaussian_blur': gaussian_blur,
                    'blur_kernel': blur_kernel,
                }
                
                if method == "distance_transform":
                    params.update({
                        'threshold_method': threshold_method,
                        'threshold_value': threshold_value,
                        'min_distance': min_distance,
                        'threshold_abs': threshold_abs if threshold_abs < 1.0 else None
                    })
                
                # Apply watershed segmentation
                results = watershed_segmentation_opencv(image_array, method=method, **params)
                
                # Create visualization
                fig = visualize_results_opencv(image_array, results, method)
                
                # Display results
                st.subheader("Segmentation Results")
                st.pyplot(fig)
                
                # Results summary
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Number of Segments", max(0, results['num_segments']))
                with col2:
                    st.metric("Unique Labels", len(np.unique(results['labels'])))
                with col3:
                    boundaries_count = np.sum(results['labels'] == -1)
                    st.metric("Boundary Pixels", boundaries_count)
                
                # Download results
                st.subheader("Download Results")
                
                # Save segmentation as image
                labels_normalized = results['labels'].copy()
                labels_normalized[labels_normalized == -1] = 0  # Set boundaries to 0
                
                if labels_normalized.max() > 0:
                    seg_image = (labels_normalized * (255 // labels_normalized.max())).astype(np.uint8)
                else:
                    seg_image = labels_normalized.astype(np.uint8)
                
                seg_pil = Image.fromarray(seg_image)
                
                # Convert to bytes for download
                buf = io.BytesIO()
                seg_pil.save(buf, format='PNG')
                byte_im = buf.getvalue()
                
                st.download_button(
                    label="📥 Download Segmentation Mask",
                    data=byte_im,
                    file_name=f"watershed_segmentation_{method}.png",
                    mime="image/png"
                )
    
    # Information section
    with st.expander("ℹ️ About Watershed Segmentation"):
        st.write("""
        **Watershed segmentation** treats the image like a topographic surface and is excellent for separating touching objects.
        
        **This implementation uses OpenCV only** - no scikit-image dependencies!
        
        **Methods:**
        - **Distance Transform**: Better for separating blob-like objects (coins, cells, particles)
        - **Gradient**: Better for edge-based segmentation of natural images
        
        **Key Parameters:**
        - **Gaussian Blur**: Reduces noise before processing
        - **Threshold Method**: How to create binary masks (Otsu is usually best)
        - **Peak Threshold**: Controls sensitivity of marker detection
        
        **Tips for better results:**
        - Use distance transform for cell counting, particle detection
        - Preprocess images to reduce noise
        - Adjust threshold parameters based on your specific image type
        """)

if __name__ == "__main__":
    main()