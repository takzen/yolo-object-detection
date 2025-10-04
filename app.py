# app.py
import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import pandas as pd

# --- Page Configuration ---
st.set_page_config(page_title="YOLO Object Detection", layout="wide")
st.title("🎯 YOLO Object Detection Explorer")
st.write("Upload an image and the YOLOv8 model will detect objects in it.")

# --- Model Loading ---
@st.cache_resource
def load_model(model_name: str):
    """Loads a YOLO model from the specified path."""
    model = YOLO(model_name)
    return model

# Load the model
try:
    model = load_model('yolov8n.pt')
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# --- Sidebar Configuration ---
st.sidebar.header("Configuration")
uploaded_file = st.sidebar.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold", 0.0, 1.0, 0.25, 0.05,
    help="Minimum probability to consider a detection valid."
)

# --- Main Logic ---
if uploaded_file is not None:
    image = Image.open(uploaded_file)
    img_array = np.array(image)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.header("Original Image")
        # --- FIX: Deprecation Warning ---
        st.image(image, caption='Uploaded Image.', use_container_width=True)

    if st.sidebar.button("Detect Objects"):
        with st.spinner('Detecting objects...'):
            results = model.predict(img_array, conf=confidence_threshold)
            
            result = results[0]
            
            annotated_img_array = img_array.copy()

            # Draw boxes and labels on the image
            for box in result.boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                class_name = model.names[cls_id]
                
                cv2.rectangle(annotated_img_array, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                label = f"{class_name} {conf:.2f}"
                
                cv2.putText(annotated_img_array, label, (x1, y1 - 10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            with col2:
                st.header("Detection Results")
                # --- FIX: Deprecation Warning ---
                st.image(annotated_img_array, caption='Detected Objects.', use_container_width=True)
                
                st.subheader("Detected Objects Summary")
                detected_objects = []
                for box in result.boxes:
                    detected_objects.append({
                        "Object": model.names[int(box.cls[0])],
                        "Confidence": f"{float(box.conf[0]):.2f}"
                    })
                
                if detected_objects:
                    df_results = pd.DataFrame(detected_objects)
                    st.dataframe(df_results)
                else:
                    st.write("No objects detected with the current confidence threshold.")