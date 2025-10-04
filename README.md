# Real-Time Object Detection with YOLOv8

![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.50.0-orange.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-red.svg)
![Ultralytics](https://img.shields.io/badge/YOLOv8-Ultralytics-blue.svg)
![OpenCV](https://img.shields.io/badge/OpenCV-4.8-blue.svg)

An interactive web application built with Streamlit that uses a state-of-the-art YOLOv8 model to perform real-time object detection on user-uploaded images.

## Core Idea: Object Detection

This project demonstrates a senior-level approach to implementing a real-world computer vision task: **object detection**. The application moves beyond simple image classification ("what is in the image?") to a more complex problem ("what objects are in the image, and where are they?").

The tool leverages a pre-trained **YOLOv8 (You Only Look Once)** model, the industry standard for fast and accurate object detection. A user can upload an image, adjust the detection confidence threshold, and instantly see the results as bounding boxes drawn directly on the image, complete with class labels and confidence scores.

## Features

-   **State-of-the-Art Model Integration:** Utilizes the **YOLOv8n** model via the `ultralytics` library. This showcases the ability to integrate and use powerful, pre-trained deep learning models, a critical skill in modern AI development.
-   **Real-Time Interactive Interface:** Built with **Streamlit**, the application provides a user-friendly GUI for uploading images and dynamically tuning model parameters.
-   **Dynamic Parameter Control:** Features an interactive slider for the **confidence threshold**, allowing the user to control the trade-off between detection recall and precision in real-time.
-   **Output Processing & Visualization:** Demonstrates the ability to process the complex tensor output from the YOLO model. The code iterates through detections, extracts bounding box coordinates, class labels, and confidence scores, and uses **OpenCV** to visually annotate the original image.
-   **Efficient Model Loading:** Employs Streamlit's `@st.cache_resource` to load the YOLO model into memory only once, ensuring a fast and responsive user experience on subsequent runs.
-   **Clean and Professional Code:** The application is well-structured, handles potential errors, and follows best practices, including the resolution of deprecation warnings.

## Getting Started

This project requires Python 3.9+ and uses `uv` for fast environment management.

### 1. Clone the repository

```bash
git clone https://github.com/takzen/yolo-object-detection.git
cd yolo-object-detection
```

### 2. Install `uv` (if you don't have it)

```bash
pip install uv
```

### 3. Create environment and install dependencies

```bash
# Create the virtual environment
uv venv

# Activate the environment
# For Windows (PowerShell):
.\.venv\Scripts\activate
# For MacOS/Linux (bash/zsh):
source .venv/bin/activate

# Install all required packages
uv pip install -r requirements.txt
```

**Note:** The first time you run the app, the `ultralytics` library will automatically download the `yolov8n.pt` model weights (approx. 6 MB).

### 4. Run the application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`.

---

## Application Workflow & Features

### Upload & Configure

The user interface provides:

-   **Image Upload:** Simple drag-and-drop file uploader supporting JPG, JPEG, and PNG formats
-   **Confidence Threshold Slider:** Real-time adjustment from 0.0 to 1.0 to control detection sensitivity
-   **Instant Processing:** Model runs immediately upon image upload or threshold change

### Detection Results

![YOLO Detection Example](images/02_yolo_detection.png)

The application displays:

-   **Annotated Image:** Original image with colored bounding boxes drawn around detected objects
-   **Class Labels:** Object category names displayed above each bounding box
-   **Confidence Scores:** Numerical confidence values showing detection certainty
-   **Detection Summary:** A table listing all detected objects with their counts and average confidence scores

---

## Technical Implementation

### Architecture Overview

The application follows a clean processing pipeline:

1.  **Image Upload** → User selects an image through Streamlit's file uploader
2.  **Model Loading** → YOLOv8n model is loaded (cached for efficiency)
3.  **Inference** → Image is processed through the neural network
4.  **Post-Processing** → Detection results are filtered by confidence threshold
5.  **Visualization** → Bounding boxes and labels are drawn using OpenCV
6.  **Display** → Annotated image and summary table are rendered in the browser

### Key Technologies

-   **YOLOv8n Model:** Nano variant of YOLOv8, optimized for speed while maintaining accuracy
-   **Streamlit Framework:** Provides the interactive web interface with minimal code
-   **OpenCV (cv2):** Handles image processing, drawing operations, and color space conversions
-   **PyTorch Backend:** Powers the YOLOv8 model's neural network computations
-   **PIL (Pillow):** Used for initial image loading and format handling

### Model Details

-   **Architecture:** YOLOv8n (You Only Look Once, version 8, nano)
-   **Parameters:** Approximately 3.2 million
-   **Training Data:** COCO dataset (80 object categories)
-   **Input:** RGB images of arbitrary size (automatically resized)
-   **Output:** Bounding boxes, class predictions, and confidence scores

### Performance Optimizations

-   **Model Caching:** `@st.cache_resource` ensures the model loads only once per session
-   **Efficient Inference:** YOLOv8n provides real-time detection even on CPU
-   **Smart Filtering:** Confidence threshold filtering reduces false positives
-   **Memory Management:** Proper image format conversions minimize memory usage

---

## Project Structure

```
yolo-object-detection/
├── app.py                 # Main Streamlit 
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignore rules
├── README.md              # This file
└── images/                # Demo screenshots
    └── 02_yolo_detection.png
```

## Configuration

You can customize the application by modifying variables in `app.py`:

-   **Confidence Threshold Range:** Adjust the slider min/max values
-   **Model Selection:** Switch to other YOLO variants (yolov8s, yolov8m, yolov8l, yolov8x)
-   **Visualization Style:** Modify bounding box colors, line thickness, or font size
-   **Supported Image Formats:** Add or remove file types in the uploader

## Learning Outcomes

This project demonstrates proficiency in:

-   ✅ Integration of pre-trained deep learning models into production applications
-   ✅ Building interactive machine learning interfaces with modern frameworks
-   ✅ Computer vision pipeline implementation (loading, processing, visualization)
-   ✅ Performance optimization through caching and efficient resource management
-   ✅ Clean code practices with proper error handling and documentation
-   ✅ Modern Python development workflows with virtual environments

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Acknowledgments

-   **Ultralytics** for the YOLOv8 implementation and model weights
-   **Streamlit** for the excellent web application framework
-   **COCO Dataset** for providing the object detection benchmark dataset