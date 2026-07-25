# AI Face Recognition System using FaceNet + MTCNN + OpenCV

A production-style, real-time **AI Face Recognition System** featuring anti-spoofing **Liveness Detection** built from scratch using **PyTorch**, **`facenet-pytorch`**, **MTCNN**, **InceptionResnetV1**, **OpenCV**, and **SciPy**. Optimized specifically for **Apple Silicon Macs (M1/M2/M3)** via PyTorch Metal Performance Shaders (MPS) hardware acceleration.

> **Zero DeepFace / TensorFlow / Keras Policy**: This codebase is built cleanly with pure PyTorch and OpenCV. It contains no legacy DeepFace or TensorFlow dependencies.

---

## 🌟 Key Features

1. **Webcam Face Enrollment & Registration (`register.py`)**:
   - Continuous real-time face sampling (no artificial 5-sample limits; captures samples until `q` is pressed).
   - Real-time quality control: filters out blurry frames (Laplacian variance) and avoids duplicate frames.
   - Live visual guidance overlay (recommends frontal, slight left/right turns, and expression changes).
   - Extracts 512-dimensional FaceNet embeddings using `InceptionResnetV1(pretrained='vggface2')` on PyTorch MPS/CPU.
   - Serializes embeddings to `face_database/embeddings_cache.pkl`.

2. **Webcam Real-Time Recognition Engine (`recognize.py`)**:
   - Detects and tracks multiple faces concurrently using MTCNN.
   - Computes 512-D FaceNet embeddings for live cropped faces.
   - Performs cosine similarity matching against cached face embeddings (`scipy.spatial.distance.cosine`).
   - Integrated anti-spoofing check before confirming identity.
   - On-screen heads-up display (HUD): Person Name, Confidence Percentage score, Liveness status, and real-time FPS monitoring.

3. **Static Image Face Enrollment (`image_register.py`) [NEW]**:
   - Allows enrolling a new person using a provided static image file path.
   - Detects and crops the face using MTCNN.
   - Saves the crop to the database directory and automatically regenerates the embeddings cache.

4. **Static Image Face Recognition (`image_recognize.py`) [NEW]**:
   - Accepts a local image file path.
   - Scans and detects multiple faces in the image.
   - Computes embeddings and matches them against the database.
   - Displays the annotated image with names and confidence scores.

5. **Anti-Spoofing & Liveness Detection (`liveness.py`)**:
   - **Eye Aspect Ratio (EAR) & Blink Tracking**: Evaluates eye openness transitions over frame history.
   - **3D Head Micro-Movement Check**: Measures landmark distance ratio variance across frames to detect static 2D photo attacks.
   - **Moiré & Texture Analysis**: Uses 2D Fast Fourier Transform (FFT) spectral power and Laplacian variance to detect screen replay or photo print artifacts.

---

## 📁 Project Structure

```
AI_Face_Recognition_System_PyTorch/
│
├── register.py              # Interactive Face Enrollment & Embedding Generator
├── recognize.py             # Multi-Face Live Recognition & Video Pipeline
├── image_register.py        # Static Image Registration & Cache Generator [NEW]
├── image_recognize.py       # Static Image Multi-Face Recognition [NEW]
├── liveness.py              # Anti-Spoofing Liveness Verification Engine
├── requirements.txt         # PyTorch Stack Dependencies
├── README.md                # System Documentation
│
└── face_database/
    ├── faces/               # Enrolled person image sample directories
    │   └── Person_Name/
    │       ├── image_1.jpg
    │       └── image_2.jpg
    └── embeddings_cache.pkl # Serialized embeddings & metadata database
```

---

## 🛠️ Technology Stack

- **Language**: Python 3.11 / 3.14
- **Deep Learning Framework**: PyTorch (`torch`, `torchvision`) with Apple Silicon MPS (`torch.device('mps')`) support
- **Face Detection & Alignment**: `facenet-pytorch` (MTCNN)
- **Feature Embedding Extraction**: `facenet-pytorch` (`InceptionResnetV1`, pretrained on `vggface2`)
- **Computer Vision & Video Stream**: OpenCV (`opencv-python`)
- **Cosine Similarity & Metrics**: SciPy (`scipy.spatial.distance.cosine`)
- **Image Processing**: Pillow (`PIL`), NumPy

---

## 🚀 Installation & Setup

### 1. Prerequisite Environment
Ensure Python is installed on your Mac:
```bash
python3 --version
```

### 2. Create a Virtual Environment
Navigate to the project directory and create an isolated Python virtual environment:
```bash
cd AI_Face_Recognition_System_PyTorch
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
Install all required packages from `requirements.txt`:
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 📖 Operating Instructions

### 1. Webcam Face Registration (`register.py`)
Run the interactive registration script to enroll a person via webcam:
```bash
python register.py
```
- Enter the person's full name when prompted.
- The webcam feed will open with an interactive HUD.
- Slowly turn your face slightly to the left, right, smile, and look straight.
- Press **`q`** on the video window to finish and build embeddings.

---

### 2. Image Face Registration (`image_register.py`)
Enroll a person using a static image file:
```bash
python image_register.py
```
- Enter the person's full name when prompted.
- Enter the absolute or relative path to the image file containing their face.
- The system will crop the face, save it, and rebuild the embeddings cache automatically.

---

### 3. Webcam Face Recognition & Liveness (`recognize.py`)
Launch the real-time multi-face recognition pipeline with active liveness checking:
```bash
python recognize.py
```
- Prompts you to blink to verify you are a real person.
- Displays name and confidence once verified.
- Press **`q`** on the video window to quit.

---

### 4. Image Face Recognition (`image_recognize.py`)
Perform recognition on a static image file:
```bash
python image_recognize.py [path_to_image]
```
- Or run `python image_recognize.py` and enter the image path when prompted.
- Displays the image with annotated bounding boxes showing names and confidence scores.
- Press any key to close the window.

---

## 🔒 How Liveness Detection Works

The `LivenessDetector` class in `liveness.py` implements a multi-layer anti-spoofing defense:

1. **Eye Openness & Blink Verification**:
   - Tracks relative intensity gradient variance around eye landmarks over consecutive frames.
   - Detects natural eyelid movement and blink state transitions.

2. **3D Landmark Motion Variance**:
   - Tracks relative landmark ratios (e.g. nose-to-eye vs. nose-to-mouth distances) over time.
   - Flat 2D photographs maintain rigid spatial ratios under translation, whereas real 3D faces experience non-linear perspective shifts during subtle head movements.

3. **High-Frequency Spectral FFT Texture Analysis**:
   - Computes 2D Fast Fourier Transform (FFT) power spectra and Laplacian variance.
   - Screen replay attacks (smartphones, tablets) introduce high-frequency Moiré grid lines and color gamut anomalies, allowing the system to flag screen or print attacks instantly.

---

## ⚙️ macOS Camera Permission Troubleshooting

If the webcam window does not appear or shows `Could not access webcam`:
1. Open **System Settings** -> **Privacy & Security** -> **Camera**.
2. Ensure your terminal app (Terminal / iTerm2 / VSCode / IDE) is enabled for camera access.
