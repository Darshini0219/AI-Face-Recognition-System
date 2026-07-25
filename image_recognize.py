"""
Image Face Recognition Module (image_recognize.py)
==================================================
Performs face recognition on static local image files using PyTorch models:
1. Loads cached 512-D FaceNet embeddings from face_database/embeddings_cache.pkl.
2. Accepts a file path to an image and loads it using OpenCV.
3. Detects all faces present in the image using CPU-based MTCNN.
4. Computes 512-D FaceNet embeddings using InceptionResnetV1 (MPS/CPU).
5. Matches face embeddings against database using Cosine Similarity.
6. Annotates and displays the image with recognized names and confidence scores.

Compatible with Python 3.11/3.14 & Apple Silicon Mac.
"""

import os
import sys
import cv2
import torch
import pickle
import numpy as np
from PIL import Image
from typing import Dict, Any, Tuple
from scipy.spatial.distance import cosine
from facenet_pytorch import MTCNN, InceptionResnetV1

# Define Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "face_database")
CACHE_FILE = os.path.join(DB_DIR, "embeddings_cache.pkl")


def setup_device() -> torch.device:
    """Detect and return PyTorch hardware device (MPS / CUDA / CPU)."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[INFO] PyTorch Hardware Acceleration: Apple Silicon Metal (MPS) active.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[INFO] PyTorch Hardware Acceleration: NVIDIA CUDA active.")
    else:
        device = torch.device("cpu")
        print("[INFO] PyTorch Hardware Acceleration: CPU mode active.")
    return device


def load_database_cache() -> Dict[str, Any]:
    """Loads facial embeddings database from pickle cache file."""
    if not os.path.exists(CACHE_FILE):
        print("\n[ERROR] Embeddings cache file not found!")
        print(f"[LOCATION] Expected at: {CACHE_FILE}")
        print("[ACTION REQUIRED] Please run 'python register.py' first to enroll faces.\n")
        return {}

    try:
        with open(CACHE_FILE, "rb") as f:
            data = pickle.load(f)
        persons = data.get("persons", {})
        print(f"[INFO] Loaded database cache successfully with {len(persons)} registered person(s).")
        return persons
    except Exception as e:
        print(f"[ERROR] Failed to load embeddings cache: {e}")
        return {}


def match_face(embedding: np.ndarray, db_cache: Dict[str, Any], similarity_threshold: float = 0.62) -> Tuple[str, float]:
    """
    Compares target face embedding against stored person embeddings using Cosine Similarity.
    
    :param embedding: 512D normalized embedding numpy array.
    :param db_cache: Loaded person database dictionary.
    :param similarity_threshold: Threshold above which identity is recognized.
    :return: Tuple of (Person Name, Cosine Similarity Percentage Score).
    """
    if not db_cache or embedding is None:
        return "UNKNOWN", 0.0

    best_match_name = "UNKNOWN"
    max_similarity = 0.0

    for person_name, person_data in db_cache.items():
        # Check against mean embedding
        mean_emb = person_data.get("mean_embedding")
        if mean_emb is not None:
            cos_dist = cosine(embedding, mean_emb)
            similarity = 1.0 - cos_dist
            if similarity > max_similarity:
                max_similarity = similarity
                best_match_name = person_name

        # Check individual sample embeddings for higher sensitivity
        embeddings_list = person_data.get("embeddings", [])
        for emb in embeddings_list:
            cos_dist = cosine(embedding, emb)
            similarity = 1.0 - cos_dist
            if similarity > max_similarity:
                max_similarity = similarity
                best_match_name = person_name

    if max_similarity >= similarity_threshold:
        confidence_percent = min(99.9, max_similarity * 100.0)
        return best_match_name, confidence_percent
    else:
        # Return UNKNOWN if confidence doesn't meet the similarity threshold
        return "UNKNOWN", 0.0


def recognize_static_image(image_path: str):
    """
    Loads a static image file, runs MTCNN detection and FaceNet recognition on it.
    """
    # 1. Load Database Cache
    db_cache = load_database_cache()
    if not db_cache:
        print("[EXIT] Cannot run recognition without enrolled faces. Exiting.")
        return

    # 2. Verify and Load Image File
    if not os.path.exists(image_path):
        print(f"[ERROR] Image path does not exist: {image_path}")
        return

    print(f"\n[INFO] Loading image: {image_path}")
    frame = cv2.imread(image_path)
    if frame is None:
        print("[ERROR] Failed to load image. Ensure it is a valid image format.")
        return

    # 3. Setup Models and Device
    device = setup_device()
    mtcnn = MTCNN(keep_all=True, device="cpu")
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    # 4. Run Face Detection
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    print("[INFO] Scanning for faces...")
    boxes, probs, landmarks = mtcnn.detect(rgb_frame, landmarks=True)

    if boxes is None or len(boxes) == 0:
        print("[INFO] No faces detected in the provided image.")
        # Display image as-is
        cv2.imshow("Scan Result", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    print(f"[SUCCESS] Detected {len(boxes)} face(s). Processing embeddings...")
    h_f, w_f, _ = frame.shape
    display_frame = frame.copy()

    for idx, (box, prob) in enumerate(zip(boxes, probs)):
        if prob < 0.85:
            continue

        x1, y1, x2, y2 = [int(v) for v in box]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_f, x2), min(h_f, y2)

        if (x2 - x1) < 20 or (y2 - y1) < 20:
            continue

        # 5. Crop and Preprocess Face for Embedding Generation
        try:
            face_crop = rgb_frame[y1:y2, x1:x2]
            pil_face = Image.fromarray(face_crop).resize((160, 160))
            
            # Preprocess image tensor to match FaceNet input requirements
            arr = np.float32(pil_face) / 255.0
            arr = (arr - 0.5) / 0.5
            face_tensor = torch.tensor(arr).permute(2, 0, 1).unsqueeze(0).to(device)

            # Generate FaceNet Embedding vector
            with torch.no_grad():
                embedding = resnet(face_tensor).squeeze(0).cpu().numpy()
            
            # Normalize embedding
            norm = np.linalg.norm(embedding)
            if norm > 0:
                embedding = embedding / norm

            # 6. Face Matching
            name, conf_percent = match_face(embedding, db_cache)
        except Exception as e:
            print(f"[ERROR] Failed to process face {idx}: {e}")
            name, conf_percent = "UNKNOWN", 0.0

        # Determine HUD styling
        if name == "UNKNOWN":
            box_color = (0, 0, 255) # Red for Unknown
            name_display = "UNKNOWN"
            conf_display = "Confidence: Low"
        else:
            box_color = (0, 255, 0) # Green for Known
            name_display = name.replace('_', ' ')
            conf_display = f"Confidence {int(conf_percent)}%"

        print(f" -> Face {idx + 1}: Name = {name_display} | {conf_display}")

        # Draw Bounding Box and Labels on display image
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)

        # Draw Facial Landmarks
        if landmarks is not None and idx < len(landmarks):
            for pt in landmarks[idx]:
                cv2.circle(display_frame, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)

        # Draw Label Panel above bounding box
        panel_h = 50
        panel_y1 = max(0, y1 - panel_h)
        panel_w = max(180, x2 - x1)
        cv2.rectangle(display_frame, (x1, panel_y1), (x1 + panel_w, y1), (20, 20, 20), -1)
        cv2.rectangle(display_frame, (x1, panel_y1), (x1 + panel_w, y1), box_color, 1)

        # Draw text overlays
        cv2.putText(display_frame, name_display, (x1 + 6, panel_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        cv2.putText(display_frame, conf_display, (x1 + 6, panel_y1 + 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    print("\n[INFO] Press any key on the image window to close.")
    cv2.imshow("Image Recognition Result", display_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    print("=" * 65)
    print("      AI FACE RECOGNITION SYSTEM - STATIC IMAGE RECOGNITION     ")
    print("=" * 65)

    if len(sys.argv) > 1:
        img_path = sys.argv[1]
    else:
        img_path = input("\nEnter the path to the image file: ").strip()

    recognize_static_image(img_path)
