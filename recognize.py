"""
Real-Time Face Recognition Module (recognize.py)
==============================================
Live recognition pipeline with anti-spoofing liveness verification:
1. Loads cached 512-D FaceNet embeddings from face_database/embeddings_cache.pkl.
2. Detects multiple faces in frame using PyTorch MTCNN.
3. Computes 512-D embeddings using InceptionResnetV1 on Apple Silicon Mac (MPS / CPU).
4. Matches embeddings against database using Cosine Similarity (scipy.spatial.distance.cosine).
5. Enforces Liveness Detection (liveness.py) to prevent photo & screen spoof attacks.
6. Overlays bounding boxes with Name, Confidence %, Liveness status, and real-time FPS.

Compatible with Python 3.11/3.14 & Apple Silicon Mac.
"""

import os
import sys
import time
import pickle
import cv2
import torch
import numpy as np
from PIL import Image
from typing import Dict, Any, List, Tuple
from scipy.spatial.distance import cosine
from facenet_pytorch import MTCNN, InceptionResnetV1

from liveness import LivenessDetector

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
        return "Unknown", 0.0

    best_match_name = "Unknown"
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
        confidence_percent = max(0.0, max_similarity * 100.0)
        return "Unknown Person", confidence_percent


def run_recognition():
    """Real-time camera multi-face recognition loop."""
    print("=" * 65)
    print("     AI FACE RECOGNITION SYSTEM - LIVE RECOGNITION & LIVENESS    ")
    print("=" * 65)

    # Load Database
    db_cache = load_database_cache()
    if not db_cache:
        print("[EXIT] Cannot start recognition without enrolled faces. Exiting.")
        return

    # Setup PyTorch Device & Models
    device = setup_device()
    mtcnn = MTCNN(keep_all=True, device="cpu")
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    # Initialize Anti-Spoofing Liveness Detector per face tracker
    liveness_detectors: Dict[int, LivenessDetector] = {}

    # Open Camera
    print("\n[INFO] Initializing webcam...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam. Check macOS Camera Permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("[SYSTEM READY] Press 'q' on video window to exit live recognition.\n")

    prev_frame_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to read frame from camera feed.")
            break

        # Calculate FPS
        curr_frame_time = time.time()
        time_diff = curr_frame_time - prev_frame_time
        prev_frame_time = curr_frame_time
        if time_diff > 0:
            fps = 1.0 / time_diff

        display_frame = frame.copy()
        h_f, w_f, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect all faces in frame
        boxes, probs, landmarks = mtcnn.detect(rgb_frame, landmarks=True)

        if boxes is not None and len(boxes) > 0:
            for idx, (box, prob) in enumerate(zip(boxes, probs)):
                if prob < 0.85:
                    continue

                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_f, x2), min(h_f, y2)

                if (x2 - x1) < 20 or (y2 - y1) < 20:
                    continue

                # 1. Evaluate Anti-Spoofing Liveness
                if idx not in liveness_detectors:
                    liveness_detectors[idx] = LivenessDetector()
                
                lm = landmarks[idx] if landmarks is not None and idx < len(landmarks) else None
                liveness_res = liveness_detectors[idx].evaluate(frame, box, lm)

                is_live = liveness_res["is_live"]
                liveness_status = liveness_res["status"]

                if is_live:
                    liveness_badge = "REAL"
                elif "SPOOF" in liveness_status:
                    liveness_badge = "SPOOF"
                else:
                    liveness_badge = "PENDING"

                # 2. Extract Face Crop & Compute FaceNet Embedding
                try:
                    face_crop = rgb_frame[y1:y2, x1:x2]
                    pil_face = Image.fromarray(face_crop).resize((160, 160))
                    
                    arr = np.float32(pil_face) / 255.0
                    arr = (arr - 0.5) / 0.5
                    face_tensor = torch.tensor(arr).permute(2, 0, 1).unsqueeze(0).to(device)

                    with torch.no_grad():
                        embedding = resnet(face_tensor).squeeze(0).cpu().numpy()
                    
                    norm = np.linalg.norm(embedding)
                    if norm > 0:
                        embedding = embedding / norm

                    # 3. Match against Database
                    name, conf_percent = match_face(embedding, db_cache)
                except Exception as e:
                    name, conf_percent = "Unknown", 0.0

                # 4. Format Display Box (Matching exact user HUD requirement)
                if liveness_badge == "SPOOF":
                    box_color = (0, 0, 255) # Red
                    name_text = "SPOOF ATTACK!"
                    conf_text = "Confidence 0%"
                elif not is_live:
                    box_color = (0, 165, 255) # Orange (Pending Blink)
                    name_text = name.replace('_', ' ') if not name.startswith("Unknown") else "Verifying..."
                    conf_text = "Confidence: Low"
                elif name.startswith("Unknown"):
                    box_color = (0, 255, 255) # Yellow
                    name_text = "Unknown Person"
                    conf_text = f"Confidence {int(conf_percent)}%"
                else:
                    box_color = (0, 255, 0) # Green
                    name_text = name.replace('_', ' ')
                    conf_text = f"Confidence {int(conf_percent)}%"

                liveness_display = f"Liveness: {liveness_badge}"

                # Draw Bounding Box around face
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), box_color, 2)

                # Draw Facial Landmarks
                if lm is not None:
                    for pt in lm:
                        cv2.circle(display_frame, (int(pt[0]), int(pt[1])), 2, (255, 255, 0), -1)

                # Overlay Label Box above face (3 distinct formatted lines)
                panel_h = 65
                panel_y1 = max(0, y1 - panel_h)
                panel_w = max(180, x2 - x1)
                
                cv2.rectangle(display_frame, (x1, panel_y1), (x1 + panel_w, y1), (20, 20, 20), -1)
                cv2.rectangle(display_frame, (x1, panel_y1), (x1 + panel_w, y1), box_color, 1)

                # Line 1: Name
                cv2.putText(display_frame, name_text, (x1 + 6, panel_y1 + 18),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                # Line 2: Confidence
                cv2.putText(display_frame, conf_text, (x1 + 6, panel_y1 + 37),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (220, 220, 220), 1)
                # Line 3: Liveness: REAL / SPOOF / PENDING
                live_color = (0, 255, 0) if liveness_badge == "REAL" else ((0, 165, 255) if liveness_badge == "PENDING" else (0, 0, 255))
                cv2.putText(display_frame, liveness_display, (x1 + 6, panel_y1 + 54),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, live_color, 1)

        # Draw Global Header & Footer HUD
        hud = display_frame.copy()
        cv2.rectangle(hud, (0, 0), (w_f, 40), (15, 15, 15), -1)
        cv2.rectangle(hud, (0, h_f - 30), (w_f, h_f), (15, 15, 15), -1)
        cv2.addWeighted(hud, 0.7, display_frame, 0.3, 0, display_frame)

        # Header Info
        cv2.putText(display_frame, "AI Face Recognition System (FaceNet + MTCNN)", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(display_frame, f"FPS: {int(fps)}", (w_f - 100, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

        # Footer Info
        cv2.putText(display_frame, "Press 'q' to Quit | Anti-Spoofing Liveness Active", (15, h_f - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        cv2.imshow("AI Real-Time Face Recognition (PyTorch + Apple Silicon)", display_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("\n[INFO] Real-time face recognition stopped by user.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_recognition()
