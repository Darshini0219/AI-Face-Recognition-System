"""
Face Registration Module (register.py)
=====================================
Professional face enrollment system:
1. Prompts for full user name.
2. Captures face samples continuously with real-time MTCNN detection & visual HUD.
3. Performs quality checks (blur detection, frame duplication prevention, angle guidance).
4. Saves high-quality images to face_database/faces/Person_Name/.
5. Computes FaceNet 512-dim embeddings using InceptionResnetV1(pretrained='vggface2') on PyTorch (MPS / CPU).
6. Caches database to face_database/embeddings_cache.pkl.

Compatible with Python 3.11 & Apple Silicon Mac.
"""

import os
import sys
import time
import pickle
import cv2
import torch
import numpy as np
from PIL import Image
from typing import List, Dict, Any
from facenet_pytorch import MTCNN, InceptionResnetV1

# Define Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_DIR = os.path.join(BASE_DIR, "face_database")
FACES_DIR = os.path.join(DB_DIR, "faces")
CACHE_FILE = os.path.join(DB_DIR, "embeddings_cache.pkl")


def setup_device() -> torch.device:
    """Detect and return PyTorch hardware device (Apple Silicon MPS / CUDA / CPU)."""
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[INFO] Hardware Acceleration: Apple Silicon Metal Performance Shaders (MPS) active.")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        print("[INFO] Hardware Acceleration: NVIDIA CUDA active.")
    else:
        device = torch.device("cpu")
        print("[INFO] Hardware Acceleration: CPU mode active.")
    return device


def sanitize_name(raw_name: str) -> str:
    """Format raw full name into a safe directory string (e.g. 'Jane Doe' -> 'Jane_Doe')."""
    clean_name = raw_name.strip().replace(" ", "_")
    clean_name = "".join(c for c in clean_name if c.isalnum() or c in ("_", "-"))
    return clean_name if clean_name else "Person_" + str(int(time.time()))


def get_blur_score(image: np.ndarray) -> float:
    """Calculate variance of Laplacian to evaluate image sharpness."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def generate_and_cache_embeddings(device: torch.device):
    """
    Reads all captured images in face_database/faces/, extracts aligned face crops using MTCNN,
    computes 512-D FaceNet embeddings via InceptionResnetV1, and updates embeddings_cache.pkl.
    """
    print("\n[INFO] Starting FaceNet embedding generation process...")
    mtcnn = MTCNN(
    image_size=160,
    margin=14,
    keep_all=False,
    device="cpu"
)

    resnet = InceptionResnetV1(
    pretrained='vggface2'
    ).eval().to(device)

    database_cache: Dict[str, Any] = {
        "persons": {},
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    if not os.path.exists(FACES_DIR):
        print("[WARNING] No faces directory found to index.")
        return

    person_dirs = [d for d in os.listdir(FACES_DIR) if os.path.isdir(os.path.join(FACES_DIR, d))]
    
    if not person_dirs:
        print("[WARNING] No registered persons found in face_database/faces/.")
        return

    total_images_processed = 0

    for person_name in person_dirs:
        person_folder = os.path.join(FACES_DIR, person_name)
        image_files = [f for f in os.listdir(person_folder) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not image_files:
            continue

        print(f"[INFO] Processing person: '{person_name}' ({len(image_files)} sample images)...")
        embeddings_list = []
        valid_paths = []

        for img_name in image_files:
            img_path = os.path.join(person_folder, img_name)
            try:
                pil_img = Image.open(img_path).convert('RGB')
                
                # Crop and align face using MTCNN
                face_tensor = mtcnn(pil_img)
                if face_tensor is None:
                    # Fallback: if MTCNN crop fails, resize whole image
                    resized_img = pil_img.resize((160, 160))
                    arr = np.float32(resized_img) / 255.0
                    arr = (arr - 0.5) / 0.5
                    face_tensor = torch.tensor(arr).permute(2, 0, 1)

                face_tensor = face_tensor.unsqueeze(0).to(device)

                with torch.no_grad():
                    embedding = resnet(face_tensor).squeeze(0).cpu().numpy()
                    
                # Normalize L2 norm
                norm = np.linalg.norm(embedding)
                if norm > 0:
                    embedding = embedding / norm

                embeddings_list.append(embedding)
                valid_paths.append(img_path)
                total_images_processed += 1
            except Exception as e:
                print(f"[ERROR] Failed to process {img_path}: {e}")

        if embeddings_list:
            avg_embedding = np.mean(embeddings_list, axis=0)
            avg_norm = np.linalg.norm(avg_embedding)
            if avg_norm > 0:
                avg_embedding = avg_embedding / avg_norm

            database_cache["persons"][person_name] = {
                "embeddings": embeddings_list,
                "mean_embedding": avg_embedding,
                "image_paths": valid_paths
            }
            print(f"[SUCCESS] Registered '{person_name}' with {len(embeddings_list)} embeddings.")

    # Save to pickle file
    os.makedirs(DB_DIR, exist_ok=True)
    with open(CACHE_FILE, "wb") as f:
        pickle.dump(database_cache, f)

    print(f"\n[COMPLETE] Successfully generated and cached embeddings for {len(database_cache['persons'])} person(s).")
    print(f"[CACHE FILE] Saved to: {CACHE_FILE}")


def run_registration():
    """Interactive face registration capturing loop."""
    print("=" * 65)
    print("      AI FACE RECOGNITION SYSTEM - FACE REGISTRATION MODULE     ")
    print("=" * 65)

    # Step 1: User Name Input
    raw_name = input("\nEnter person's full name: ").strip()
    if not raw_name:
        print("[ERROR] Person name cannot be empty. Exiting registration.")
        return

    person_name = sanitize_name(raw_name)
    person_dir = os.path.join(FACES_DIR, person_name)
    os.makedirs(person_dir, exist_ok=True)
    print(f"[INFO] Target Directory: {person_dir}")

    # Step 2: Initialize Device & MTCNN
    device = setup_device()
    mtcnn = MTCNN(
    keep_all=False,
    device="cpu"
)

    # Step 3: Start Webcam
    print("\n[INFO] Opening camera feed...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not access webcam. Please check macOS Camera permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    count = 0
    last_saved_time = 0.0
    min_time_interval = 0.35  # seconds between captures to avoid identical frames
    blur_threshold = 60.0    # Laplacian blur threshold

    pose_prompts = [
        "Look straight at the camera",
        "Turn head slightly to the LEFT",
        "Turn head slightly to the RIGHT",
        "Smile / change expression",
        "Tilt head slightly UP/DOWN"
    ]

    print("\n[INSTRUCTIONS]")
    print(" - Look at the camera and slowly turn your head to capture different angles.")
    print(" - Unlimited samples will be captured automatically.")
    print(" - Press 'q' on the video window to finish registration and generate embeddings.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Camera frame capture failed.")
            break

        display_frame = frame.copy()
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect face with MTCNN
        boxes, probs, landmarks = mtcnn.detect(rgb_frame, landmarks=True)

        face_detected = False
        status_text = "Searching for face..."
        status_color = (0, 165, 255) # Orange

        if boxes is not None and len(boxes) > 0:
            box = boxes[0]
            prob = probs[0]

            if prob > 0.85:
                face_detected = True
                x1, y1, x2, y2 = [int(v) for v in box]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)

                face_crop = frame[y1:y2, x1:x2]
                blur_score = get_blur_score(face_crop) if face_crop.size > 0 else 0.0

                current_time = time.time()
                
                # Check quality & capture interval
                if blur_score < blur_threshold:
                    status_text = f"Blurry frame ({int(blur_score)} < {int(blur_threshold)})"
                    status_color = (0, 0, 255) # Red
                elif (current_time - last_saved_time) >= min_time_interval:
                    # Save image sample
                    count += 1
                    img_filename = f"image_{count}_{int(current_time*1000)}.jpg"
                    img_save_path = os.path.join(person_dir, img_filename)
                    cv2.imwrite(img_save_path, face_crop)
                    last_saved_time = current_time
                    status_text = f"CAPTURED #{count}"
                    status_color = (0, 255, 0) # Green
                else:
                    status_text = f"Ready (Captured {count})"
                    status_color = (255, 255, 0) # Cyan

                # Draw Face Box & Landmarks
                cv2.rectangle(display_frame, (x1, y1), (x2, y2), status_color, 2)
                if landmarks is not None and len(landmarks) > 0:
                    for pt in landmarks[0]:
                        cv2.circle(display_frame, (int(pt[0]), int(pt[1])), 3, (0, 255, 255), -1)

        # Draw HUD Overlays
        overlay = display_frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (15, 15, 15), -1)
        cv2.rectangle(overlay, (0, h - 45), (w, h), (15, 15, 15), -1)
        cv2.addWeighted(overlay, 0.7, display_frame, 0.3, 0, display_frame)

        # Header HUD
        cv2.putText(display_frame, f"Registering: {raw_name}", (15, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(display_frame, f"Images Captured: {count}", (15, 52),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.putText(display_frame, f"Status: {status_text}", (15, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

        # Pose Guidance (Cycle based on count)
        guide_idx = (count // 4) % len(pose_prompts)
        cv2.putText(display_frame, f"Tip: {pose_prompts[guide_idx]}", (w - 340, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 255), 1)
        
        # Footer HUD
        cv2.putText(display_frame, "Press 'q' to STOP registration & generate embeddings", (15, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 1)

        cv2.imshow("AI Face Registration System (PyTorch + MTCNN)", display_frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            print(f"\n[INFO] Registration stopped by user. Captured {count} images.")
            break

    cap.release()
    cv2.destroyAllWindows()

    if count == 0:
        print("[WARNING] No images were saved. Skipping embedding generation.")
        return

    # Step 4: Generate & Cache Embeddings
    generate_and_cache_embeddings(device)


if __name__ == "__main__":
    run_registration()
