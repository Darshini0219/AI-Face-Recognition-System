"""
AI Face Recognition System - Multi Image Registration Module

Features:
1. Registers a person using multiple static images from a folder.
2. Detects faces using MTCNN.
3. Saves cropped face samples.
4. Updates embedding database automatically.
"""

import os
import cv2
import time
from facenet_pytorch import MTCNN

from register import (
    setup_device,
    sanitize_name,
    get_blur_score,
    generate_and_cache_embeddings,
    FACES_DIR
)


def register_from_images():

    print("=" * 65)
    print("      AI FACE RECOGNITION SYSTEM - IMAGE REGISTRATION MODULE")
    print("=" * 65)

    # 1. Person Name
    raw_name = input("\nEnter person's full name: ").strip()

    if not raw_name:
        print("[ERROR] Name cannot be empty.")
        return

    person_name = sanitize_name(raw_name)

    person_dir = os.path.join(
        FACES_DIR,
        person_name
    )

    os.makedirs(person_dir, exist_ok=True)


    # 2. Folder Path
    folder_path = input(
        "Enter folder path containing images: "
    ).strip()


    if not os.path.exists(folder_path):
        print("[ERROR] Folder does not exist.")
        return


    # Supported image formats
    valid_extensions = (
        ".jpg",
        ".jpeg",
        ".png",
        ".webp"
    )


    image_files = [
        f for f in os.listdir(folder_path)
        if f.lower().endswith(valid_extensions)
    ]


    if len(image_files) == 0:
        print("[ERROR] No images found in folder.")
        return


    print(
        f"\n[INFO] Found {len(image_files)} image(s)"
    )


    # Initialize detector
    device = setup_device()

    mtcnn = MTCNN(
        keep_all=False,
        device="cpu"
    )


    saved_count = 0


    # 3. Process every image

    for img_name in image_files:

        img_path = os.path.join(
            folder_path,
            img_name
        )


        print(
            f"\n[INFO] Processing: {img_name}"
        )


        frame = cv2.imread(img_path)


        if frame is None:
            print(
                "[WARNING] Cannot read image. Skipping."
            )
            continue


        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )


        boxes, probs, landmarks = mtcnn.detect(
            rgb_frame,
            landmarks=True
        )


        if boxes is None:
            print(
                "[WARNING] No face detected. Skipping."
            )
            continue


        box = boxes[0]
        prob = probs[0]


        if prob < 0.85:
            print(
                "[WARNING] Low face confidence. Skipping."
            )
            continue


        h, w, _ = frame.shape


        x1, y1, x2, y2 = [
            int(v) for v in box
        ]


        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)


        face_crop = frame[
            y1:y2,
            x1:x2
        ]


        if face_crop.size == 0:
            print(
                "[WARNING] Empty crop. Skipping."
            )
            continue


        blur_score = get_blur_score(
            face_crop
        )


        print(
            f"[INFO] Sharpness: {int(blur_score)}"
        )


        if blur_score < 40:
            print(
                "[WARNING] Image is blurry."
            )


        timestamp = int(
            time.time()*1000
        )


        save_name = (
            f"image_{timestamp}.jpg"
        )


        save_path = os.path.join(
            person_dir,
            save_name
        )


        cv2.imwrite(
            save_path,
            face_crop
        )


        saved_count += 1


        print(
            f"[SUCCESS] Saved: {save_path}"
        )


    # 4. Update database

    if saved_count == 0:

        print(
            "\n[ERROR] No valid face images registered."
        )
        return


    print(
        "\n[INFO] Updating embeddings database..."
    )


    generate_and_cache_embeddings(
        device
    )


    print("\n" + "="*65)
    print(
        f"[COMPLETE] Registered '{raw_name}' successfully"
    )
    print(
        f"[INFO] Total face samples added: {saved_count}"
    )
    print("="*65)



if __name__ == "__main__":

    register_from_images()