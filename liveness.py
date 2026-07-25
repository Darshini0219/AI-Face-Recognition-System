"""
Liveness Detection Module (Anti-Spoofing Engine)
================================================
Robust Anti-Spoofing & Liveness Verification:
1. Differential Eye Blink Challenge (Requires active blink or 3D depth movement)
2. 2D Affine Rigidity Analysis (Detects moving/static photo prints & paper cutouts)
3. Screen Glare & Specular Reflection Analysis (Detects smartphone/tablet screens)

Designed for Python 3.11/3.14 & Apple Silicon Mac (PyTorch + OpenCV Stack).
"""

import cv2
import numpy as np
from collections import deque
from typing import Tuple, Dict, Any, Optional


class LivenessDetector:
    """
    Real-time anti-spoofing detector:
    - Prompts user to blink to verify real human presence.
    - Rejects static photo prints, moving photo cutouts, and phone screens.
    """

    def __init__(self, history_len: int = 15):
        """Initialize liveness tracking buffers."""
        self.history_len = history_len
        self.landmark_history = deque(maxlen=history_len)
        self.eye_skin_diff_history = deque(maxlen=history_len)
        
        self.blink_count = 0
        self.eye_closed = False
        self.verified_live = False

    def reset(self):
        """Reset state for new detection."""
        self.landmark_history.clear()
        self.eye_skin_diff_history.clear()
        self.blink_count = 0
        self.eye_closed = False
        self.verified_live = False

    def check_screen_glare(self, face_crop: np.ndarray) -> bool:
        """Detects bright specular glare reflections typical of smartphone/tablet screens."""
        if face_crop is None or face_crop.size == 0:
            return False

        hsv = cv2.cvtColor(face_crop, cv2.COLOR_BGR2HSV)
        v_channel = hsv[:, :, 2]
        s_channel = hsv[:, :, 1]

        # Specular reflection patch (High V > 240, Low S < 35)
        overexposed = (v_channel > 240) & (s_channel < 35)
        glare_ratio = float(np.sum(overexposed)) / float(face_crop.shape[0] * face_crop.shape[1])
        
        return glare_ratio > 0.04

    def get_eye_skin_contrast(self, gray_frame: np.ndarray, landmarks: np.ndarray) -> float:
        """Computes relative Eye-to-Skin contrast (decreases sharply when eye closes)."""
        if landmarks is None or len(landmarks) < 5:
            return 0.0

        h, w = gray_frame.shape

        def get_mean(pt, r=8):
            x, y = int(pt[0]), int(pt[1])
            x1, x2 = max(0, x - r), min(w, x + r)
            y1, y2 = max(0, y - r), min(h, y + r)
            if x2 <= x1 or y2 <= y1:
                return 128.0
            return float(np.mean(gray_frame[y1:y2, x1:x2]))

        left_eye_val = get_mean(landmarks[0], r=8)
        right_eye_val = get_mean(landmarks[1], r=8)
        skin_val = get_mean(landmarks[2], r=12) # Nose bridge skin

        avg_eye = (left_eye_val + right_eye_val) / 2.0
        contrast = (skin_val - avg_eye) / (skin_val + 1e-5)
        return contrast

    def update_blink(self, contrast: float) -> bool:
        """Detects eye blink state transition."""
        self.eye_skin_diff_history.append(contrast)
        if len(self.eye_skin_diff_history) < 5:
            return False

        recent = list(self.eye_skin_diff_history)
        avg_c = float(np.mean(recent))
        min_c = float(np.min(recent))

        # Eye closure produces a distinct dip in differential contrast
        if avg_c > 0.04 and min_c < avg_c * 0.55 and not self.eye_closed:
            self.eye_closed = True
        elif self.eye_closed and recent[-1] > avg_c * 0.85:
            self.eye_closed = False
            self.blink_count += 1
            return True

        return False

    def analyze_motion(self, landmarks: np.ndarray, bbox: np.ndarray) -> Tuple[float, float, str]:
        """Classifies motion into Static Photo, Rigid Moving Photo, or Natural 3D Face."""
        landmarks_clean = np.asarray(landmarks, dtype=np.float64)
        self.landmark_history.append(landmarks_clean)

        if len(self.landmark_history) < 5:
            return 0.0, 0.0, "INITIALIZING"

        history_pts = np.stack(list(self.landmark_history), axis=0) # (N, 5, 2)
        displacement = float(np.mean(np.std(history_pts, axis=0)))
        bbox_w = max(10, float(bbox[2] - bbox[0]))
        norm_motion = float(displacement / bbox_w)

        # Fit 2D Affine transform to check rigidity
        affine_errs = []
        for i in range(1, len(history_pts)):
            p_prev = history_pts[i-1].astype(np.float32)
            p_curr = history_pts[i].astype(np.float32)
            matrix, _ = cv2.estimateAffinePartial2D(p_prev, p_curr)
            if matrix is not None:
                p_trans = cv2.transform(np.array([p_prev]), matrix)[0]
                err = float(np.mean(np.linalg.norm(p_curr - p_trans, axis=1)))
                affine_errs.append(err)

        mean_err = float(np.mean(affine_errs)) if affine_errs else 0.0

        if norm_motion < 0.0035:
            motion_type = "STATIC_PHOTO"
        elif norm_motion >= 0.0035 and mean_err < 0.40:
            motion_type = "RIGID_PHOTO"
        else:
            motion_type = "NATURAL_3D"

        return norm_motion, mean_err, motion_type

    def evaluate(self, frame: np.ndarray, bbox: np.ndarray, landmarks: Optional[np.ndarray]) -> Dict[str, Any]:
        """Evaluates liveness and returns a clear, simple status."""
        if bbox is None or landmarks is None:
            self.verified_live = False
            return {"is_live": False, "status": "NO_FACE", "display_text": "No Face Detected"}

        x1, y1, x2, y2 = [int(v) for v in bbox]
        h_f, w_f, _ = frame.shape
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_f, x2), min(h_f, y2)

        face_crop = frame[y1:y2, x1:x2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Check Screen Glare Spoof
        if self.check_screen_glare(face_crop):
            self.verified_live = False
            return {
                "is_live": False,
                "status": "SPOOF_SCREEN",
                "display_text": "SPOOF: Phone Screen Detected"
            }

        # 2. Eye Blink Tracking
        contrast = self.get_eye_skin_contrast(gray, landmarks)
        self.update_blink(contrast)

        # 3. Motion & Rigidity Check
        norm_motion, rigidity_err, motion_type = self.analyze_motion(landmarks, bbox)

        # 4. Enforce Spoof Detection Rules (If photo detected, reset verification)
        if len(self.landmark_history) >= 5:
            if motion_type == "STATIC_PHOTO":
                self.verified_live = False
                return {
                    "is_live": False,
                    "status": "SPOOF_STATIC",
                    "display_text": "SPOOF: Static Photo Detected"
                }
            elif motion_type == "RIGID_PHOTO":
                self.verified_live = False
                return {
                    "is_live": False,
                    "status": "SPOOF_PRINT",
                    "display_text": "SPOOF: Printed Photo Attack"
                }

        # 5. Live Person Verification Rule
        # Requires an active eye blink OR established 3D natural head movement over 8+ frames
        if self.blink_count >= 1 or (motion_type == "NATURAL_3D" and len(self.landmark_history) >= 8):
            self.verified_live = True

        if self.verified_live:
            return {
                "is_live": True,
                "status": "REAL",
                "display_text": "VERIFIED LIVE"
            }
        else:
            return {
               "is_live": False,
               "status": "PROMPT_BLINK",
               "display_text": "Please Blink Your Eyes"
            }
            
