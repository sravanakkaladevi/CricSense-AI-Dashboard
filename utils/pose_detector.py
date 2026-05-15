import cv2
import mediapipe as mp
import numpy as np
from utils.angle_utils import calculate_angle
import os

# New MediaPipe Tasks API for Python 3.13 support
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class PoseDetector:
    def __init__(self, model_path="models/pose_landmarker.task"):
        if not os.path.exists(model_path):
            print(f"ERROR: Model file not found at {model_path}")
            # We will handle this gracefully or the user will see it in logs
            self.landmarker = None
            return

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.PoseLandmarkerOptions(
            base_options=base_options,
            output_segmentation_masks=False,
            running_mode=vision.RunningMode.VIDEO
        )
        self.landmarker = vision.PoseLandmarker.create_from_options(options)
        self.timestamp_ms = 0

    def process_frame(self, image):
        """Processes a frame using the new Tasks API."""
        if self.landmarker is None:
            return image, None

        # Convert to MediaPipe Image
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
        
        # Increment timestamp (required for VIDEO mode)
        self.timestamp_ms += 33 
        
        # Detection
        detection_result = self.landmarker.detect_for_video(mp_image, self.timestamp_ms)
        
        landmarks_row = None
        image_bgr = image.copy()

        if detection_result.pose_landmarks and len(detection_result.pose_landmarks) > 0:
            landmarks = detection_result.pose_landmarks[0]
            
            # Draw skeletons manually since mp.solutions is missing
            h, w, _ = image.shape
            
            # Connections to draw (simplified skeleton)
            connections = [
                (11, 12), (11, 13), (13, 15), (12, 14), (14, 16), # Upper body
                (11, 23), (12, 24), (23, 24), # Torso
                (23, 25), (25, 27), (24, 26), (26, 28) # Legs
            ]
            
            for start_idx, end_idx in connections:
                if start_idx < len(landmarks) and end_idx < len(landmarks):
                    pt1 = (int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h))
                    pt2 = (int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h))
                    cv2.line(image_bgr, pt1, pt2, (245, 66, 230), 2)

            for lm in landmarks:
                cx, cy = int(lm.x * w), int(lm.y * h)
                cv2.circle(image_bgr, (cx, cy), 3, (245, 117, 66), -1)

            # Extract relevant landmarks for cricket (same as before)
            important_indices = [11, 12, 13, 14, 15, 16, 23, 24, 25, 26, 27, 28]
            landmarks_row = []
            for idx in important_indices:
                lm = landmarks[idx]
                landmarks_row.extend([lm.x, lm.y, lm.z, lm.visibility if hasattr(lm, 'visibility') else 1.0])

            # Calculate key angles
            try:
                # Left elbow: 11, 13, 15
                l_elbow_angle = calculate_angle(
                    [landmarks[11].x, landmarks[11].y],
                    [landmarks[13].x, landmarks[13].y],
                    [landmarks[15].x, landmarks[15].y]
                )
                # Right elbow: 12, 14, 16
                r_elbow_angle = calculate_angle(
                    [landmarks[12].x, landmarks[12].y],
                    [landmarks[14].x, landmarks[14].y],
                    [landmarks[16].x, landmarks[16].y]
                )
                # Left knee: 23, 25, 27
                l_knee_angle = calculate_angle(
                    [landmarks[23].x, landmarks[23].y],
                    [landmarks[25].x, landmarks[25].y],
                    [landmarks[27].x, landmarks[27].y]
                )
                # Right knee: 24, 26, 28
                r_knee_angle = calculate_angle(
                    [landmarks[24].x, landmarks[24].y],
                    [landmarks[26].x, landmarks[26].y],
                    [landmarks[28].x, landmarks[28].y]
                )
                landmarks_row.extend([l_elbow_angle, r_elbow_angle, l_knee_angle, r_knee_angle])
            except:
                landmarks_row.extend([0.0, 0.0, 0.0, 0.0])

        return image_bgr, landmarks_row
