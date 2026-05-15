# pyrefly: ignore [missing-import]
import cv2
from utils.logger import setup_logger

logger = setup_logger("camera_stream")

class CameraStream:
    def __init__(self, src=0):
        self.src = src
        self.cap = None

    def start(self):
        self.cap = cv2.VideoCapture(self.src)
        if not self.cap.isOpened():
            logger.error(f"Failed to open camera source: {self.src}")
            return False
        return True

    def read_frame(self):
        if self.cap is None or not self.cap.isOpened():
            return False, None
        return self.cap.read()

    def stop(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
