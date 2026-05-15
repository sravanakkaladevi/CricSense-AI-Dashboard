import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# pyrefly: ignore [missing-import]
import cv2
import csv
import glob
from utils.pose_detector import PoseDetector
from utils.logger import setup_logger

logger = setup_logger("dataset_builder")

def build_dataset(dataset_dir="datasets/videos", output_csv="datasets/landmarks_dataset.csv", max_frames_per_video=30):
    """
    Reads videos from dataset_dir, extracts frames, detects pose, and writes to CSV.
    Assumes dataset_dir has subfolders named after the classes.
    """
    logger.info("Starting dataset building process...")
    
    detector = PoseDetector()
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)
    
    if not os.path.exists(dataset_dir):
        logger.warning(f"Dataset directory {dataset_dir} does not exist. Create it and add class folders with videos.")
        return

    classes = [d for d in os.listdir(dataset_dir) if os.path.isdir(os.path.join(dataset_dir, d))]
    logger.info(f"Found classes: {classes}")
    
    if not classes:
        logger.warning(f"No class directories found in {dataset_dir}. Please add folders like 'Cover Drive', 'Pull Shot'.")
        return
    
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        header_written = False
        
        for class_name in classes:
            class_dir = os.path.join(dataset_dir, class_name)
            videos = glob.glob(os.path.join(class_dir, "*.mp4")) + glob.glob(os.path.join(class_dir, "*.avi"))
            
            for video_path in videos:
                logger.info(f"Processing video: {video_path}")
                cap = cv2.VideoCapture(video_path)
                frame_count = 0
                
                while cap.isOpened() and frame_count < max_frames_per_video:
                    success, frame = cap.read()
                    if not success:
                        break
                        
                    _, landmarks = detector.process_frame(frame)
                    
                    if landmarks:
                        if not header_written:
                            header = [f"f_{i}" for i in range(len(landmarks))] + ["label"]
                            writer.writerow(header)
                            header_written = True
                            
                        row = landmarks + [class_name]
                        writer.writerow(row)
                        frame_count += 1
                        
                cap.release()
                
    logger.info(f"Dataset building complete. Saved to {output_csv}")

if __name__ == "__main__":
    build_dataset()
