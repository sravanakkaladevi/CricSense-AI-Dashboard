import os
import cv2
import pickle
import numpy as np
import mediapipe as mp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(static_image_mode=True, min_detection_confidence=0.5)

def extract_landmarks(image_path):
    """Extracts landmarks from a single image."""
    image = cv2.imread(image_path)
    if image is None:
        return None
    
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = pose.process(image_rgb)
    
    if results.pose_landmarks:
        landmarks = []
        for lm in results.pose_landmarks.landmark:
            landmarks.extend([lm.x, lm.y, lm.z, lm.visibility])
        return landmarks
    return None

def train_on_dataset(dataset_path):
    """Iterates through a folder of shots and trains the model."""
    X = []
    y = []
    
    print(f"Starting training on dataset at: {dataset_path}")
    
    # Expecting folders like: /dataset/Straight_Drive/img1.jpg
    for label in os.listdir(dataset_path):
        label_path = os.path.join(dataset_path, label)
        if not os.path.isdir(label_path):
            continue
            
        print(f"Processing action: {label}...")
        count = 0
        for img_name in os.listdir(label_path):
            if count >= 100: break # Limit to 100 per action for speed
            
            img_path = os.path.join(label_path, img_name)
            landmarks = extract_landmarks(img_path)
            
            if landmarks:
                X.append(landmarks)
                y.append(label)
                count += 1
        
        print(f"Finished {label}: {count} images processed.")

    if not X:
        print("Error: No landmarks could be extracted. Check your image paths!")
        return

    print("Training the Random Forest model...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
    
    clf = RandomForestClassifier(n_estimators=100)
    clf.fit(X_train, y_train)
    
    score = clf.score(X_test, y_test)
    print(f"Model Accuracy: {score * 100:.2f}%")
    
    # Save the real model
    os.makedirs('models', exist_ok=True)
    with open('models/cricket_shot_rf_model.pkl', 'wb') as f:
        pickle.dump(clf, f)
    
    print("✅ Real Model Saved successfully at models/cricket_shot_rf_model.pkl")

if __name__ == "__main__":
    # YOU CAN CHANGE THIS PATH to your Kaggle download path
    DATA_PATH = input("Enter the path to your Kaggle dataset folder: ")
    if os.path.exists(DATA_PATH):
        train_on_dataset(DATA_PATH)
    else:
        print("Invalid Path!")
