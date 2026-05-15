import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os
from utils.logger import setup_logger

logger = setup_logger("train_model")

def train(csv_path="datasets/landmarks_dataset.csv", model_output="models/cricket_shot_rf_model.pkl"):
    logger.info("Starting model training process...")
    
    if not os.path.exists(csv_path):
        logger.error(f"Dataset not found at {csv_path}. Please run dataset_builder.py first.")
        return
        
    df = pd.read_csv(csv_path)
    
    X = df.drop('label', axis=1)
    y = df['label']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info(f"Training RandomForestClassifier on {len(X_train)} samples...")
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    
    logger.info("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    logger.info(f"Accuracy: {accuracy * 100:.2f}%")
    logger.info("\n" + classification_report(y_test, y_pred))
    
    os.makedirs(os.path.dirname(model_output), exist_ok=True)
    joblib.dump(model, model_output)
    logger.info(f"Model saved to {model_output}")

if __name__ == "__main__":
    train()
