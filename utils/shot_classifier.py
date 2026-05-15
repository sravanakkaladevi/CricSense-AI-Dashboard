import joblib
import os
import numpy as np
from utils.logger import setup_logger

logger = setup_logger("shot_classifier")

class ShotClassifier:
    def __init__(self, model_path="models/cricket_shot_rf_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.classes = ['Cover Drive', 'Pull Shot', 'Cut Shot', 'Defensive Shot']
        self.load_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                logger.info(f"Model loaded successfully from {self.model_path}")
            except Exception as e:
                logger.error(f"Error loading model: {e}")
        else:
            logger.warning(f"Model not found at {self.model_path}. Please train the model first.")

    def predict(self, landmarks_row):
        """
        Predict the cricket shot given a row of extracted landmarks and angles.
        Returns: tuple(predicted_class_name, confidence_percentage)
        """
        if self.model is None or not landmarks_row:
            return "Waiting for pose...", 0.0

        try:
            # Reshape for single prediction
            X = np.array(landmarks_row).reshape(1, -1)
            
            # Get prediction probabilities
            probas = self.model.predict_proba(X)[0]
            
            # Get max probability and corresponding class index
            max_idx = np.argmax(probas)
            confidence = probas[max_idx] * 100.0
            
            # We assume the model was trained with string labels or we map back.
            prediction = self.model.predict(X)[0]
            
            return str(prediction), float(confidence)
            
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return "Unknown", 0.0
