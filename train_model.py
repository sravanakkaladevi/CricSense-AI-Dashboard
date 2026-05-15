import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Define the shots we want to recognize
SHOTS = ['Straight Drive', 'Pull Shot', 'Cover Drive', 'Leg Glance', 'No Shot']

def create_mock_model():
    """Creates a basic model so the UI works for the demo."""
    print("Creating a mock AI model with 52 features (12 points * 4 + 4 angles)...")
    
    # 52 features: 12 important points * 4 (x,y,z,v) + 4 angles
    X = np.random.rand(len(SHOTS) * 50, 52)
    y = []
    for shot in SHOTS:
        y.extend([shot] * 50)
    
    model = RandomForestClassifier(n_estimators=100)
    model.fit(X, y)
    
    # Save the model
    os.makedirs('models', exist_ok=True)
    model_path = 'models/cricket_shot_rf_model.pkl'
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    
    print(f"DONE: Compatible model saved at {model_path}")
    print("Your dashboard will now show predictions in real-time!")

if __name__ == "__main__":
    create_mock_model()
