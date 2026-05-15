# CricSense AI - Advanced Cricket Shot Analytics

CricSense AI is a real-time cricket shot classification system designed for high-performance analysis using Computer Vision and Machine Learning. It utilizes a mobile-as-a-sensor architecture to stream video data to a centralized dashboard for neural processing.

## 🚀 Features
- **Remote Sync**: Scan a QR code to use your mobile camera as a wireless sensor.
- **Pose Estimation**: Real-time human skeleton tracking using MediaPipe.
- **Shot Classification**: Neural-based classification of shots (Cover Drive, Pull Shot, Cut Shot, Defensive Shot).
- **Glassmorphic Dashboard**: Premium dark-mode UI with live FPS and system logs.
- **Responsive Design**: Optimized for 15-inch laptops and modern browsers.

## 🛠️ Technology Stack
- **Backend**: Django, Channels (WebSockets)
- **Vision**: OpenCV, MediaPipe (Tasks API)
- **ML Engine**: Scikit-Learn (RandomForest)
- **Frontend**: Vanilla JS, Glassmorphism CSS

## 📦 Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/YOUR_USERNAME/CricSense-AI-Dashboard.git
   cd CricSense-AI-Dashboard
   ```

2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the server**:
   ```bash
   python manage.py runserver 0.0.0.0:8000
   ```

4. **Access the Dashboard**:
   Open `http://localhost:8000` on your laptop and scan the QR code with your mobile.

## 📜 Project Structure
- `analysis/`: Core Django application and WebSocket consumers.
- `utils/`: AI processing modules (Pose detection, Shot classification).
- `static/`: Modern UI assets and styling.
- `templates/`: HTML structure for dashboard and mobile node.

## 🎓 Credit
Developed as part of an MCA Project for Advanced AI Analytics.
