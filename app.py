import eventlet
eventlet.monkey_patch()
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO
import cv2
import base64
import time
import socket
import qrcode
import os
import numpy as np
from utils.pose_detector import PoseDetector
from utils.shot_classifier import ShotClassifier
from utils.logger import setup_logger

app = Flask(__name__)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='eventlet')
logger = setup_logger("flask_app")

# Global components
pose_detector = PoseDetector()
shot_classifier = ShotClassifier()
camera = None
is_detecting = False
fps = 0
last_time = time.time()
mobile_frame_buffer = None
use_mobile_camera = False

def get_local_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(('10.255.255.255', 1))
        IP = s.getsockname()[0]
    except Exception:
        IP = '127.0.0.1'
    finally:
        s.close()
    return IP

LOCAL_IP = get_local_ip()
PORT = 5001
MOBILE_URL = f"http://{LOCAL_IP}:{PORT}/mobile"

@app.route('/qr_code')
def qr_code():
    img_path = os.path.join("static", "assets", "qr_code.png")
    # Always regenerate QR
    qr = qrcode.QRCode(version=1, box_size=10, border=5)
    qr.add_data(MOBILE_URL)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    img.save(img_path)
    
    from flask import send_file
    return send_file(img_path, mimetype='image/png')

@app.route('/')
def index():
    return render_template('index.html', mobile_url=MOBILE_URL)

@app.route('/mobile')
def mobile():
    return render_template('mobile.html')

def gen_frames():
    global camera, is_detecting, fps, last_time, mobile_frame_buffer, use_mobile_camera
    
    if camera is None and not use_mobile_camera:
        camera = cv2.VideoCapture(0) 
        
    while True:
        frame = None
        if use_mobile_camera and mobile_frame_buffer is not None:
            frame = mobile_frame_buffer.copy()
        elif not use_mobile_camera and camera is not None:
            success, cam_frame = camera.read()
            if success:
                frame = cam_frame
        
        if frame is None:
            time.sleep(0.05)
            continue

        if is_detecting:
            try:
                frame, landmarks = pose_detector.process_frame(frame)
                if landmarks:
                    prediction, confidence = shot_classifier.predict(landmarks)
                    socketio.emit('prediction_update', {
                        'shot': prediction,
                        'confidence': confidence
                    })
            except Exception as e:
                logger.error(f"Error in pose detection: {e}")

        current_time = time.time()
        fps = 1 / (current_time - last_time) if current_time > last_time else 0
        last_time = current_time
        socketio.emit('fps_update', {'fps': int(fps)})

        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/toggle_detection', methods=['POST'])
def toggle_detection():
    global is_detecting
    is_detecting = not is_detecting
    logger.info(f"Detection toggled: {is_detecting}")
    return jsonify({"status": "success", "is_detecting": is_detecting})

@app.route('/api/toggle_camera', methods=['POST'])
def toggle_camera():
    global use_mobile_camera, camera
    data = request.json
    use_mobile_camera = data.get('use_mobile', False)
    logger.info(f"Camera source toggled. Use mobile: {use_mobile_camera}")
    if not use_mobile_camera and camera is None:
        camera = cv2.VideoCapture(0)
    return jsonify({"status": "success", "use_mobile": use_mobile_camera})

@socketio.on('mobile_frame')
def handle_mobile_frame(data):
    global mobile_frame_buffer
    try:
        img_data = data['image']
        img_bytes = base64.b64decode(img_data.split(',')[1])
        np_arr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is not None:
            mobile_frame_buffer = frame
    except Exception as e:
        logger.error(f"Error decoding mobile frame: {e}")

if __name__ == '__main__':
    logger.info(f"Starting server on http://{LOCAL_IP}:{PORT}")
    socketio.run(app, host='0.0.0.0', port=PORT, debug=False)
