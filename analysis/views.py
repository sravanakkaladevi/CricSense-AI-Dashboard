import os
import cv2
import socket
import qrcode
import time
import base64
import logging
import numpy as np
import asyncio
from django.shortcuts import render
from django.http import StreamingHttpResponse, JsonResponse, FileResponse
from django.views.decorators.csrf import csrf_exempt
from asgiref.sync import sync_to_async
from channels.layers import get_channel_layer
from utils.pose_detector import PoseDetector
from utils.shot_classifier import ShotClassifier
from . import consumers

# Configure logging
logger = logging.getLogger(__name__)

class AnalysisEngine:
    def __init__(self):
        self.pose_detector = PoseDetector()
        self.shot_classifier = ShotClassifier()
        self.camera = None
        self.is_detecting = False
        self.use_mobile_camera = True # Default to Mobile Only
        self.last_time = time.time()
        self.fps = 0

    def get_camera(self):
        # Webcam disabled as per user request to focus on mobile
        return None

    def release_camera(self):
        if self.camera is not None:
            self.camera.release()
            self.camera = None

engine = AnalysisEngine()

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
PORT = 8000 
MOBILE_URL = f"http://{LOCAL_IP}:{PORT}/mobile"

def index(request):
    return render(request, 'index.html', {'mobile_url': MOBILE_URL})

def mobile(request):
    return render(request, 'mobile.html')

def qr_code(request):
    img_path = os.path.join("static", "assets", "qr_code.png")
    qr = qrcode.QRCode(version=1, box_size=10, border=5)
    qr.add_data(MOBILE_URL)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    img.save(img_path)
    return FileResponse(open(img_path, 'rb'), content_type='image/png')

async def gen_frames():
    channel_layer = get_channel_layer()
    
    while True:
        frame = None
        if engine.use_mobile_camera:
            # Strictly mobile
            if consumers.mobile_frame_buffer is not None:
                frame = consumers.mobile_frame_buffer.copy()
        else:
            # Strictly webcam
            cam = await sync_to_async(engine.get_camera)()
            if cam is not None:
                success, cam_frame = await sync_to_async(cam.read)()
                if success:
                    frame = cam_frame
                else:
                    # If webcam fails, release it
                    engine.release_camera()

        if frame is None:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "WAITING FOR SOURCE...", (150, 240), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 210, 255), 2)
            ret, buffer = await sync_to_async(cv2.imencode)('.jpg', frame)
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            await asyncio.sleep(0.1)
            continue

        if engine.is_detecting:
            try:
                # Add status text to frame
                cv2.putText(frame, "ANALYSIS ACTIVE", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                frame, landmarks = await sync_to_async(engine.pose_detector.process_frame)(frame)
                if landmarks:
                    prediction, confidence = await sync_to_async(engine.shot_classifier.predict)(landmarks)
                    if channel_layer:
                        await channel_layer.group_send(
                            "analysis",
                            {
                                "type": "send_update",
                                "message": {
                                    "type": "prediction_update",
                                    "shot": prediction,
                                    "confidence": confidence,
                                    "detected": True
                                }
                            }
                        )
                else:
                    if channel_layer:
                        await channel_layer.group_send(
                            "analysis",
                            {
                                "type": "send_update",
                                "message": {
                                    "type": "prediction_update",
                                    "shot": "NO HUMAN DETECTED",
                                    "confidence": 0,
                                    "detected": False
                                }
                            }
                        )
            except Exception as e:
                logger.error(f"Detection error: {e}")
        else:
            cv2.putText(frame, "SYSTEM STANDBY", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            # Send standby message so UI doesn't look dead
            if channel_layer:
                await channel_layer.group_send(
                    "analysis",
                    {
                        "type": "send_update",
                        "message": {
                            "type": "prediction_update",
                            "shot": "SYSTEM STANDBY",
                            "confidence": 0,
                            "detected": False
                        }
                    }
                )



        # FPS Calc and sync reporting
        curr = time.time()
        time_diff = curr - engine.last_time
        if time_diff > 0:
            engine.fps = 1.0 / time_diff
        engine.last_time = curr
        
        # Only send FPS updates occasionally to save bandwidth
        if int(curr) % 2 == 0: 
            if channel_layer:
                await channel_layer.group_send(
                    "analysis", {"type": "send_update", "message": {"type": "fps_update", "fps": int(engine.fps)}}
                )


        ret, buffer = await sync_to_async(cv2.imencode)('.jpg', frame)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        await asyncio.sleep(0.03) # Cap at ~30 FPS to save resources


def video_feed(request):
    return StreamingHttpResponse(gen_frames(), content_type='multipart/x-mixed-replace; boundary=frame')

@csrf_exempt
def toggle_detection(request):
    if request.method == 'POST':
        import json
        try:
            data = json.loads(request.body)
            if data.get('force_off'):
                engine.is_detecting = False
            else:
                engine.is_detecting = not engine.is_detecting
        except:
            engine.is_detecting = not engine.is_detecting
            
        return JsonResponse({"status": "success", "is_detecting": engine.is_detecting})


@csrf_exempt
def toggle_camera(request):
    if request.method == 'POST':
        import json
        data = json.loads(request.body)
        engine.use_mobile_camera = data.get('use_mobile', False)
        
        if engine.use_mobile_camera:
            logger.info("Switching to MOBILE: Releasing webcam.")
            engine.release_camera()
        else:
            logger.info("Switching to WEBCAM.")
            
        return JsonResponse({"status": "success", "use_mobile": engine.use_mobile_camera})
