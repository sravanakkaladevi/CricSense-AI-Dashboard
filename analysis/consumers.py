import json
import base64
import cv2
import numpy as np
from channels.generic.websocket import AsyncWebsocketConsumer

# Global state
mobile_connections = 0
mobile_frame_buffer = None

class AnalysisConsumer(AsyncWebsocketConsumer):
    async def connect(self):
        await self.accept()
        await self.channel_layer.group_add("analysis", self.channel_name)

    async def disconnect(self, close_code):
        global mobile_connections
        await self.channel_layer.group_discard("analysis", self.channel_name)
        
        if hasattr(self, 'is_mobile') and self.is_mobile:
            mobile_connections = max(0, mobile_connections - 1)
            if mobile_connections == 0:
                await self.channel_layer.group_send("analysis", {
                    "type": "send_update", 
                    "message": {"type": "mobile_status", "connected": False}
                })

    async def receive(self, text_data):
        global mobile_frame_buffer, mobile_connections
        data = json.loads(text_data)
        
        # Init mobile client
        if data.get('type') == 'mobile_init':
            self.is_mobile = True
            mobile_connections += 1
            await self.channel_layer.group_send("analysis", {
                "type": "send_update", 
                "message": {"type": "mobile_status", "connected": True}
            })
            return

        # End analysis signal
        if data.get('type') == 'end_analysis':
            await self.channel_layer.group_send("analysis", {
                "type": "send_update",
                "message": {"type": "end_signal"}
            })
            return

        # Receive frame
        if 'image' in data:
            try:
                img_data = data['image']
                img_bytes = base64.b64decode(img_data.split(',')[1])
                np_arr = np.frombuffer(img_bytes, np.uint8)
                frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
                if frame is not None:
                    mobile_frame_buffer = frame
            except Exception as e:
                print(f"Error decoding mobile frame: {e}")

    async def send_update(self, event):
        await self.send(text_data=json.dumps(event['message']))
