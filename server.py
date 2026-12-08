import cv2
import os
import time
import asyncio
import threading
from datetime import datetime
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, StreamingResponse
from deepface import DeepFace
import uvicorn

app = FastAPI(title="Overwatch Spatial Intelligence")

CAMERA_ID = "CAM-01-EXEC-SUITE"
ROOM_NAME = "Executive Office - Floor 2"
KNOWN_FACES_DIR = "known_faces"

# Shared state across video stream and WebSockets
system_state = {
    "target": "Scanning...",
    "status": "SCANNING",
    "camera_id": CAMERA_ID,
    "room": ROOM_NAME,
    "timestamp": datetime.now().strftime("%H:%M:%S"),
    "alert": False
}

latest_frame = None
connected_clients = set()

def vision_worker():
    """Runs camera capture and facial recognition in a dedicated background thread."""
    global latest_frame, system_state
    cap = cv2.VideoCapture(0)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            time.sleep(0.1)
            continue

        # Run facial recognition every 25 frames
        if frame_count % 25 == 0:
            try:
                results = DeepFace.find(
                    img_path=frame,
                    db_path=KNOWN_FACES_DIR,
                    model_name="Facenet512",
                    threshold=0.45,
                    enforce_detection=False,
                    silent=True
                )
                now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                
                if len(results) > 0 and not results[0].empty:
                    matched_path = results[0].iloc[0]['identity']
                    name = os.path.splitext(os.path.basename(matched_path))[0]
                    system_state.update({
                        "target": name,
                        "status": "IDENTIFIED",
                        "timestamp": now_str,
                        "alert": True
                    })
                else:
                    system_state.update({
                        "target": "Unknown Subject",
                        "status": "UNVERIFIED",
                        "timestamp": now_str,
                        "alert": False
                    })
            except Exception as e:
                print(f"[VISION ERROR] {e}")

        # Draw tactical HUD overlay on video stream
        color = (0, 255, 136) if system_state["alert"] else (0, 80, 255)
        cv2.putText(frame, f"UNIT: {CAMERA_ID} | {ROOM_NAME}", (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"SUBJECT: {system_state['target']}", (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        _, buffer = cv2.imencode('.jpg', frame)
        latest_frame = buffer.tobytes()
        frame_count += 1

def generate_video_stream():
    """Yields MJPEG frames to the browser video feed."""
    while True:
        if latest_frame is not None:
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + latest_frame + b'\r\n')
        time.sleep(0.03)

@app.on_event("startup")
def start_background_tasks():
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    threading.Thread(target=vision_worker, daemon=True).start()

@app.get("/", response_class=HTMLResponse)
async def serve_dashboard():
    with open("frontend/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.get("/video_feed")
async def video_feed():
    return StreamingResponse(generate_video_stream(), media_type="multipart/x-mixed-replace; boundary=frame")

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    connected_clients.add(websocket)
    try:
        while True:
            await websocket.send_json(system_state)
            await asyncio.sleep(1)
    except WebSocketDisconnect:
        connected_clients.remove(websocket)

if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
