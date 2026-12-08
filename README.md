# Overwatch // On-Premise Spatial & Biometric Intelligence

A privacy-first, real-time facial recognition and geospatial tracking dashboard built with **FastAPI**, **OpenCV**, **DeepFace**, and **WebSockets**.

## Key Features
- **100% On-Premise Inference:** Runs facial embeddings (`Facenet512`) locally with zero cloud API dependencies.
- **Real-Time WebSocket Telemetry:** Pushes instant detection alerts, room-zone assignments, and audit logs to a unified dark-mode dashboard.
- **Live Geospatial Tracking:** Integrates HTML5 device geolocation with high-resolution satellite map layers.

## Setup & Installation
1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: .\venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Add reference face images (e.g., `Employee_Name.jpg`) inside the `known_faces/` directory.
4. Start the Command Center server:
   ```bash
   python server.py
   ```
5. Open `http://127.0.0.1:8000` in your browser.
