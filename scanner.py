import cv2
import os
import time
import folium
from datetime import datetime
from deepface import DeepFace

CAMERA_ID = "CAM-01-MOBILE-UNIT"
KNOWN_FACES_DIR = "known_faces"
OUTPUT_MAP = "outputs/tracking_map.html"

# Default starting view before browser GPS locks on
DEFAULT_LAT = 30.7398
DEFAULT_LON = 76.7827

def generate_tactical_map(person_name, cam_id):
    """Generates a satellite map that uses real-time HTML5 Browser/Device GPS."""
    tactical_map = folium.Map(
        location=[DEFAULT_LAT, DEFAULT_LON],
        zoom_start=18,
        tiles="Esri.WorldImagery"
    )
    
    # Full Esri Labels URL (split cleanly so formatting never breaks it)
    labels_url = (
        "https://arcgisonline.com"
        "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}"
    )
    folium.TileLayer(
        tiles=labels_url,
        attr="Esri Labels",
        overlay=True
    ).add_to(tactical_map)
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Injects real-time HTML5 GPS tracking directly in the browser
    live_gps_script = f"""
    <script>
        setTimeout(function() {{
            window.location.reload();
        }}, 20000);

        document.addEventListener("DOMContentLoaded", function() {{
            if (navigator.geolocation) {{
                navigator.geolocation.watchPosition(function(pos) {{
                    var realLat = pos.coords.latitude;
                    var realLon = pos.coords.longitude;
                    var acc = Math.round(pos.coords.accuracy);
                    
                    for (var key in window) {{
                        if (key.startsWith("map_")) {{
                            var mapObj = window[key];
                            mapObj.setView([realLat, realLon], 18);
                            
                            var popupHtml = (
                                "<div style='font-family: monospace; font-size: 12px;'>" +
                                "<b style='color: #d9534f;'>LIVE TARGET:</b> {person_name}<br>" +
                                "<b>CAMERA:</b> {cam_id}<br>" +
                                "<b>EXACT GPS:</b> " + realLat.toFixed(5) + ", " + realLon.toFixed(5) + "<br>" +
                                "<b>ACCURACY:</b> ±" + acc + "m<br>" +
                                "<b>LAST SEEN:</b> {timestamp}" +
                                "</div>"
                            );

                            if (window.liveMarker) {{
                                window.liveMarker.setLatLng([realLat, realLon]);
                                window.liveMarker.setPopupContent(popupHtml);
                                window.liveCircle.setLatLng([realLat, realLon]);
                                window.liveCircle.setRadius(acc);
                            }} else {{
                                window.liveCircle = L.circle([realLat, realLon], {{
                                    radius: acc,
                                    color: '#ff2a2a',
                                    fillColor: '#ff2a2a',
                                    fillOpacity: 0.25
                                }}).addTo(mapObj);

                                window.liveMarker = L.marker([realLat, realLon]).addTo(mapObj)
                                    .bindPopup(popupHtml)
                                    .openPopup();
                            }}
                        }}
                    }}
                }}, function(err) {{
                    alert("Location Access Blocked: Please enable Location in Windows Settings and click 'Allow' in your browser.");
                }}, {{ enableHighAccuracy: true, maximumAge: 0 }});
            }} else {{
                alert("Geolocation is not supported by this browser.");
            }}
        }});
    </script>
    """
    tactical_map.get_root().html.add_child(folium.Element(live_gps_script))
    
    tactical_map.save(OUTPUT_MAP)
    print(f"[MAP SAVED] Live GPS tracking active for {person_name} at {timestamp}")

def start_scanner():
    generate_tactical_map("STANDBY - SCANNING", CAMERA_ID)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Could not open webcam.")
        return

    print(f"[{CAMERA_ID}] Live Scanner Active. Press 'q' to quit.")
    frame_count = 0
    detected_name = "Scanning..."
    last_map_update = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % 30 == 0:
            try:
                results = DeepFace.find(
                    img_path=frame,
                    db_path=KNOWN_FACES_DIR,
                    model_name="Facenet512",
                    threshold=0.45,
                    enforce_detection=False,
                    silent=True
                )
                
                if len(results) > 0 and not results[0].empty:
                    matched_path = results[0].iloc[0]['identity']
                    detected_name = os.path.splitext(os.path.basename(matched_path))[0]
                    
                    if time.time() - last_map_update > 20:
                        generate_tactical_map(detected_name, CAMERA_ID)
                        last_map_update = time.time()
                else:
                    detected_name = "Unknown Subject"
            except Exception as e:
                print(f"[DEBUG] {e}")

        color = (0, 255, 0) if detected_name not in ["Scanning...", "Unknown Subject"] else (0, 0, 255)
        cv2.putText(frame, f"UNIT: {CAMERA_ID} | LIVE GPS ENABLED", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(frame, f"TARGET: {detected_name}", (10, 65), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.imshow("Private Overwatch - Live GPS Tracking", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    start_scanner()
