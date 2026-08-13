import cv2
import json
import time
import paho.mqtt.client as mqtt
from ultralytics import YOLO
import threading
import requests
import base64
import os
import numpy as np

# --- FACE RECOGNITION SETUP ---
try:
    import face_recognition
    FACE_REC_ENABLED = True
except ImportError:
    FACE_REC_ENABLED = False
    print(" face_recognition library not found. Facial recognition will be disabled.")

# Change 5: Use absolute paths so script works from any launch directory
_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_FILE = os.path.join(_DIR, "known_faces.json")

def load_known_faces():
    if os.path.exists(FACES_FILE):
        with open(FACES_FILE, 'r') as f:
            db = json.load(f)
            encodings = []
            names = []
            for pid, data in db.items():
                encodings.append(np.array(data['encoding']))
                names.append(f"{data['name']} ({data['relation']})")
            print(f"Loaded {len(names)} known faces from database.")
            return encodings, names
    return [], []

known_face_encodings, known_face_names = load_known_faces()
# We will cache the identified faces by their YOLO track_id so we don't recalculate embeddings every frame!
identity_cache = {}
# Change 3: Lock to protect identity_cache from concurrent thread access
_face_rec_lock = threading.Lock()

class VideoStreamThread:
    """Runs the camera stream on a background thread to eliminate network latency."""
    def __init__(self, src):
        self.stream = cv2.VideoCapture(src)
        self.stream.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.ret, self.frame = self.stream.read()
        self.stopped = False

        # Start the background thread
        threading.Thread(target=self.update, daemon=True).start()

    def update(self):
        # Constantly pull the newest frame in the background
        while not self.stopped:
            if not self.stream.isOpened():
                self.stopped = True
            else:
                self.ret, self.frame = self.stream.read()
            time.sleep(0.01) # Tiny sleep to prevent CPU overload

    def read(self):
        # Return the most recent frame instantly
        return self.ret, self.frame

    def stop(self):
        self.stopped = True
        self.stream.release()

    def isOpened(self):
        return self.stream.isOpened()

    def release(self):
        self.stop()

MQTT_BROKER_IP = "127.0.0.1" 
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2) 

TARGET_OBJECT = None
TRIGGER_VQA_COMMAND = None

def process_vqa(frame, command):
    print(f"\n[VQA] Processing {command} with Moondream...")
    try:
        # Encode frame to base64
        _, buffer = cv2.imencode('.jpg', frame)
        img_str = base64.b64encode(buffer).decode('utf-8')

        if command == "VQA_READ":
            # Step 1: First ask if there IS any text at all
            check_prompt = (
                "Look very carefully at this image. "
                "Is there any text, writing, letters, words, numbers, or printed content visible? "
                "Answer with only YES or NO."
            )
            check_response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "moondream",
                    "prompt": check_prompt,
                    "stream": False,
                    "images": [img_str],
                    "options": {"temperature": 0.1}
                },
                timeout=10.0
            )
            if check_response.status_code == 200:
                check_text = check_response.json().get("response", "").strip().lower()
                print(f"[VQA] Text presence check: '{check_text}'")

                # Step 2a: No text found — tell the user immediately
                if "no" in check_text and "yes" not in check_text:
                    speech = "I cannot see any text. The paper or surface appears blank."
                    print(f"[VQA] Result: {speech}")
                    mqtt_client.publish("assistive/direct_speech", json.dumps({"text": speech}), qos=0)
                    return

                # Step 2b: Text found — read it out word for word
                read_prompt = (
                    "Read all the text visible in this image exactly as it appears, "
                    "word for word. Do not describe the image. Only output the text you can read."
                )
                read_response = requests.post(
                    "http://localhost:11434/api/generate",
                    json={
                        "model": "moondream",
                        "prompt": read_prompt,
                        "stream": False,
                        "images": [img_str],
                        "options": {"temperature": 0.1}
                    },
                    timeout=12.0
                )
                if read_response.status_code == 200:
                    read_text = read_response.json().get("response", "").strip()
                    if read_text:
                        speech = f"The text reads: {read_text}"
                        print(f"[VQA] Text found: '{read_text}'")
                        mqtt_client.publish("assistive/direct_speech", json.dumps({"text": speech}), qos=0)
                    else:
                        speech = "I could see something but could not read the text clearly."
                        mqtt_client.publish("assistive/direct_speech", json.dumps({"text": speech}), qos=0)

        else:
            # Standard scene description
            response = requests.post(
                "http://localhost:11434/api/generate",
                json={
                    "model": "moondream",
                    "prompt": "Describe this scene accurately and concisely for a blind person.",
                    "stream": False,
                    "images": [img_str]
                },
                timeout=10.0
            )
            if response.status_code == 200:
                text = response.json().get("response", "").strip()
                print(f"[VQA] Scene description: {text}")
                mqtt_client.publish("assistive/direct_speech", json.dumps({"text": text}), qos=0)
            else:
                print(f"[VQA] API Error: {response.status_code}")

    except Exception as e:
        print(f"[VQA] Error: {e}")
        # Fallback so the user always hears something
        mqtt_client.publish("assistive/direct_speech",
                            json.dumps({"text": "Sorry, I could not process the image right now."}), qos=0)

def on_message(client, userdata, msg):
    global TARGET_OBJECT
    global TRIGGER_VQA_COMMAND
    if msg.topic == "assistive/set_target":
        try:
            payload = json.loads(msg.payload.decode())
            target = payload.get("target")
            if target == "NONE":
                TARGET_OBJECT = None
                print("\n[VOICE] Target tracking disabled.")
            elif target:
                TARGET_OBJECT = target
                print(f"\n[VOICE] New Target Received: {TARGET_OBJECT}")
        except Exception as e:
            print(f"Error parsing target: {e}")
    elif msg.topic == "assistive/vqa_command":
        try:
            payload = json.loads(msg.payload.decode())
            command = payload.get("command")
            if command:
                TRIGGER_VQA_COMMAND = command
                print(f"\n[VOICE] VQA Command Triggered: {command}")
        except Exception as e:
            print(f"Error parsing VQA command: {e}")

mqtt_client.on_message = on_message
mqtt_client.connect(MQTT_BROKER_IP, 1883, 60)
mqtt_client.subscribe("assistive/set_target")
mqtt_client.subscribe("assistive/vqa_command")
mqtt_client.loop_start()

# Load our optimized YOLO model — Change 5: absolute path
model = YOLO(os.path.join(_DIR, "yolo26n.pt"))

def test_ip_vision_loop():
    IP_CAMERA_URL = "http://10.105.185.64:8080/video" 
    cap = VideoStreamThread(IP_CAMERA_URL)

    last_broadcast_time = 0
    frame_counter = 0 
    
    class_history = {}
    REQUIRED_FRAMES_NORMAL   = 3  # "ahead" objects — stable detection
    REQUIRED_FRAMES_CRITICAL = 2  # "very close" — faster critical warnings (Change 2)
    
    target_history_count = 0
    last_valid_target_info = None

    PROXIMITY_THRESHOLDS = {
        "large": 0.60, 
        "medium": 0.40, 
        "small": 0.20 
    }
    
    LARGE_IDS = [0, 2, 5, 7, 57, 60]
    MEDIUM_IDS = [1, 3, 56]
    SMALL_IDS = [24, 26, 39, 63]

    TARGET_HAZARDS = LARGE_IDS + MEDIUM_IDS + SMALL_IDS

    global TARGET_OBJECT
    global TRIGGER_VQA_COMMAND
    target_class_id = None
    last_known_target = None

    print("Network Camera active. Scanning environment with strict filters and performance mode...") 

    untracked_counter = 0

    while cap.isOpened():
        ret, frame = cap.read() 
        if not ret:
            print("Failed to grab frame. Check your IP stream URL.")
            break

        if TRIGGER_VQA_COMMAND:
            threading.Thread(target=process_vqa, args=(frame.copy(), TRIGGER_VQA_COMMAND), daemon=True).start()
            TRIGGER_VQA_COMMAND = None

        frame_counter += 1
        if frame_counter % 3 != 0:
            continue

        global TARGET_OBJECT
        if TARGET_OBJECT != last_known_target:
            last_known_target = TARGET_OBJECT
            target_class_id = None
            if TARGET_OBJECT:
                for class_id, class_name in model.names.items():
                    if class_name == TARGET_OBJECT:
                        target_class_id = class_id
                        break
                
                if target_class_id is not None:
                    print(f"Target Mode Active: Seeking '{TARGET_OBJECT}' (Class ID {target_class_id})")
                    if target_class_id not in TARGET_HAZARDS:
                        TARGET_HAZARDS.append(target_class_id)
                else:
                    print(f"Warning: Target '{TARGET_OBJECT}' not found in model classes. Reverting to normal mode.")
                    TARGET_OBJECT = None
                    last_known_target = None

        h, w, _ = frame.shape

        # Change 4: Resize frame to 640x480 before YOLO — 30-50% faster on large streams
        yolo_frame = cv2.resize(frame, (640, 480)) if (w > 640 or h > 480) else frame
        yolo_h, yolo_w = yolo_frame.shape[:2]
        # Scale factor to map YOLO coords back to original frame for display
        scale_x = w / yolo_w
        scale_y = h / yolo_h

        results = model.track(
            yolo_frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=0.45,
            classes=TARGET_HAZARDS,
            verbose=False,
            stream=True
        )
        
        current_frame_objects = {}
        target_in_frame = None
        
        # Cleanup identity cache occasionally to prevent memory leak
        if frame_counter % 300 == 0:
            identity_cache.clear()

        for result in results:
            boxes = result.boxes
            for box in boxes:
                coords_raw = box.xyxy.tolist()[0]
                # Scale YOLO coordinates back to original frame size for display
                coords = [
                    coords_raw[0] * scale_x, coords_raw[1] * scale_y,
                    coords_raw[2] * scale_x, coords_raw[3] * scale_y
                ]
                cls_id = int(box.cls.item())
                label = model.names[cls_id]

                if box.id is not None:
                    track_id = int(box.id.item())
                    object_key = f"{label}_{track_id}"
                else:
                    track_id = None
                    untracked_counter = (untracked_counter + 1) % 1000
                    object_key = f"{label}_untracked_{untracked_counter}"

                # --- FACE RECOGNITION INJECTION (Change 3: runs in background thread) ---
                if cls_id == 0 and FACE_REC_ENABLED and len(known_face_encodings) > 0:
                    with _face_rec_lock:
                        cached = identity_cache.get(track_id)
                    if cached:
                        label = cached
                    elif track_id is not None:
                        # Fire off recognition in a background thread — main loop never waits
                        def _recognize(tid, crop, coords_copy):
                            try:
                                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                                if rgb.shape[0] > 300:
                                    rgb = cv2.resize(rgb, (0, 0), fx=0.5, fy=0.5)
                                locs = face_recognition.face_locations(rgb, model="hog")
                                if locs:
                                    encs = face_recognition.face_encodings(rgb, locs)
                                    for enc in encs:
                                        dists = face_recognition.face_distance(known_face_encodings, enc)
                                        idx = np.argmin(dists)
                                        if dists[idx] < 0.55:
                                            name = known_face_names[idx]
                                            with _face_rec_lock:
                                                identity_cache[tid] = name
                                            print(f"[Face] Identified: {name}")
                                            return
                                with _face_rec_lock:
                                    identity_cache[tid] = "person"  # no match
                            except Exception:
                                pass

                        x1, y1, x2, y2 = max(0,int(coords[0])), max(0,int(coords[1])), min(w,int(coords[2])), min(h,int(coords[3]))
                        crop = frame[y1:y2, x1:x2]
                        if crop.size > 0:
                            threading.Thread(target=_recognize, args=(track_id, crop.copy(), coords), daemon=True).start()
                        # Mark as pending so we don't spawn duplicate threads
                        with _face_rec_lock:
                            identity_cache[track_id] = "person"
                
                # Update object_key if label changed due to face recognition
                if label != "person" and cls_id == 0:
                    object_key = f"{label}_{track_id}"

                # Spatial Grid logic[cite: 1]
                x_center = (coords[0] + coords[2]) / 2 #[cite: 1]
                if x_center < (w / 3): #[cite: 1]
                    position = "on your left" #[cite: 1]
                elif x_center < (2 * w / 3): #[cite: 1]
                    position = "directly ahead" #[cite: 1]
                else:
                    position = "on your right" #[cite: 1]

                # Class-Specific Proximity Metric
                box_height = coords[3] - coords[1] #[cite: 1]
                height_ratio = box_height / h #[cite: 1]
                
                if cls_id in LARGE_IDS:
                    threshold = PROXIMITY_THRESHOLDS["large"]
                elif cls_id in SMALL_IDS:
                    threshold = PROXIMITY_THRESHOLDS["small"]
                else:
                    threshold = PROXIMITY_THRESHOLDS["medium"]

                proximity = "very close" if height_ratio > threshold else "ahead"

                # Danger Priority Score
                score = 0
                if proximity == "very close":
                    score += 10
                else:
                    score += 5
                
                if position == "directly ahead":
                    score += 5
                else:
                    score += 2

                if TARGET_OBJECT and cls_id == target_class_id:
                    # Target-specific logic (Visual Servoing)
                    if height_ratio > 0.60: # Target takes up most of screen
                        nav_command = "target reached"
                    elif position == "on your left":
                        nav_command = "turn left"
                    elif position == "on your right":
                        nav_command = "turn right"
                    else:
                        nav_command = "walk forward"
                    
                    target_in_frame = {
                        "target": TARGET_OBJECT,
                        "command": nav_command,
                        "status": "reached" if nav_command == "target reached" else "seeking"
                    }
                    
                    # Visual debugging for target (Blue box)
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (255, 0, 0), 3)
                    cv2.putText(frame, f"TARGET: {nav_command.upper()}", (int(coords[0]), int(coords[1]) - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                else:
                    # Normal Hazard Logic
                    # Save the latest position and proximity using the unique object key
                    current_frame_objects[object_key] = {
                        "item": label, 
                        "prox": proximity, 
                        "pos": position,
                        "score": score
                    }
    
                    # Visual debugging on laptop screen (Green box)
                    cv2.rectangle(frame, (int(coords[0]), int(coords[1])), (int(coords[2]), int(coords[3])), (0, 255, 0), 2)
                    cv2.putText(frame, f"{object_key} {proximity} ({score})", (int(coords[0]), int(coords[1]) - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

        # 4. TEMPORAL SMOOTHING LOGIC (Glitch Prevention)
        valid_detected_items = []
        
        # Smooth the target commands
        if target_in_frame:
            target_history_count = min(REQUIRED_FRAMES, target_history_count + 1)
            last_valid_target_info = target_in_frame
        else:
            target_history_count -= 1
            if target_history_count <= 0:
                target_history_count = 0
                last_valid_target_info = None
        
        # Increase the counter for objects seen in this current frame
        # Change 2: critical "very close" objects only need 2 frames; normal need 3
        for obj_key, details in current_frame_objects.items():
            class_history[obj_key] = class_history.get(obj_key, 0) + 1
            required = REQUIRED_FRAMES_CRITICAL if details.get("prox") == "very close" else REQUIRED_FRAMES_NORMAL
            if class_history[obj_key] >= required:
                valid_detected_items.append(details)
                class_history[obj_key] = required  # cap at threshold

        # Decrease the counter for objects that disappeared from this frame
        for obj_key in list(class_history.keys()):
            if obj_key not in current_frame_objects:
                class_history[obj_key] -= 1
                # If it hasn't been seen in a while, completely wipe it from memory
                if class_history[obj_key] <= 0:
                    del class_history[obj_key]

        # 5. PUBLISH VALIDATED DATA TO MQTT
        current_time = time.time()

        # Change 1: Critical "very close" scenes broadcast immediately (0s cooldown)
        #           Normal "ahead" scenes broadcast every 0.5s (was 1.5s)
        is_critical_scene = any(o.get("prox") == "very close" for o in valid_detected_items)
        broadcast_cooldown = 0.0 if is_critical_scene else 0.5

        has_data = bool(valid_detected_items) or (TARGET_OBJECT is not None)
        if has_data and (current_time - last_broadcast_time > broadcast_cooldown):
            payload_dict = {}

            # Add navigation commands if Target Mode is active
            if TARGET_OBJECT:
                if target_history_count >= REQUIRED_FRAMES and last_valid_target_info:
                    payload_dict["navigation"] = last_valid_target_info
                else:
                    payload_dict["navigation"] = {
                        "target": TARGET_OBJECT,
                        "command": "scanning",
                        "status": "scanning"
                    }

            # Add obstacles if any
            if valid_detected_items:
                # Sort by danger score (descending) and take top 2
                sorted_items = sorted(valid_detected_items, key=lambda x: x["score"], reverse=True)
                top_hazards = sorted_items[:2]
                
                # Remove the internal 'score' key before sending payload
                for hazard in top_hazards:
                    hazard.pop("score", None)

                payload_dict["obstacles"] = top_hazards
            else:
                if TARGET_OBJECT:
                    payload_dict["obstacles"] = []

            if "obstacles" in payload_dict or "navigation" in payload_dict:
                payload = json.dumps(payload_dict) #[cite: 1]
                
                # Publish with QoS=0 for maximum speed
                mqtt_client.publish("assistive/spatial_data", payload, qos=0) 
                last_broadcast_time = current_time #[cite: 1]
                
                # Print the validated payload to the terminal so you can verify the smoothing worked
                print(f"Validated Payload Sent: {payload}")

        cv2.imshow('IP Webcam Prototype', frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release() #[cite: 1]
    cv2.destroyAllWindows()

if __name__ == "__main__":
    test_ip_vision_loop()