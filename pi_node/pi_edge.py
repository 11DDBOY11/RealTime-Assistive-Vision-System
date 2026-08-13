import time
import json
import cv2
import paho.mqtt.client as mqtt
from ultralytics import YOLO
import pygame

# 1. Initialize local low-latency audio engine for safety alarms
pygame.mixer.init()
try:
    hazard_sound = pygame.mixer.Sound("warning_beep.wav")
except Exception:
    print("CRITICAL: 'warning_beep.wav' missing. Local alarm fallback disabled.")
    hazard_sound = None

# 2. Load our optimized OpenVINO edge model folder
model = YOLO("yolo26n_openvino_model/")

# 3. Connect to the Laptop's MQTT broker
MQTT_BROKER_IP = "192.0.0.4" # <-- Replace with your Laptop's Local IP Address
mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("Connected to MQTT Broker!")
    else:
        print(f"Failed to connect, return code {reason_code}")

def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
    print("Disconnected from MQTT Broker. Attempting to reconnect...")

mqtt_client.on_connect = on_connect
mqtt_client.on_disconnect = on_disconnect

def connect_mqtt():
    while True:
        try:
            mqtt_client.connect(MQTT_BROKER_IP, 1883, 60)
            mqtt_client.loop_start() # Start background thread for automatic reconnects
            break
        except Exception as e:
            print(f"Waiting for MQTT Broker at {MQTT_BROKER_IP}... Error: {e}")
            time.sleep(3)

connect_mqtt()

def main_vision_loop():
    # Initialize the camera stream
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    last_broadcast_time = 0
    last_beep_time = 0

    # Temporal smoothing variables
    class_history = {}
    REQUIRED_FRAMES = 3

    print("Camera active. Processing tracking metrics...")

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        # Stream=True allows continuous generator processing to save Pi RAM
        results = model(frame, verbose=False, stream=True)

        for result in results:
            detected_items = []
            immediate_hazard_detected = False
            boxes = result.boxes
            current_frame_objects = {}

            for box in boxes:
                coords = box.xyxy.tolist()[0]
                conf = box.conf.item()
                label = model.names[int(box.cls.item())]

                if conf < 0.45: # Ignore low-confidence anomalies
                    continue

                # Calculate horizontal coordinate center
                x_center = (coords[0] + coords[2]) / 2
                if x_center < (w / 3):
                    position = "on your left"
                elif x_center < (2 * w / 3):
                    position = "directly ahead"
                else:
                    position = "on your right"

                # Calculate vertical bounding box height percentage
                box_height = coords[3] - coords[1]
                height_ratio = box_height / h
                proximity = "very close" if height_ratio > 0.45 else "ahead"

                # Store for current frame
                current_frame_objects[label] = {"item": label, "prox": proximity, "pos": position}

            # Temporal Smoothing Logic
            for label, details in current_frame_objects.items():
                class_history[label] = class_history.get(label, 0) + 1
                if class_history[label] >= REQUIRED_FRAMES:
                    # Calculate Danger Score for sorting
                    prox_score = 2 if details["prox"] == "very close" else 1
                    pos_score = 2 if details["pos"] == "directly ahead" else 1
                    details["score"] = prox_score + pos_score

                    detected_items.append(details)
                    class_history[label] = REQUIRED_FRAMES # Cap the history
                    
                    # Trip safety alarm if valid object blocks the path immediately ahead
                    if details["prox"] == "very close" and details["pos"] == "directly ahead":
                        immediate_hazard_detected = True

            # Decrease counter for objects that disappeared
            for label in list(class_history.keys()):
                if label not in current_frame_objects:
                    class_history[label] -= 1
                    if class_history[label] <= 0:
                        del class_history[label]

            # SUB-10ms LOCAL OVERRIDE ALARM
            if immediate_hazard_detected and hazard_sound:
                current_time = time.time()
                # Rate-limit audio playback to prevent crashing the sound card driver
                if current_time - last_beep_time > 0.4:
                    hazard_sound.play()
                    print("⚠️ EMERGENCY OVERRIDE TRIPPED: Object directly ahead!")
                    last_beep_time = current_time

            # THROTTLE TEXT DATA TELEMETRY TO GEMMA
            # Send standard scene summaries to the laptop only every 1.5 seconds
            current_time = time.time()
            if detected_items and (current_time - last_broadcast_time > 1.5):
                # Sort by danger score descending and keep top 3
                detected_items = sorted(detected_items, key=lambda x: x["score"], reverse=True)[:3]
                # Remove score before sending to save bandwidth
                for item in detected_items:
                    del item["score"]

                payload = json.dumps({"obstacles": detected_items})
                try:
                    mqtt_client.publish("assistive/spatial_data", payload)
                except Exception:
                    pass # Ignore if not connected to avoid crashing the vision loop
                last_broadcast_time = current_time

    cap.release()

if __name__ == "__main__":
    main_vision_loop()
