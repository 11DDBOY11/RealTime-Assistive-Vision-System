import sys
import json
import time
import threading
import requests
import paho.mqtt.client as mqtt
import pyttsx3
import multiprocessing

# For handling Windows terminal Unicode issues
try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

# ─── TTS Worker ───────────────────────────────────────────────────────────────
def speak_worker(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 165)
    engine.say(text)
    engine.runAndWait()

current_speech_process = None
speech_lock = threading.Lock()

def play_speech(audio_script):
    global current_speech_process
    with speech_lock:
        # Kill only if we have a higher-priority override (not for same-data repeats)
        if current_speech_process and current_speech_process.is_alive():
            current_speech_process.terminate()
            current_speech_process.join(timeout=0.3)
        current_speech_process = multiprocessing.Process(target=speak_worker, args=(audio_script,))
        current_speech_process.start()

def is_speaking():
    with speech_lock:
        return current_speech_process is not None and current_speech_process.is_alive()

# ─── Smart Deduplication ──────────────────────────────────────────────────────
last_spoken_key = None
last_speech_time = 0.0

# How long to wait before repeating the SAME warning (seconds)
REPEAT_COOLDOWN_NORMAL   = 4.0   # "ahead" — repeat every 4 seconds max
REPEAT_COOLDOWN_CRITICAL = 2.5   # "very close" — repeat every 2.5 seconds

def get_scene_key(obstacles):
    """Create a short fingerprint of the current scene."""
    parts = sorted([f"{o['item']}_{o['prox']}_{o['pos']}" for o in obstacles])
    return "|".join(parts)

def is_critical(obstacles):
    """True if ANY obstacle is 'very close' directly ahead."""
    return any(o.get("prox") == "very close" for o in obstacles)

def build_warning(obstacles):
    """
    Build a clean, spoken-English warning from structured obstacle data.
    No markdown, no LLM — instant and deterministic.
    """
    # Sort: "very close" items first
    sorted_obs = sorted(obstacles, key=lambda o: 0 if o.get("prox") == "very close" else 1)
    parts = []
    for obj in sorted_obs:
        item = obj.get('item', 'object').capitalize()
        prox = obj.get('prox', 'ahead')
        pos  = obj.get('pos', 'ahead')

        if prox == "very close":
            parts.append(f"Warning! {item} very close {pos}")
        else:
            parts.append(f"{item} {pos}")

    return ". ".join(parts)

# ─── MQTT Message Handler ─────────────────────────────────────────────────────
def on_message(client, userdata, msg):
    global last_spoken_key, last_speech_time

    try:
        payload = json.loads(msg.payload.decode())

        if msg.topic == "assistive/spatial_data":
            obstacles = payload.get("obstacles", [])
            if not obstacles:
                return

            now = time.time()
            scene_key = get_scene_key(obstacles)
            critical   = is_critical(obstacles)
            cooldown   = REPEAT_COOLDOWN_CRITICAL if critical else REPEAT_COOLDOWN_NORMAL

            scene_changed   = (scene_key != last_spoken_key)
            cooldown_passed = (now - last_speech_time >= cooldown)
            currently_speaking = is_speaking()

            # Speak if:
            #   A) Scene changed AND not currently speaking (let current speech finish)
            #   B) Scene changed AND it's a critical "very close" (interrupt)
            #   C) Same scene but cooldown passed AND not speaking (periodic reminder)
            should_speak = False

            if scene_changed:
                if critical or not currently_speaking:
                    should_speak = True
            elif cooldown_passed and not currently_speaking:
                should_speak = True

            if should_speak:
                warning = build_warning(obstacles)
                print(f"[Brain] Speaking: \"{warning}\"")
                play_speech(warning)
                last_spoken_key  = scene_key
                last_speech_time = now
            else:
                reason = "same scene, still speaking" if currently_speaking else "cooldown active"
                print(f"[Brain] Skipping repeat ({reason})")

        elif msg.topic == "assistive/direct_speech":
            # VQA scene description — always play in full, no deduplication
            text = payload.get("text", "").strip()
            if text:
                print(f"[Brain] VQA: \"{text[:80]}\"")
                play_speech(text)

    except Exception as e:
        print(f"[Brain] Error: {e}")

# ─── Startup ──────────────────────────────────────────────────────────────────
def start_server():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message

    def on_connect(client, userdata, flags, reason_code, properties):
        if reason_code == 0:
            print("[Brain] Connected to MQTT Broker!")
            client.subscribe("assistive/spatial_data")
            client.subscribe("assistive/direct_speech")
        else:
            print(f"[Brain] Failed to connect: {reason_code}")

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        print("[Brain] Disconnected.")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    while True:
        try:
            client.connect("127.0.0.1", 1883, 60)
            break
        except Exception as e:
            print(f"[Brain] Waiting for Mosquitto... ({e})")
            time.sleep(3)

    print("[Brain] PC Core Brain Active. Listening for telemetry...")
    client.loop_forever()

if __name__ == "__main__":
    multiprocessing.freeze_support()
    start_server()
