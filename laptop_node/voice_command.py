import os
import sys
import json
import queue
import paho.mqtt.client as mqtt
import sounddevice as sd
from vosk import Model, KaldiRecognizer

try: sys.stdout.reconfigure(encoding='utf-8')
except: pass

MQTT_BROKER  = "localhost"
MQTT_PORT    = 1883
VQA_TOPIC    = "assistive/vqa_command"
TARGET_TOPIC = "assistive/set_target"

MODEL_PATH = os.path.join(os.path.dirname(__file__), "vosk-model-small-en-us-0.15")

mqtt_client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

def on_connect(client, userdata, flags, reason_code, properties):
    if reason_code == 0:
        print("[Voice] Connected to MQTT Broker!")

# ─── Intent Detection ──────────────────────────────────────────────────────────
#
# Instead of matching full phrases (fragile), we match individual keyword sets.
# This handles mishearing and natural speech variation automatically.
#
# Rule: if ANY word from SET_A appears AND ANY word from SET_B appears → intent matches

INTENTS = {

    # ── DESCRIBE SCENE ─────────────────────────────────────────────────────────
    # Triggers: any question word + any scene/spatial word
    # Examples: "what do you see", "what is in front", "what is in the front",
    #           "describe the scene", "what is around me", "what is ahead",
    #           "is anyone there", "am i safe", "tell me what is there",
    #           "what's happening", "help me", "what is to my left"
    "describe": {
        "require_any": [
            # Set A: question / trigger words
            {"what", "describe", "scene", "tell", "explain", "help",
             "safe", "anyone", "someone", "see", "vision", "look"},
            # Set B: spatial / scene words (or standalone triggers)
            {"front", "ahead", "around", "left", "right", "behind",
             "there", "here", "scene", "see", "happening", "safe",
             "describe", "vision", "environment", "area", "place"}
        ]
    },

    # ── READ TEXT ──────────────────────────────────────────────────────────────
    # Triggers: read-related words
    # Examples: "read this", "read the sign", "what does it say",
    #           "read the text", "what is written"
    "read": {
        "require_any": [
            {"read", "say", "written", "text", "sign", "word", "letter",
             "board", "notice", "label", "number", "write"},
            {"this", "that", "there", "here", "it", "the", "say",
             "read", "written", "text", "sign"}
        ]
    },

    # ── STOP NAVIGATION ────────────────────────────────────────────────────────
    # Examples: "stop", "cancel", "never mind", "abort", "quit"
    "stop": {
        "any_of": {"stop", "cancel", "abort", "quit", "nevermind",
                   "never", "enough", "back", "return"}
    },

    # ── NAVIGATE / FIND OBJECT ─────────────────────────────────────────────────
    # Examples: "where is the person", "find a chair", "go to the door",
    #           "locate the bottle", "take me to the table",
    #           "is there a chair", "navigate to the exit"
    "navigate": {
        "any_of": {"where", "find", "locate", "go", "take", "navigate",
                   "search", "look", "lead", "guide", "bring"}
    },
}

# Words to strip when extracting the target object from a navigate command
FILLER_WORDS = {
    "where", "is", "the", "a", "an", "my", "find", "locate", "go",
    "to", "are", "there", "in", "that", "this", "some", "any",
    "navigate", "lead", "guide", "take", "me", "bring", "search",
    "look", "for", "i", "want", "please", "can", "you"
}

# Known YOLO object names for better extraction
KNOWN_OBJECTS = {
    "person", "chair", "table", "dining table", "sofa", "couch",
    "bed", "bottle", "cup", "door", "window", "laptop", "phone",
    "mobile", "book", "bag", "backpack", "car", "bus", "bicycle",
    "motorcycle", "dog", "cat", "stairs", "step", "wall", "pillar",
    "bench", "desk", "monitor", "keyboard", "mouse", "tv", "television",
    "refrigerator", "sink", "toilet", "potted plant", "clock", "exit",
    "box", "suitcase", "umbrella"
}

def detect_intent(text):
    words = set(text.lower().split())

    # Check stop first (highest priority)
    if "stop" in INTENTS and words & INTENTS["stop"]["any_of"]:
        return "stop"

    # Check read
    ri = INTENTS["read"]
    if words & ri["require_any"][0] and words & ri["require_any"][1]:
        return "read"

    # Check describe
    di = INTENTS["describe"]
    if words & di["require_any"][0] and words & di["require_any"][1]:
        return "describe"

    # Check navigate
    ni = INTENTS["navigate"]
    if words & ni["any_of"]:
        return "navigate"

    return None

def extract_target(text):
    """Extract the target object from a navigate phrase."""
    words = text.lower().split()

    # First: check if any known object name appears in the text
    for obj in KNOWN_OBJECTS:
        if obj in text:
            return obj

    # Fallback: remove filler words, whatever remains is the target
    remaining = [w for w in words if w not in FILLER_WORDS]
    return " ".join(remaining) if remaining else None

def handle_command(text):
    intent = detect_intent(text)

    if intent == "describe":
        print("[Voice] Intent: DESCRIBE → asking Moondream to describe scene")
        mqtt_client.publish(VQA_TOPIC, json.dumps({"command": "describe"}))

    elif intent == "read":
        print("[Voice] Intent: READ → asking Moondream to read text")
        mqtt_client.publish(VQA_TOPIC, json.dumps({"command": "VQA_READ"}))

    elif intent == "stop":
        print("[Voice] Intent: STOP → cancelling navigation")
        mqtt_client.publish(TARGET_TOPIC, json.dumps({"target": "NONE"}))

    elif intent == "navigate":
        target = extract_target(text)
        if target:
            print(f"[Voice] Intent: NAVIGATE → finding '{target}'")
            mqtt_client.publish(TARGET_TOPIC, json.dumps({"target": target}))
        else:
            # Can't extract object — describe scene instead
            print("[Voice] Intent: NAVIGATE (no object found) → describing scene")
            mqtt_client.publish(VQA_TOPIC, json.dumps({"command": "describe"}))

    else:
        print(f"[Voice] No intent matched for: '{text}'")

# ─── Main Voice Loop ───────────────────────────────────────────────────────────
def start_voice_node():
    print("[Voice] Starting...")

    try:
        mqtt_client.on_connect = on_connect
        mqtt_client.connect(MQTT_BROKER, MQTT_PORT, 60)
        mqtt_client.loop_start()
    except Exception as e:
        print(f"[Voice] MQTT error: {e}")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"[Voice] Vosk model not found at: {MODEL_PATH}")
        return

    print("[Voice] Loading speech recognition model...")
    model = Model(MODEL_PATH)
    recognizer = KaldiRecognizer(model, 16000)

    audio_q = queue.Queue()
    def audio_callback(indata, frames, t, status):
        if status:
            print(status, file=sys.stderr)
        audio_q.put(bytes(indata))

    print("[Voice] Ready. Speak naturally — examples:")
    print("  'where is the person / chair / door'")
    print("  'find a chair'")
    print("  'what is in front / ahead / to my left'")
    print("  'describe the scene / what do you see'")
    print("  'read this / read the sign'")
    print("  'stop / cancel'")

    try:
        with sd.RawInputStream(samplerate=16000, blocksize=8000, dtype='int16',
                               channels=1, callback=audio_callback):
            while True:
                data = audio_q.get()
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get("text", "").lower().strip()
                    if text and len(text) > 2:  # Ignore single-word noise like "huh"
                        print(f"[Voice] Heard: '{text}'")
                        handle_command(text)

    except KeyboardInterrupt:
        print("[Voice] Stopping...")
    finally:
        mqtt_client.loop_stop()

if __name__ == "__main__":
    start_voice_node()
