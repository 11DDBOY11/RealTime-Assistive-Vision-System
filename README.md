# 👁️ RealTime-Assistive-Vision-System

> **An AI-Powered Real-Time Spatial Navigation, Facial Recognition, and Voice Assistant for visually impaired individuals.**

---

## 📌 Overview

The **Real-Time Assistive Vision System** acts as a wearable visual companion for blind and visually impaired individuals. By capturing live video feeds from a wearable camera/phone, the system processes environmental hazards using **YOLOv8 + ByteTrack**, identifies known individuals via **Facial Recognition**, reads printed text via **Moondream VLM**, and converts visual awareness into instant, non-blocking **audio navigation warnings**.

```
                   ┌─────────────────────────┐
                   │    IP Camera / Phone    │
                   └────────────┬────────────┘
                                │ (Live Stream)
                                ▼
 ┌───────────────────────────────────────────────────────────────────┐
 │                     Laptop Vision Node                            │
 │  • YOLOv8 + ByteTrack Hazard Tracking                             │
 │  • Threaded Facial Recognition Engine                             │
 │  • Spatial Calculation (Left / Ahead / Right + Distance Score)    │
 │  • Moondream VLM (Scene Description & Smart OCR)                 │
 └─────────────┬───────────────────────────────────────▲─────────────┘
               │                                       │
               │ MQTT Topic:                           │ MQTT Topic:
               │ "assistive/spatial_data"              │ "assistive/vqa_command"
               │ "assistive/direct_speech"             │ "assistive/set_target"
               ▼                                       │
 ┌───────────────────────────┐           ┌─────────────┴─────────────┐
 │       PC Brain Node       │           │    Voice Command Node     │
 │  • Deduplicated Speech    │           │  • Vosk Offline ASR       │
 │  • Isolated TTS Process   │           │  • Intent Keyword Engine  │
 │  • Sub-500ms Audio Alert  │           │  • Real-time Microphone   │
 └───────────────────────────┘           └───────────────────────────┘
```

---

## ✨ Key Features

- **⚡ Sub-500ms Obstacle Warning System**: Detects nearby hazards (people, chairs, tables, vehicles, doors) and delivers instant spatial direction alerts (e.g., *"Warning! Person very close directly ahead"*).
- **😎 Personalized Facial Recognition**: Recognizes registered friends and family members from a face database and speaks their names directly instead of generic object terms (e.g., *"Darshan Dashyal (friend) on your right"*).
- **📄 Smart Document Reader (VLM OCR)**: Detects printed text on documents, medicine labels, or signs. Automatically informs the user if a paper is blank (*"I cannot see any text. The paper appears blank"*) or reads the full text out loud word-for-word.
- **🎙️ Natural Offline Voice Commands**: Uses Vosk offline speech recognition to process natural voice intents without needing an internet connection.
- **🎯 Visual Target Navigation**: Tracks specific targets specified by the user (e.g., *"where is my chair"*) and provides real-time servoing guidance (*"turn left"*, *"walk forward"*, *"target reached"*).
- **🔊 Non-Blocking Audio Pipeline**: Uses process-isolated Text-to-Speech (TTS) with smart deduplication and cooldowns to eliminate audio lag and prevent repetitive speech spam.

---

## 🛠️ Technology Stack

| Domain | Technology / Library |
|---|---|
| **Core Language** | Python 3.11 |
| **Object Detection & Tracking** | YOLOv8 (`yolo26n.pt`), ByteTrack, OpenCV |
| **Face Recognition** | `face_recognition` (dlib), NumPy |
| **Vision-Language Model (VQA & OCR)** | Moondream VLM via local [Ollama](https://ollama.com/) |
| **Offline Speech Recognition** | Vosk ASR (`vosk-model-small-en-us-0.15`), SoundDevice |
| **Text-to-Speech (TTS)** | `pyttsx3` (Windows SAPI5) in isolated `multiprocessing` processes |
| **Inter-Module Messaging** | Eclipse Mosquitto (MQTT Protocol, `paho-mqtt`) |

---

## 📁 Repository Structure

```
RealTime-Assistive-Vision-System/
├── laptop_node/
│   ├── laptop_prototype.py    # Main vision pipeline: YOLO, Face Rec, VQA, MQTT
│   ├── pc_brain.py            # Audio coordinator & deduplicated TTS engine
│   ├── voice_command.py        # Vosk offline microphone listener & intent parser
│   ├── register_face.py        # Helper utility to enroll new faces into database
│   ├── known_faces.json        # Encoded facial embeddings database
│   └── yolo26n.pt             # Pre-trained YOLO neural network model
├── pi_node/
│   └── pi_edge.py              # Lightweight edge vision script for Raspberry Pi
├── .gitignore                 # Pre-configured Git exclusion rules
├── requirements_laptop_full.txt# Full exact Python dependencies list
└── README.md                  # Project documentation
```

---

## 🚀 Quick Start & Installation

### Prerequisites

1. **Python 3.11+** installed on your system.
2. **Eclipse Mosquitto MQTT Broker** installed and running on port `1883`.
   - Download from: [mosquitto.org](https://mosquitto.org/download/)
3. **Ollama** installed with required vision models pulled:
   ```bash
   ollama pull moondream
   ollama pull gemma:2b
   ```

---

### Step 1: Clone Repository & Create Virtual Environment

```powershell
git clone https://github.com/11DDBOY11/RealTime-Assistive-Vision-System.git
cd RealTime-Assistive-Vision-System

# Create and activate virtual environment
python -m venv venv
.\venv\Scripts\activate
```

### Step 2: Install Python Dependencies

```powershell
pip install -r requirements_laptop_full.txt
```

---

## 🏃 Running the System

Start the 3 core nodes in separate terminal windows (in the following order):

### Terminal 1: Core Brain & Speech Node
```powershell
python laptop_node\pc_brain.py
```
*Listens to MQTT spatial telemetry and coordinates non-blocking speech warnings.*

### Terminal 2: Offline Voice Command Listener
```powershell
python laptop_node\voice_command.py
```
*Listens to your microphone for natural commands like "where is the chair" or "describe the scene".*

### Terminal 3: Main Vision & Detection Node
```powershell
python laptop_node\laptop_prototype.py
```
*Connects to your camera stream, runs YOLOv8 tracking, performs face identification, and broadcasts telemetry.*

---

## 🗣️ Voice Command Reference

| Spoken Command | Action | Output |
|---|---|---|
| *"where is the [object]"* | Target Navigation Mode | Tracks target and speaks step-by-step direction |
| *"find a [chair / person / door]"* | Target Navigation Mode | Searches camera field of view for specified item |
| *"describe the scene"* / *"what do you see"* | VQA Mode | Moondream describes the surrounding environment |
| *"read this"* / *"read the sign"* | Smart OCR Reader | Detects text; informs if paper is blank or reads content |
| *"stop"* / *"cancel"* | Cancel Navigation | Disables active tracking mode |

---

## 👤 Registering New Faces

To add a new person to the facial recognition memory:

```powershell
python laptop_node\register_face.py --image path/to/photo.jpg --name "John Doe" --relation "Brother"
```

---

## ⚡ Performance Benchmarks

| Pipeline Stage | Latency |
|---|---|
| **YOLOv8 Detection + Tracking** | ~30ms / frame |
| **Critical Hazard Validation** | 2 consecutive frames (~60ms) |
| **MQTT Payload Delivery** | Sub-5ms |
| **Instant Audio Warning Trigger** | < 50ms |
| **End-to-End Emergency Alert** | **~150ms - 450ms total** |

---

## 📄 License

Distributed under the MIT License. See `LICENSE` for details.
