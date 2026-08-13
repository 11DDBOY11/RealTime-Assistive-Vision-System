# Project Setup & Execution Guide

This document outlines exactly how to install, configure, and run your Assistive Vision System step-by-step.

The system is divided into two parts: the **Laptop Node** (which handles the Heavy AI models, text-to-speech, and offline voice recognition) and the **Raspberry Pi Node** (which handles the camera feed and edge processing).

---

## Part 1: System-Level Dependencies

Before installing Python packages, you must install the core background services on your laptop.

### 1. Install Eclipse Mosquitto (MQTT Broker)
This acts as the "post office" that allows your scripts to talk to each other instantly.
- **Windows/Mac/Linux:** Download from [mosquitto.org/download](https://mosquitto.org/download/).
- **Explanation:** `paho.mqtt` in your python scripts connects to this local server on port 1883 to pass messages between the vision system and the brain. Ensure the Mosquitto service is running in the background.

### 2. Install Ollama (Local LLM Server)
This powers your local text generation (Gemma) and vision generation (Moondream).
- **Download:** Get the installer from [ollama.com](https://ollama.com/).
- **Pull Models:** Once installed, open a terminal and run the following commands to download the required AI models:
  ```bash
  ollama pull gemma:2b
  ollama pull moondream
  ```
- **Explanation:** `gemma:2b` is used by `pc_brain.py` to condense raw spatial data into an 8-word safety warning. `moondream` is used by `laptop_prototype.py` when you ask it to "describe the scene".

---

## Part 2: Python Dependencies

It is highly recommended to use a virtual environment (`venv`) to prevent package conflicts.

### Laptop Node Setup
Open a terminal in the `laptop_node` folder and run:
```bash
pip install -r requirements_laptop.txt
```
*(Note: Because of `voice_command.py`, you also need to install the audio libraries manually if they aren't in the txt file:)*
```bash
pip install vosk sounddevice
```

### Raspberry Pi Node Setup
If you are deploying to a Raspberry Pi, open a terminal in the `pi_node` folder on the Pi and run:
```bash
pip install -r requirements_pi.txt
```
*(Note: The Pi also requires `pygame` to play the emergency `warning_beep.wav`)*

---

## Part 3: Running the System

You must start the scripts in a specific order so that the network listeners are ready before data starts flowing.

### Step 1: Start the PC Brain
Open a terminal in `laptop_node` and run:
```bash
python pc_brain.py
```
- **What this does:** It connects to the Mosquitto broker and waits. Whenever it receives spatial data, it asks Ollama to generate a warning, then uses `pyttsx3` to speak it out loud. It also listens for direct VQA answers to speak.

### Step 2: Start the Voice Command Node
Open a second terminal in `laptop_node` and run:
```bash
python voice_command.py
```
- **What this does:** It activates your microphone using `vosk` offline speech recognition. It listens for wake words like "find a chair" (sets a navigation target) or "describe scene" (triggers the vision model). 

### Step 3: Start the Vision Node
Finally, you start the camera feed. 

**If testing locally on the laptop:**
Open a third terminal in `laptop_node` and run:
```bash
python laptop_prototype.py
```

**If running on the Raspberry Pi:**
Open a terminal on the Pi in `pi_node` and run:
```bash
python pi_edge.py
```
*(Make sure to edit line 20 in `pi_edge.py` to replace `"YOUR_LAPTOP_IP_HERE"` with your laptop's actual local IPv4 address so it can find the Mosquitto broker!)*

- **What this does:** It captures the camera feed, runs the YOLO object detection model (using ByteTrack), filters objects based on danger scores, and publishes the telemetry via MQTT. If a VQA command is triggered, it temporarily grabs a frame and asks Ollama to describe it.
