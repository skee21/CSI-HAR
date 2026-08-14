# Wi-Fi CSI Activity Recognition (Fall Detection)

This project leverages the **Channel State Information (CSI)** extracted from standard Wi-Fi signals using an ESP32 microcontroller to recognize human activities in real-time. Specifically, it distinguishes between an **Empty Room**, a person **Walking**, and an emergency **Fall** using advanced Digital Signal Processing (DSP) and a lightweight Convolutional Neural Network (CNN).

For a detailed, chronological breakdown of how this project was engineered across multiple phases (including all challenges faced and solutions implemented), see the detailed [Progress Log](file:///home/skee/esp/csi_processing/progress.md).

---

## 📖 The Basics: What is CSI?

Whenever a Wi-Fi device transmits a packet, the electromagnetic waves bounce off walls, furniture, and people before reaching the receiver. This phenomenon is known as **multipath fading**.

The **Channel State Information (CSI)** is a mathematical matrix that describes exactly how the Wi-Fi signal was distorted by the physical environment between the transmitter and the receiver. By extracting this CSI data from the Wi-Fi chip (at high frequencies like 100 Hz), we can analyze the micro-distortions caused by the human body moving through the RF field. 

Since different activities (like walking or falling) create uniquely shaped distortions in the CSI data over time, we can train Neural Networks to classify these activities without using any cameras or wearable devices. This enables passive, privacy-preserving monitoring.

---

## 🛠️ System Architecture

The project pipeline is divided into several core components, transitioning from raw physical RF signals all the way to a PyQt5 Real-Time Inference Dashboard.

### 1. Hardware & Firmware (Data Collection)
- **Hardware:** Two ESP32-WROOM-32 microcontrollers.
- **Transmitter (TX):** Runs custom ESP-NOW firmware designed to aggressively blast management frames at ~100 Hz, bypassing standard Wi-Fi collision avoidance (CSMA/CA) to penetrate congested 2.4 GHz spectrums.
- **Receiver (RX):** Runs custom firmware in promiscuous mode. It intercepts the broadcast ESP-NOW packets, extracts the CSI subcarriers using the internal ESP-IDF CSI callback, and streams them over UART (at 460800 baud) to the host computer using a dedicated FreeRTOS queue to prevent bottlenecking.

*(Detailed in [Phase 1 & Phase 7 of the Progress Log](file:///home/skee/esp/csi_processing/progress.md#phase-1-csi-data-collection--labeling-completed))*

### 2. Digital Signal Processing (DSP) Pipeline
Raw CSI is notoriously noisy. To extract usable motion signatures, the data is passed through a strict DSP pipeline (`CSIDenoisePipeline`):
1. **Hampel Filter (Median Absolute Deviation):** Strips out impulse noise spikes caused by packet corruption.
2. **Time Interpolation:** Resamples the jittery, non-uniform serial data to a strict 100 Hz grid using linear interpolation.
3. **Butterworth Low-Pass Filter (5 Hz Cutoff):** Isolates the 0.1-5 Hz frequency band corresponding to human motion, discarding high-frequency static.
4. **Principal Component Analysis (PCA):** Reduces the 64 raw subcarriers down to 5 principal components that capture the maximum variance.

*(Detailed in [Phase 2 of the Progress Log](file:///home/skee/esp/csi_processing/progress.md#phase-2-digital-signal-processing-dsp--cleansing-completed))*

### 3. Spatial-Temporal Feature Engineering
To allow our CNN to classify time-series data effectively, the 1D PCA streams are transformed into 2D images called **Recurrence Plots (RP)**. 
- A 2.0-second sliding window of data is converted into a 64x64 Euclidean distance matrix. 
- Walking produces repetitive checkerboard patterns, while a Fall produces a sharp, unique cross-shaped burst. 

*(Detailed in [Phase 3 of the Progress Log](file:///home/skee/esp/csi_processing/progress.md#phase-3-spatial-temporal-feature-engineering-completed))*

### 4. Lightweight Deep Learning (CNN)
The 64x64 Recurrence Plots are fed into `CSIActivityCNN`, a custom ultra-lightweight Convolutional Neural Network.
- **Parameters:** ~32,000 (suitable for edge deployment).
- **Classes:** Empty, Walking, Falling.
- **Handling Imbalance:** The "Falling" class is a rare event. We used a `WeightedRandomSampler` and weighted CrossEntropy loss during training to force the model to prioritize high Recall (>92%) for falls.

*(Detailed in [Phase 4 of the Progress Log](file:///home/skee/esp/csi_processing/progress.md#phase-4-lightweight-deep-learning-architecture-completed))*

### 5. Real-Time Inference & Transfer Learning
The main application is `live_inference.py`, a multi-threaded PyQt5 GUI that unifies the pipeline.
- **Domain Shift Resolution:** Moving the ESP32 to a new room completely changes the RF geometry, which usually breaks pre-trained RF models. To solve this, the application features a **Dynamic Calibration** boot sequence.
- **On-Device Fine-Tuning:** The application records 10 seconds of the new room's Empty and Walking baseline data, merges it with historical Falling data, and uses GPU acceleration to perform 25 epochs of Transfer Learning *in seconds* before launching inference.
- **Debouncing:** AI predictions are smoothed via a 5-step rolling majority vote to prevent flickering.

*(Detailed in [Phase 5 & Phase 6 of the Progress Log](file:///home/skee/esp/csi_processing/progress.md#phase-5-real-time-inference-engine-completed))*

---

## 🚀 How to Run the System

### 1. Hardware Setup
1. Flash the ESP-NOW Transmitter firmware (`firmware_espnow/tx/`) to your first ESP32.
2. Flash the ESP-NOW Receiver firmware (`firmware_espnow/rx/`) to your second ESP32.
3. Connect the Receiver (RX) to your host computer. Ensure the serial port matches `SERIAL_PORT_RX` in the code (e.g., `/dev/ttyUSB1`).
4. Place the TX and RX nodes on opposite sides of the room you wish to monitor. Power on the TX node.

### 2. Software Setup
Ensure you have the Python dependencies installed:
```bash
python -m venv .venv
source .venv/bin/activate
pip install PyQt5 matplotlib numpy scipy scikit-learn torch opencv-python-headless
```

### 3. Launching Live Inference
Run the primary dashboard:
```bash
python live_inference.py
```
Upon launching, the UI will present a mandatory Calibration Sequence. Follow the on-screen prompts:
1. **Empty Room Calibration:** Leave the room. The system will record the ambient RF baseline.
2. **Walking Calibration:** Walk naturally around the room. The system will record the dynamic RF variance.
3. The system will briefly freeze as it triggers the GPU to fine-tune the CNN weights to your specific room's geometry.
4. **Live Inference:** The dashboard will appear, plotting live CSI heatmaps, PCA curves, and real-time AI predictions.

### 4. Headless Mode & Logging
For edge deployment or remote monitoring, run the system without the GUI:
```bash
python live_inference.py --headless
```
- This executes the identical calibration, transfer learning, and inference pipelines entirely within the terminal.
- **Logging:** Whether in GUI or Headless mode, every session automatically logs precise JSON metadata (hardware events, state transitions, model predictions) to the `logs/` directory for full observability and auditing.

---
*For a detailed chronological log of the engineering hurdles solved—such as defeating 2.4 GHz Wi-Fi spectrum congestion and isolating high-frequency hardware interrupts—please read the full [Progress Log](file:///home/skee/esp/csi_processing/progress.md).*
