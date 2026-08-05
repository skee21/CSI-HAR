import sys
import time
import serial
import io
from pathlib import Path
from collections import deque
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QTextEdit, QPushButton,
                             QSplitter, QProgressBar)
from PyQt5.QtCore import QThread, pyqtSignal, QTimer, Qt
from PyQt5.QtGui import QFont, QColor, QPalette, QTextCursor

import matplotlib
matplotlib.use('Qt5Agg')
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt

# Import custom modules
from dsp_pipeline import CSIDenoisePipeline
from feature_engineering import RecurrencePlotTransformer
from model import CSIActivityCNN

# Global Configuration
SERIAL_PORT_RX = '/dev/ttyUSB1'
SERIAL_PORT_TX = '/dev/ttyUSB0'
BAUD_RATE = 460800
NUM_SUBCARRIERS = 64
WINDOW_SECONDS = 2.0
STRIDE_SECONDS = 0.25
INFERENCE_INTERVAL_MS = 100
DEBOUNCE_BUFFER_SIZE = 5

LABEL_NAMES = ['EMPTY', 'WALKING', 'FALLING']
COLORS = {
    'EMPTY': '#4CAF50',    # Material Green
    'WALKING': '#FF9800',  # Material Orange
    'FALLING': '#F44336'   # Material Red
}

# State Machine
STATE_INIT_EMPTY = 0
STATE_RECORD_EMPTY = 1
STATE_INIT_WALK = 2
STATE_RECORD_WALK = 3
STATE_RETRAIN = 4
STATE_INFERENCE = 5


def parse_csi(csi_line: str):
    try:
        array_str = csi_line.split("[")[1].split("]")[0]
        raw = np.array(
            [int(x) for x in array_str.split() if x], dtype=np.float32
        )
        if len(raw) < 2:
            return None
        imaginary = raw[0::2]
        real = raw[1::2]
        return np.sqrt(imaginary ** 2 + real ** 2)
    except (IndexError, ValueError):
        return None


class SerialReaderThread(QThread):
    new_data = pyqtSignal(float, np.ndarray)
    log_message = pyqtSignal(str)

    def __init__(self, rx_port, tx_port, baud, parent=None):
        super().__init__(parent)
        self.rx_port = rx_port
        self.tx_port = tx_port
        self.baud = baud
        self.running = False
        self.ser = None

    def _log(self, msg):
        self.log_message.emit(msg)

    def run(self):
        try:
            self.ser = serial.Serial(self.rx_port, self.baud, timeout=1.0)
            self.ser.dtr = False
            self.ser.rts = False
            self._log(f"[SERIAL] Opened RX {self.rx_port} (AP booting ~2s)...")
            
            time.sleep(2.0)
            self.ser.reset_input_buffer()
            
            if self.tx_port:
                try:
                    self._log(f"[SERIAL] Resetting TX on {self.tx_port}...")
                    tx = serial.Serial(self.tx_port, self.baud, timeout=0)
                    tx.dtr = False
                    tx.rts = False
                    time.sleep(1.5)
                    tx.close()
                    self._log("[SERIAL] TX reset done, waiting for connection...")
                    time.sleep(1.0)
                except serial.SerialException as exc:
                    self._log(f"[SERIAL] TX port warning (non-fatal): {exc}")
            
            self.ser.reset_input_buffer()
            self.running = True
            self._log("[SERIAL] Listening for CSI data...")
            csi_count = 0

            while self.running:
                line = self.ser.readline().decode('utf-8', errors='ignore').strip()
                if line.startswith("CSI_DATA"):
                    amps = parse_csi(line)
                    if amps is not None:
                        if len(amps) > NUM_SUBCARRIERS:
                            amps = amps[:NUM_SUBCARRIERS]
                        elif len(amps) < NUM_SUBCARRIERS:
                            amps = np.pad(amps, (0, NUM_SUBCARRIERS - len(amps)))
                        
                        timestamp = time.time()
                        self.new_data.emit(timestamp, amps)
                        csi_count += 1
                        if csi_count <= 3 or csi_count % 100 == 0:
                            self._log(f"[SERIAL] CSI packet #{csi_count}: "
                                      f"{len(amps)} subcarriers")
        except Exception as e:
            self._log(f"[SERIAL] Error: {e}")
        finally:
            if self.ser and self.ser.is_open:
                self.ser.close()

    def stop(self):
        self.running = False
        self.wait()


class RetrainingThread(QThread):
    progress = pyqtSignal(str)
    finished_training = pyqtSignal()

    def __init__(self, model, empty_images, walk_images, base_dir, parent=None):
        super().__init__(parent)
        self.model = model
        self.empty_images = empty_images
        self.walk_images = walk_images
        self.base_dir = base_dir

    def run(self):
        self.progress.emit("Loading Phase 3 Falling Data...")
        try:
            X_train = np.load(self.base_dir / 'data' / 'features' / 'X_train.npy')
            y_train = np.load(self.base_dir / 'data' / 'features' / 'y_train.npy')
            
            # Extract only the FALLING (2) class
            falling_mask = (y_train == 2)
            falling_images = X_train[falling_mask]
            
            self.progress.emit(f"Merged: {len(self.empty_images)} Empty, {len(self.walk_images)} Walk, {len(falling_images)} Fall")
            
            X_all = np.vstack([self.empty_images, self.walk_images, falling_images])
            y_all = np.concatenate([
                np.zeros(len(self.empty_images), dtype=np.int64),
                np.ones(len(self.walk_images), dtype=np.int64),
                np.full(len(falling_images), 2, dtype=np.int64)
            ])
            
            # Weighted Random Sampler
            class_counts = np.bincount(y_all, minlength=3)
            weights = 1.0 / np.maximum(class_counts, 1)
            sample_weights = weights[y_all]
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(sample_weights),
                replacement=True
            )
            
            dataset = TensorDataset(
                torch.tensor(X_all, dtype=torch.float32),
                torch.tensor(y_all, dtype=torch.long)
            )
            dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)
            
            # Reset Classifier Weights
            for module in self.model.classifier:
                if isinstance(module, nn.Linear):
                    module.reset_parameters()
                    
            device = torch.device('cuda:0')
            self.model.to(device)
            self.model.train()
            
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
            criterion = nn.CrossEntropyLoss()
            
            epochs = 25
            for epoch in range(epochs):
                self.progress.emit(f"FINE-TUNING NEURAL NETWORK ON NEW ENVIRONMENT... (Epoch {epoch+1}/{epochs})")
                for batch_x, batch_y in dataloader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    
            self.model.eval()
            self.progress.emit("Transfer Learning Complete!")
            self.finished_training.emit()
            
        except Exception as e:
            self.progress.emit(f"RETRAINING ERROR: {e}")
            import traceback
            traceback.print_exc()


class Dashboard(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("CSI Activity Recognition - Live Inference")
        self.resize(1400, 900)
        
        self.apply_theme()
        
        # State Machine Buffers
        self.time_buffer = deque(maxlen=300)
        self.amp_buffer = deque(maxlen=300)
        self.prediction_buffer = deque(maxlen=DEBOUNCE_BUFFER_SIZE)
        self.packet_count = 0
        self.inference_count = 0
        
        # Calibration State
        self.state = STATE_INIT_EMPTY
        self.state_start_time = time.time()
        self.calib_times = []
        self.calib_amps = []
        self.empty_images = None
        self.walk_images = None
        
        self.log_buffer = [] 
        self._load_log("Application starting...")
        self.load_models()
        
        self.init_ui()
        
        for msg in self.log_buffer:
            self.log_terminal.append(msg)
        self.log_buffer = None
        
        self.serial_thread = SerialReaderThread(SERIAL_PORT_RX, SERIAL_PORT_TX, BAUD_RATE)
        self.serial_thread.new_data.connect(self.on_new_data)
        self.serial_thread.log_message.connect(self.append_log)
        self.serial_thread.start()
        
        self.inference_timer = QTimer()
        self.inference_timer.timeout.connect(self.run_state_machine)
        self.inference_timer.start(INFERENCE_INTERVAL_MS)

    def _load_log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        print(formatted)
        if self.log_buffer is not None:
            self.log_buffer.append(formatted)

    def append_log(self, msg):
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        print(formatted)
        if hasattr(self, 'log_terminal'):
            self.log_terminal.append(formatted)
            cursor = self.log_terminal.textCursor()
            cursor.movePosition(QTextCursor.End)
            self.log_terminal.setTextCursor(cursor)

    def apply_theme(self):
        palette = QPalette()
        palette.setColor(QPalette.Window, QColor(18, 18, 18))
        palette.setColor(QPalette.WindowText, Qt.white)
        palette.setColor(QPalette.Base, QColor(18, 18, 18))
        palette.setColor(QPalette.AlternateBase, QColor(33, 33, 33))
        palette.setColor(QPalette.ToolTipBase, Qt.white)
        palette.setColor(QPalette.ToolTipText, Qt.white)
        palette.setColor(QPalette.Text, Qt.white)
        palette.setColor(QPalette.Button, QColor(33, 33, 33))
        palette.setColor(QPalette.ButtonText, Qt.white)
        self.setPalette(palette)

    def load_models(self):
        try:
            self._load_log("Loading DSP Pipeline...")
            self.base_dir = Path(__file__).parent
            self.dsp_pipeline = CSIDenoisePipeline.load(
                self.base_dir / 'models' / 'dsp_pipeline.pkl'
            )
            # HARDWARE FIX: Force 2.5Hz cutoff to obey 6Hz hardware Nyquist limit
            self.dsp_pipeline.cutoff_hz = 2.5
                
            self._load_log("Loading Feature Transformer...")
            self.rp_transformer = RecurrencePlotTransformer(
                window_size=200, stride=200, output_size=64
            )
            
            self._load_log("Loading CNN Model...")
            self.device = torch.device('cuda:0')
            self.model = CSIActivityCNN(num_classes=3)
            self.model.load_state_dict(torch.load(
                self.base_dir / 'models' / 'csi_activity_cnn.pth',
                map_location='cpu', weights_only=True
            ))
            # Keep on CPU until retraining, or push to GPU now
            self.model.to(self.device)
            self.model.eval()
            self._load_log("All models loaded into memory successfully.")
        except Exception as e:
            self._load_log(f"FATAL: Error loading models: {e}")
            sys.exit(1)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        main_layout.setContentsMargins(15, 15, 15, 15)
        main_layout.setSpacing(10)
        
        self.alert_label = QLabel("INITIALIZING...")
        self.alert_label.setFont(QFont("Arial", 42, QFont.Bold))
        self.alert_label.setAlignment(Qt.AlignCenter)
        self.alert_label.setMinimumHeight(80)
        self.alert_label.setMaximumHeight(100)
        self.alert_label.setStyleSheet(
            "color: white; background-color: #212121; "
            "padding: 15px; border-radius: 10px;"
        )
        main_layout.addWidget(self.alert_label)
        
        plt.style.use('dark_background')
        
        plots_layout = QHBoxLayout()
        
        self.fig_hm = Figure(figsize=(5, 3.5), facecolor='#121212')
        self.canvas_hm = FigureCanvas(self.fig_hm)
        self.ax_hm = self.fig_hm.add_subplot(111)
        self.ax_hm.set_title("Live CSI Stream (64 Subcarriers)", color='white', fontsize=10)
        self.ax_hm.set_ylabel("Subcarrier", color='white', fontsize=9)
        self.ax_hm.set_xlabel("Time", color='white', fontsize=9)
        self.ax_hm.tick_params(colors='white', left=False, bottom=False, labelbottom=False)
        self.im_hm = None
        plots_layout.addWidget(self.canvas_hm)
        
        self.fig_pca = Figure(figsize=(5, 3.5), facecolor='#121212')
        self.canvas_pca = FigureCanvas(self.fig_pca)
        self.ax_pca = self.fig_pca.add_subplot(111)
        self.ax_pca.set_title("DSP Smoothed (5 PCA Components)", color='white', fontsize=10)
        self.ax_pca.set_ylabel("Z-Score", color='white', fontsize=9)
        self.ax_pca.set_xlabel("Sample Index (100 Hz)", color='white', fontsize=9)
        self.ax_pca.tick_params(colors='white')
        self.pca_lines = [self.ax_pca.plot([], [], linewidth=1.2)[0] for _ in range(5)]
        self.ax_pca.set_xlim(0, 200)
        self.ax_pca.set_ylim(-5, 5)
        plots_layout.addWidget(self.canvas_pca)
        
        main_layout.addLayout(plots_layout)
        
        bottom_layout = QHBoxLayout()
        
        self.fig_bar = Figure(figsize=(5, 2), facecolor='#121212')
        self.canvas_bar = FigureCanvas(self.fig_bar)
        self.ax_bar = self.fig_bar.add_subplot(111)
        self.bars = self.ax_bar.bar(
            LABEL_NAMES, [0, 0, 0], 
            color=[COLORS['EMPTY'], COLORS['WALKING'], COLORS['FALLING']]
        )
        self.ax_bar.set_ylim(0, 1.0)
        self.ax_bar.set_ylabel("Probability", color='white', fontsize=9)
        self.ax_bar.set_title("Class Probabilities", color='white', fontsize=10)
        self.ax_bar.tick_params(colors='white')
        self.ax_bar.spines['top'].set_visible(False)
        self.ax_bar.spines['right'].set_visible(False)
        bottom_layout.addWidget(self.canvas_bar, stretch=1)
        
        log_container = QVBoxLayout()
        log_header = QHBoxLayout()
        log_title = QLabel("System Log")
        log_title.setFont(QFont("Arial", 10, QFont.Bold))
        log_title.setStyleSheet("color: #BDBDBD;")
        log_header.addWidget(log_title)
        log_header.addStretch()
        
        self.copy_btn = QPushButton("Copy Logs")
        self.copy_btn.setStyleSheet(
            "QPushButton { background-color: #333333; color: #BDBDBD; "
            "border: 1px solid #555555; border-radius: 4px; padding: 4px 12px; "
            "font-size: 11px; }"
            "QPushButton:hover { background-color: #444444; }"
            "QPushButton:pressed { background-color: #555555; }"
        )
        self.copy_btn.clicked.connect(self.copy_logs)
        log_header.addWidget(self.copy_btn)
        log_container.addLayout(log_header)
        
        self.log_terminal = QTextEdit()
        self.log_terminal.setReadOnly(True)
        self.log_terminal.setFont(QFont("Monospace", 9))
        self.log_terminal.setStyleSheet(
            "QTextEdit { background-color: #1a1a1a; color: #E0E0E0; "
            "border: 1px solid #333333; border-radius: 4px; padding: 5px; }"
            "QTextEdit QScrollBar:vertical { background: #1a1a1a; width: 8px; }"
            "QTextEdit QScrollBar::handle:vertical { background: #555555; "
            "border-radius: 4px; }"
        )
        self.log_terminal.setMinimumHeight(120)
        log_container.addWidget(self.log_terminal)
        
        bottom_layout.addLayout(log_container, stretch=1)
        main_layout.addLayout(bottom_layout)

    def copy_logs(self):
        clipboard = QApplication.clipboard()
        clipboard.setText(self.log_terminal.toPlainText())
        self.copy_btn.setText("Copied!")
        QTimer.singleShot(1500, lambda: self.copy_btn.setText("Copy Logs"))

    def on_new_data(self, timestamp, amps):
        self.time_buffer.append(timestamp)
        self.amp_buffer.append(amps)
        self.packet_count += 1
        
        if self.state in [STATE_RECORD_EMPTY, STATE_RECORD_WALK]:
            self.calib_times.append(timestamp)
            self.calib_amps.append(amps)

    def extract_features(self, times, amps):
        """Processes 10s of calibration data into (N, 1, 64, 64) tensor"""
        times = np.array(times)
        amps = np.array(amps)
        images = []
        
        t_start = times[0]
        t_end = times[-1]
        t_curr = t_start
        
        while t_curr + WINDOW_SECONDS <= t_end:
            mask = (times >= t_curr) & (times < t_curr + WINDOW_SECONDS)
            w_times = times[mask]
            w_amps = amps[mask]
            
            if len(w_times) >= 10:
                rel_times = w_times - w_times[0]
                filtered_amps, _ = self.dsp_pipeline.preprocess(w_amps, rel_times)
                
                # Apply PCA and Dynamic Z-Score Normalization with Variance Clamp
                pca_features = self.dsp_pipeline.pca.transform(filtered_amps)
                std_clamped = np.clip(np.std(pca_features, axis=0), a_min=1.0, a_max=None)
                pca_features = (pca_features - np.mean(pca_features, axis=0)) / std_clamped
                
                target_samples = int(WINDOW_SECONDS * self.dsp_pipeline.target_fs)
                if pca_features.shape[0] > target_samples:
                    pca_features = pca_features[-target_samples:]
                elif pca_features.shape[0] < target_samples:
                    pad_size = target_samples - pca_features.shape[0]
                    padding = np.tile(pca_features[-1], (pad_size, 1))
                    pca_features = np.vstack([pca_features, padding])
                
                rp, _ = self.rp_transformer.transform(pca_features)
                if rp.shape[0] > 0:
                    images.append(rp[0])
            
            t_curr += STRIDE_SECONDS
            
        return np.array(images)

    def update_alert(self, text, bg_color="#212121", text_color="#757575"):
        self.alert_label.setText(text)
        self.alert_label.setStyleSheet(
            f"color: {text_color}; background-color: {bg_color}; "
            f"padding: 15px; border-radius: 10px; border: 2px solid {text_color};"
        )

    def run_state_machine(self):
        now = time.time()
        elapsed = now - self.state_start_time
        
        if self.state == STATE_INIT_EMPTY:
            left = 5 - int(elapsed)
            self.update_alert(f"CALIBRATION: LEAVE ROOM. RECORDING BASELINE IN {left}s...")
            if elapsed >= 5:
                self.calib_times = []
                self.calib_amps = []
                self.state = STATE_RECORD_EMPTY
                self.state_start_time = now
                
        elif self.state == STATE_RECORD_EMPTY:
            left = 10 - int(elapsed)
            self.update_alert(f"RECORDING EMPTY BASELINE... {left}s left", text_color="#4CAF50")
            if elapsed >= 10:
                if len(self.calib_amps) == 0:
                    self.update_alert("ERROR: 0 PACKETS RECEIVED! RESTARTING CALIBRATION...", text_color="#F44336")
                    self.state = STATE_INIT_EMPTY
                    self.state_start_time = now
                    return
                self.empty_images = self.extract_features(self.calib_times, self.calib_amps)
                self.append_log(f"Extracted {len(self.empty_images)} Empty images.")
                self.state = STATE_INIT_WALK
                self.state_start_time = now
                
        elif self.state == STATE_INIT_WALK:
            left = 5 - int(elapsed)
            self.update_alert(f"CALIBRATION: PLEASE WALK. RECORDING IN {left}s...")
            if elapsed >= 5:
                self.calib_times = []
                self.calib_amps = []
                self.state = STATE_RECORD_WALK
                self.state_start_time = now
                
        elif self.state == STATE_RECORD_WALK:
            left = 10 - int(elapsed)
            self.update_alert(f"RECORDING WALKING DATA... {left}s left", text_color="#FF9800")
            if elapsed >= 10:
                if len(self.calib_amps) == 0:
                    self.update_alert("ERROR: 0 PACKETS RECEIVED! RESTARTING CALIBRATION...", text_color="#F44336")
                    self.state = STATE_INIT_EMPTY
                    self.state_start_time = now
                    return
                self.walk_images = self.extract_features(self.calib_times, self.calib_amps)
                self.append_log(f"Extracted {len(self.walk_images)} Walking images.")
                self.state = STATE_RETRAIN
                self.state_start_time = now
                
                # Start Retraining
                self.update_alert("FINE-TUNING NEURAL NETWORK ON NEW ENVIRONMENT...", text_color="#9C27B0")
                self.retrain_thread = RetrainingThread(
                    self.model, self.empty_images, self.walk_images, self.base_dir
                )
                self.retrain_thread.progress.connect(self.on_retrain_progress)
                self.retrain_thread.finished_training.connect(self.on_retrain_finished)
                self.retrain_thread.start()
                
        elif self.state == STATE_RETRAIN:
            # UI updated via signals
            pass
            
        elif self.state == STATE_INFERENCE:
            self.run_inference()

    def on_retrain_progress(self, msg):
        self.update_alert(msg, text_color="#9C27B0")
        self.append_log(msg)
        
    def on_retrain_finished(self):
        self.state = STATE_INFERENCE
        self.state_start_time = time.time()
        self.append_log("Inference Mode Started.")

    def update_ui_plots(self, raw_amps, pca_data, probs):
        if self.im_hm is None:
            self.im_hm = self.ax_hm.imshow(
                raw_amps.T, aspect='auto', cmap='viridis', 
                origin='lower', interpolation='none'
            )
            self.fig_hm.colorbar(self.im_hm, ax=self.ax_hm)
        else:
            self.im_hm.set_data(raw_amps.T)
            self.im_hm.set_clim(vmin=np.min(raw_amps), vmax=np.max(raw_amps))
        self.canvas_hm.draw()
        
        for i in range(min(5, pca_data.shape[1])):
            self.pca_lines[i].set_data(np.arange(len(pca_data)), pca_data[:, i])
        self.ax_pca.set_xlim(0, max(200, len(pca_data)))
        ymin = pca_data.min() - 0.5
        ymax = pca_data.max() + 0.5
        self.ax_pca.set_ylim(ymin, ymax)
        self.canvas_pca.draw()
        
        for bar, prob in zip(self.bars, probs):
            bar.set_height(prob)
        self.canvas_bar.draw()

    def run_inference(self):
        if len(self.time_buffer) < 2:
            return
            
        times = np.array(self.time_buffer)
        duration = times[-1] - times[0]
        
        if duration < WINDOW_SECONDS:
            return
            
        cutoff_time = times[-1] - WINDOW_SECONDS
        valid_indices = np.where(times >= cutoff_time)[0]
        
        n_packets = len(valid_indices)
        if n_packets < 10:
            self.update_alert(f"WAITING FOR DENSER DATA... (< 10 pkts)")
            return
            
        window_times = times[valid_indices]
        times_diff = np.diff(window_times)
        if np.max(times_diff) > 0.50:
            self.update_alert("WAITING FOR STABLE STREAM (Jitter/Drops detected)")
            return
            
        amp_list = list(self.amp_buffer)
        window_amps = np.array([amp_list[i] for i in valid_indices])
        
        try:
            rel_times = window_times - window_times[0]
            filtered_amps, _ = self.dsp_pipeline.preprocess(window_amps, rel_times)
            
            # Dynamic Z-Score Normalization with Variance Clamp directly on PCA output
            pca_features = self.dsp_pipeline.pca.transform(filtered_amps)
            std_clamped = np.clip(np.std(pca_features, axis=0), a_min=1.0, a_max=None)
            pca_features = (pca_features - np.mean(pca_features, axis=0)) / std_clamped
            
            target_samples = int(WINDOW_SECONDS * self.dsp_pipeline.target_fs)
            if pca_features.shape[0] > target_samples:
                pca_features = pca_features[-target_samples:]
            elif pca_features.shape[0] < target_samples:
                pad_size = target_samples - pca_features.shape[0]
                padding = np.tile(pca_features[-1], (pad_size, 1))
                pca_features = np.vstack([pca_features, padding])
                
        except Exception as e:
            self.append_log(f"[DSP] Error: {e}")
            return
            
        try:
            images, _ = self.rp_transformer.transform(pca_features)
            if images.shape[0] < 1:
                return 
            
            # Move input to CUDA
            tensor_input = torch.tensor(
                images[:1], dtype=torch.float32
            ).to(self.device)
        except Exception as e:
            self.append_log(f"[FEATURE] Error: {e}")
            return
            
        with torch.no_grad():
            logits = self.model(tensor_input)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            pred_idx = int(np.argmax(probs))
            
        self.prediction_buffer.append(pred_idx)
        votes = np.bincount(list(self.prediction_buffer), minlength=3)
        debounced_pred = int(np.argmax(votes))
        
        self.inference_count += 1
        if self.inference_count <= 3 or self.inference_count % 50 == 0:
            self.append_log(
                f"[INFER] #{self.inference_count} | "
                f"raw={LABEL_NAMES[pred_idx]} | "
                f"debounced={LABEL_NAMES[debounced_pred]} | "
                f"probs=[{probs[0]:.2f}, {probs[1]:.2f}, {probs[2]:.2f}] | "
                f"pkts={self.packet_count}"
            )
        
        label = LABEL_NAMES[debounced_pred]
        color = COLORS[label]
        text = f"ROOM {label}" if label == 'EMPTY' else f"HUMAN {label}"
        if label == 'FALLING':
            text = "EMERGENCY: FALL DETECTED"
        self.update_alert(text, text_color=color)
            
        self.update_ui_plots(window_amps, pca_features, probs)

    def closeEvent(self, event):
        self.serial_thread.stop()
        event.accept()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = Dashboard()
    window.show()
    sys.exit(app.exec_())
