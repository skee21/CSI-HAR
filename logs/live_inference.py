import sys
import time
import copy
import math
import serial
import io
import json
import logging
import threading
from pathlib import Path
from collections import deque
from datetime import datetime
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, WeightedRandomSampler

from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QLabel, QTextEdit, QPushButton,
                             QSplitter, QProgressBar, QInputDialog)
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

LABEL_NAMES = ['EMPTY', 'WALKING']
COLORS = {
    'EMPTY': '#4CAF50',    # Material Green
    'WALKING': '#FF9800',  # Material Orange
}

# Confidence threshold: Walking is only predicted if prob > this value
WALKING_CONFIDENCE_THRESHOLD = 0.55

# Adaptive Energy Threshold Constants
MIN_ENERGY_FLOOR = 0.0050       # hard minimum to prevent near-zero thresholds
ENERGY_PERCENTILE = 95          # percentile of empty-room energy distribution
ENERGY_SAFETY_MARGIN = 1.5      # multiplier above noise floor

# State Machine
STATE_INIT_EMPTY = 0
STATE_RECORD_EMPTY = 1
STATE_INIT_WALK = 2
STATE_RECORD_WALK = 3
STATE_RETRAIN = 4
STATE_INFERENCE = 5
STATE_TEST_INIT_EMPTY = 6
STATE_TEST_EMPTY = 7
STATE_TEST_INIT_WALK = 8
STATE_TEST_WALK = 9
STATE_TEST_COMPLETE = 10

STATE_NAMES = {
    STATE_INIT_EMPTY: 'INIT_EMPTY',
    STATE_RECORD_EMPTY: 'RECORD_EMPTY',
    STATE_INIT_WALK: 'INIT_WALK',
    STATE_RECORD_WALK: 'RECORD_WALK',
    STATE_RETRAIN: 'RETRAIN',
    STATE_INFERENCE: 'INFERENCE',
    STATE_TEST_INIT_EMPTY: 'TEST_INIT_EMPTY',
    STATE_TEST_EMPTY: 'TEST_EMPTY',
    STATE_TEST_INIT_WALK: 'TEST_INIT_WALK',
    STATE_TEST_WALK: 'TEST_WALK',
    STATE_TEST_COMPLETE: 'TEST_COMPLETE',
}

import threading
test_active = threading.Event()


def setup_logging(is_mock=False):
    """Configure persistent file logging for each session.

    Creates a timestamped log file in the ``logs/`` directory at the project
    root.  A console StreamHandler is also attached so messages continue to
    appear in stdout as before.
    """
    log_dir = Path(__file__).parent / 'logs'
    if is_mock:
        log_dir = log_dir / 'test'
    log_dir.mkdir(parents=True, exist_ok=True)

    session_ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_file = log_dir / f'session_{session_ts}.log'

    logger = logging.getLogger('csi_har')
    logger.setLevel(logging.DEBUG)

    # Prevent duplicate handlers on re-import
    if not logger.handlers:
        # File handler -- captures everything
        fh = logging.FileHandler(log_file, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            '%(asctime)s | %(levelname)-8s | %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        ))
        logger.addHandler(fh)

        # Console handler -- INFO and above
        ch = logging.StreamHandler(sys.stdout)
        ch.setLevel(logging.INFO)
        ch.setFormatter(logging.Formatter('[%(asctime)s] %(message)s',
                                          datefmt='%H:%M:%S'))
        logger.addHandler(ch)

    logger.info(f'Session log file: {log_file}')
    return logger, log_file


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
        complex_csi = real + 1j * imaginary
        return np.abs(complex_csi).astype(np.float32)
    except (IndexError, ValueError):
        return None


class MockSerialReaderThread(QThread):
    new_data = pyqtSignal(float, np.ndarray)
    log_message = pyqtSignal(str)

    def __init__(self, state_getter, parent=None):
        super().__init__(parent)
        self.running = True
        self.state_getter = state_getter
        self.packet_count = 0

    def run(self):
        start_time = time.time()
        self.log_message.emit('[MOCK_SERIAL] Started mock serial generator...')
        while self.running:
            now = time.time()
            elapsed = now - start_time
            current_st = self.state_getter()
            is_walking = (current_st in [3, 9]) # STATE_RECORD_WALK or STATE_TEST_WALK
            
            if is_walking:
                noise = (np.random.randn(64) * 0.1) + 1j * (np.random.randn(64) * 0.1)
            else:
                noise = (np.random.randn(64) * 0.001) + 1j * (np.random.randn(64) * 0.001)
                
            agc = np.random.uniform(0.5, 1.5)
            packet = noise * agc
            
            if is_walking:
                sine = np.sin(2 * np.pi * 1.5 * elapsed)
                packet[:32] += sine
                packet[32:] -= sine
            
            self.new_data.emit(now, np.abs(packet).astype(np.float32))
            self.packet_count += 1
            if self.packet_count % 100 == 0:
                self.log_message.emit(f'[MOCK_SERIAL] Generated 100 packets. Mode: {"WALKING" if is_walking else "EMPTY"}')
            time.sleep(0.01)

    def stop(self):
        self.running = False
        self.wait()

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

    def __init__(self, model, empty_images, walk_images, parent=None):
        super().__init__(parent)
        self.model = model
        self.empty_images = empty_images
        self.walk_images = walk_images

    def run(self):
        self.progress.emit("Building binary calibration dataset...")
        try:
            self.progress.emit(f"Merged: {len(self.empty_images)} Empty, {len(self.walk_images)} Walk")
            
            X_all = np.vstack([self.empty_images, self.walk_images]) if len(self.empty_images) + len(self.walk_images) > 0 else np.empty((0, 1, 64, 64))
            y_all = np.concatenate([
                np.zeros(len(self.empty_images), dtype=np.int64),
                np.ones(len(self.walk_images), dtype=np.int64),
            ])
            
            if len(y_all) == 0:
                self.progress.emit("No samples collected. Skipping retrain.")
                self.model.eval()
                return

            # Weighted Random Sampler
            class_counts = np.bincount(y_all, minlength=2)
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
            
            # Fine-tune the pre-trained model (do NOT reset the classifier)
            device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
            self.model.to(device)
            self.model.train()
            
            # Use a smaller learning rate to prevent catastrophic forgetting
            optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-4)
            # Empty bias: penalize errors on Empty (label 0) 1.2x more,
            # gently forcing the model to default to Empty unless confident.
            # This weight MUST match train.py and ContinualLearningThread.
            criterion = nn.CrossEntropyLoss(
                weight=torch.tensor([1.2, 1.0]).to(device)
            )
            
            epochs = 25
            for epoch in range(epochs):
                epoch_loss = 0.0
                n_batches = 0
                for batch_x, batch_y in dataloader:
                    batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                    optimizer.zero_grad()
                    outputs = self.model(batch_x)
                    loss = criterion(outputs, batch_y)
                    loss.backward()
                    optimizer.step()
                    epoch_loss += loss.item()
                    n_batches += 1
                avg_loss = epoch_loss / max(n_batches, 1)
                self.progress.emit(f"FINE-TUNING NEURAL NETWORK ON NEW ENVIRONMENT... (Epoch {epoch+1}/{epochs}, loss={avg_loss:.4f})")
                    
            self.model.eval()
            self.progress.emit("Transfer Learning Complete!")
            
        except Exception as e:
            self.progress.emit(f"RETRAINING ERROR: {e}")
            import traceback
            traceback.print_exc()
            self.model.eval()
        finally:
            self.finished_training.emit()


# Continual Learning Constants
CL_WAKE_INTERVAL_S = 60      # seconds between background training checks
CL_MIN_SAMPLES = 50          # minimum pseudo-labeled frames to trigger training
CL_REPLAY_FRAC = 0.5         # fraction of batch that comes from replay buffer
CL_QUEUE_MAXLEN = 500        # max capacity of the pseudo-label queue
EMPTY_PSEUDO_LABEL_THRESHOLD = 0.95
CL_MIN_STABLE_FRAMES = 5  # P(empty) must exceed this to pseudo-label
CL_ENERGY_STABILITY_WINDOW = 30  # seconds of consistently low energy before trusting pseudo-labels


class ContinualLearningThread(threading.Thread):
    """Background thread for Online Continual Learning via pseudo-labeling.

    Wakes every ``CL_WAKE_INTERVAL_S`` seconds, checks if at least
    ``CL_MIN_SAMPLES`` confident Empty frames have been enqueued by the
    inference loop, then executes 1 epoch of backpropagation on a deep
    copy of the active model.  After training, the updated weights are
    swapped back into the live model under a lock.

    Thread-safety contract:
        * ``model_lock`` is acquired to deepcopy the model (prevents
          concurrent forward passes from reading partially-copied state).
        * ``model_lock`` is acquired again to swap the trained state_dict
          back into the live model.
        * The actual GPU training happens OUTSIDE the lock, so the 10 Hz
          inference loop is never blocked for more than a few milliseconds.
    """

    def __init__(self, model, model_lock, cl_queue, cl_queue_lock, replay_empty,
                 replay_walk, device, logger):
        super().__init__(daemon=True)
        self.model = model              # reference to the LIVE inference model
        self.model_lock = model_lock
        self.cl_queue = cl_queue        # deque of (1, 64, 64) numpy RP tensors
        self.cl_queue_lock = cl_queue_lock
        self.replay_empty = replay_empty  # numpy array (N, 1, 64, 64)
        self.replay_walk = replay_walk    # numpy array (N, 1, 64, 64)
        self.device = device
        self.logger = logger
        self.running = True
        self.epochs_completed = 0

    def stop(self):
        self.running = False

    def run(self):
        self.logger.info('[CONTINUAL LEARNING] Background thread started.')

        while self.running:
            # Sleep in small increments so stop() is responsive
            for _ in range(CL_WAKE_INTERVAL_S * 10):
                if not self.running:
                    return
                time.sleep(0.1)

            with self.cl_queue_lock:
                n_available = len(self.cl_queue)
                if n_available < CL_MIN_SAMPLES:
                    self.logger.debug(
                        f'[CONTINUAL LEARNING] Only {n_available}/{CL_MIN_SAMPLES} '
                        f'confident frames queued. Skipping.'
                    )
                    continue

                # Drain the queue
                new_samples = []
                while self.cl_queue:
                    try:
                        new_samples.append(self.cl_queue.popleft())
                    except IndexError:
                        break

            n_new = len(new_samples)
            if n_new < CL_MIN_SAMPLES:
                continue

            self.logger.info(
                f'[CONTINUAL LEARNING] Draining {n_new} confident frames...'
            )

            try:
                self._train_epoch(new_samples)
            except Exception as e:
                self.logger.error(f'[CONTINUAL LEARNING] Training error: {e}')
                import traceback
                traceback.print_exc()

        self.logger.info('[CONTINUAL LEARNING] Background thread stopped.')

    def _train_epoch(self, new_samples):
        """Execute 1 epoch of background training with replay buffer mixing."""
        # Build pseudo-labeled Empty dataset
        X_new = np.array(new_samples, dtype=np.float32)  # (N, 1, 64, 64)
        y_new = np.zeros(len(X_new), dtype=np.int64)     # all label 0 (Empty)

        # Build replay buffer (balanced subset of calibration data)
        n_replay = max(1, int(len(X_new) * CL_REPLAY_FRAC))
        n_replay_per_class = n_replay // 2

        # Sample from replay buffers
        if len(self.replay_empty) > 0 and len(self.replay_walk) > 0:
            idx_e = np.random.choice(
                len(self.replay_empty),
                size=min(n_replay_per_class, len(self.replay_empty)),
                replace=len(self.replay_empty) < n_replay_per_class,
            )
            idx_w = np.random.choice(
                len(self.replay_walk),
                size=min(n_replay_per_class, len(self.replay_walk)),
                replace=len(self.replay_walk) < n_replay_per_class,
            )
            X_replay = np.vstack([self.replay_empty[idx_e], self.replay_walk[idx_w]])
            y_replay = np.concatenate([
                np.zeros(len(idx_e), dtype=np.int64),
                np.ones(len(idx_w), dtype=np.int64),
            ])
        else:
            X_replay = np.empty((0, 1, 64, 64), dtype=np.float32)
            y_replay = np.empty((0,), dtype=np.int64)

        # Merge
        X_all = np.vstack([X_new, X_replay]) if len(X_replay) > 0 else X_new
        y_all = np.concatenate([y_new, y_replay]) if len(y_replay) > 0 else y_new

        self.logger.info(
            f'[CONTINUAL LEARNING] Merged {len(X_new)} new + '
            f'{len(X_replay)} replay = {len(X_all)} total samples.'
        )

        if len(y_all) == 0:
            self.logger.warning("[CONTINUAL LEARNING] No samples to train on. Skipping epoch.")
            return

        # Balance CL training dataset using WeightedRandomSampler
        class_counts = np.bincount(y_all, minlength=2)
        self.logger.info(f"[CONTINUAL LEARNING] CL dataset class counts: EMPTY={class_counts[0]}, WALKING={class_counts[1]}")
        weights_arr = 1.0 / np.maximum(class_counts, 1.0)
        sample_weights = weights_arr[y_all]

        sampler = torch.utils.data.WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )

        dataset = TensorDataset(
            torch.tensor(X_all, dtype=torch.float32),
            torch.tensor(y_all, dtype=torch.long),
        )
        dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

        # Deep-copy model under lock (prevents race with inference forward pass)
        with self.model_lock:
            training_model = copy.deepcopy(self.model)

        training_model.to(self.device)
        training_model.train()

        optimizer = torch.optim.Adam(training_model.parameters(), lr=1e-4)
        self.logger.info('[CONTINUAL LEARNING] Optimizer learning rate set to 1e-4')
        criterion = nn.CrossEntropyLoss(
            weight=torch.tensor([1.2, 1.0]).to(self.device)
        )

        epoch_loss = 0.0
        n_batches = 0
        for bx, by in dataloader:
            bx, by = bx.to(self.device), by.to(self.device)
            optimizer.zero_grad()
            loss = criterion(training_model(bx), by)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
            n_batches += 1

        avg_loss = epoch_loss / max(n_batches, 1)

        # Swap weights back under lock
        with self.model_lock:
            self.model.load_state_dict(training_model.state_dict())

        self.epochs_completed += 1
        self.logger.info(
            f'[CONTINUAL LEARNING] Merged {len(X_new)} new confident frames. '
            f'Epoch 1/1 complete. Weights swapped. '
            f'Loss={avg_loss:.4f} (CL epoch #{self.epochs_completed})'
        )

class Dashboard(QMainWindow):
    def __init__(self, calib_duration=120, is_test_mode=False):
        super().__init__()
        self.is_test_mode = is_test_mode
        self.test_duration_empty = 0
        self.test_duration_walk = 0
        self.setWindowTitle("CSI Activity Recognition - Live Inference")
        self.resize(1400, 900)
        
        self.apply_theme()
        
        # Persistent logging
        self.logger, self.log_file = setup_logging(is_mock=getattr(self, 'is_mock', False))
        self.session_start_time = time.time()

        # Calibration duration (seconds) -- configurable via CLI or GUI prompt
        self._cli_calib_duration = max(1, int(calib_duration))
        self.calib_duration = self._cli_calib_duration
        self.energy_threshold = 0.0120  # fallback (overwritten by adaptive calibration)

        # State Machine Buffers
        self.time_buffer = deque(maxlen=300)
        self.amp_buffer = deque(maxlen=300)
        self.prediction_buffer = deque(maxlen=DEBOUNCE_BUFFER_SIZE)
        self.packet_count = 0
        self.inference_count = 0
        self.inference_latencies = []
        
        # Calibration State
        self.state = STATE_INIT_EMPTY
        self.state_start_time = time.time()
        self.calib_times = []
        self.calib_amps = []
        self.empty_images = None
        self.walk_images = None
        self._calib_prompted = False

        # Continual Learning infrastructure
        self.model_lock = threading.Lock()
        self.continual_learning_queue = deque(maxlen=CL_QUEUE_MAXLEN)
        self.cl_queue_lock = threading.Lock()
        self.cl_candidates = []
        self.cl_cooldown = 0
        self.replay_empty = None   # populated after calibration
        self.replay_walk = None    # populated after calibration
        self.cl_thread = None
        
        self.log_buffer = [] 
        self._load_log("Application starting...")
        self.load_models()
        
        self.init_ui()
        
        for msg in self.log_buffer:
            self.log_terminal.append(msg)
        self.log_buffer = None
        
        import sys
        args = parser.parse_args() if 'parser' in locals() else None # Hacky way to get args, but better is to pass args to App. Actually, let's just parse args globally or use sys.argv.
        is_mock = '--mock' in sys.argv
        self.is_mock = is_mock
        if is_mock:
            # Try to get calib_duration from argv
            calib_dur = 120
            self.serial_thread = MockSerialReaderThread(state_getter=lambda: self.state)
        else:
            self.serial_thread = SerialReaderThread(SERIAL_PORT_RX, SERIAL_PORT_TX, BAUD_RATE)
        self.serial_thread.new_data.connect(self.on_new_data)
        self.serial_thread.log_message.connect(self.append_log)
        
        self.inference_timer = QTimer()
        self.inference_timer.timeout.connect(self.run_state_machine)

        # Prompt for calibration duration after the UI has rendered;
        # serial thread and state machine start ONLY after the user confirms.
        QTimer.singleShot(100, self.ask_calibration_duration)

    def ask_calibration_duration(self):
        """Show a dialog asking the user for calibration recording duration."""
        if self._calib_prompted:
            return
        self._calib_prompted = True
        duration, ok = QInputDialog.getInt(
            self,
            "Calibration Setup",
            "Enter Calibration Duration (seconds):",
            value=self._cli_calib_duration,
            min=1,
            max=600,
        )
        if ok:
            self.calib_duration = max(1, duration)
        else:
            self.calib_duration = self._cli_calib_duration
        self.append_log(f"Calibration duration set to {self.calib_duration}s")
        
        if self.is_test_mode:
            t_empty, ok1 = QInputDialog.getInt(self, "Test Setup", "Enter Test Duration for EMPTY (seconds):", value=60, min=1, max=3600)
            self.test_duration_empty = t_empty if ok1 else 60
            t_walk, ok2 = QInputDialog.getInt(self, "Test Setup", "Enter Test Duration for WALKING (seconds):", value=60, min=1, max=3600)
            self.test_duration_walk = t_walk if ok2 else 60
            self.append_log(f"Test durations set: Empty={self.test_duration_empty}s, Walk={self.test_duration_walk}s")

        # Now start hardware and state machine
        self.state_start_time = time.time()
        self.serial_thread.start()
        self.inference_timer.start(INFERENCE_INTERVAL_MS)

    def _load_log(self, msg, level=logging.INFO):
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        if hasattr(self, 'logger'):
            self.logger.log(level, msg)
        else:
            print(formatted)
        if self.log_buffer is not None:
            self.log_buffer.append(formatted)

    def append_log(self, msg, level=logging.INFO):
        ts = datetime.now().strftime("%H:%M:%S")
        formatted = f"[{ts}] {msg}"
        if hasattr(self, 'logger'):
            self.logger.log(level, msg)
        else:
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
                
            self._load_log("Loading Feature Transformer...")
            self.rp_transformer = RecurrencePlotTransformer(
                window_size=200, stride=200, output_size=64
            )
            
            self._load_log("Loading CNN Model...")
            self.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
            self.model = CSIActivityCNN(num_classes=2)
            self.model.load_state_dict(torch.load(
                self.base_dir / 'models' / 'csi_activity_cnn.pth',
                map_location='cpu', weights_only=True
            ))
            # Keep on CPU until retraining, or push to GPU now
            self.model.to(self.device)
            self.model.eval()
            self._load_log("All models loaded into memory successfully.")
        except Exception as e:
            self._load_log(f"FATAL: Error loading models: {e}", logging.CRITICAL)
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
            LABEL_NAMES, [0, 0], 
            color=[COLORS['EMPTY'], COLORS['WALKING']]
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

    def extract_features(self, times, amps, collect_energies=False):
        """Processes calibration data into (N, 1, 64, 64) RP tensor.
        
        If collect_energies=True, also returns per-window mti_energy values.
        """
        times = np.array(times)
        amps = np.array(amps)
        images = []
        energies = []
        
        if len(times) < 10:
            return (np.array(images), energies) if collect_energies else np.array(images)
            
        # Preprocess the ENTIRE calibration phase at once to avoid IIR transients
        rel_times = times - times[0]
        filtered_amps, new_ts = self.dsp_pipeline.preprocess(amps, rel_times)
        
        # Apply PCA to the whole sequence
        pca_features_all = self.dsp_pipeline.pca.transform(filtered_amps)
        
        target_samples = int(WINDOW_SECONDS * self.dsp_pipeline.target_fs)
        stride_samples = int(STRIDE_SECONDS * self.dsp_pipeline.target_fs)
        
        n_samples = pca_features_all.shape[0]
        idx = 0
        while idx + target_samples <= n_samples:
            pca_window = pca_features_all[idx:idx + target_samples]
            
            if collect_energies:
                energies.append(float(np.mean(np.var(pca_window, axis=0))))
                
            rp, _ = self.rp_transformer.transform(pca_window)
            if rp.shape[0] > 0:
                images.append(rp[0])
                
            idx += stride_samples
            
        return (np.array(images), energies) if collect_energies else np.array(images)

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
            left = self.calib_duration - int(elapsed)
            self.update_alert(f"RECORDING EMPTY BASELINE... {left}s left", text_color="#4CAF50")
            if elapsed >= self.calib_duration:
                if len(self.calib_amps) == 0:
                    self.update_alert("ERROR: 0 PACKETS RECEIVED! RESTARTING CALIBRATION...", text_color="#F44336")
                    self.append_log("CALIBRATION RETRY: 0 packets during empty recording", logging.WARNING)
                    self.state = STATE_INIT_EMPTY
                    self.state_start_time = now
                    return
                self.empty_images, empty_energies = self.extract_features(
                    self.calib_times, self.calib_amps, collect_energies=True
                )

                # Adaptive Energy Threshold: set from the empty room's noise floor
                if len(empty_energies) > 0:
                    self.energy_threshold = max(
                        np.percentile(empty_energies, ENERGY_PERCENTILE) * ENERGY_SAFETY_MARGIN,
                        MIN_ENERGY_FLOOR,
                    )
                else:
                    self.energy_threshold = MIN_ENERGY_FLOOR
                
                self.append_log(
                    f"Adaptive energy threshold: {self.energy_threshold:.6f} "
                    f"(from {len(empty_energies)} windows, "
                    f"p95={np.percentile(empty_energies, 95):.6f})" if len(empty_energies) > 0 else
                    f"Energy threshold: {self.energy_threshold:.6f} (fallback — no energy windows)"
                )
                
                self.append_log(f"Extracted {len(self.empty_images)} Empty images.")
                self.append_log(f"STATE TRANSITION: RECORD_EMPTY -> INIT_WALK", logging.DEBUG)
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
            left = self.calib_duration - int(elapsed)
            self.update_alert(f"RECORDING WALKING DATA... {left}s left", text_color="#FF9800")
            if elapsed >= self.calib_duration:
                if len(self.calib_amps) == 0:
                    self.update_alert("ERROR: 0 PACKETS RECEIVED! RESTARTING CALIBRATION...", text_color="#F44336")
                    self.append_log("CALIBRATION RETRY: 0 packets during walk recording", logging.WARNING)
                    self.state = STATE_INIT_EMPTY
                    self.state_start_time = now
                    return
                    
                self.walk_images, walk_energies = self.extract_features(
                    self.calib_times, self.calib_amps, collect_energies=True
                )

                # Validate that walking energy exceeds the threshold
                if len(walk_energies) > 0:
                    avg_walk_energy = float(np.mean(walk_energies))
                    self.append_log(
                        f"Walking avg energy: {avg_walk_energy:.6f} "
                        f"(threshold: {self.energy_threshold:.6f}, "
                        f"ratio: {avg_walk_energy / self.energy_threshold:.1f}x)"
                    )
                    if avg_walk_energy < self.energy_threshold:
                        self.append_log(
                            "WARNING: Walking signal too weak! Average walking energy is "
                            "below the empty-room threshold. Consider moving closer to "
                            "the line-of-sight path between TX and RX.",
                            logging.WARNING
                        )
                        self.update_alert(
                            "⚠ WARNING: Walking signal too weak! Move closer to sensor path.",
                            text_color="#F44336"
                        )
                self.append_log(f"Extracted {len(self.walk_images)} Walking images.")
                self.append_log(f"STATE TRANSITION: RECORD_WALK -> RETRAIN", logging.DEBUG)
                self.state = STATE_RETRAIN
                self.state_start_time = now
                
                # Start Retraining
                self.update_alert("FINE-TUNING NEURAL NETWORK ON NEW ENVIRONMENT...", text_color="#9C27B0")
                self.retrain_thread = RetrainingThread(
                    self.model, self.empty_images, self.walk_images
                )
                self.retrain_thread.progress.connect(self.on_retrain_progress)
                self.retrain_thread.finished_training.connect(self.on_retrain_finished)
                self.retrain_thread.start()
                
        elif self.state == STATE_RETRAIN:
            # UI updated via signals
            pass
            
        elif self.state == STATE_TEST_INIT_EMPTY:
            test_active.set()
            left = 5 - int(elapsed)
            self.update_alert(f"TEST: PLEASE LEAVE THE ROOM. STARTING IN {left}s...")
            if elapsed >= 5:
                self.prediction_buffer.clear()
                self.state = STATE_TEST_EMPTY
                self.state_start_time = now
                
        elif self.state == STATE_TEST_EMPTY:
            left = self.test_duration_empty - int(elapsed)
            self.update_alert(f"TESTING EMPTY... {left}s left", text_color="#2196F3")
            if elapsed >= self.test_duration_empty:
                self.state = STATE_TEST_INIT_WALK
                self.state_start_time = now
            self.run_inference()
            
        elif self.state == STATE_TEST_INIT_WALK:
            left = 5 - int(elapsed)
            self.update_alert(f"TEST: PLEASE WALK. STARTING IN {left}s...")
            if elapsed >= 5:
                self.prediction_buffer.clear()
                self.state = STATE_TEST_WALK
                self.state_start_time = now
            
        elif self.state == STATE_TEST_WALK:
            left = self.test_duration_walk - int(elapsed)
            self.update_alert(f"TESTING WALKING... {left}s left", text_color="#FF9800")
            if elapsed >= self.test_duration_walk:
                test_active.clear()
                self.state = STATE_TEST_COMPLETE
                self.state_start_time = now
            self.run_inference()
            
        elif self.state == STATE_TEST_COMPLETE:
            if getattr(self, '_report_generated', False) is False:
                self.update_alert("CONTROLLED TEST COMPLETE. SAVING METRICS...", text_color="#4CAF50")
                self.generate_test_report()
                self._report_generated = True
            
        elif self.state == STATE_INFERENCE:
            self.run_inference()

    def on_retrain_progress(self, msg):
        self.update_alert(msg, text_color="#9C27B0")
        self.append_log(msg)
        
    def on_retrain_finished(self):
        if self.is_test_mode:
            self.state = STATE_TEST_INIT_EMPTY
            self.state_start_time = time.time()
            self.append_log("Test Mode: Initializing EMPTY test...")
        else:
            self.state = STATE_INFERENCE
            self.state_start_time = time.time()
            self.append_log("Inference Mode Started.")

        # Populate replay buffers for Continual Learning
        self.replay_empty = self.empty_images.copy() if self.empty_images is not None else np.empty((0, 1, 64, 64))
        self.replay_walk = self.walk_images.copy() if self.walk_images is not None else np.empty((0, 1, 64, 64))

        # Start Continual Learning background thread
        self.cl_thread = ContinualLearningThread(
            model=self.model,
            model_lock=self.model_lock,
            cl_queue=self.continual_learning_queue,
            cl_queue_lock=self.cl_queue_lock,
            replay_empty=self.replay_empty,
            replay_walk=self.replay_walk,
            device=self.device,
            logger=self.logger,
        )
        self.cl_thread.start()
        self.append_log("[CONTINUAL LEARNING] Background thread launched.")

    def update_ui_plots(self, raw_amps, pca_data, probs):
        # Matplotlib cannot plot complex numbers directly, take absolute magnitude
        abs_amps = np.abs(raw_amps)
        
        if self.im_hm is None:
            self.im_hm = self.ax_hm.imshow(
                abs_amps.T, aspect='auto', cmap='viridis', 
                origin='lower', interpolation='none'
            )
            self.fig_hm.colorbar(self.im_hm, ax=self.ax_hm)
        else:
            self.im_hm.set_data(abs_amps.T)
            self.im_hm.set_clim(vmin=np.min(abs_amps), vmax=np.max(abs_amps))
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
            
        # Extract up to 4 seconds of data to allow MTI filter to settle
        SETTLE_SECONDS = 4.0
        cutoff_time = times[-1] - min(duration, SETTLE_SECONDS)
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
            
            # Apply PCA directly (no Z-Score scaling which flattens MTI output)
            pca_features = self.dsp_pipeline.pca.transform(filtered_amps)
            
            target_samples = int(WINDOW_SECONDS * self.dsp_pipeline.target_fs)
            if pca_features.shape[0] > target_samples:
                pca_features = pca_features[-target_samples:]
            elif pca_features.shape[0] < target_samples:
                pad_size = target_samples - pca_features.shape[0]
                padding = np.tile(pca_features[-1], (pad_size, 1))
                pca_features = np.vstack([pca_features, padding])
                
        except Exception as e:
            self.append_log(f"[DSP] Error: {e}", logging.ERROR)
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
            self.append_log(f"[FEATURE] Error: {e}", logging.ERROR)
            return
            
        with torch.no_grad():
            with self.model_lock:
                logits = self.model(tensor_input)
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
            
            mti_energy = float(np.mean(np.var(pca_features, axis=0)))
            
            # Physical DSP Override: Energy too low to be human walking
            if mti_energy < self.energy_threshold:
                pred_idx = 0
                # Override display probs so bar chart matches the banner
                display_probs = np.array([1.0, 0.0])
            else:
                display_probs = probs
                # Confidence thresholding: only predict Walking if prob > 0.55
                if probs[1] > WALKING_CONFIDENCE_THRESHOLD:
                    pred_idx = 1
                else:
                    pred_idx = 0

        # Shannon Entropy of the 2-class probability distribution
        eps = 1e-9
        entropy = -(probs[0] * math.log2(probs[0] + eps)
                     + probs[1] * math.log2(probs[1] + eps))

        self.prediction_buffer.append(pred_idx)
        votes = np.bincount(list(self.prediction_buffer), minlength=2)
        debounced_pred = int(np.argmax(votes))

        gt_label = None
        test_phase = None
        if getattr(self, 'state', STATE_INFERENCE) in [STATE_TEST_INIT_EMPTY, STATE_TEST_EMPTY, STATE_TEST_INIT_WALK, STATE_TEST_WALK]:
            test_phase = STATE_NAMES.get(self.state)
            if self.state == STATE_TEST_EMPTY:
                gt_label = "EMPTY"
            elif self.state == STATE_TEST_WALK:
                gt_label = "WALKING"

        # Temporal CL Gate
        if self.cl_cooldown > 0:
            self.cl_cooldown -= 1
        else:
            reason = None
            if pred_idx != 0:
                reason = "walking_prediction"
            elif debounced_pred != 0:
                reason = "debounced_walking"
            elif mti_energy >= self.energy_threshold:
                reason = "energy_above_threshold"
            elif probs[0] < EMPTY_PSEUDO_LABEL_THRESHOLD:
                reason = "empty_confidence_below_threshold"
                
            is_stable_empty = (reason is None)
            
            if is_stable_empty:
                self.cl_candidates.append(images[0])
                # Require sustained low-energy period before pseudo-labeling
                cl_seconds_stable = len(self.cl_candidates) * (INFERENCE_INTERVAL_MS / 1000)
                if (len(self.cl_candidates) >= CL_MIN_STABLE_FRAMES and
                        cl_seconds_stable >= CL_ENERGY_STABILITY_WINDOW):
                    with self.cl_queue_lock:
                        self.continual_learning_queue.append(self.cl_candidates[-1])
                    self.logger.info(f"[CL GATE] Accepted pseudo-label (run length {len(self.cl_candidates)})")
                    self.cl_candidates.clear()
                    self.cl_cooldown = CL_MIN_STABLE_FRAMES
            else:
                if len(self.cl_candidates) > 0:
                    self.logger.debug(f"[CL GATE] Rejected pending run (length {len(self.cl_candidates)}). Reason: {reason}")
                self.cl_candidates.clear()
        
        self.inference_count += 1

        infer_data = {
            'n': self.inference_count,
            'raw': LABEL_NAMES[pred_idx],
            'debounced': LABEL_NAMES[debounced_pred],
            'probs': [round(float(p), 4) for p in probs],
            'entropy': round(float(entropy), 4),
            'mti_energy': round(mti_energy, 4),
            'energy_threshold': round(self.energy_threshold, 6),
            'cl_buffer_size': len(self.continual_learning_queue),
            'pkts': self.packet_count,
            'ground_truth': gt_label,
            'test_phase': test_phase,
            'session_type': "synthetic_mock" if getattr(self, 'is_mock', False) else ("controlled_hardware_test" if getattr(self, 'is_test_mode', False) else "unlabeled_live"),
            'cl_candidate_run_length': len(self.cl_candidates),
            'cl_rejection_reason': reason if (self.cl_cooldown == 0 and not is_stable_empty) else None,
            'cl_cooldown': self.cl_cooldown,
        }
        self.logger.debug(f"INFERENCE {json.dumps(infer_data)}")

        if self.inference_count <= 3 or self.inference_count % 50 == 0:
            self.append_log(
                f"[INFER] #{self.inference_count} | "
                f"raw={LABEL_NAMES[pred_idx]} | "
                f"debounced={LABEL_NAMES[debounced_pred]} | "
                f"probs=[{probs[0]:.2f}, {probs[1]:.2f}] | "
                f"pkts={self.packet_count}"
            )

        label = LABEL_NAMES[debounced_pred]
        color = COLORS[label]
        text = f"ROOM {label}" if label == 'EMPTY' else f"HUMAN {label}"
        if getattr(self, 'state', STATE_INFERENCE) == STATE_INFERENCE:
            self.update_alert(text, text_color=color)
            
        self.update_ui_plots(window_amps, pca_features, display_probs)

    def generate_test_report(self):
        import analyze_logs
        res_dir = Path(__file__).parent / 'results' / f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        res_dir.mkdir(parents=True, exist_ok=True)
        summary_md, metrics = analyze_logs.generate_report_from_log(self.log_file)
        with open(res_dir / 'summary.md', 'w') as f:
            f.write(summary_md)
        self.append_log(f"Test metrics saved to {res_dir}")
        print(f"\n--- TEST METRICS ---\n{summary_md}\n--------------------\n")

    def closeEvent(self, event):
        # Stop Continual Learning thread
        if self.cl_thread is not None:
            self.cl_thread.stop()
            self.cl_thread.join(timeout=5)
        self.serial_thread.stop()
        uptime = time.time() - self.session_start_time
        summary = {
            'total_packets': self.packet_count,
            'total_inferences': self.inference_count,
            'uptime_seconds': round(uptime, 1),
            'final_state': STATE_NAMES.get(self.state, 'UNKNOWN'),
        }
        self.logger.info(f"SESSION SUMMARY {json.dumps(summary)}")
        self.logger.info('Session ended.')
        event.accept()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='CSI-HAR Live Inference')
    parser.add_argument('--mock', action='store_true', help='Use mock serial data generator')
    parser.add_argument('--headless', action='store_true',
                        help='Run in terminal-only mode (no PyQt5 GUI)')
    parser.add_argument('--duration', type=int, default=0,
                        help='Headless: stop after N seconds of inference (0=unlimited)')
    parser.add_argument('--calib-duration', type=int, default=120,
                        help='Calibration recording duration in seconds (default: 120)')
    parser.add_argument('--test', action='store_true',
                        help='Enable controlled hardware validation mode')
    cli_args = parser.parse_args()
    calib_dur = max(1, cli_args.calib_duration)
    
    # Global flag for test mode
    is_test_mode = cli_args.test
    test_dur_empty = 0
    test_dur_walk = 0
    
    if is_test_mode and cli_args.headless:
        try:
            test_dur_empty = int(input("Enter Test Duration for EMPTY (seconds): "))
            test_dur_walk = int(input("Enter Test Duration for WALKING (seconds): "))
        except ValueError:
            print("Invalid input. Defaulting to 60s.")
            test_dur_empty = 60
            test_dur_walk = 60

    if cli_args.headless:
        # ── Headless Mode ──────────────────────────────────────────────
        import signal

        logger, log_file = setup_logging(is_mock=cli_args.mock)
        logger.info('=== HEADLESS MODE ===')

        base_dir = Path(__file__).parent

        # Load models
        logger.info('Loading DSP Pipeline...')
        dsp_pipeline = CSIDenoisePipeline.load(base_dir / 'models' / 'dsp_pipeline.pkl')

        logger.info('Loading Feature Transformer...')
        rp_transformer = RecurrencePlotTransformer(window_size=200, stride=200, output_size=64)

        logger.info('Loading CNN Model...')
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = CSIActivityCNN(num_classes=2)
        model.load_state_dict(torch.load(
            base_dir / 'models' / 'csi_activity_cnn.pth',
            map_location='cpu', weights_only=True
        ))
        model.to(device)
        model.eval()
        logger.info(f'All models loaded. Device: {device}')

        # Shared buffers
        time_buffer = deque(maxlen=300)
        amp_buffer = deque(maxlen=300)
        buffer_lock = threading.Lock()
        calib_times = []
        calib_amps = []
        recording = [False]
        running = [True]
        packet_count = [0]
        current_state = [STATE_INIT_EMPTY]

        # Continual Learning infrastructure (headless)
        model_lock = threading.Lock()
        cl_queue = deque(maxlen=CL_QUEUE_MAXLEN)
        cl_queue_lock = threading.Lock()
        cl_candidates = []
        cl_cooldown = [0]
        cl_thread_ref = [None]

        def serial_reader():
            """Background thread: read serial CSI data."""
            try:
                ser = serial.Serial(SERIAL_PORT_RX, BAUD_RATE, timeout=1.0)
                ser.dtr = False
                ser.rts = False
                logger.info(f'[SERIAL] Opened RX {SERIAL_PORT_RX}')
                time.sleep(2.0)
                ser.reset_input_buffer()

                # Reset TX
                try:
                    logger.info(f'[SERIAL] Resetting TX on {SERIAL_PORT_TX}...')
                    tx = serial.Serial(SERIAL_PORT_TX, BAUD_RATE, timeout=0)
                    tx.dtr = False
                    tx.rts = False
                    time.sleep(1.5)
                    tx.close()
                    logger.info('[SERIAL] TX reset done.')
                    time.sleep(1.0)
                except serial.SerialException as e:
                    logger.warning(f'[SERIAL] TX warning: {e}')

                ser.reset_input_buffer()
                logger.info('[SERIAL] Listening for CSI data...')

                while running[0]:
                    line = ser.readline().decode('utf-8', errors='ignore').strip()
                    if line.startswith('CSI_DATA'):
                        amps = parse_csi(line)
                        if amps is not None:
                            if len(amps) > NUM_SUBCARRIERS:
                                amps = amps[:NUM_SUBCARRIERS]
                            elif len(amps) < NUM_SUBCARRIERS:
                                amps = np.pad(amps, (0, NUM_SUBCARRIERS - len(amps)))
                            ts = time.time()
                            with buffer_lock:
                                time_buffer.append(ts)
                                amp_buffer.append(amps)
                            packet_count[0] += 1
                            if recording[0]:
                                calib_times.append(ts)
                                calib_amps.append(amps)
                            pc = packet_count[0]
                            if pc <= 3 or pc % 100 == 0:
                                logger.info(f'[SERIAL] CSI packet #{pc}: {len(amps)} subcarriers')
            except Exception as e:
                logger.error(f'[SERIAL] Fatal: {e}')
            finally:
                if 'ser' in dir() and ser.is_open:
                    ser.close()

        def extract_features(times_list, amps_list, collect_energies=False):
            """Identical to Dashboard.extract_features but standalone."""
            times_arr = np.array(times_list)
            amps_arr = np.array(amps_list)
            images = []
            energies = []
            
            if len(times_arr) < 10:
                return (np.array(images), energies) if collect_energies else np.array(images)
                
            rel = times_arr - times_arr[0]
            filt, _ = dsp_pipeline.preprocess(amps_arr, rel)
            pca_feat_all = dsp_pipeline.pca.transform(filt)
            
            target = int(WINDOW_SECONDS * dsp_pipeline.target_fs)
            stride = int(STRIDE_SECONDS * dsp_pipeline.target_fs)
            
            idx = 0
            while idx + target <= pca_feat_all.shape[0]:
                pca_feat = pca_feat_all[idx:idx+target]
                if collect_energies:
                    energies.append(float(np.mean(np.var(pca_feat, axis=0))))
                rp, _ = rp_transformer.transform(pca_feat)
                if rp.shape[0] > 0:
                    images.append(rp[0])
                idx += stride
                
            return (np.array(images), energies) if collect_energies else np.array(images)

        def mock_serial_reader():
            start_time = time.time()
            logger.info('[MOCK_SERIAL] Started mock serial generator...')
            while running[0]:
                now = time.time()
                elapsed = now - start_time
                if current_state[0] in [STATE_RECORD_WALK, STATE_TEST_WALK]:
                    is_walking = True
                elif current_state[0] in [STATE_RECORD_EMPTY, STATE_TEST_EMPTY]:
                    is_walking = False
                elif current_state[0] == STATE_INFERENCE:
                    is_walking = int(elapsed) % 30 >= 15
                else:
                    is_walking = False
                
                if is_walking:
                    noise = (np.random.randn(64) * 0.1) + 1j * (np.random.randn(64) * 0.1)
                else:
                    noise = (np.random.randn(64) * 0.001) + 1j * (np.random.randn(64) * 0.001)
                    
                agc = np.random.uniform(0.5, 1.5)
                packet = noise * agc
                
                if is_walking:
                    sine = np.sin(2 * np.pi * 1.5 * elapsed) * 5.0
                    packet[0:16] += sine
                    
                with buffer_lock:
                    amp_buffer.append(np.abs(packet).astype(np.float32))
                    time_buffer.append(now)
                
                if recording[0]:
                    calib_amps.append(np.abs(packet).astype(np.float32))
                    calib_times.append(now)
                    
                packet_count[0] += 1
                time.sleep(0.01)

        # Start serial thread
        if cli_args.mock:
            reader_thread = threading.Thread(target=mock_serial_reader, daemon=True)
        else:
            reader_thread = threading.Thread(target=serial_reader, daemon=True)
        reader_thread.start()

        # Handle Ctrl+C
        def signal_handler(sig, frame):
            running[0] = False
        signal.signal(signal.SIGINT, signal_handler)

        # ── State Machine (blocking loop) ──────────────────────────────
        current_state[0] = STATE_INIT_EMPTY
        state_start = time.time()
        prediction_buffer = deque(maxlen=DEBOUNCE_BUFFER_SIZE)
        inference_count = 0
        session_start = time.time()
        energy_threshold = 0.0120  # fallback (overwritten by adaptive calibration)

        print('\n' + '=' * 60)
        print('  CSI-HAR HEADLESS INFERENCE')
        print(f'  Calibration duration: {calib_dur}s per phase')
        print('=' * 60)

        try:
            while running[0]:
                now = time.time()
                elapsed = now - state_start

                if current_state[0] == STATE_INIT_EMPTY:
                    left = max(0, 5 - int(elapsed))
                    print(f'\r  CALIBRATION: Leave the room. Recording in {left}s...   ',
                          end='', flush=True)
                    if elapsed >= 5:
                        print()
                        calib_times.clear()
                        calib_amps.clear()
                        recording[0] = True
                        current_state[0] = STATE_RECORD_EMPTY
                        state_start = now
                        logger.info('STATE -> RECORD_EMPTY')

                elif current_state[0] == STATE_RECORD_EMPTY:
                    left = max(0, calib_dur - int(elapsed))
                    print(f'\r  RECORDING EMPTY BASELINE... {left}s left  '
                          f'[{len(calib_amps)} pkts]   ', end='', flush=True)
                    if elapsed >= calib_dur:
                        print()
                        recording[0] = False
                        if len(calib_amps) == 0:
                            logger.warning('0 packets during empty recording! Retrying.')
                            print('  ERROR: 0 packets received. Restarting calibration.')
                            current_state[0] = STATE_INIT_EMPTY
                            state_start = now
                            continue
                        empty_images, empty_energies = extract_features(calib_times, calib_amps, collect_energies=True)
                        
                        # Adaptive Energy Threshold
                        if len(empty_energies) > 0:
                            energy_threshold = max(
                                np.percentile(empty_energies, ENERGY_PERCENTILE) * ENERGY_SAFETY_MARGIN,
                                MIN_ENERGY_FLOOR,
                            )
                        else:
                            energy_threshold = MIN_ENERGY_FLOOR
                        logger.info(f'Adaptive energy threshold: {energy_threshold:.6f}')
                        print(f'  Adaptive energy threshold: {energy_threshold:.6f}')
                        if len(empty_images) == 0:
                            logger.warning('0 Empty images extracted! Retrying.')
                            print('  ERROR: 0 Empty images extracted. Restarting calibration.')
                            current_state[0] = STATE_INIT_EMPTY
                            state_start = now
                            continue
                        energy_threshold = 0.0020  # Reverted to hardcoded threshold as requested
                        logger.info(f'Extracted {len(empty_images)} Empty images.')
                        print(f'  Extracted {len(empty_images)} Empty images.')
                        current_state[0] = STATE_INIT_WALK
                        state_start = now

                elif current_state[0] == STATE_INIT_WALK:
                    left = max(0, 5 - int(elapsed))
                    print(f'\r  CALIBRATION: Start walking. Recording in {left}s...   ',
                          end='', flush=True)
                    if elapsed >= 5:
                        print()
                        calib_times.clear()
                        calib_amps.clear()
                        recording[0] = True
                        current_state[0] = STATE_RECORD_WALK
                        state_start = now
                        logger.info('STATE -> RECORD_WALK')

                elif current_state[0] == STATE_RECORD_WALK:
                    left = max(0, calib_dur - int(elapsed))
                    print(f'\r  RECORDING WALKING DATA... {left}s left  '
                          f'[{len(calib_amps)} pkts]   ', end='', flush=True)
                    if elapsed >= calib_dur:
                        print()
                        recording[0] = False
                        if len(calib_amps) == 0:
                            logger.warning('0 packets during walk recording! Retrying.')
                            print('  ERROR: 0 packets received. Restarting calibration.')
                            current_state[0] = STATE_INIT_EMPTY
                            state_start = now
                            continue
                        walk_images, walk_energies = extract_features(calib_times, calib_amps, collect_energies=True)
                        if len(walk_energies) > 0:
                            avg_walk_energy = float(np.mean(walk_energies))
                            logger.info(
                                f'Walking avg energy: {avg_walk_energy:.6f} '
                                f'(threshold: {energy_threshold:.6f}, '
                                f'ratio: {avg_walk_energy / energy_threshold:.1f}x)'
                            )
                            print(f'  Walking avg energy: {avg_walk_energy:.6f} '
                                  f'(ratio: {avg_walk_energy / energy_threshold:.1f}x vs threshold)')
                            if avg_walk_energy < energy_threshold:
                                logger.warning('Walking signal too weak! Move closer to LOS path.')
                                print('  ⚠ WARNING: Walking signal too weak!')
                        if len(walk_images) == 0:
                            logger.warning('0 Walking images extracted! Retrying.')
                            print('  ERROR: 0 Walking images extracted. Restarting calibration.')
                            current_state[0] = STATE_INIT_EMPTY
                            state_start = now
                            continue
                                
                        logger.info(f'Extracted {len(walk_images)} Walking images.')
                        print(f'  Extracted {len(walk_images)} Walking images.')
                        current_state[0] = STATE_RETRAIN
                        state_start = now

                elif current_state[0] == STATE_RETRAIN:
                    print('  FINE-TUNING NEURAL NETWORK...')
                    logger.info('STATE -> RETRAIN')
                    try:
                        X_all = np.vstack([empty_images, walk_images]) if len(empty_images) + len(walk_images) > 0 else np.empty((0, 1, 64, 64))
                        y_all = np.concatenate([
                            np.zeros(len(empty_images), dtype=np.int64),
                            np.ones(len(walk_images), dtype=np.int64),
                        ])
                        
                        print(f'  Merged: {len(empty_images)} Empty, {len(walk_images)} Walk')
                        logger.info(f'Merged: {len(empty_images)} Empty, {len(walk_images)} Walk')

                        if len(y_all) == 0:
                            print('  No samples collected. Skipping retrain.')
                            logger.info('No samples collected. Skipping retrain.')
                        else:
                            class_counts = np.bincount(y_all, minlength=2)
                            weights = 1.0 / np.maximum(class_counts, 1)
                            sample_weights = weights[y_all]
                            sampler = WeightedRandomSampler(
                                weights=sample_weights, num_samples=len(sample_weights),
                                replacement=True)

                            dataset = TensorDataset(
                                torch.tensor(X_all, dtype=torch.float32),
                                torch.tensor(y_all, dtype=torch.long))
                            dataloader = DataLoader(dataset, batch_size=32, sampler=sampler)

                            model.to(device)
                            model.train()
                            optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
                            # Empty bias: penalize errors on Empty (label 0) slightly more
                            criterion = nn.CrossEntropyLoss(
                                weight=torch.tensor([1.2, 1.0]).to(device)
                            )

                            for epoch in range(25):
                                epoch_loss = 0.0
                                n_batches = 0
                                for bx, by in dataloader:
                                    bx, by = bx.to(device), by.to(device)
                                    optimizer.zero_grad()
                                    loss = criterion(model(bx), by)
                                    loss.backward()
                                    optimizer.step()
                                    epoch_loss += loss.item()
                                    n_batches += 1
                                avg_loss = epoch_loss / max(n_batches, 1)
                                print(f'    Epoch {epoch+1}/25  loss={avg_loss:.4f}')
                                logger.info(f'Retrain epoch {epoch+1}/25 loss={avg_loss:.4f}')

                            model.eval()
                            logger.info('Transfer Learning Complete!')
                            print('  Transfer Learning Complete!')
                    except Exception as e:
                        logger.error(f'Retraining error: {e}')
                        print(f'  RETRAINING ERROR: {e}')

                    # Start Continual Learning background thread FIRST (it handles its own pausing)
                    replay_empty = empty_images.copy() if 'empty_images' in locals() else np.empty((0, 1, 64, 64))
                    replay_walk = walk_images.copy() if 'walk_images' in locals() else np.empty((0, 1, 64, 64))
                    cl_thread_ref[0] = ContinualLearningThread(
                        model=model,
                        model_lock=model_lock,
                        cl_queue=cl_queue,
                        cl_queue_lock=cl_queue_lock,
                        replay_empty=replay_empty,
                        replay_walk=replay_walk,
                        device=device,
                        logger=logger,
                    )
                    cl_thread_ref[0].start()
                    logger.info('[CONTINUAL LEARNING] Background thread launched.')

                    if is_test_mode:
                        current_state[0] = STATE_TEST_INIT_EMPTY
                        state_start = now
                        logger.info('STATE -> TEST_INIT_EMPTY')
                    else:
                        current_state[0] = STATE_INFERENCE
                        state_start = now
                        logger.info('STATE -> INFERENCE')
                        print('\n  LIVE INFERENCE STARTED')
                        print('  ' + '-' * 50)
                        
                elif current_state[0] == STATE_TEST_INIT_EMPTY:
                    test_active.set()
                    left = max(0, 5 - int(elapsed))
                    print(f'\r  TEST: Leave the room. Starting EMPTY test in {left}s...   ', end='', flush=True)
                    if elapsed >= 5:
                        print()
                        prediction_buffer.clear()
                        current_state[0] = STATE_TEST_EMPTY
                        state_start = now
                        logger.info('STATE -> TEST_EMPTY')
                        continue
                
                elif current_state[0] == STATE_TEST_INIT_WALK:
                    left = max(0, 5 - int(elapsed))
                    print(f'\r  TEST: Start walking. Starting WALK test in {left}s...   ', end='', flush=True)
                    if elapsed >= 5:
                        print()
                        prediction_buffer.clear()
                        current_state[0] = STATE_TEST_WALK
                        state_start = now
                        logger.info('STATE -> TEST_WALK')
                        continue
                        
                elif current_state[0] == STATE_TEST_COMPLETE:
                    if not getattr(cli_args, '_report_generated', False):
                        logger.info('STATE -> TEST_COMPLETE')
                        print('\n  CONTROLLED TEST COMPLETE. SAVING METRICS...')
                        
                        import analyze_logs
                        res_dir = Path(__file__).parent / 'results' / f"test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
                        res_dir.mkdir(parents=True, exist_ok=True)
                        summary_md, _ = analyze_logs.generate_report_from_log(log_file)
                        with open(res_dir / 'summary.md', 'w') as f:
                            f.write(summary_md)
                        logger.info(f"Test metrics saved to {res_dir}")
                        print(f"\n--- TEST METRICS ---\n{summary_md}\n--------------------\n")
                        cli_args._report_generated = True
                        break

                if current_state[0] in (STATE_INFERENCE, STATE_TEST_EMPTY, STATE_TEST_WALK):
                    if current_state[0] == STATE_TEST_EMPTY:
                        left = max(0, test_dur_empty - int(elapsed))
                        if elapsed >= test_dur_empty:
                            current_state[0] = STATE_TEST_INIT_WALK
                            state_start = now
                            logger.info('STATE -> TEST_INIT_WALK')
                            continue
                    elif current_state[0] == STATE_TEST_WALK:
                        left = max(0, test_dur_walk - int(elapsed))
                        if elapsed >= test_dur_walk:
                            test_active.clear()
                            current_state[0] = STATE_TEST_COMPLETE
                            state_start = now
                            continue
                            
                    # Check duration limit only in normal inference
                    if current_state[0] == STATE_INFERENCE and cli_args.duration > 0:
                        infer_elapsed = now - state_start
                        if infer_elapsed >= cli_args.duration:
                            logger.info(f'Duration limit ({cli_args.duration}s) reached.')
                            print(f'\n  Duration limit ({cli_args.duration}s) reached.')
                            break

                    if len(time_buffer) < 2:
                        time.sleep(0.1)
                        continue

                    with buffer_lock:
                        times = np.array(time_buffer)
                        amp_list = list(amp_buffer)

                    duration = times[-1] - times[0]
                    if duration < WINDOW_SECONDS:
                        time.sleep(0.1)
                        continue

                    SETTLE_SECONDS = 4.0
                    cutoff = times[-1] - min(duration, SETTLE_SECONDS)
                    valid = np.where(times >= cutoff)[0]
                    if len(valid) < 10:
                        time.sleep(0.1)
                        continue

                    w_times = times[valid]
                    if np.max(np.diff(w_times)) > 0.50:
                        time.sleep(0.1)
                        continue

                    w_amps = np.array([amp_list[i] for i in valid])

                    try:
                        rel = w_times - w_times[0]
                        filt, _ = dsp_pipeline.preprocess(w_amps, rel)
                        pca_feat = dsp_pipeline.pca.transform(filt)
                        target = int(WINDOW_SECONDS * dsp_pipeline.target_fs)
                        if pca_feat.shape[0] > target:
                            pca_feat = pca_feat[-target:]
                        elif pca_feat.shape[0] < target:
                            pad = np.tile(pca_feat[-1], (target - pca_feat.shape[0], 1))
                            pca_feat = np.vstack([pca_feat, pad])
                    except Exception as e:
                        logger.error(f'DSP error: {e}')
                        time.sleep(0.1)
                        continue

                    try:
                        imgs, _ = rp_transformer.transform(pca_feat)
                        if imgs.shape[0] < 1:
                            time.sleep(0.1)
                            continue
                        tensor_in = torch.tensor(imgs[:1], dtype=torch.float32).to(device)
                    except Exception as e:
                        logger.error(f'Feature error: {e}')
                        time.sleep(0.1)
                        continue

                    with torch.no_grad():
                        with model_lock:
                            logits = model(tensor_in)
                        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                        
                        mti_energy = float(np.mean(np.var(pca_feat, axis=0)))
                        
                        # Physical DSP Override: Energy too low to be human walking
                        if mti_energy < energy_threshold:
                            pred_idx = 0
                        else:
                            # Confidence thresholding: only predict Walking if prob > 0.55
                            if probs[1] > WALKING_CONFIDENCE_THRESHOLD:
                                pred_idx = 1
                            else:
                                pred_idx = 0

                    # Shannon Entropy of the 2-class probability distribution
                    eps = 1e-9
                    entropy = -(probs[0] * math.log2(probs[0] + eps)
                                 + probs[1] * math.log2(probs[1] + eps))

                    prediction_buffer.append(pred_idx)
                    votes = np.bincount(list(prediction_buffer), minlength=2)
                    debounced = int(np.argmax(votes))

                    gt_label = None
                    test_phase = None
                    if current_state[0] in [STATE_TEST_INIT_EMPTY, STATE_TEST_EMPTY, STATE_TEST_INIT_WALK, STATE_TEST_WALK]:
                        test_phase = STATE_NAMES.get(current_state[0])
                        if current_state[0] == STATE_TEST_EMPTY:
                            gt_label = "EMPTY"
                        elif current_state[0] == STATE_TEST_WALK:
                            gt_label = "WALKING"

                    # Temporal CL Gate
                    if cl_cooldown[0] > 0:
                        cl_cooldown[0] -= 1
                    else:
                        reason = None
                        if pred_idx != 0:
                            reason = "walking_prediction"
                        elif debounced != 0:
                            reason = "debounced_walking"
                        elif mti_energy >= energy_threshold:
                            reason = "energy_above_threshold"
                        elif probs[0] < EMPTY_PSEUDO_LABEL_THRESHOLD:
                            reason = "empty_confidence_below_threshold"
                            
                        is_stable_empty = (reason is None)
                        
                        if is_stable_empty:
                            cl_candidates.append(imgs[0])
                            # Require sustained low-energy period before pseudo-labeling
                            cl_seconds_stable = len(cl_candidates) * 0.1  # 10 Hz inference approx
                            if (len(cl_candidates) >= CL_MIN_STABLE_FRAMES and
                                    cl_seconds_stable >= CL_ENERGY_STABILITY_WINDOW):
                                with cl_queue_lock:
                                    cl_queue.append(cl_candidates[-1])
                                logger.info(f"[CL GATE] Accepted pseudo-label (run length {len(cl_candidates)})")
                                cl_candidates.clear()
                                cl_cooldown[0] = CL_MIN_STABLE_FRAMES
                        else:
                            if len(cl_candidates) > 0:
                                logger.debug(f"[CL GATE] Rejected pending run (length {len(cl_candidates)}). Reason: {reason}")
                            cl_candidates.clear()
                    inference_count += 1
                    
                    

                    infer_data = {
                        'n': inference_count,
                        'raw': LABEL_NAMES[pred_idx],
                        'debounced': LABEL_NAMES[debounced],
                        'probs': [round(float(p), 4) for p in probs],
                        'entropy': round(float(entropy), 4),
                        'mti_energy': round(mti_energy, 4),
                        'energy_threshold': round(energy_threshold, 6),
                        'cl_buffer_size': len(cl_queue),
                        'pkts': packet_count[0],
                        'ground_truth': gt_label,
                        'test_phase': test_phase,
                        'session_type': "synthetic_mock" if cli_args.mock else ("controlled_hardware_test" if is_test_mode else "unlabeled_live"),
                        'cl_candidate_run_length': len(cl_candidates),
                        'cl_rejection_reason': reason if (cl_cooldown[0] == 0 and not is_stable_empty) else None,
                        'cl_cooldown': cl_cooldown[0],
                    }
                    logger.debug(f'INFERENCE {json.dumps(infer_data)}')

                    if inference_count <= 5 or inference_count % 20 == 0:
                        label = LABEL_NAMES[debounced]
                        print(f'  [{inference_count:>5d}] {label:<10s} | '
                              f'raw={LABEL_NAMES[pred_idx]:<10s} | '
                              f'P=[{probs[0]:.2f}, {probs[1]:.2f}] | '
                              f'pkts={packet_count[0]}')

                    time.sleep(0.1)

                time.sleep(0.05)

        except KeyboardInterrupt:
            pass

        running[0] = False
        # Stop Continual Learning thread
        if cl_thread_ref[0] is not None:
            cl_thread_ref[0].stop()
            cl_thread_ref[0].join(timeout=5)
        uptime = time.time() - session_start
        summary = {
            'total_packets': packet_count[0],
            'total_inferences': inference_count,
            'uptime_seconds': round(uptime, 1),
            'final_state': STATE_NAMES.get(current_state[0], 'UNKNOWN'),
        }
        logger.info(f'SESSION SUMMARY {json.dumps(summary)}')
        logger.info('Session ended.')
        print(f'\n  Session Summary: {json.dumps(summary, indent=2)}')
        print(f'  Log file: {log_file}')

    else:
        # ── GUI Mode ───────────────────────────────────────────────────
        app = QApplication(sys.argv)
        window = Dashboard(calib_duration=calib_dur, is_test_mode=is_test_mode)
        window.show()
        sys.exit(app.exec_())
