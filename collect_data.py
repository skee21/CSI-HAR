#!/usr/bin/env python3
"""
collect_data.py - Automated CSI Data Collection & Labeling Tool

Phase 1 of the Wi-Fi CSI Human Presence & Fall Detection Pipeline.

Reads all subcarriers from an ESP32 serial stream, provides a PyQt5 GUI
for real-time keyboard-driven labeling (Empty / Walking / Falling), and
saves labeled amplitude tensors to disk as compressed NumPy .npz files
in configurable chunks.

Usage:
    python collect_data.py [--port /dev/ttyUSB1] [--baud 115200]
                           [--duration 10] [--no-plot] [--data-dir data/raw]

Controls:
    E         - Record "Empty Room" for the set duration
    W         - Record "Walking" for the set duration
    F         - Record "Falling" for the set duration
    Space     - Cancel current recording
    P         - Toggle live heatmap
    Q         - Quit
"""

import sys
import os
import argparse
import time
import numpy as np
import serial
from datetime import datetime

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QProgressBar, QSpinBox, QCheckBox,
    QGroupBox, QTextEdit, QSizePolicy,
)
from PyQt5.QtCore import Qt, QObject, pyqtSignal, QTimer
from PyQt5.QtGui import QFont, QColor, QPalette

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_PORT = "/dev/ttyUSB1"
DEFAULT_TX_PORT = "/dev/ttyUSB0"
DEFAULT_BAUD = 460800
DEFAULT_DURATION = 10        # seconds per recording session
DEFAULT_DATA_DIR = "data/raw"
CHUNK_SIZE = 500             # packets per auto-save chunk
HEATMAP_HISTORY = 200        # recent packets visible on heatmap

LABELS = {
    Qt.Key_E: "empty",
    Qt.Key_W: "walking",
    Qt.Key_F: "falling",
}

LABEL_COLORS = {
    "empty":   "#4CAF50",    # green
    "walking": "#2196F3",    # blue
    "falling": "#F44336",    # red
    "idle":    "#9E9E9E",    # gray
}


# ---------------------------------------------------------------------------
# CSI parser
# ---------------------------------------------------------------------------
def parse_csi(csi_line: str):
    """Return amplitude array for *all* subcarriers, or None on failure."""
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


# ---------------------------------------------------------------------------
# Serial reader -- QTimer in the main thread (no QThread needed)
# ---------------------------------------------------------------------------
class SerialReader(QObject):
    """Polls the serial port from the main-thread event loop via QTimer.

    This mirrors the architecture of live_csi.py (which works) and avoids
    any QThread / GIL contention issues with pyserial on Linux.
    """

    data_received = pyqtSignal(object, float)   # (amplitude ndarray, timestamp)
    error_occurred = pyqtSignal(str)
    connection_status = pyqtSignal(bool)

    def __init__(self, port: str, baud_rate: int, tx_port: str = "",
                 parent=None):
        super().__init__(parent)
        self.port = port
        self.baud_rate = baud_rate
        self.tx_port = tx_port
        self._ser = None
        self._buf = b""
        self._timer = QTimer(self)
        self._timer.setInterval(10)       # poll at ~100 Hz
        self._timer.timeout.connect(self._poll)
        self._dbg_polls = 0
        self._dbg_csi = 0
        self._dbg_lines = 0

    def start(self):
        """Open RX port, wait for AP, then reset TX so it connects."""
        try:
            # timeout=0 => fully non-blocking reads
            self._ser = serial.Serial(self.port, self.baud_rate, timeout=0)
            self._ser.dtr = False
            self._ser.rts = False
            print(f"[SERIAL] Opened RX {self.port} (AP will boot ~1s)")

            # Wait for the RX AP to fully boot (~1.5s from reset)
            time.sleep(2.0)
            self._ser.reset_input_buffer()

            # Now reset the TX station so it connects to the fresh AP.
            # Opening the TX port toggles DTR which resets the TX ESP32.
            # The TX boots, finds the AP on SSID 'myssid', and connects.
            if self.tx_port:
                try:
                    print(f"[SERIAL] Resetting TX on {self.tx_port}...")
                    tx = serial.Serial(self.tx_port, self.baud_rate, timeout=0)
                    tx.dtr = False
                    tx.rts = False
                    time.sleep(1.5)   # let TX boot and start connecting
                    tx.close()
                    print("[SERIAL] TX reset done, waiting for connection...")
                    time.sleep(1.0)   # give TX time to join AP
                except serial.SerialException as exc:
                    print(f"[SERIAL] TX port warning (non-fatal): {exc}")

            # Clear any boot messages from RX buffer
            self._ser.reset_input_buffer()
            self._buf = b""

            self.connection_status.emit(True)
            self._timer.start()
            print("[SERIAL] Polling started, waiting for CSI...")
        except serial.SerialException as exc:
            print(f"[SERIAL] Cannot open {self.port}: {exc}")
            self.error_occurred.emit(f"Cannot open {self.port}: {exc}")
            self.connection_status.emit(False)

    def stop(self):
        """Stop polling and close the port."""
        self._timer.stop()
        if self._ser and self._ser.is_open:
            self._ser.close()
        self.connection_status.emit(False)

    # ---- timer callback (runs in main thread) ------------------------------
    def _poll(self):
        if not self._ser or not self._ser.is_open:
            return
        try:
            self._dbg_polls += 1
            waiting = self._ser.in_waiting

            # Debug: print poll status periodically
            if self._dbg_polls <= 5 or self._dbg_polls == 50:
                print(
                    f"[POLL] #{self._dbg_polls} in_waiting={waiting} "
                    f"lines={self._dbg_lines} csi={self._dbg_csi}"
                )

            if waiting == 0:
                return
            if waiting > 16384:
                self._ser.reset_input_buffer()
                self._buf = b""
                self.error_occurred.emit(
                    "Serial buffer overflow - cleared"
                )
                return

            chunk = self._ser.read(waiting)
            if not chunk:
                return

            self._buf += chunk

            # Process every complete line
            while b"\n" in self._buf:
                raw_line, self._buf = self._buf.split(b"\n", 1)
                line_str = raw_line.decode("utf-8", errors="ignore").strip()
                self._dbg_lines += 1

                # Debug: print first few lines regardless of content
                if self._dbg_lines <= 3:
                    print(f"[SERIAL] line {self._dbg_lines}: {line_str[:80]!r}")

                if line_str.startswith("CSI_DATA"):
                    amps = parse_csi(line_str)
                    if amps is not None:
                        self._dbg_csi += 1
                        self.data_received.emit(amps, time.time())
                        if self._dbg_csi <= 3:
                            print(
                                f"[SERIAL] CSI packet #{self._dbg_csi}: "
                                f"{len(amps)} subcarriers"
                            )

        except serial.SerialException as exc:
            self.error_occurred.emit(f"Serial error: {exc}")
            print(f"[SERIAL] Error: {exc}")


# ---------------------------------------------------------------------------
# Heatmap canvas
# ---------------------------------------------------------------------------
class HeatmapCanvas(FigureCanvas):
    """Live scrolling heatmap of CSI amplitude across all subcarriers."""

    def __init__(self, parent=None):
        self.fig = Figure(figsize=(8, 4), dpi=100)
        self.fig.patch.set_facecolor("#1e1e2e")
        self.ax = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)

        self._history = None
        self._num_sub = None
        self._im = None
        self._init_axes()

    def _init_axes(self):
        self.ax.set_facecolor("#1e1e2e")
        self.ax.set_title(
            "Live CSI Amplitude Heatmap (All Subcarriers)",
            color="white", fontsize=12, fontweight="bold",
        )
        self.ax.set_xlabel("Subcarrier Index", color="white")
        self.ax.set_ylabel("Time (recent packets)", color="white")
        self.ax.tick_params(colors="white")
        self.fig.tight_layout()

    def update_heatmap(self, amplitudes: np.ndarray):
        n = len(amplitudes)
        amplitudes = np.abs(amplitudes)

        if self._history is None or self._num_sub != n:
            self._num_sub = n
            self._history = np.zeros(
                (HEATMAP_HISTORY, n), dtype=np.float32
            )
            if self._im is not None:
                self._im.remove()
                self._im = None

        self._history = np.roll(self._history, -1, axis=0)
        self._history[-1, :] = amplitudes

        if self._im is None:
            self._im = self.ax.imshow(
                self._history, aspect="auto", cmap="inferno",
                interpolation="nearest", origin="lower",
            )
            self.fig.colorbar(self._im, ax=self.ax, label="Amplitude", pad=0.02)
        else:
            self._im.set_data(self._history)
            pos = self._history[self._history > 0]
            if pos.size:
                self._im.set_clim(np.percentile(pos, 5), np.percentile(pos, 95))

        self.draw_idle()


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    """PyQt5 application for CSI data collection and labeling."""

    def __init__(self, args):
        super().__init__()
        self.args = args

        # ---- state ---------------------------------------------------------
        self.current_label = "idle"
        self.is_recording = False
        self.record_start_time = 0.0
        self.record_duration = args.duration
        self.packet_count = 0
        self.recorded_packets = 0
        self.files_saved = 0
        self.session_id = ""
        self.chunk_index = 0
        self.show_plot = not args.no_plot

        # ---- data buffers --------------------------------------------------
        self._amp_buf: list[np.ndarray] = []
        self._ts_buf: list[float] = []
        self._lbl_buf: list[str] = []

        os.makedirs(args.data_dir, exist_ok=True)

        self._build_ui()
        self._start_serial()
        self._start_timers()

        self.setWindowTitle("CSI Data Collector - Phase 1")
        self.resize(1100, 720)
        self.show()

    # ================================================================ UI ====
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        # ---- left panel: controls ------------------------------------------
        left = QVBoxLayout()
        left.setSpacing(12)

        self._lbl_conn = QLabel("Connecting...")
        self._lbl_conn.setFont(QFont("Monospace", 13, QFont.Bold))
        self._lbl_conn.setAlignment(Qt.AlignCenter)
        self._lbl_conn.setStyleSheet(
            "background:#FFA726; color:black; padding:10px; border-radius:6px;"
        )
        left.addWidget(self._lbl_conn)

        self._lbl_state = QLabel("IDLE")
        self._lbl_state.setFont(QFont("Monospace", 26, QFont.Bold))
        self._lbl_state.setAlignment(Qt.AlignCenter)
        self._lbl_state.setMinimumHeight(80)
        self._style_state("idle")
        left.addWidget(self._lbl_state)

        self._progress = QProgressBar()
        self._progress.setRange(0, 100)
        self._progress.setValue(0)
        self._progress.setFormat("Not Recording")
        self._progress.setStyleSheet("""
            QProgressBar {
                border:2px solid #555; border-radius:5px;
                text-align:center; height:25px;
                background:#2d2d3d; color:white;
            }
            QProgressBar::chunk { background:#4CAF50; border-radius:3px; }
        """)
        left.addWidget(self._progress)

        dur_row = QHBoxLayout()
        dur_row.addWidget(QLabel("Record duration (s):"))
        self._spin_dur = QSpinBox()
        self._spin_dur.setRange(1, 120)
        self._spin_dur.setValue(self.record_duration)
        self._spin_dur.valueChanged.connect(self._on_duration_changed)
        dur_row.addWidget(self._spin_dur)
        left.addLayout(dur_row)

        grp = QGroupBox("Recording Controls  (keyboard shortcuts)")
        grp_lay = QVBoxLayout()

        self._btn_empty = self._make_btn(
            "Empty Room  [E]", LABEL_COLORS["empty"],
            lambda: self._begin_recording("empty"),
        )
        grp_lay.addWidget(self._btn_empty)

        self._btn_walk = self._make_btn(
            "Walking  [W]", LABEL_COLORS["walking"],
            lambda: self._begin_recording("walking"),
        )
        grp_lay.addWidget(self._btn_walk)

        self._btn_fall = self._make_btn(
            "Falling  [F]", LABEL_COLORS["falling"],
            lambda: self._begin_recording("falling"),
        )
        grp_lay.addWidget(self._btn_fall)

        self._btn_cancel = QPushButton("Cancel Recording  [Space]")
        self._btn_cancel.setFont(QFont("Sans", 11))
        self._btn_cancel.setMinimumHeight(38)
        self._btn_cancel.setStyleSheet(
            "background:#757575; color:white; border-radius:6px;"
        )
        self._btn_cancel.clicked.connect(self._cancel_recording)
        self._btn_cancel.setEnabled(False)
        grp_lay.addWidget(self._btn_cancel)

        grp.setLayout(grp_lay)
        left.addWidget(grp)

        stats = QGroupBox("Statistics")
        sl = QVBoxLayout()
        self._lbl_pkts = QLabel("Total Packets: 0")
        self._lbl_rec = QLabel("Recorded Packets: 0")
        self._lbl_subs = QLabel("Subcarriers: --")
        self._lbl_files = QLabel("Files Saved: 0")
        for w in (self._lbl_pkts, self._lbl_rec, self._lbl_subs, self._lbl_files):
            sl.addWidget(w)
        stats.setLayout(sl)
        left.addWidget(stats)

        self._chk_plot = QCheckBox("Show Live Heatmap  [P]")
        self._chk_plot.setChecked(self.show_plot)
        self._chk_plot.toggled.connect(self._toggle_plot)
        left.addWidget(self._chk_plot)

        left.addStretch()

        # ---- right panel: heatmap + log ------------------------------------
        right = QVBoxLayout()

        self._heatmap = HeatmapCanvas()
        self._heatmap.setVisible(self.show_plot)
        self._heatmap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        right.addWidget(self._heatmap)

        self._log = QTextEdit()
        self._log.setReadOnly(True)
        self._log.setMaximumHeight(130)
        self._log.setFont(QFont("Monospace", 9))
        self._log.setStyleSheet("background:#1a1a2e; color:#00ff88;")
        right.addWidget(self._log)

        left_w = QWidget()
        left_w.setLayout(left)
        left_w.setFixedWidth(360)
        right_w = QWidget()
        right_w.setLayout(right)

        root.addWidget(left_w)
        root.addWidget(right_w, stretch=1)

        self.setStyleSheet("""
            QMainWindow { background:#1e1e2e; }
            QWidget     { color:#cdd6f4; }
            QGroupBox   {
                border:1px solid #555; border-radius:6px;
                margin-top:10px; padding-top:15px; font-weight:bold;
            }
            QGroupBox::title {
                subcontrol-origin:margin; left:10px; padding:0 5px;
            }
            QLabel    { font-size:12px; }
            QSpinBox  {
                background:#2d2d3d; border:1px solid #555;
                border-radius:4px; padding:4px; color:white;
            }
            QCheckBox { font-size:12px; spacing:8px; }
        """)

    @staticmethod
    def _make_btn(text: str, color: str, slot) -> QPushButton:
        btn = QPushButton(text)
        btn.setFont(QFont("Sans", 13))
        btn.setMinimumHeight(50)
        btn.setStyleSheet(
            f"background:{color}; color:white; border-radius:6px;"
        )
        btn.clicked.connect(slot)
        return btn

    # ============================================================ serial ====
    def _start_serial(self):
        self._serial = SerialReader(
            self.args.port, self.args.baud,
            tx_port=self.args.tx_port,
        )
        self._serial.data_received.connect(self._on_data)
        self._serial.error_occurred.connect(self._log_msg)
        self._serial.connection_status.connect(self._on_conn)
        self._serial.start()

    # ============================================================ timers ====
    def _start_timers(self):
        self._rec_timer = QTimer()
        self._rec_timer.setInterval(100)
        self._rec_timer.timeout.connect(self._tick_recording)

        self._plot_timer = QTimer()
        self._plot_timer.setInterval(100)
        self._plot_timer.timeout.connect(self._tick_plot)
        self._pending_amps: np.ndarray | None = None
        if self.show_plot:
            self._plot_timer.start()

    # ======================================================== keyboard ======
    def keyPressEvent(self, event):
        key = event.key()
        if key in LABELS:
            self._begin_recording(LABELS[key])
        elif key == Qt.Key_Space:
            self._cancel_recording()
        elif key == Qt.Key_P:
            self._chk_plot.toggle()
        elif key == Qt.Key_Q:
            self.close()
        else:
            super().keyPressEvent(event)

    # ======================================================= recording =====
    def _begin_recording(self, label: str):
        if self.is_recording:
            self._log_msg(
                f"Already recording '{self.current_label}'. "
                "Cancel first or wait for it to finish."
            )
            return

        self.current_label = label
        self.is_recording = True
        self.record_start_time = time.time()
        self.recorded_packets = 0
        self.chunk_index = 0
        self.session_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self._amp_buf.clear()
        self._ts_buf.clear()
        self._lbl_buf.clear()

        self._style_state(label)
        self._lbl_state.setText(f"REC: {label.upper()}")
        self._btn_cancel.setEnabled(True)
        self._rec_timer.start()

        self._log_msg(
            f">> Recording '{label}' for {self.record_duration}s "
            f"(session {self.session_id})"
        )

    def _cancel_recording(self):
        if self.is_recording:
            self._end_recording(cancelled=True)

    def _end_recording(self, *, cancelled: bool = False):
        self._rec_timer.stop()
        self.is_recording = False
        self._flush_buffer()

        label = self.current_label
        self.current_label = "idle"
        self._style_state("idle")
        self._lbl_state.setText("IDLE")
        self._btn_cancel.setEnabled(False)
        self._progress.setValue(0)
        self._progress.setFormat("Not Recording")

        verb = "cancelled" if cancelled else "complete"
        self._log_msg(
            f"Recording '{label}' {verb}! "
            f"{self.recorded_packets} packets saved."
        )

    def _tick_recording(self):
        if not self.is_recording:
            return
        elapsed = time.time() - self.record_start_time
        pct = min(100, int(elapsed / self.record_duration * 100))
        remaining = max(0.0, self.record_duration - elapsed)
        self._progress.setValue(pct)
        self._progress.setFormat(
            f"Recording {self.current_label.upper()} -- {remaining:.1f}s left"
        )
        if elapsed >= self.record_duration:
            self._end_recording(cancelled=False)

    # ======================================================== data slot =====
    def _on_data(self, amplitudes: np.ndarray, timestamp: float):
        self.packet_count += 1
        self._lbl_pkts.setText(f"Total Packets: {self.packet_count}")
        self._lbl_subs.setText(f"Subcarriers: {len(amplitudes)}")

        if self.show_plot:
            self._pending_amps = amplitudes

        if self.is_recording:
            self._amp_buf.append(amplitudes.copy())
            self._ts_buf.append(timestamp)
            self._lbl_buf.append(self.current_label)

            self.recorded_packets += 1
            self._lbl_rec.setText(f"Recorded Packets: {self.recorded_packets}")

            if len(self._amp_buf) >= CHUNK_SIZE:
                self._flush_buffer()

    # ======================================================= persistence ====
    def _flush_buffer(self):
        if not self._amp_buf:
            return
        amp_list = list(self._amp_buf)
        ts_list = list(self._ts_buf)
        lbl_list = list(self._lbl_buf)
        self._amp_buf.clear()
        self._ts_buf.clear()
        self._lbl_buf.clear()

        # Handle packets with inconsistent subcarrier counts by padding
        lengths = {len(a) for a in amp_list}
        if len(lengths) > 1:
            max_len = max(lengths)
            amp_list = [
                np.pad(a, (0, max_len - len(a))) if len(a) < max_len else a
                for a in amp_list
            ]
            self._log_msg(
                f"Padded packets to {max_len} subcarriers "
                f"(saw sizes {sorted(lengths)})"
            )

        amplitudes = np.stack(amp_list).astype(np.float32)
        timestamps = np.array(ts_list, dtype=np.float64)
        labels = np.array(lbl_list, dtype="U10")

        label_tag = labels[0] if len(set(labels)) == 1 else "mixed"
        fname = f"{label_tag}_{self.session_id}_chunk{self.chunk_index:03d}.npz"
        fpath = os.path.join(self.args.data_dir, fname)

        np.savez_compressed(
            fpath, amplitudes=amplitudes, timestamps=timestamps, labels=labels
        )

        self.chunk_index += 1
        self.files_saved += 1
        self._lbl_files.setText(f"Files Saved: {self.files_saved}")
        self._log_msg(
            f"Saved {fpath}  ({amplitudes.shape[0]} pkts, "
            f"{amplitudes.shape[1]} subs)"
        )

    # ========================================================== plotting ====
    def _tick_plot(self):
        if self._pending_amps is not None and self.show_plot:
            self._heatmap.update_heatmap(self._pending_amps)
            self._pending_amps = None

    def _toggle_plot(self, checked: bool):
        self.show_plot = checked
        self._heatmap.setVisible(checked)
        if checked:
            self._plot_timer.start()
        else:
            self._plot_timer.stop()
        self._log_msg("Plot " + ("enabled" if checked else "disabled"))

    # =========================================================== helpers ====
    def _on_conn(self, connected: bool):
        if connected:
            self._lbl_conn.setText(f"Connected: {self.args.port}")
            self._lbl_conn.setStyleSheet(
                "background:#4CAF50; color:white; padding:10px; border-radius:6px;"
            )
        else:
            self._lbl_conn.setText(f"Disconnected: {self.args.port}")
            self._lbl_conn.setStyleSheet(
                "background:#F44336; color:white; padding:10px; border-radius:6px;"
            )

    def _on_duration_changed(self, value: int):
        self.record_duration = value

    def _style_state(self, label: str):
        c = LABEL_COLORS.get(label, LABEL_COLORS["idle"])
        self._lbl_state.setStyleSheet(
            f"background:{c}; color:white; padding:10px; "
            f"border-radius:10px; font-size:26px; font-weight:bold;"
        )

    def _log_msg(self, msg: str):
        ts = datetime.now().strftime("%H:%M:%S")
        self._log.append(f"[{ts}] {msg}")
        sb = self._log.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ========================================================= shutdown =====
    def closeEvent(self, event):
        if self.is_recording:
            self._end_recording(cancelled=True)
        self._serial.stop()
        self._rec_timer.stop()
        self._plot_timer.stop()
        event.accept()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Phase 1 - CSI Data Collection & Labeling"
    )
    p.add_argument("--port", default=DEFAULT_PORT,
                   help=f"RX serial port (default: {DEFAULT_PORT})")
    p.add_argument("--tx-port", default=DEFAULT_TX_PORT,
                   help=f"TX serial port for auto-reset (default: {DEFAULT_TX_PORT}). "
                        "Set to '' to skip TX reset.")
    p.add_argument("--baud", type=int, default=DEFAULT_BAUD,
                   help=f"Baud rate (default: {DEFAULT_BAUD})")
    p.add_argument("--duration", type=int, default=DEFAULT_DURATION,
                   help=f"Recording duration in seconds (default: {DEFAULT_DURATION})")
    p.add_argument("--no-plot", action="store_true",
                   help="Disable live heatmap on startup")
    p.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                   help=f"Output directory for .npz files (default: {DEFAULT_DATA_DIR})")
    return p.parse_args()


def main():
    args = parse_args()

    print("CSI Data Collector - Phase 1")
    print(f"  Port:     {args.port}")
    print(f"  Baud:     {args.baud}")
    print(f"  Duration: {args.duration}s")
    print(f"  Data dir: {args.data_dir}")
    print(f"  Plot:     {'disabled' if args.no_plot else 'enabled'}")
    print()

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    pal = QPalette()
    pal.setColor(QPalette.Window,          QColor(30, 30, 46))
    pal.setColor(QPalette.WindowText,      QColor(205, 214, 244))
    pal.setColor(QPalette.Base,            QColor(30, 30, 46))
    pal.setColor(QPalette.AlternateBase,   QColor(45, 45, 61))
    pal.setColor(QPalette.Text,            QColor(205, 214, 244))
    pal.setColor(QPalette.Button,          QColor(45, 45, 61))
    pal.setColor(QPalette.ButtonText,      QColor(205, 214, 244))
    pal.setColor(QPalette.Highlight,       QColor(137, 180, 250))
    pal.setColor(QPalette.HighlightedText, QColor(30, 30, 46))
    app.setPalette(pal)

    window = MainWindow(args)            # noqa: F841
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
