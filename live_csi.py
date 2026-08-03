import serial
import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from collections import deque
import sys

SERIAL_PORT = '/dev/ttyUSB1' 
BAUD_RATE = 115200

TARGET_SUBCARRIER = 15 
HISTORY_LENGTH = 300 
amplitude_history = deque([0]*HISTORY_LENGTH, maxlen=HISTORY_LENGTH)

def process_csi_string(csi_string):
    try:
        array_str = csi_string.split('[')[1].split(']')[0]
        raw_data = np.array([int(x) for x in array_str.split() if x])
        imaginary = raw_data[0::2]
        real = raw_data[1::2]
        return np.sqrt(imaginary**2 + real**2)
    except Exception:
        return None

def main():
    print(f"Connecting to {SERIAL_PORT}...")
    try:
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

    plt.ion()
    fig, ax = plt.subplots(figsize=(10, 6))
    line, = ax.plot(range(HISTORY_LENGTH), amplitude_history, lw=2, color='red')
    
    # Add a text box to the graph for live numbers
    info_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12,
                        verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    ax.set_title(f"Time-Series: Wi-Fi Motion Monitor (Subcarrier {TARGET_SUBCARRIER})")
    ax.set_xlabel("Time (Recent Packets)")
    ax.set_ylabel("Amplitude")
    ax.set_ylim(10, 40)
    plt.show()
    
    print(f"{'PACKET':<10} | {'RAW AMP':<10} | {'MEAN (50p)':<12} | {'STD DEV (MOTION)':<18} | {'STATUS'}")
    print("-" * 75)
    
    packet_count = 0
    try:
        while True:
            line_bytes = ser.readline()
            if not line_bytes:
                continue
                
            line_str = line_bytes.decode('utf-8', errors='ignore').strip()
            
            if line_str.startswith("CSI_DATA"):
                amplitude_data = process_csi_string(line_str)
                
                if amplitude_data is not None and len(amplitude_data) > TARGET_SUBCARRIER:
                    subcarrier_amp = amplitude_data[TARGET_SUBCARRIER]
                    amplitude_history.append(subcarrier_amp)
                    packet_count += 1
                    
                    # Calculate rolling statistics every packet (using the last 50 packets)
                    if packet_count > 50:
                        recent_window = list(amplitude_history)[-50:]
                        rolling_mean = np.mean(recent_window)
                        rolling_std = np.std(recent_window)
                        
                        # Threshold logic (Adjust this 3.0 threshold based on your room's baseline)
                        status = "🚨 MOTION DETECTED" if rolling_std > 3.0 else "Still"
                        
                        # Print to terminal every 5 packets so it's readable
                        if packet_count % 5 == 0:
                            print(f"{packet_count:<10} | {subcarrier_amp:<10.2f} | {rolling_mean:<12.2f} | {rolling_std:<18.2f} | {status}")
                            
                            # Update graph UI
                            line.set_ydata(amplitude_history)
                            info_text.set_text(f"Raw Amp: {subcarrier_amp:.2f}\nMean: {rolling_mean:.2f}\nMotion (StdDev): {rolling_std:.2f}")
                            
                            max_amp = max(amplitude_history)
                            min_amp = min(amplitude_history)
                            ax.set_ylim(min_amp - 5, max_amp + 5)

                            fig.canvas.draw()
                            fig.canvas.flush_events()
                            
    except KeyboardInterrupt:
        print("\nStopping data collection.")
    finally:
        ser.close()
        plt.ioff()
        plt.show()

if __name__ == '__main__':
    main()