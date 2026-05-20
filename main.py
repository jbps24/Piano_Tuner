import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import sounddevice as sd
import numpy as np
import librosa
import json
import threading
import os
import time
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Constants from the paper
SAMPLE_RATE = 44100
RECORDING_TIME = 5
AMPLITUDE_THRESHOLD = 0.0015
BINS_PER_OCTAVE = 1200
FREQ_MIN = 10.0
FREQ_MAX = 12000.0

# All 88 keys (A0 to C8)
NOTES = [f"{n}{o}" for o in range(0, 9) for n in ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]]
NOTES = NOTES[9:97]  # A0 to C8

def get_nominal_freq(note_index):
    return 440.0 * (2 ** ((note_index - 48) / 12))

def get_tuning_instructions(note_name):
    note_idx = NOTES.index(note_name)
    if note_idx < 10:
        return "Single string. No mutes needed. Tune this single string to the target peak."
    elif note_idx < 20:
        return "Double strings. \n1. Mute the LEFT string.\n2. Tune the RIGHT (Center) string to the app's target.\n3. Remove mute and tune LEFT string by ear to match RIGHT."
    else:
        return ("Triple strings.\n1. Insert mutes to silence LEFT and RIGHT strings.\n"
                "2. Tune the CENTER string to the app's target peak.\n"
                "3. Remove LEFT mute, tune LEFT string to match CENTER.\n"
                "4. Remove RIGHT mute, tune RIGHT string to match the pair.")

def a_weighting(f):
    if f < 1.0: return 0.0
    f2 = f**2
    num = (12200**2) * (f**4)
    den = (f2 + 20.6**2) * (f2 + 12200**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2))
    return num / den

class EntropyTunerEngine:
    def __init__(self):
        self.spectra = {}
        self.current_pitches = np.zeros(88)
        self.is_optimized = False
        
    def compute_log_spectrum(self, audio):
        spectrum = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))**2
        freqs = np.fft.rfftfreq(len(audio), 1 / SAMPLE_RATE)
        num_bins = int(BINS_PER_OCTAVE * np.log2(FREQ_MAX / FREQ_MIN))
        log_spec = np.zeros(num_bins)
        valid_idx = freqs >= FREQ_MIN
        m_vals = (BINS_PER_OCTAVE * np.log2(freqs[valid_idx] / FREQ_MIN)).astype(int)
        for i, m in enumerate(m_vals):
            if m < num_bins:
                f = freqs[valid_idx][i]
                weight = a_weighting(f)
                log_spec[m] += spectrum[valid_idx][i] * (weight**2)
        if np.sum(log_spec) > 0:
            log_spec /= np.sum(log_spec)
        return log_spec

    def get_total_entropy(self, pitches):
        num_bins = int(BINS_PER_OCTAVE * np.log2(FREQ_MAX / FREQ_MIN))
        combined_ps = np.zeros(num_bins)
        for idx, log_spec in self.spectra.items():
            shift = int(pitches[idx])
            if shift == 0:
                combined_ps += log_spec
            elif shift > 0:
                combined_ps[shift:] += log_spec[:-shift]
            else:
                combined_ps[:shift] += log_spec[-shift:]
        total_sum = np.sum(combined_ps)
        if total_sum == 0: return float('inf')
        pm = combined_ps / total_sum
        mask = pm > 1e-12
        return -np.sum(pm[mask] * np.log(pm[mask]))

    def optimize(self, iterations=10000, callback=None):
        if not self.spectra: return
        current_entropy = self.get_total_entropy(self.current_pitches)
        recorded_notes = list(self.spectra.keys())
        for i in range(iterations):
            note_idx = np.random.choice(recorded_notes)
            if note_idx == 48: continue
            change = np.random.choice([-1, 1])
            new_pitches = self.current_pitches.copy()
            new_pitches[note_idx] += change
            new_entropy = self.get_total_entropy(new_pitches)
            if new_entropy < current_entropy:
                self.current_pitches = new_pitches
                current_entropy = new_entropy
            if callback and i % 500 == 0:
                callback(i, current_entropy, self.current_pitches)
        self.is_optimized = True

class PianoApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Entropy Piano Tuner - Pro Edition")
        self.engine = EntropyTunerEngine()
        
        # Professional Sequence: A4, then A3-A4 Octave, then Treble expansion, then Bass expansion
        self.sequence = [48] + list(range(36, 48)) + list(range(49, 88)) + list(range(35, -1, -1))
        self.seq_index = 0
        self.current_note_idx = self.sequence[self.seq_index]
        
        self.is_recording = False
        self.stop_recording_event = threading.Event()
        
        self.setup_ui()
        
        # Start Live Meter
        self.meter_active = True
        self.meter_thread = threading.Thread(target=self.live_meter_loop, daemon=True)
        self.meter_thread.start()
        
    def setup_ui(self):
        self.main_frame = tk.Frame(self.master)
        self.main_frame.pack(padx=20, pady=20, fill=tk.BOTH, expand=True)

        # Left Column: Controls and Feedback
        self.left_col = tk.Frame(self.main_frame)
        self.left_col.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 20))

        tk.Label(self.left_col, text="Entropy Piano Tuner", font=("Arial", 18, "bold")).pack(pady=(0, 10))
        
        # Phase Label
        self.phase_label = tk.Label(self.left_col, text="Phase 1: Anchor (A4)", font=("Arial", 12, "italic"), fg="darkgreen")
        self.phase_label.pack(pady=5)

        # 88-Key Progress Tracker
        tk.Label(self.left_col, text="Progress (88 Keys):", font=("Arial", 10)).pack(anchor=tk.W)
        self.prog_frame = tk.Frame(self.left_col, bg="#f0f0f0", bd=2, relief=tk.RIDGE)
        self.prog_frame.pack(fill=tk.X, pady=5)
        self.note_indicators = []
        for i in range(88):
            row = i // 22
            col = i % 22
            lbl = tk.Label(self.prog_frame, width=1, height=1, bg="white", relief=tk.FLAT, bd=1)
            lbl.grid(row=row, column=col, padx=1, pady=1)
            self.note_indicators.append(lbl)

        # Live Meter
        meter_frame = tk.Frame(self.left_col)
        meter_frame.pack(fill=tk.X, pady=10)
        tk.Label(meter_frame, text="Mic Input:", font=("Arial", 10)).pack(side=tk.LEFT)
        self.vol_meter = ttk.Progressbar(meter_frame, orient=tk.HORIZONTAL, length=200, mode='determinate')
        self.vol_meter.pack(side=tk.LEFT, padx=10, fill=tk.X, expand=True)

        # Active Note Info
        self.note_frame = tk.LabelFrame(self.left_col, text="Target Note", padx=10, pady=10)
        self.note_frame.pack(fill=tk.X, pady=10)
        self.note_display = tk.Label(self.note_frame, text=NOTES[self.current_note_idx], font=("Arial", 32, "bold"), fg="darkblue")
        self.note_display.pack()
        self.freq_display = tk.Label(self.note_frame, text=f"Target: {get_nominal_freq(self.current_note_idx):.2f} Hz", font=("Arial", 12))
        self.freq_display.pack()

        # Instructions
        self.instr_frame = tk.LabelFrame(self.left_col, text="Tuning Instructions", padx=10, pady=10, fg="darkred")
        self.instr_frame.pack(fill=tk.X, pady=10)
        self.instr_text = tk.Label(self.instr_frame, text="", justify=tk.LEFT, wraplength=280, font=("Arial", 11))
        self.instr_text.pack()

        # Recording Controls
        self.rec_btn_frame = tk.Frame(self.left_col)
        self.rec_btn_frame.pack(pady=10)
        self.record_btn = tk.Button(self.rec_btn_frame, text="Start Recording", command=self.record_note, 
                                   width=20, height=2, bg="#add8e6", font=("Arial", 11, "bold"))
        self.record_btn.pack(side=tk.LEFT, padx=5)
        
        self.cancel_btn = tk.Button(self.rec_btn_frame, text="Cancel", command=self.cancel_recording, 
                                   width=8, height=2, state=tk.DISABLED, bg="#ffcccb")
        self.cancel_btn.pack(side=tk.LEFT, padx=5)
        
        # Global Controls
        self.optimize_btn = tk.Button(self.left_col, text="Run Optimization", command=self.run_optimization, 
                                     state=tk.DISABLED, width=30, height=2)
        self.optimize_btn.pack(pady=5)

        # Navigation
        self.nav_frame = tk.Frame(self.left_col)
        self.nav_frame.pack(pady=10)
        self.prev_btn = tk.Button(self.nav_frame, text="< Previous in Sequence", command=self.prev_note, width=18)
        self.prev_btn.pack(side=tk.LEFT, padx=5)
        self.next_btn = tk.Button(self.nav_frame, text="Next in Sequence >", command=self.next_note, width=18)
        self.next_btn.pack(side=tk.LEFT, padx=5)

        self.status = tk.Label(self.left_col, text="Status: Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X, pady=(20, 0))

        # Right Column: Visualizer
        self.right_col = tk.Frame(self.main_frame)
        self.right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.figure, (self.ax_spec, self.ax_stretch) = plt.subplots(2, 1, figsize=(6, 8))
        self.canvas = FigureCanvasTkAgg(self.figure, self.right_col)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.update_ui_state()

    def live_meter_loop(self):
        """Updates the volume meter in real-time."""
        while self.meter_active:
            try:
                # Query small chunk to check volume
                duration = 0.1
                recording = sd.rec(int(duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
                sd.wait()
                rms = np.sqrt(np.mean(recording**2))
                # Map RMS (approx 0 to 0.1) to 0-100
                level = min(100, int(rms * 1000))
                self.vol_meter['value'] = level
            except:
                pass
            time.sleep(0.05)

    def update_ui_state(self):
        note_name = NOTES[self.current_note_idx]
        self.note_display.config(text=note_name)
        self.freq_display.config(text=f"Target: {get_nominal_freq(self.current_note_idx):.2f} Hz")
        self.instr_text.config(text=get_tuning_instructions(note_name))
        
        # Color Anchor A4 differently
        if self.current_note_idx == 48:
            self.note_display.config(fg="red")
        else:
            self.note_display.config(fg="darkblue")

        # Update Phase Info
        if self.seq_index == 0:
            self.phase_label.config(text="Phase 1: Anchor (A4)", fg="red")
        elif self.seq_index <= 12:
            self.phase_label.config(text="Phase 2: Temperament Octave (A3-A4)", fg="darkblue")
        elif self.seq_index <= 51:
            self.phase_label.config(text="Phase 3: Treble Expansion", fg="darkorange")
        else:
            self.phase_label.config(text="Phase 4: Bass Expansion", fg="brown")

        # Update Progress Indicators
        for i, lbl in enumerate(self.note_indicators):
            if i == self.current_note_idx:
                lbl.config(bg="red", relief=tk.RAISED) # Active Note
            elif i in self.engine.spectra:
                if self.engine.is_optimized:
                    lbl.config(bg="lightgreen", relief=tk.FLAT) # Finished
                else:
                    lbl.config(bg="lightblue", relief=tk.FLAT) # Recorded
            else:
                lbl.config(bg="white", relief=tk.FLAT)

        if self.current_note_idx in self.engine.spectra:
            self.record_btn.config(text="Re-record Note", bg="#d3d3d3")
        else:
            self.record_btn.config(text="Record Reference", bg="#add8e6")

        if len(self.engine.spectra) >= 12:
            self.optimize_btn.config(state=tk.NORMAL)

    def prev_note(self):
        if self.seq_index > 0:
            self.seq_index -= 1
            self.current_note_idx = self.sequence[self.seq_index]
            self.update_ui_state()

    def next_note(self):
        if self.seq_index < len(self.sequence) - 1:
            self.seq_index += 1
            self.current_note_idx = self.sequence[self.seq_index]
            self.update_ui_state()

    def cancel_recording(self):
        self.stop_recording_event.set()
        sd.stop()
        self.status.config(text="Recording cancelled.")
        self._reset_recording_ui()

    def _reset_recording_ui(self):
        self.is_recording = False
        self.record_btn.config(state=tk.NORMAL)
        self.cancel_btn.config(state=tk.DISABLED)
        self.next_btn.config(state=tk.NORMAL)
        self.prev_btn.config(state=tk.NORMAL)

    def record_note(self):
        self.is_recording = True
        self.stop_recording_event.clear()
        self.record_btn.config(state=tk.DISABLED)
        self.cancel_btn.config(state=tk.NORMAL)
        self.next_btn.config(state=tk.DISABLED)
        self.prev_btn.config(state=tk.DISABLED)
        
        self.status.config(text=f"Recording {NOTES[self.current_note_idx]} for 5s...")
        threading.Thread(target=self._record_thread).start()
        
    def _record_thread(self):
        # We record in small chunks so we can check the stop event
        chunk_duration = 0.5
        chunks = []
        for _ in range(int(RECORDING_TIME / chunk_duration)):
            if self.stop_recording_event.is_set():
                return
            rec = sd.rec(int(chunk_duration * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1)
            sd.wait()
            chunks.append(rec.flatten())
        
        if self.stop_recording_event.is_set():
            return
            
        audio = np.concatenate(chunks)
        rms = np.sqrt(np.mean(audio**2))
        
        if rms < AMPLITUDE_THRESHOLD:
            self.master.after(0, lambda: messagebox.showwarning("Too Quiet", "Recording too quiet. Check mic/mutes and play firmly."))
            self.master.after(0, self._reset_recording_ui)
            return
            
        log_spec = self.engine.compute_log_spectrum(audio)
        self.engine.spectra[self.current_note_idx] = log_spec
        
        self.master.after(0, self._after_record)

    def _after_record(self):
        self.status.config(text=f"Captured {NOTES[self.current_note_idx]}.")
        self._reset_recording_ui()
        self.update_ui_state()
        self.plot_all()

    def run_optimization(self):
        self.optimize_btn.config(state=tk.DISABLED)
        self.status.config(text="Optimizing entropy...")
        threading.Thread(target=self._optimize_thread).start()

    def _optimize_thread(self):
        def update_cb(it, entropy, pitches):
            self.master.after(0, lambda: self.status.config(text=f"Minimizing Entropy... Iter {it}"))
            self.master.after(0, lambda: self._plot_stretch(pitches))
        self.engine.optimize(iterations=10000, callback=update_cb)
        self.master.after(0, lambda: messagebox.showinfo("Complete", "Stretch curve calculated. You can now tune the rest of the strings to match the red curve."))
        self.master.after(0, self.update_ui_state)
        self.master.after(0, lambda: self.optimize_btn.config(state=tk.NORMAL))

    def plot_all(self):
        self.ax_spec.clear()
        for idx, spec in self.engine.spectra.items():
            alpha = 1.0 if idx == self.current_note_idx else 0.1
            self.ax_spec.plot(spec, alpha=alpha)
        self.ax_spec.set_title("A-Weighted Spectra (Reference Strings)")
        self.canvas.draw()

    def _plot_stretch(self, pitches):
        self.ax_stretch.clear()
        recorded_idxs = sorted(list(self.engine.spectra.keys()))
        devs = [pitches[i] for i in recorded_idxs]
        self.ax_stretch.plot(recorded_idxs, devs, 'o-r', markersize=3)
        self.ax_stretch.set_title("Target Tuning Deviation (Cents)")
        self.ax_stretch.set_ylabel("Cents")
        self.ax_stretch.set_ylim(-50, 50)
        self.ax_stretch.grid(True, alpha=0.3)
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("1100x950")
    app = PianoApp(root)
    root.mainloop()
