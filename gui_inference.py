"""
Bird Sound Classifier — Live GUI (Improved)
---------------------------------------------
Features:
  - All 10 trained species shown with live confidence bars
  - Load any audio file and classify
  - Live continuous microphone prediction (updates every second)
  - Real-time scrolling mel spectrogram
  - Highlighted top prediction in species list

Usage:  python gui_inference.py
"""

import os, sys, threading, time
import numpy as np
import torch
import torch.nn.functional as F
import librosa, librosa.util
import sounddevice as sd
from collections import deque
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from model_db import BirdTinyML

# ── Constants ─────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints_db", "best_model_db.pth")

SR           = 22_050
CHUNK_LEN    = SR * 5
N_MELS       = 128
N_FFT        = 1024
HOP_LENGTH   = 512
FMIN, FMAX   = 500, 8_000
PRE_EMPHASIS = 0.97
VAD_THRESH   = 1e-4
UPDATE_MS    = 1000        # live prediction interval (ms)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPECIES = [
    "American Robin", "Carolina Wren", "Northern Raven",
    "Eurasian Collared Dove", "Common Starling", "Great Horned Owl",
    "Grey Catbird", "House Sparrow", "House Wren", "Marsh Wren",
]
SPECIES_EMOJI = ["🐦","🎵","🦅","🕊️","⭐","🦉","🐈","🏠","🏡","🌿"]

BAR_COLORS = [
    "#E63946","#457B9D","#2A9D8F","#E9C46A","#F4A261",
    "#264653","#A8DADC","#6A4C93","#52B788","#D62828",
]

# Theme
BG     = "#0d1117"
PANEL  = "#161b22"
CARD   = "#21262d"
ACCENT = "#58a6ff"
GREEN  = "#3fb950"
RED    = "#f85149"
TEXT   = "#e6edf3"
MUTED  = "#8b949e"
BORDER = "#30363d"


# ── Audio helpers ─────────────────────────────────────────────────────────────

def preprocess(audio: np.ndarray) -> np.ndarray:
    audio = librosa.util.normalize(audio)
    audio = audio - np.mean(audio)
    audio = np.append(audio[0], audio[1:] - PRE_EMPHASIS * audio[:-1])
    fl = int(SR * 20 / 1000)
    n  = len(audio) // fl
    if n > 0:
        frames = audio[:n*fl].reshape(n, fl)
        rms    = np.sqrt(np.mean(frames**2, axis=1))
        voiced = frames[rms > VAD_THRESH]
        if len(voiced) > 0:
            audio = voiced.flatten()
    return audio.astype(np.float32)


def to_spec(chunk: np.ndarray) -> np.ndarray:
    if len(chunk) < CHUNK_LEN:
        chunk = np.pad(chunk, (0, CHUNK_LEN - len(chunk)))
    mel    = librosa.feature.melspectrogram(
        y=chunk[:CHUNK_LEN], sr=SR, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX,
    )
    return librosa.power_to_db(mel, ref=1.0)[np.newaxis].astype(np.float32)


def mel_display(audio: np.ndarray) -> np.ndarray:
    """Mel spectrogram for display (no VAD, raw audio)."""
    mel = librosa.feature.melspectrogram(
        y=audio[:SR*5] if len(audio) >= SR*5 else np.pad(audio,(0,SR*5-len(audio))),
        sr=SR, n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
        fmin=FMIN, fmax=FMAX,
    )
    return librosa.power_to_db(mel, ref=1.0)


@torch.no_grad()
def run_model(model, audio: np.ndarray) -> np.ndarray:
    proc   = preprocess(audio)
    chunks = [proc[i:i+CHUNK_LEN] for i in range(0, max(len(proc),1), CHUNK_LEN)]
    probs  = []
    for c in chunks:
        t    = torch.from_numpy(to_spec(c)).unsqueeze(0).to(DEVICE)
        prob = F.softmax(model(t), dim=1).cpu().numpy()[0]
        probs.append(prob)
    return np.mean(probs, axis=0)


# ── Main GUI ──────────────────────────────────────────────────────────────────

class BirdGUI:
    def __init__(self, root: tk.Tk):
        self.root      = root
        self.model     = None
        self.live_on   = False
        self.audio_buf = deque(maxlen=SR * 5)   # 5-second circular buffer
        self.sd_stream = None
        self._probs    = np.zeros(10)

        self._setup_window()
        self._build_ui()
        self._load_model_async()

    # ── Window ────────────────────────────────────────────────────────────────
    def _setup_window(self):
        self.root.title("Bird Sound Classifier — Live TinyML")
        self.root.configure(bg=BG)
        self.root.geometry("1280x800")
        self.root.minsize(1100, 700)

    # ── UI ────────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # ── Header ────────────────────────────────────────────────────────────
        hdr = tk.Frame(self.root, bg=PANEL, pady=10, highlightbackground=BORDER,
                       highlightthickness=1)
        hdr.pack(fill="x")

        tk.Label(hdr, text="🐦 Bird Sound Classifier", bg=PANEL, fg=ACCENT,
                 font=("Helvetica", 16, "bold")).pack(side="left", padx=16)

        self.status_var = tk.StringVar(value="Loading model...")
        tk.Label(hdr, textvariable=self.status_var, bg=PANEL, fg=MUTED,
                 font=("Helvetica", 9)).pack(side="right", padx=16)

        # ── Controls ──────────────────────────────────────────────────────────
        ctrl = tk.Frame(self.root, bg=BG, pady=8)
        ctrl.pack(fill="x", padx=16)

        def btn(parent, text, color, cmd):
            b = tk.Button(parent, text=text, bg=color, fg="white",
                          font=("Helvetica", 10, "bold"), bd=0,
                          padx=14, pady=7, cursor="hand2",
                          activebackground=color, command=cmd)
            b.pack(side="left", padx=5)
            return b

        self.btn_file  = btn(ctrl, "📂  Load Audio File", "#1f6feb", self._load_file)
        self.btn_live  = btn(ctrl, "🎙  Start Live",      GREEN,     self._toggle_live)
        self.btn_clear = btn(ctrl, "✕  Clear",            "#6e7681",  self._clear)

        tk.Label(ctrl, text="Mic duration (s):", bg=BG, fg=MUTED,
                 font=("Helvetica", 9)).pack(side="left", padx=(20, 4))
        self.rec_dur = tk.DoubleVar(value=5.0)
        ttk.Spinbox(ctrl, from_=2, to=30, increment=1,
                    textvariable=self.rec_dur, width=5).pack(side="left")

        self.progress = ttk.Progressbar(ctrl, mode="indeterminate", length=120)
        self.progress.pack(side="right", padx=8)

        # ── Main body ─────────────────────────────────────────────────────────
        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True, padx=16, pady=8)

        # Left panel: species list
        self._build_species_panel(body)

        # Right panel: spectrogram + predictions
        right = tk.Frame(body, bg=BG)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))

        # Prediction headline
        pred_card = tk.Frame(right, bg=CARD, pady=10,
                             highlightbackground=BORDER, highlightthickness=1)
        pred_card.pack(fill="x", pady=(0, 8))

        tk.Label(pred_card, text="Predicted Species:", bg=CARD, fg=MUTED,
                 font=("Helvetica", 10)).pack(side="left", padx=16)
        self.pred_var = tk.StringVar(value="—")
        self.pred_lbl = tk.Label(pred_card, textvariable=self.pred_var, bg=CARD,
                                 fg=ACCENT, font=("Helvetica", 17, "bold"))
        self.pred_lbl.pack(side="left", padx=8)
        self.conf_var = tk.StringVar(value="")
        tk.Label(pred_card, textvariable=self.conf_var, bg=CARD, fg=GREEN,
                 font=("Helvetica", 12, "bold")).pack(side="left")

        # Mel spectrogram (matplotlib)
        spec_card = tk.Frame(right, bg=CARD, highlightbackground=BORDER,
                             highlightthickness=1)
        spec_card.pack(fill="x", pady=(0, 8))

        self.fig_spec = Figure(figsize=(7, 2.2), facecolor=CARD)
        self.ax_spec  = self.fig_spec.add_subplot(111)
        self.ax_spec.set_facecolor(PANEL)
        self.ax_spec.set_title("Mel Spectrogram", color=TEXT, fontsize=9, pad=4)
        self.ax_spec.set_xlabel("Time (s)", color=MUTED, fontsize=8)
        self.ax_spec.set_ylabel("Freq (Hz)", color=MUTED, fontsize=8)
        self.ax_spec.tick_params(colors=MUTED, labelsize=7)
        for sp in self.ax_spec.spines.values():
            sp.set_color(BORDER)
        self.fig_spec.tight_layout(pad=0.8)
        self.canvas_spec = FigureCanvasTkAgg(self.fig_spec, master=spec_card)
        self.canvas_spec.get_tk_widget().pack(fill="x")

        # All-10 confidence bars
        bars_card = tk.Frame(right, bg=CARD, highlightbackground=BORDER,
                             highlightthickness=1)
        bars_card.pack(fill="both", expand=True)

        self.fig_bar = Figure(figsize=(7, 3.8), facecolor=CARD)
        self.ax_bar  = self.fig_bar.add_subplot(111)
        self.ax_bar.set_facecolor(PANEL)
        self.ax_bar.tick_params(colors=MUTED, labelsize=8)
        for sp in self.ax_bar.spines.values():
            sp.set_color(BORDER)
        self.fig_bar.tight_layout(pad=0.8)
        self.canvas_bar = FigureCanvasTkAgg(self.fig_bar, master=bars_card)
        self.canvas_bar.get_tk_widget().pack(fill="both", expand=True)

    def _build_species_panel(self, parent):
        frame = tk.Frame(parent, bg=CARD, width=220,
                         highlightbackground=BORDER, highlightthickness=1)
        frame.pack(side="left", fill="y")
        frame.pack_propagate(False)

        tk.Label(frame, text="Trained Species", bg=CARD, fg=ACCENT,
                 font=("Helvetica", 11, "bold"), pady=8).pack(fill="x", padx=10)
        tk.Frame(frame, bg=BORDER, height=1).pack(fill="x")

        tk.Label(frame, text="Try any of these bird sounds:", bg=CARD, fg=MUTED,
                 font=("Helvetica", 8), wraplength=190,
                 justify="left").pack(anchor="w", padx=10, pady=(6, 2))

        self.species_labels = []
        self.species_conf_vars = []

        for i, (name, color) in enumerate(zip(SPECIES, BAR_COLORS)):
            row = tk.Frame(frame, bg=CARD, pady=3)
            row.pack(fill="x", padx=8)

            # Color dot
            dot = tk.Label(row, text="●", fg=color, bg=CARD,
                           font=("Helvetica", 10))
            dot.pack(side="left")

            # Name
            lbl = tk.Label(row, text=name, bg=CARD, fg=TEXT,
                           font=("Helvetica", 9), anchor="w")
            lbl.pack(side="left", fill="x", expand=True, padx=4)

            # Confidence
            conf_var = tk.StringVar(value="")
            conf_lbl = tk.Label(row, textvariable=conf_var, bg=CARD, fg=MUTED,
                                font=("Helvetica", 9, "bold"), width=6, anchor="e")
            conf_lbl.pack(side="right")

            self.species_labels.append((row, lbl, dot))
            self.species_conf_vars.append(conf_var)

        tk.Frame(frame, bg=BORDER, height=1).pack(fill="x", pady=8)
        tk.Label(frame, text=f"Device: {DEVICE}", bg=CARD, fg=MUTED,
                 font=("Helvetica", 8)).pack(padx=10, anchor="w")

    # ── Model loading ─────────────────────────────────────────────────────────
    def _load_model_async(self):
        def _load():
            try:
                m = BirdTinyML(num_classes=10).to(DEVICE)
                m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE,
                                             weights_only=True))
                m.eval()
                self.model = m
                self.root.after(0, lambda: self.status_var.set(
                    f"Model ready  ({DEVICE})  |  87.7% test accuracy"))
            except Exception as e:
                self.root.after(0, lambda: self.status_var.set(f"Error: {e}"))
        threading.Thread(target=_load, daemon=True).start()

    # ── File loading ──────────────────────────────────────────────────────────
    def _load_file(self):
        path = filedialog.askopenfilename(
            title="Select Bird Audio",
            filetypes=[("Audio", "*.mp3 *.wav *.flac *.ogg *.m4a"), ("All", "*.*")]
        )
        if not path:
            return
        self._stop_live()
        self.status_var.set(f"Loading: {os.path.basename(path)}")
        self._set_busy(True)

        def _run():
            try:
                audio, sr = librosa.load(path, sr=None, mono=True)
                if sr != SR:
                    audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
                audio = audio.astype(np.float32)
                probs = run_model(self.model, audio)
                self.root.after(0, lambda: self._update_display(audio, probs,
                    os.path.basename(path)))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("Error", str(e)))
            finally:
                self.root.after(0, lambda: self._set_busy(False))

        threading.Thread(target=_run, daemon=True).start()

    # ── Live streaming ────────────────────────────────────────────────────────
    def _toggle_live(self):
        if self.live_on:
            self._stop_live()
        else:
            self._start_live()

    def _start_live(self):
        if self.model is None:
            messagebox.showwarning("Not ready", "Model still loading.")
            return
        self.audio_buf.clear()
        self.live_on = True
        self.btn_live.config(text="⏹  Stop Live", bg=RED)
        self.status_var.set("Live listening... (updates every second)")

        def _callback(indata, frames, t, status):
            self.audio_buf.extend(indata[:, 0].tolist())

        self.sd_stream = sd.InputStream(
            samplerate=SR, channels=1, dtype="float32",
            blocksize=1024, callback=_callback,
        )
        self.sd_stream.start()
        self._schedule_live_update()

    def _stop_live(self):
        self.live_on = False
        if self.sd_stream:
            try:
                self.sd_stream.stop()
                self.sd_stream.close()
            except Exception:
                pass
            self.sd_stream = None
        self.btn_live.config(text="🎙  Start Live", bg=GREEN)
        self.status_var.set(f"Model ready  ({DEVICE})  |  87.7% test accuracy")

    def _schedule_live_update(self):
        if not self.live_on:
            return

        def _infer():
            if len(self.audio_buf) < SR * 2:          # need at least 2s
                self.root.after(UPDATE_MS, self._schedule_live_update)
                return
            audio = np.array(self.audio_buf, dtype=np.float32)
            try:
                probs = run_model(self.model, audio)
                self.root.after(0, lambda: self._update_display(
                    audio, probs, "Live Microphone"))
            except Exception:
                pass
            self.root.after(UPDATE_MS, self._schedule_live_update)

        threading.Thread(target=_infer, daemon=True).start()

    # ── Display update ────────────────────────────────────────────────────────
    def _update_display(self, audio, probs, source):
        self._probs = probs
        top_idx   = int(np.argmax(probs))
        top_name  = SPECIES[top_idx]
        top_conf  = probs[top_idx] * 100

        # Headline
        self.pred_var.set(top_name)
        self.conf_var.set(f"{top_conf:.1f}%")

        # Species list highlight
        for i, (row, lbl, dot) in enumerate(self.species_labels):
            if i == top_idx:
                row.config(bg="#1f2d3d")
                lbl.config(bg="#1f2d3d", fg=ACCENT, font=("Helvetica", 9, "bold"))
                dot.config(bg="#1f2d3d")
                self.species_conf_vars[i].set(f"{probs[i]*100:.0f}%")
            else:
                row.config(bg=CARD)
                lbl.config(bg=CARD, fg=TEXT, font=("Helvetica", 9))
                dot.config(bg=CARD)
                self.species_conf_vars[i].set(f"{probs[i]*100:.0f}%")

        # Mel spectrogram
        mel_db = mel_display(audio)
        self.ax_spec.clear()
        self.ax_spec.set_facecolor(PANEL)
        dur = len(audio) / SR
        self.ax_spec.imshow(mel_db, aspect="auto", origin="lower",
                            cmap="magma", extent=[0, min(dur, 5), FMIN, FMAX])
        self.ax_spec.set_title(f"Mel Spectrogram — {source}", color=TEXT,
                               fontsize=9, pad=4)
        self.ax_spec.set_xlabel("Time (s)", color=MUTED, fontsize=8)
        self.ax_spec.set_ylabel("Freq (Hz)", color=MUTED, fontsize=8)
        self.ax_spec.tick_params(colors=MUTED, labelsize=7)
        for sp in self.ax_spec.spines.values():
            sp.set_color(BORDER)
        self.fig_spec.tight_layout(pad=0.8)
        self.canvas_spec.draw()

        # All-10 confidence bars
        self.ax_bar.clear()
        self.ax_bar.set_facecolor(PANEL)
        y_pos  = range(10)
        colors = [BAR_COLORS[i] if i != top_idx else "#ffd700" for i in range(10)]
        bars   = self.ax_bar.barh(list(y_pos), probs * 100,
                                  color=colors, edgecolor=BORDER,
                                  linewidth=0.5, height=0.65)
        self.ax_bar.set_yticks(list(y_pos))
        self.ax_bar.set_yticklabels(
            [SPECIES[i] for i in range(10)],
            color=TEXT, fontsize=8)
        self.ax_bar.set_xlabel("Confidence (%)", color=MUTED, fontsize=8)
        self.ax_bar.set_xlim(0, 108)
        self.ax_bar.set_title("All Species Confidence", color=TEXT,
                               fontsize=9, pad=4)
        self.ax_bar.tick_params(colors=MUTED, labelsize=7)
        for sp in self.ax_bar.spines.values():
            sp.set_color(BORDER)
        for bar, val in zip(bars, probs * 100):
            if val > 2:
                self.ax_bar.text(val + 0.5, bar.get_y() + bar.get_height()/2,
                                 f"{val:.1f}%", va="center",
                                 color="white", fontsize=8)
        self.fig_bar.tight_layout(pad=0.8)
        self.canvas_bar.draw()

    def _clear(self):
        self._stop_live()
        self.pred_var.set("—")
        self.conf_var.set("")
        for i, (row, lbl, dot) in enumerate(self.species_labels):
            row.config(bg=CARD); lbl.config(bg=CARD, fg=TEXT,
                                             font=("Helvetica", 9))
            dot.config(bg=CARD)
            self.species_conf_vars[i].set("")
        self.ax_spec.clear(); self.ax_spec.set_facecolor(PANEL)
        self.ax_bar.clear();  self.ax_bar.set_facecolor(PANEL)
        self.canvas_spec.draw(); self.canvas_bar.draw()

    def _set_busy(self, busy: bool):
        if busy:
            self.progress.start(10)
        else:
            self.progress.stop()


# ── Entry ─────────────────────────────────────────────────────────────────────

def main():
    if not os.path.exists(MODEL_PATH):
        root = tk.Tk(); root.withdraw()
        messagebox.showerror("Model Not Found",
            f"No trained model at:\n{MODEL_PATH}\n\nRun: python train_db.py")
        sys.exit(1)

    root = tk.Tk()
    BirdGUI(root)
    root.protocol("WM_DELETE_WINDOW", lambda: (root.destroy(), sys.exit(0)))
    root.mainloop()


if __name__ == "__main__":
    main()
