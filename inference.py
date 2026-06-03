"""
Live Bird Sound Inference
--------------------------
Two modes:
  python inference.py --file path/to/audio.mp3   # classify an audio file
  python inference.py --mic                       # record 5s from microphone

Preprocessing matches preprocess_db.py exactly:
  resample → normalize → DC offset → pre-emphasis → VAD → chunk
  → mel spectrogram (ref=1.0) → raw dB

Shows:
  - Mel spectrogram of the audio
  - Top-5 species predictions with confidence bars
  - Saves results image to  inference_result.png
"""

import os
import sys
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import librosa
import librosa.util
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from model_db import BirdTinyML

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "checkpoints_db", "best_model_db.pth")

SR           = 22_050
CHUNK_SEC    = 5
CHUNK_LEN    = SR * CHUNK_SEC
N_MELS       = 128
N_FFT        = 1024
HOP_LENGTH   = 512
FMIN         = 500
FMAX         = 8_000
PRE_EMPHASIS = 0.97
VAD_FRAME_MS = 20
VAD_THRESH   = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SPECIES = {
    0: "American Robin",
    1: "Carolina Wren",
    2: "Northern Raven",
    3: "Eurasian Collared Dove",
    4: "Common Starling",
    5: "Great Horned Owl",
    6: "Grey Catbird",
    7: "House Sparrow",
    8: "House Wren",
    9: "Marsh Wren",
}

COLORS = [
    "#E63946", "#457B9D", "#2A9D8F", "#E9C46A", "#F4A261",
    "#264653", "#A8DADC", "#6A4C93", "#52B788", "#D62828",
]


# ── Preprocessing ─────────────────────────────────────────────────────────────

def load_audio(path: str) -> np.ndarray:
    audio, sr = librosa.load(path, sr=None, mono=True)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return audio.astype(np.float32)


def preprocess(audio: np.ndarray) -> np.ndarray:
    audio = librosa.util.normalize(audio)
    audio = audio - np.mean(audio)
    audio = np.append(audio[0], audio[1:] - PRE_EMPHASIS * audio[:-1])

    # VAD
    fl     = int(SR * VAD_FRAME_MS / 1000)
    n      = len(audio) // fl
    frames = audio[:n * fl].reshape(n, fl)
    rms    = np.sqrt(np.mean(frames ** 2, axis=1))
    voiced = frames[rms > VAD_THRESH]
    if len(voiced) > 0:
        audio = voiced.flatten()

    return audio.astype(np.float32)


def audio_to_chunks(audio: np.ndarray) -> list:
    chunks = []
    for start in range(0, max(len(audio), 1), CHUNK_LEN):
        seg = audio[start: start + CHUNK_LEN]
        if len(seg) < CHUNK_LEN:
            seg = np.pad(seg, (0, CHUNK_LEN - len(seg)))
        chunks.append(seg)
    return chunks


def chunk_to_spec(chunk: np.ndarray) -> np.ndarray:
    mel    = librosa.feature.melspectrogram(
        y=chunk, sr=SR, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0)
    return mel_db[np.newaxis, :, :].astype(np.float32)   # (1, 128, 216)


# ── Inference ─────────────────────────────────────────────────────────────────

def load_model() -> BirdTinyML:
    model = BirdTinyML(num_classes=10).to(DEVICE)
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()
    return model


def predict(model: BirdTinyML, specs: list) -> np.ndarray:
    """
    specs : list of (1, 128, 216) numpy arrays
    Returns averaged softmax probabilities across all chunks.
    """
    all_probs = []
    with torch.no_grad():
        for spec in specs:
            t     = torch.from_numpy(spec).unsqueeze(0).to(DEVICE)  # (1,1,128,216)
            logit = model(t)
            prob  = F.softmax(logit, dim=1).cpu().numpy()[0]
            all_probs.append(prob)
    return np.mean(all_probs, axis=0)   # (10,)


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_result(audio: np.ndarray, probs: np.ndarray,
                title: str, save_path: str):
    top5_idx  = np.argsort(probs)[::-1][:5]
    top5_name = [SPECIES[i] for i in top5_idx]
    top5_prob = probs[top5_idx]
    predicted = SPECIES[top5_idx[0]]
    conf      = top5_prob[0] * 100

    # Compute mel spectrogram of full audio for display
    mel    = librosa.feature.melspectrogram(
        y=audio[:SR * 10], sr=SR, n_mels=N_MELS, n_fft=N_FFT,
        hop_length=HOP_LENGTH, fmin=FMIN, fmax=FMAX,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0)

    fig = plt.figure(figsize=(16, 8))
    fig.patch.set_facecolor("#1a1a2e")
    gs  = gridspec.GridSpec(2, 2, figure=fig, height_ratios=[1, 1.4],
                            hspace=0.4, wspace=0.35)

    # ── Title panel ──────────────────────────────────────────────────────────
    ax_title = fig.add_subplot(gs[0, :])
    ax_title.set_facecolor("#16213e")
    ax_title.text(0.5, 0.65, f"Predicted: {predicted}",
                  ha="center", va="center", fontsize=20, fontweight="bold",
                  color="#e94560", transform=ax_title.transAxes)
    ax_title.text(0.5, 0.25, f"Confidence: {conf:.1f}%  |  {title}",
                  ha="center", va="center", fontsize=12,
                  color="#a8dadc", transform=ax_title.transAxes)
    ax_title.axis("off")

    # ── Mel spectrogram ───────────────────────────────────────────────────────
    ax_spec = fig.add_subplot(gs[1, 0])
    ax_spec.set_facecolor("#0f3460")
    duration = len(audio) / SR
    img = ax_spec.imshow(mel_db, aspect="auto", origin="lower",
                         cmap="magma",
                         extent=[0, min(duration, 10), FMIN, FMAX])
    plt.colorbar(img, ax=ax_spec).set_label("dB", color="white", fontsize=9)
    ax_spec.set_title("Mel Spectrogram (raw dB)", color="white", fontsize=11)
    ax_spec.set_xlabel("Time (s)", color="white"); ax_spec.set_ylabel("Freq (Hz)", color="white")
    ax_spec.tick_params(colors="white"); ax_spec.spines[:].set_color("#a8dadc")

    # ── Confidence bar chart ──────────────────────────────────────────────────
    ax_bar = fig.add_subplot(gs[1, 1])
    ax_bar.set_facecolor("#0f3460")
    y_pos  = range(len(top5_idx))
    bars   = ax_bar.barh(list(y_pos), top5_prob * 100,
                         color=[COLORS[i] for i in top5_idx],
                         edgecolor="white", linewidth=0.5, height=0.6)
    ax_bar.set_yticks(list(y_pos))
    ax_bar.set_yticklabels(top5_name, color="white", fontsize=10)
    ax_bar.set_xlabel("Confidence (%)", color="white")
    ax_bar.set_title("Top-5 Predictions", color="white", fontsize=11)
    ax_bar.set_xlim(0, 105)
    ax_bar.tick_params(colors="white"); ax_bar.spines[:].set_color("#a8dadc")
    for bar, val in zip(bars, top5_prob * 100):
        ax_bar.text(val + 1, bar.get_y() + bar.get_height()/2,
                    f"{val:.1f}%", va="center", color="white", fontsize=10)

    plt.savefig(save_path, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"Result saved: {save_path}")


# ── Microphone recording ──────────────────────────────────────────────────────

def record_mic(duration: float = 5.0) -> np.ndarray:
    import sounddevice as sd
    print(f"Recording {duration}s from microphone... (speak/play now)")
    audio = sd.rec(int(SR * duration), samplerate=SR,
                   channels=1, dtype="float32")
    sd.wait()
    print("Recording complete.")
    return audio.flatten()


# ── CLI ───────────────────────────────────────────────────────────────────────

def run_inference(audio: np.ndarray, label: str):
    model   = load_model()
    proc    = preprocess(audio)
    chunks  = audio_to_chunks(proc)
    specs   = [chunk_to_spec(c) for c in chunks]
    probs   = predict(model, specs)

    print(f"\nSource   : {label}")
    print(f"Duration : {len(audio)/SR:.1f}s  |  Chunks: {len(chunks)}")
    print(f"\nTop-5 Predictions:")
    for i, idx in enumerate(np.argsort(probs)[::-1][:5]):
        print(f"  {i+1}. {SPECIES[idx]:<30} {probs[idx]*100:5.1f}%")

    save_path = os.path.join(BASE_DIR, "inference_result.png")
    plot_result(audio, probs, label, save_path)
    return probs


def main():
    parser = argparse.ArgumentParser(description="Bird Sound Live Inference")
    group  = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--file", type=str, help="Path to audio file (mp3/wav/flac)")
    group.add_argument("--mic",  action="store_true", help="Record 5s from microphone")
    parser.add_argument("--duration", type=float, default=5.0,
                        help="Microphone recording duration in seconds (default: 5)")
    args = parser.parse_args()

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Model not found at {MODEL_PATH}")
        print("Train the model first: python train_db.py")
        sys.exit(1)

    if args.mic:
        audio = record_mic(args.duration)
        label = f"Microphone ({args.duration}s)"
    else:
        if not os.path.exists(args.file):
            print(f"ERROR: File not found: {args.file}")
            sys.exit(1)
        print(f"Loading: {args.file}")
        audio = load_audio(args.file)
        label = os.path.basename(args.file)

    run_inference(audio, label)


if __name__ == "__main__":
    main()
