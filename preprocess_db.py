"""
Bird Audio Preprocessing Pipeline — Raw dB version
----------------------------------------------------
Identical to preprocess.py except step 11 (normalise to [0,1]) is skipped.
Spectrograms are saved in raw power-to-dB scale (range roughly -80 to 0 dB).

Per audio file:
  1.  Load with librosa (native sample rate)
  2.  Skip if sr out of [8000, 48000] range
  3.  Resample to 22,050 Hz
  4.  Normalize amplitude  (librosa.util.normalize)
  5.  Remove DC offset
  6.  Pre-emphasis filter  (coeff = 0.97)
  7.  Energy-based VAD     (20 ms frames, RMS threshold 1e-4)
  8.  Chunk into 5-second segments; zero-pad last chunk
  9.  Mel spectrogram      (n_mels=128, n_fft=1024, hop=512, fmin=500, fmax=8000)
  10. Power → dB           (librosa.power_to_db, ref=1.0)  — absolute dB, values ~[-40, +40]
  11. Save each chunk as   spectrograms_db/<ebird_code>/<stem>_chunk<NNN>.npy
      shape: (1, 128, 216)
"""

import os
import numpy as np
import pandas as pd
import librosa
import librosa.util
from tqdm import tqdm

# ── Parameters ────────────────────────────────────────────────────────────────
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

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)
AUDIO_DIR  = os.path.join(PARENT_DIR, "archive (3)", "A-M")
CSV_PATH   = os.path.join(PARENT_DIR, "train_10species.csv")
OUT_DIR    = os.path.join(BASE_DIR,   "spectrograms_db")

TARGET_CODES = [
    "amerob", "carwre", "eursta", "eucdov", "grhowl",
    "grycat", "houspa", "houwre", "marwre", "comrav",
]


# ── Audio helpers (identical to preprocess.py) ────────────────────────────────

def load_and_resample(path: str):
    audio, sr = librosa.load(path, sr=None, mono=True)
    if sr < 8_000 or sr > 48_000:
        return None
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    return audio.astype(np.float32)


def normalize(audio: np.ndarray) -> np.ndarray:
    audio = librosa.util.normalize(audio)
    audio = audio - np.mean(audio)
    audio = np.append(audio[0], audio[1:] - PRE_EMPHASIS * audio[:-1])
    return audio.astype(np.float32)


def apply_vad(audio: np.ndarray) -> np.ndarray:
    frame_len = int(SR * VAD_FRAME_MS / 1000)
    n_frames  = len(audio) // frame_len
    if n_frames == 0:
        return audio
    frames = audio[:n_frames * frame_len].reshape(n_frames, frame_len)
    rms    = np.sqrt(np.mean(frames ** 2, axis=1))
    voiced = frames[rms > VAD_THRESH]
    if len(voiced) == 0:
        return audio
    return voiced.flatten().astype(np.float32)


def chunk_audio(audio: np.ndarray) -> list:
    chunks = []
    for start in range(0, max(len(audio), 1), CHUNK_LEN):
        seg = audio[start : start + CHUNK_LEN]
        if len(seg) < CHUNK_LEN:
            seg = np.pad(seg, (0, CHUNK_LEN - len(seg)))
        chunks.append(seg)
    return chunks


def to_db_mel(chunk: np.ndarray) -> np.ndarray:
    """
    Compute raw dB Mel spectrogram — NO [0,1] normalisation.
    Returns shape (1, N_MELS, T), values in [-80, 0] dB.
    """
    mel    = librosa.feature.melspectrogram(
        y=chunk, sr=SR,
        n_mels=N_MELS, n_fft=N_FFT, hop_length=HOP_LENGTH,
        fmin=FMIN, fmax=FMAX,
    )
    mel_db = librosa.power_to_db(mel, ref=1.0)         # absolute dB, values ~[-40, +40]
    return mel_db[np.newaxis, :, :].astype(np.float32) # (1, 128, T)


# ── Main ──────────────────────────────────────────────────────────────────────

def preprocess():
    df = pd.read_csv(CSV_PATH)
    os.makedirs(OUT_DIR, exist_ok=True)

    total_chunks = 0
    skipped      = 0

    for code in TARGET_CODES:
        species_df = df[df["ebird_code"] == code]
        out_dir    = os.path.join(OUT_DIR, code)
        os.makedirs(out_dir, exist_ok=True)

        filenames = species_df["filename"].tolist()
        print(f"\n[{code}]  {len(filenames)} files")

        for fname in tqdm(filenames, desc=code, unit="file"):
            audio_path = os.path.join(AUDIO_DIR, code, fname)
            if not os.path.exists(audio_path):
                skipped += 1
                continue

            try:
                audio = load_and_resample(audio_path)
                if audio is None:
                    skipped += 1
                    continue

                audio  = normalize(audio)
                audio  = apply_vad(audio)
                chunks = chunk_audio(audio)

                stem = os.path.splitext(fname)[0]
                for i, chunk in enumerate(chunks):
                    spec     = to_db_mel(chunk)
                    out_path = os.path.join(out_dir, f"{stem}_chunk{i:03d}.npy")
                    np.save(out_path, spec)
                    total_chunks += 1

            except Exception as e:
                skipped += 1
                tqdm.write(f"  ERROR {fname}: {e}")

    print(f"\nDone.  Chunks saved: {total_chunks}  |  Files skipped: {skipped}")
    print(f"Output: {OUT_DIR}")


if __name__ == "__main__":
    preprocess()
