"""
Spectrogram Dataset Cleaning  —  Raw dB version  (absolute dB, ref=1.0)
------------------------------------------------------------------------
Values range approximately [-40, +40] dB.

Pass 1 — Silence detection
  Remove any chunk that contains a CONTINUOUS silent region of 3+ seconds
  anywhere (start, middle, or end).
  A frame is "silent" if its peak mel-bin energy < SILENCE_DB (-30 dB).
  3 seconds = 129 frames  (sr=22050, hop=512).

Pass 2 — Three cascaded quality sub-passes (AND logic per sub-pass)
  Sub-pass A : mean < -30.0  AND  max < -20.0  AND  nonzero_ratio < 1%
  Sub-pass B : mean < -28.0  AND  max < -18.0  AND  nonzero_ratio < 2%
  Sub-pass C : mean < -25.0  AND  max < -15.0  AND  nonzero_ratio < 5%
  nonzero_ratio = fraction of cells strictly above 0 dB.
  Each sub-pass runs on survivors of the previous one.

Pass 3 — Second-half energy check
  Remove chunks where the maximum energy in the second half < 12 dB.
  (sound event only at start, latter half silent)

Bad .npy files are physically deleted.
mel_spectrograms_db_clean.csv rebuilt from survivors.
"""

import os
import re
import json
import numpy as np
import pandas as pd
from glob import glob
from tqdm import tqdm

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
SPECT_DIR = os.path.join(BASE_DIR, "spectrograms_db")
OUT_CSV   = os.path.join(BASE_DIR, "mel_spectrograms_db_clean.csv")

# ── Pass 1 thresholds ─────────────────────────────────────────────────────────
SILENCE_DB         = -30.0   # frame peak below this → silent frame
SILENCE_MIN_FRAMES = 129     # 3 seconds (3 * 22050 / 512)

# ── Pass 2 sub-pass thresholds ────────────────────────────────────────────────
SUB_PASSES = [
    {"name": "A", "mean": -30.0, "max_db": -20.0, "ratio": 0.01},
    {"name": "B", "mean": -28.0, "max_db": -18.0, "ratio": 0.02},
    {"name": "C", "mean": -25.0, "max_db": -15.0, "ratio": 0.05},
]

# ── Pass 3 threshold ──────────────────────────────────────────────────────────
SECOND_HALF_MIN_DB = 12.0    # second-half peak must be ≥ 12 dB

CODE_TO_SPECIES = {
    "amerob": "American Robin",
    "carwre": "Carolina Wren",
    "comrav": "Northern Raven",
    "eucdov": "Eurasian Collared Dove",
    "eursta": "Common Starling",
    "grhowl": "Great Horned Owl",
    "grycat": "Grey Catbird",
    "houspa": "House Sparrow",
    "houwre": "House Wren",
    "marwre": "Marsh Wren",
}
SORTED_CODES  = sorted(CODE_TO_SPECIES.keys())
CODE_TO_LABEL = {c: i for i, c in enumerate(SORTED_CODES)}


# ── Pass 1: silence run detection ─────────────────────────────────────────────

def has_long_silence(spec: np.ndarray) -> bool:
    """
    True if any consecutive stretch of SILENCE_MIN_FRAMES (3s) frames
    are all silent (peak mel-bin energy < SILENCE_DB).
    """
    frame_peak = spec[0].max(axis=0)          # (n_frames,) max across mel bands
    silent     = frame_peak < SILENCE_DB      # boolean mask

    count = 0
    for s in silent:
        if s:
            count += 1
            if count >= SILENCE_MIN_FRAMES:
                return True
        else:
            count = 0
    return False


# ── Pass 2: cascaded quality sub-passes ───────────────────────────────────────

def fails_sub_pass(spec: np.ndarray, p: dict) -> bool:
    """
    True if chunk fails this sub-pass (should be discarded).
    Condition: mean < p['mean'] AND max < p['max_db'] AND ratio < p['ratio']
    nonzero_ratio = fraction of cells strictly above 0 dB.
    """
    mean_db    = float(spec.mean())
    max_db     = float(spec.max())
    nonzero_r  = float(np.mean(spec > 0.0))

    return (
        mean_db   < p["mean"]   and
        max_db    < p["max_db"] and
        nonzero_r < p["ratio"]
    )


# ── Pass 3: second-half energy check ─────────────────────────────────────────

def second_half_silent(spec: np.ndarray) -> bool:
    """True if second-half peak is below SECOND_HALF_MIN_DB (12 dB)."""
    half = spec.shape[-1] // 2
    return float(spec[..., half:].max()) < SECOND_HALF_MIN_DB


# ── Main ──────────────────────────────────────────────────────────────────────

def clean():
    all_files = []
    for code in SORTED_CODES:
        sp = os.path.join(SPECT_DIR, code)
        if not os.path.isdir(sp):
            print(f"  WARNING: {code} folder missing, skipping.")
            continue
        all_files.extend(sorted(glob(os.path.join(sp, "*.npy"))))

    total         = len(all_files)
    reason_counts = {}
    discard_set   = set()
    surviving     = list(all_files)

    print(f"Total chunks to clean: {total:,}\n")

    # ── Pass 1: 3-second silence anywhere ────────────────────────────────────
    print("Pass 1 — silence detection (3+ consecutive silent seconds)...")
    before   = len(surviving)
    new_surv = []
    for f in tqdm(surviving, unit="chunk"):
        try:
            spec = np.load(f).astype(np.float32)
            if has_long_silence(spec):
                discard_set.add(f)
                reason_counts["P1_long_silence"] = \
                    reason_counts.get("P1_long_silence", 0) + 1
            else:
                new_surv.append(f)
        except Exception:
            discard_set.add(f)
            reason_counts["P1_load_error"] = \
                reason_counts.get("P1_load_error", 0) + 1
    surviving = new_surv
    print(f"  Removed: {before - len(surviving):,}  "
          f"(silence_db<{SILENCE_DB}, run>={SILENCE_MIN_FRAMES} frames / 3s)\n")

    # ── Pass 2: cascaded quality sub-passes ───────────────────────────────────
    print("Pass 2 — cascaded quality sub-passes...")
    for p in SUB_PASSES:
        before   = len(surviving)
        new_surv = []
        for f in surviving:
            spec = np.load(f).astype(np.float32)
            if fails_sub_pass(spec, p):
                discard_set.add(f)
                key = f"P2_sub{p['name']}"
                reason_counts[key] = reason_counts.get(key, 0) + 1
            else:
                new_surv.append(f)
        surviving = new_surv
        print(f"  Sub-pass {p['name']}: removed {before - len(surviving):,}  "
              f"(mean<{p['mean']}, max<{p['max_db']}, ratio<{p['ratio']:.0%})")
    print()

    # ── Pass 3: second-half silence ───────────────────────────────────────────
    print("Pass 3 — second-half energy check...")
    before   = len(surviving)
    new_surv = []
    for f in tqdm(surviving, unit="chunk"):
        spec = np.load(f).astype(np.float32)
        if second_half_silent(spec):
            discard_set.add(f)
            reason_counts["P3_second_half_silent"] = \
                reason_counts.get("P3_second_half_silent", 0) + 1
        else:
            new_surv.append(f)
    surviving = new_surv
    print(f"  Removed: {before - len(surviving):,}  "
          f"(second_half_max < {SECOND_HALF_MIN_DB} dB)\n")

    # ── Delete bad files ──────────────────────────────────────────────────────
    for f in discard_set:
        try:
            os.remove(f)
        except Exception:
            pass
    removed = len(discard_set)

    # ── Summary ───────────────────────────────────────────────────────────────
    kept = total - removed
    print("-" * 55)
    print(f"Total    : {total:>8,}")
    print(f"Removed  : {removed:>8,}  ({removed/total*100:.1f}%)")
    print(f"Kept     : {kept:>8,}  ({kept/total*100:.1f}%)")
    print("-" * 55)
    print("\nRemoval breakdown:")
    for tag, cnt in sorted(reason_counts.items(), key=lambda x: -x[1]):
        print(f"  {tag:<28s}: {cnt:>6,}")

    # ── Rebuild CSV ───────────────────────────────────────────────────────────
    CHUNK_RE = re.compile(r"^(.+)_chunk(\d+)\.npy$")
    rows = []
    for code in SORTED_CODES:
        sp = os.path.join(SPECT_DIR, code)
        if not os.path.isdir(sp):
            continue
        for npy_name in sorted(os.listdir(sp)):
            if not npy_name.endswith(".npy"):
                continue
            m           = CHUNK_RE.match(npy_name)
            source_file = (m.group(1) + ".mp3") if m else ""
            chunk_index = int(m.group(2))        if m else -1
            rows.append({
                "filepath":    f"spectrograms_db/{code}/{npy_name}",
                "filename":    npy_name,
                "ebird_code":  code,
                "species":     CODE_TO_SPECIES[code],
                "source_file": source_file,
                "chunk_index": chunk_index,
                "label":       CODE_TO_LABEL[code],
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)

    print("\nPer-species chunks after cleaning:")
    summary = (df.groupby(["label", "ebird_code", "species"])["filepath"]
                 .count().reset_index()
                 .rename(columns={"filepath": "chunks"}))
    print(summary.to_string(index=False))
    print(f"\nSaved to: {OUT_CSV}")

    info = {
        "version":       "raw_db_absolute",
        "num_classes":   len(SORTED_CODES),
        "species":       {CODE_TO_SPECIES[c]: CODE_TO_LABEL[c] for c in SORTED_CODES},
        "total_chunks":  int(kept),
        "feature_shape": [1, 128, 216],
        "value_range":   "absolute dB (librosa power_to_db, ref=1.0)",
        "thresholds": {
            "pass1_silence_db":       SILENCE_DB,
            "pass1_silence_frames":   SILENCE_MIN_FRAMES,
            "pass2_sub_passes":       SUB_PASSES,
            "pass3_second_half_min":  SECOND_HALF_MIN_DB,
        },
    }
    with open(os.path.join(BASE_DIR, "dataset_info_db.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"Dataset info saved.")


if __name__ == "__main__":
    clean()
