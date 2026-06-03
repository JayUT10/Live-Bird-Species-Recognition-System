"""
Data Augmentation for Underrepresented Species
-----------------------------------------------
Generates synthetic chunks using 6 augmentation techniques to reach
TARGET = 1,500 clean chunks per underrepresented species.

Handles both:
  spectrograms/       (norm [0,1])   → mel_spectrograms_clean.csv
  spectrograms_db/    (raw dB)       → mel_spectrograms_db_clean.csv

Augmentation techniques (1-2 applied randomly per chunk):
  1. Time Stretch    : compress / expand time axis (rate 0.8 or 1.2)
  2. Pitch Shift     : shift mel bands up/down by 2-4 bins
  3. Add Noise       : Gaussian noise (σ relative to value range)
  4. Time Shift      : circular shift ±20-30 frames along time axis
  5. Frequency Mask  : zero out 1-2 random mel-band blocks
  6. Time Mask       : zero out 1-2 random time blocks

Augmented files are saved as:
  <original_stem>_aug<NNNN>.npy
"""

import os
import re
import random
import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from tqdm import tqdm

random.seed(42)
np.random.seed(42)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.abspath(__file__))   # raw_db/
PARENT_DIR = os.path.dirname(BASE_DIR)                    # Birds_Models/
TARGET     = 1_500

VERSIONS = {
    "norm": {
        "spect_dir": os.path.join(PARENT_DIR, "spectrograms"),
        "csv_in":    os.path.join(PARENT_DIR, "mel_spectrograms_clean.csv"),
        "csv_out":   os.path.join(PARENT_DIR, "mel_spectrograms_clean.csv"),
        "noise_sigma": 0.02,        # relative to [0,1] range
        "floor_val":   0.0,
    },
    "db": {
        "spect_dir": os.path.join(BASE_DIR, "spectrograms_db"),
        "csv_in":    os.path.join(BASE_DIR, "mel_spectrograms_db_clean.csv"),
        "csv_out":   os.path.join(BASE_DIR, "mel_spectrograms_db_clean.csv"),
        "noise_sigma": 1.0,         # dB
        "floor_val":   None,        # use per-chunk min
    },
}

UNDERREP = ["comrav", "eucdov", "grhowl", "grycat", "marwre"]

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


# ── Augmentation functions ────────────────────────────────────────────────────

def aug_time_stretch(spec: np.ndarray) -> np.ndarray:
    rate     = random.choice([0.8, 0.85, 1.15, 1.2])
    n_frames = spec.shape[-1]
    stretched = zoom(spec[0], (1.0, rate), order=1)
    if stretched.shape[1] < n_frames:
        pad = n_frames - stretched.shape[1]
        stretched = np.pad(stretched, ((0, 0), (0, pad)), mode="edge")
    else:
        stretched = stretched[:, :n_frames]
    return stretched[np.newaxis].astype(np.float32)


def aug_pitch_shift(spec: np.ndarray) -> np.ndarray:
    n_steps = random.choice([-4, -3, -2, 2, 3, 4])
    floor   = float(spec.min())
    shifted = np.roll(spec[0], n_steps, axis=0)
    if n_steps > 0:
        shifted[:n_steps, :] = floor
    else:
        shifted[n_steps:, :] = floor
    return shifted[np.newaxis].astype(np.float32)


def aug_add_noise(spec: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0, sigma, spec.shape).astype(np.float32)
    noisy = spec + noise
    return noisy.astype(np.float32)


def aug_time_shift(spec: np.ndarray) -> np.ndarray:
    shift = random.randint(20, 30) * random.choice([-1, 1])
    return np.roll(spec, shift, axis=-1).astype(np.float32)


def aug_freq_mask(spec: np.ndarray) -> np.ndarray:
    result = spec.copy()
    floor  = float(result.min())
    for _ in range(random.randint(1, 2)):
        f0 = random.randint(0, spec.shape[1] - 15)
        fw = random.randint(5, 15)
        result[0, f0:f0 + fw, :] = floor
    return result


def aug_time_mask(spec: np.ndarray) -> np.ndarray:
    result = spec.copy()
    floor  = float(result.min())
    for _ in range(random.randint(1, 2)):
        t0 = random.randint(0, spec.shape[-1] - 25)
        tw = random.randint(10, 25)
        result[0, :, t0:t0 + tw] = floor
    return result


def apply_augmentation(spec: np.ndarray, sigma: float) -> np.ndarray:
    """Apply 1-2 randomly chosen augmentations."""
    funcs = [
        aug_time_stretch,
        aug_pitch_shift,
        lambda s: aug_add_noise(s, sigma),
        aug_time_shift,
        aug_freq_mask,
        aug_time_mask,
    ]
    chosen = random.sample(funcs, k=random.randint(1, 2))
    result = spec.copy()
    for fn in chosen:
        result = fn(result)
    return result.astype(np.float32)


# ── Main ──────────────────────────────────────────────────────────────────────

def augment_version(version: str, cfg: dict):
    print(f"\n{'='*55}")
    print(f"  Version: {version.upper()}")
    print(f"{'='*55}")

    df      = pd.read_csv(cfg["csv_in"])
    new_rows = []

    for code in UNDERREP:
        species_df = df[df["ebird_code"] == code]
        current    = len(species_df)
        needed     = max(0, TARGET - current)

        if needed == 0:
            print(f"  {CODE_TO_SPECIES[code]:<30}: {current} >= {TARGET}, skipping.")
            continue

        print(f"\n  {CODE_TO_SPECIES[code]}: {current} chunks -> need {needed} more")

        # All existing .npy paths for this species
        existing_paths = [
            os.path.join(cfg["spect_dir"], code,
                         row.filename.replace("/", os.sep))
            for row in species_df.itertuples()
            if os.path.exists(os.path.join(cfg["spect_dir"], code, row.filename))
        ]

        if not existing_paths:
            print(f"    No files found, skipping.")
            continue

        aug_counter = 0
        for i in tqdm(range(needed), desc=f"  Augmenting {code}", unit="chunk"):
            src_path = random.choice(existing_paths)
            try:
                spec    = np.load(src_path).astype(np.float32)
                aug     = apply_augmentation(spec, cfg["noise_sigma"])

                # Build output filename
                stem    = os.path.splitext(os.path.basename(src_path))[0]
                # strip existing _aug suffix if present
                stem    = re.sub(r"_aug\d+$", "", stem)
                out_name = f"{stem}_aug{aug_counter:04d}.npy"
                out_path = os.path.join(cfg["spect_dir"], code, out_name)
                np.save(out_path, aug)

                rel_path = f"spectrograms{'_db' if version == 'db' else ''}/{code}/{out_name}"
                m = re.match(r"^(.+)_chunk\d+", stem)
                source_file = (m.group(1) + ".mp3") if m else ""

                new_rows.append({
                    "filepath":    rel_path,
                    "filename":    out_name,
                    "ebird_code":  code,
                    "species":     CODE_TO_SPECIES[code],
                    "source_file": source_file,
                    "chunk_index": -1,
                    "label":       CODE_TO_LABEL[code],
                    "augmented":   True,
                })
                aug_counter += 1

            except Exception as e:
                tqdm.write(f"    ERROR {src_path}: {e}")

    # Append new rows to CSV
    if new_rows:
        new_df = pd.DataFrame(new_rows)
        df_out = pd.concat([df, new_df], ignore_index=True)
        df_out.to_csv(cfg["csv_out"], index=False)

        print(f"\n  Added {len(new_rows)} augmented chunks.")
        print(f"  Updated CSV: {cfg['csv_out']}")

        # Print final counts
        print(f"\n  Final counts after augmentation:")
        for code in UNDERREP:
            cnt = (df_out["ebird_code"] == code).sum()
            print(f"    {CODE_TO_SPECIES[code]:<30}: {cnt}")
    else:
        print("  No augmentation needed.")


def main():
    for version, cfg in VERSIONS.items():
        augment_version(version, cfg)

    print("\n\nAugmentation complete for both versions.")


if __name__ == "__main__":
    main()
