# Bird Sound Classification — Raw dB TinyML Model

A deep learning pipeline for classifying **10 bird species** from audio recordings using raw decibel (dB) mel spectrograms and a lightweight TinyML CNN.

---

## Table of Contents
1. [Dataset](#1-dataset)
2. [Preprocessing Pipeline](#2-preprocessing-pipeline)
3. [Spectrogram Cleaning](#3-spectrogram-cleaning)
4. [Data Augmentation](#4-data-augmentation)
5. [Model Architecture](#5-model-architecture)
6. [Training Configuration](#6-training-configuration)
7. [Train / Val / Test Split](#7-train--val--test-split)
8. [Results](#8-results)
9. [Graphs & Visualisations](#9-graphs--visualisations)
10. [Live GUI](#10-live-gui)
11. [File Structure](#11-file-structure)
12. [How to Run](#12-how-to-run)

---

## 1. Dataset

| Property | Value |
|---|---|
| Source | Xeno-canto bird recordings (BirdCLEF dataset) |
| Original species | 153 species |
| Selected species | 10 |
| Audio format | MP3 |
| Total audio files | 5,548 |

### Target Species

| Label | ebird Code | Species | Audio Files |
|---|---|---|---|
| 0 | amerob | American Robin | 407 |
| 1 | carwre | Carolina Wren | 371 |
| 2 | comrav | Northern Raven | 889 |
| 3 | eucdov | Eurasian Collared Dove | 318 |
| 4 | eursta | Common Starling | 694 |
| 5 | grhowl | Great Horned Owl | 194 |
| 6 | grycat | Grey Catbird | 235 |
| 7 | houspa | House Sparrow | 1,216 |
| 8 | houwre | House Wren | 984 |
| 9 | marwre | Marsh Wren | 240 |

---

## 2. Preprocessing Pipeline

Each audio file goes through the following 9-step pipeline (`preprocess_db.py`):

```
Audio File (.mp3)
      │
      ▼
1. Load with librosa (native sample rate)
      │
      ▼
2. Validate sample rate [8,000 – 48,000 Hz]  →  skip if invalid
      │
      ▼
3. Resample to 22,050 Hz
      │
      ▼
4. Normalize amplitude  (librosa.util.normalize)
      │
      ▼
5. Remove DC offset     (subtract mean)
      │
      ▼
6. Pre-emphasis filter  (y[n] = y[n] − 0.97 × y[n−1])
      │
      ▼
7. Voice Activity Detection (VAD)
   — 20 ms frames, RMS threshold = 1e-4
   — Silent frames discarded, voiced frames concatenated
      │
      ▼
8. Chunk into 5-second segments (zero-pad last chunk)
      │
      ▼
9. Mel Spectrogram → Power-to-dB (ref = 1.0)
   — Absolute dB scale, values ≈ [−40, +40] dB
      │
      ▼
Save as  spectrograms_db/<ebird_code>/<stem>_chunk<NNN>.npy
Shape: (1, 128, 216)
```

### Spectrogram Parameters

| Parameter | Value |
|---|---|
| Sample Rate | 22,050 Hz |
| Chunk Duration | 5 seconds |
| Mel Bands (n_mels) | 128 |
| FFT Size (n_fft) | 1,024 |
| Hop Length | 512 |
| Frequency Min (fmin) | 500 Hz |
| Frequency Max (fmax) | 8,000 Hz |
| Pre-emphasis Coefficient | 0.97 |
| VAD Frame Size | 20 ms |
| VAD Threshold (RMS) | 1e-4 |
| dB Reference | 1.0 (absolute dB) |
| Output Shape | (1, 128, 216) |

### Raw dB Mel Spectrograms — All 10 Species

![Mel Spectrograms](images/spectrogram_comparison.png)

---

## 3. Spectrogram Cleaning

Three cascaded passes followed by a second-half silence check (`clean_db.py`).

### Pass 1 — Silence Detection
Scans every time frame for its **peak mel-bin energy**.
If any **129+ consecutive frames** have peak < −30 dB → chunk is removed.

> 129 frames = 3 seconds at hop_length=512, sr=22,050

Catches silence at the **start**, **middle**, and **end** of a chunk.

### Pass 2 — Quality Sub-passes (AND logic)
Three increasingly strict sub-passes. A chunk is removed only if **ALL three** conditions are met:

| Sub-pass | Mean dB | Max dB | Non-zero Ratio |
|---|---|---|---|
| A | < −30.0 | < −20.0 | < 1% |
| B | < −28.0 | < −18.0 | < 2% |
| C | < −25.0 | < −15.0 | < 5% |

> Non-zero ratio = fraction of cells strictly above 0 dB

### Pass 3 — Second-Half Energy Check
Remove chunks where the **maximum energy in the second half** (frames 108–216, seconds 2.5–5.0) is **below 12 dB**.

Catches recordings where the bird called only at the start and silence follows.

### Cleaning Results

| Pass | Removed | Reason |
|---|---|---|
| Pass 1 | 3,096 | 3+ seconds continuous silence |
| Pass 2 Sub-A | 1,215 | Very low energy (mean/max/ratio) |
| Pass 2 Sub-B | 458 | Low energy (moderate threshold) |
| Pass 2 Sub-C | 948 | Marginal energy |
| Pass 3 | 46,984 | Second half silent (< 12 dB) |
| **Total Removed** | **52,701 (68.8%)** | |
| **Kept** | **23,899 (31.2%)** | |

---

## 4. Data Augmentation

Five species had fewer than 1,500 clean chunks. Synthetic augmentation was applied to reach the **1,500 chunk target** (`augment.py`).

### Underrepresented Species

| Species | Before | After | Added |
|---|---|---|---|
| Great Horned Owl | 344 | 1,500 | +1,156 |
| Eurasian Collared Dove | 681 | 1,500 | +819 |
| Marsh Wren | 865 | 1,500 | +635 |
| Northern Raven | 1,226 | 1,500 | +274 |
| Grey Catbird | 1,396 | 1,500 | +104 |
| **Total Added** | | | **+2,988** |

### Augmentation Techniques (1–2 applied randomly per chunk)

| Technique | Description |
|---|---|
| Time Stretch | Compress/expand time axis (rate: 0.8×, 0.85×, 1.15×, 1.2×) |
| Pitch Shift | Shift mel bands up/down by ±2–4 bins |
| Add Noise | Gaussian noise (σ = 1.0 dB) |
| Time Shift | Circular shift ±20–30 frames along time axis |
| Frequency Mask | Zero out 1–2 random mel-band blocks (5–15 bands wide) |
| Time Mask | Zero out 1–2 random time blocks (10–25 frames wide) |

> Augmented chunks are used **only in training** — never in validation or test sets.

---

## 5. Model Architecture

**BirdTinyML** — a lightweight CNN with 2.62 million parameters (`model_db.py`).

| Layer | Type | Output Shape | Details |
|---|---|---|---|
| Input | — | (1, 128, 216) | Raw dB mel spectrogram |
| Block 1 | Conv2D + BN + ReLU + MaxPool | (32, 64, 108) | 3×3 kernel, pool 2×2 |
| Block 2 | Conv2D + BN + ReLU + MaxPool | (64, 32, 54) | 3×3 kernel, pool 2×2 |
| Block 3 | Conv2D + BN + ReLU + MaxPool | (128, 16, 27) | 3×3 kernel, pool 2×2 |
| Block 4 | Conv2D + BN + ReLU | (256, 16, 27) | 3×3 kernel, no pool |
| AdaptiveAvgPool | — | (256, 4, 4) | Global spatial reduction |
| Flatten | — | 4,096 | — |
| FC + ReLU + Dropout | — | 512 | Dropout = 0.5 |
| FC + ReLU + Dropout | — | 256 | Dropout = 0.5 |
| FC (Output) | — | 10 | Softmax probabilities |

**Total parameters: 2,619,882**

---

## 6. Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning Rate | 0.001 |
| Weight Decay | 1e-4 |
| LR Scheduler | ReduceLROnPlateau (factor=0.5, patience=3) |
| Loss Function | CrossEntropyLoss (label_smoothing = 0.1) |
| Batch Size | 16 |
| Epochs | 25 |
| Gradient Clipping | Max Norm = 1.0 |
| Dropout | 0.5 (both FC layers) |
| Batch Normalization | After every Conv2D |
| SpecAugment | Time mask (T≤30) + Frequency mask (F≤15), 2 per batch |
| Hardware | CUDA GPU |
| Data Loading | All chunks pre-loaded into RAM (~332 MB) |

---

## 7. Train / Val / Test Split

| Split | Chunks per Species | Total | Source |
|---|---|---|---|
| **Test** | 300 | 3,000 | Real (non-augmented) only |
| **Train** | 960 | 9,600 | Real + augmented |
| **Validation** | 240 | 2,400 | 20% of train pool |

> Test set uses only **real (non-augmented)** chunks to ensure fair evaluation.
> Augmented chunks are only used in training.

---

## 8. Results

### Overall Performance

| Metric | Value |
|---|---|
| **Test Accuracy** | **87.73%** |
| Macro Avg Precision | 0.882 |
| Macro Avg Recall | 0.877 |
| Macro Avg F1 | 0.879 |
| Macro Avg AUC-ROC | 0.986 |

### Per-Species Results

| Species | Precision | Recall | F1-Score | AUC |
|---|---|---|---|---|
| American Robin | 0.89 | 0.86 | 0.87 | 0.98 |
| Carolina Wren | 0.89 | 0.82 | 0.85 | 0.99 |
| Northern Raven | 0.93 | 0.88 | 0.91 | 0.99 |
| Eurasian Collared Dove | 0.97 | 0.87 | 0.92 | 0.98 |
| Common Starling | 0.76 | 0.80 | 0.78 | 0.98 |
| **Great Horned Owl** | **0.97** | **0.96** | **0.96** | **0.99** |
| Grey Catbird | 0.76 | 0.91 | 0.83 | 0.99 |
| House Sparrow | 0.84 | 0.94 | 0.89 | 0.99 |
| House Wren | 0.87 | 0.79 | 0.83 | 0.98 |
| **Marsh Wren** | **0.94** | **0.94** | **0.94** | **0.99** |

---

## 9. Graphs & Visualisations

### Training Curves — Loss & Accuracy

![Training Curves](images/training_curves_db.png)

### Confusion Matrix

![Confusion Matrix](images/confusion_matrix_db.png)

### Per-class F1 Score

![F1 Scores](images/f1_scores_db.png)

### ROC Curves (One-vs-Rest)

![ROC Curves](images/roc_curves_db.png)

### Precision, Recall & AUC per Species

![Precision Recall AUC](images/precision_recall_auc_db.png)

---

## 10. Live GUI

The interactive GUI (`gui_inference.py`) allows real-time bird sound classification.

### Screenshot

![GUI Screenshot](images/gui_screenshot.png)

### Features

| Feature | Description |
|---|---|
| Load Audio File | Browse and classify any `.mp3`, `.wav`, `.flac`, `.ogg` file |
| Start Live | Stream microphone continuously — predictions update every second |
| Stop Live | Stop microphone stream |
| Species Panel | All 10 trained species shown with color dots and live confidence % |
| Mel Spectrogram | Live-updating spectrogram display |
| Confidence Bars | All 10 species confidence bars updated in real-time |
| Top Prediction | Highlighted in gold on the bar chart |

### Usage

```bash
# From raw_db/ folder:
python gui_inference.py

# Command-line inference on a file:
python inference.py --file path/to/audio.mp3

# Command-line from microphone (10 seconds):
python inference.py --mic --duration 10
```

---

## 11. File Structure

```
raw_db/
├── preprocess_db.py              # Step 1: Audio → Raw dB .npy chunks
├── clean_db.py                   # Step 2: 3-pass spectrogram cleaning
├── augment.py                    # Step 3: Synthetic data augmentation
├── model_db.py                   # TinyML CNN architecture (2.62M params)
├── train_db.py                   # Step 4: Training + evaluation + graphs
├── inference.py                  # Command-line inference
├── gui_inference.py              # Live GUI with real-time prediction
├── take_screenshot.py            # GUI screenshot utility
│
├── spectrograms_db/              # Raw dB .npy chunks (76,600 total)
│   ├── amerob/  carwre/  comrav/ ...
│
├── mel_spectrograms_db_clean.csv # Cleaned chunk index (26,887 rows)
├── dataset_info_db.json          # Dataset metadata + thresholds
│
├── checkpoints_db/
│   ├── best_model_db.pth         # Best model weights (87.73% accuracy)
│   ├── final_model_db.pth        # Final epoch weights
│   ├── history_db.json           # Per-epoch loss/accuracy
│   └── test_results_db.json      # Full per-class metrics
│
└── images/
    ├── spectrogram_comparison.png
    ├── training_curves_db.png
    ├── confusion_matrix_db.png
    ├── f1_scores_db.png
    ├── roc_curves_db.png
    ├── precision_recall_auc_db.png
    └── gui_screenshot.png
```

---

## 12. How to Run

### Step 1 — Preprocess Audio

```bash
cd raw_db/
python preprocess_db.py
# Output: spectrograms_db/<code>/*.npy  (76,600 chunks)
```

### Step 2 — Clean Spectrograms

```bash
python clean_db.py
# Output: mel_spectrograms_db_clean.csv  (23,899 clean chunks)
```

### Step 3 — Augment Underrepresented Species

```bash
python augment.py
# Output: +2,988 augmented chunks, CSV updated to 26,887 rows
```

### Step 4 — Train Model

```bash
python train_db.py
# Output: checkpoints_db/best_model_db.pth  (87.73% test accuracy)
#         images/*.png  (5 training graphs)
```

### Step 5 — Live Testing

```bash
# GUI (recommended):
python gui_inference.py

# Command-line on a file:
python inference.py --file /path/to/bird.mp3

# Command-line microphone:
python inference.py --mic --duration 5
```

---

## Requirements

```
torch >= 2.5
torchaudio
librosa >= 0.11
numpy
pandas
matplotlib
scipy
scikit-learn
sounddevice
pillow
tqdm
```

---

*Model trained on CUDA GPU | Test Accuracy: 87.73% | AUC-ROC: 0.986*
