# Messy Mashup — Music Genre Classification from Noisy Audio

A deep learning project that classifies **music genre from noisy mashup audio** using mel-spectrogram representations and CNN architectures. The project explores 4 model families across 10 iterative experiments, achieving a **Macro F1 of 0.906** on the Kaggle leaderboard. Built with PyTorch for the Messy Mashup Kaggle Competition.

---

## Overview

Unlike standard music classification where audio is clean and from a single song, the **Messy Mashup** challenge uses audio files created by mixing different stems (vocals, drums, bass, other) — possibly from different songs or genres. This makes the task significantly harder, requiring robust augmentation and strong feature extraction.

The core idea: treat audio as images by converting waveforms to **log mel-spectrograms**, then classify using CNN architectures originally designed for image recognition.

---

## Dataset

- **Source:** [Messy Mashup — Kaggle Competition](https://www.kaggle.com/competitions/jan-2026-dl-gen-ai-project)
- **Training Data:** `genres_stems/` — 10 genres, multiple songs each, 4 stems per song (vocals, drums, bass, other)
- **Test Data:** `mashups/` — 3,020 pre-mixed mashup audio files
- **Noise Bank:** ESC-50 environmental sounds (used for noise injection augmentation)
- **Genres:** blues, classical, country, disco, hiphop, jazz, metal, pop, reggae, rock (10 classes)
- **Sample Rate:** 22,050 Hz

---

## Pipeline

### 1. Audio Preprocessing
- Load audio with `torchaudio`, resample to 22,050 Hz, convert stereo → mono
- **RMS normalization** so all stems have similar loudness before mixing
- Mix 4 stems (from same genre, possibly different songs) with padding
- Random crop to 15 seconds during training

### 2. Feature Extraction — Mel-Spectrogram

| Parameter | Value |
|-----------|-------|
| Sample Rate | 22,050 Hz |
| n_mels | 128 |
| n_fft | 2048 (~93ms window) |
| hop_length | 512 (~23ms step, 75% overlap) |
| f_min / f_max | 20 Hz / 11,025 Hz |
| Scale | AmplitudeToDB (log) |

### 3. Data Augmentation

| Augmentation | Stage | Details |
|-------------|-------|---------|
| Random gain per stem | Waveform | Uniform(0.4, 1.6) |
| Tempo stretch | Waveform | Librosa, rate [0.80, 1.20], prob=0.6 |
| Pitch shift | Waveform | Librosa, ±3 semitones, prob=0.4 |
| ESC-50 noise injection | Waveform | SNR 5–20 dB, prob=0.5–0.6 |
| SpecAugment — Freq Masking | Spectrogram | freq_mask_param=25, prob=0.7 |
| SpecAugment — Time Masking | Spectrogram | time_mask_param=60, prob=0.7 |
| Time reversal | TTA (inference) | torch.flip on time axis |
| Time shift | TTA (inference) | torch.roll, shift=2000 samples |
| Gain boost | TTA (inference) | wave × 1.1 |

### 4. Test-Time Augmentation (TTA)
- 7 overlapping 15-second crops from each ~30s test mashup
- Predictions averaged across crops + augmented variants (time-flip, shift, gain)

---

## Models

### Model 1: AudioCNN (Scratch Baseline)
4 convolutional blocks (32→64→128→256) + AdaptiveAvgPool + classifier. ~1.2M parameters. Lightweight but lacks residual connections — used as a baseline.

### Model 2: ResNet18 / ResNet50 (Fine-Tuned — Best Model)
ImageNet-pretrained ResNet adapted for single-channel mel-spectrograms. Key modifications: mono input layer (RGB weights averaged), dual pooling head (GAP + GMP), custom classifier with dropout + BatchNorm. All layers fine-tuned end-to-end.

### Model 3: PANNs CNN14 (Audio-Native Pretrained)
AudioSet-pretrained CNN14 backbone (trained on 2M audio clips, 527 classes). 6 ConvBlock layers (64→2048 channels) with attention pooling. Audio-native features but slightly overfit on the smaller dataset.

---

## Experiment Progression

| # | Model | Key Change | Kaggle F1 |
|---|-------|-----------|-----------|
| 1 | AudioCNN (5s) | Baseline, Gaussian noise | ~0.39 |
| 2 | AudioCNN (30s) | Cross-genre stem mixing, ESC noise | ~0.53 |
| 3 | ResNet18 (scratch) | ResNet backbone, no pretrain | ~0.65 |
| 4 | ResNet18 | TTA with time-flip & gain boost, 60% noise | ~0.72 |
| 5 | ResNet18 (pretrained) | ImageNet init, dual pool, cosine LR | ~0.78 |
| 6 | ResNet18 + tempo/pitch | Librosa augmentation, SNR noise | ~0.81 |
| 7 | ResNet18 + RMS norm | Per-stem normalization, TTA at inference | ~0.87 |
| 8 | ResNet50 v1 | Deeper backbone, 40 epochs | ~0.89 |
| 9 | ResNet50 v2 + stem sync | Beat-sync stem alignment | ~0.91 |
| 10 | PANNs CNN14 | AudioSet-pretrained backbone | ~0.85 |

---

## Results

| Approach | Macro F1 |
|----------|----------|
| Best on leaderboard | **0.99** |
| **This project (ResNet50)** | **0.906** |

> Achieved **0.906 Macro F1** using a fine-tuned ResNet50 with mel-spectrograms, heavy augmentation, and 7-crop TTA. The score improved from 0.39 → 0.906 across 10 iterative experiments.

---

## Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | AdamW (weight_decay=1e-4) |
| Learning Rate | 2e-4 |
| LR Schedule | CosineAnnealingLR (T_max=40, eta_min=1e-6) |
| Loss | CrossEntropyLoss (label_smoothing=0.1) |
| Gradient Clipping | max_norm=1.0 |
| Epochs | 40 (early stopping patience=15) |
| Batch Size | 16 |
| Duration | 15 seconds |

---

## Pretrained Weights

Model weights are hosted on Kaggle Model Hub (too large for GitHub):

| Model | Download Link |
|-------|---------------|
| AudioCNN (scratch) | [messy-mash-scratch-cnn](https://www.kaggle.com/models/jatinnahatajain/messy-mash-scratch-cnn) |
| ResNet18 | [messy-mash-restnet](https://www.kaggle.com/models/jatinnahatajain/messy-mash-restnet) |
| ResNet50 (best) | [messy-mash-restnet50](https://www.kaggle.com/models/jatinnahatajain/messy-mash-restnet50) |
| PANNs CNN14 | [messy-mash-panns](https://www.kaggle.com/models/jatinnahatajain/messy-mash-panns) |

---

## Project Structure

```
├── notebook.ipynb          # Main Kaggle notebook
├── Report.pdf              # Report on notebook
└── README.md               # This file
```

---

## How to Run

1. **On Kaggle / Google Colab (recommended):**
   - Open the [notebook on Kaggle](https://www.kaggle.com/) and click **"Copy & Edit"**
   - Or upload `notebook.ipynb` to [Google Colab](https://colab.research.google.com/)
   - Enable **GPU accelerator** (16GB+ VRAM recommended for ResNet50)
   - Run all cells

2. **Locally:**
   ```bash
   pip install torch torchaudio torchvision librosa pandas numpy scikit-learn kagglehub wandb
   jupyter notebook notebook.ipynb
   ```

---

## Tech Stack

- Python 3
- PyTorch / Torchaudio / Torchvision
- Librosa (tempo stretch, pitch shift)
- Scikit-learn (train/test split, F1 score)
- WandB (experiment tracking)
- KaggleHub (model upload/download)
- Pandas / NumPy

---

## Key Features

- Audio-as-image approach: mel-spectrograms + CNN architectures
- 10 iterative experiments showing progressive improvement (0.39 → 0.906)
- 4 model families compared: Scratch CNN, ResNet18, ResNet50, PANNs CNN14
- Heavy augmentation pipeline: tempo/pitch stretch, ESC-50 noise injection, SpecAugment
- Test-Time Augmentation with 7 overlapping crops + time-flip/shift/gain variants
- ImageNet → audio transfer learning with mono input adaptation
- Dual pooling (GAP + GMP) for richer feature aggregation
- RMS normalization for consistent stem loudness
- Beat-sync stem alignment for realistic mashup generation
- CosineAnnealingLR + label smoothing + gradient clipping

---

## Author

**Jatin Nahata Jain** — [Kaggle Profile](https://www.kaggle.com/jatinnahatajain)

---

## License

This project is open source and available under the [MIT License](LICENSE).