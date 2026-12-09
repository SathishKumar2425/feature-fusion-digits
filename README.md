# Early vs Late Feature Fusion (digits)

Combining two feature representations of the same data to beat either one alone. A practice project on feature fusion - the technique behind multimodal biometric systems that fuse, say, signature and face features.

## Overview

- **Task:** classify handwritten digits (sklearn `digits`, 1,797 images of 8x8 pixels, 10 classes)
- **"Modality" A:** raw pixels (64 features) + RBF-SVM
- **"Modality" B:** handcrafted statistics (38 features: row/col means and stds, quadrant means) + random forest
- **Early fusion (C):** concatenate both feature sets, one SVM
- **Late fusion (D):** average the two models' predicted probabilities

## Results (real run, seed 42)

| Approach | Full data (acc) | Full data (macro-F1) | 10% data (acc) | 10% data (macro-F1) |
|---|---|---|---|---|
| A - raw pixels + SVM | 0.9800 | 0.9799 | 0.9048 | 0.9059 |
| B - handcrafted + random forest | 0.9400 | 0.9393 | 0.8980 | 0.8977 |
| C - EARLY fusion (concat) | 0.9800 | 0.9799 | 0.9234 | 0.9238 |
| D - LATE fusion (avg probabilities) | **0.9822** | **0.9822** | **0.9339** | 0.9333 |

**The pattern:** with plenty of training data the best single model is already strong and fusion adds little (+0.2 points). With scarce training data (10%), fusion earns its keep: late fusion beats the best single model by ~3 points (0.934 vs 0.905). Fusion helps most when each view is limited and they carry complementary information - which is why it boosted accuracy in multimodal biometric work where each single feature set plateaued.

**Late beats early here** in the scarce regime: concatenating 102 features for 179 training examples starves early fusion, while averaging two models' scores keeps each view's own regularization.

## Run it

```bash
pip install -r requirements.txt
python fusion.py
```

## Repo structure

```
fusion.py         # feature extraction, all four approaches, both data regimes
STUDY_NOTES.md    # interview questions to answer about this code
requirements.txt
```

## Honest limitations

- Digits is an easy dataset; on hard problems the gaps between approaches are larger and less tidy.
- Late fusion averages probabilities from two different model families. SVM probabilities come from Platt scaling and a random forest's from vote fractions - they are not perfectly calibrated, which a production system would fix first.
- One seed, one dataset. A real claim needs multiple seeds and a variance estimate.
- The "handcrafted modality" is simple statistics, not a carefully engineered feature extractor.
