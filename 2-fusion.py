"""
Early vs late feature fusion, on the sklearn digits dataset.

Practice project: treat two different feature representations of the same
images as two "modalities" - raw pixels and handcrafted statistics - and
compare:

  A) model on raw pixels alone
  B) model on handcrafted features alone
  C) EARLY fusion: concatenate both feature sets, train one model
  D) LATE fusion: average the predicted probabilities of the two models

This mirrors a real biometric pattern: fusing handcrafted features from
two sources (e.g. signature + face) to beat either one alone.

Run:  python fusion.py
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42


def handcrafted_features(X):
    """Simple statistics per image: row/col means and stds, quadrant means.

    8x8 image -> 8 row means + 8 col means + 8 row stds + 8 col stds
    + 4 quadrant means + overall mean/std = 38 features.
    """
    imgs = X.reshape(-1, 8, 8)
    feats = [
        imgs.mean(axis=2),              # row means (8)
        imgs.mean(axis=1),              # col means (8)
        imgs.std(axis=2),               # row stds (8)
        imgs.std(axis=1),               # col stds (8)
        np.stack([imgs[:, :4, :4].mean(axis=(1, 2)),
                  imgs[:, :4, 4:].mean(axis=(1, 2)),
                  imgs[:, 4:, :4].mean(axis=(1, 2)),
                  imgs[:, 4:, 4:].mean(axis=(1, 2))], axis=1),  # quadrants (4)
        imgs.mean(axis=(1, 2))[:, None],  # overall mean (1)
        imgs.std(axis=(1, 2))[:, None],   # overall std (1)
    ]
    return np.concatenate(feats, axis=1)


def run_experiment(X_raw, X_hand, y, test_size, label):
    Xr_tr, Xr_te, Xh_tr, Xh_te, y_tr, y_te = train_test_split(
        X_raw, X_hand, y, test_size=test_size,
        stratify=y, random_state=RANDOM_STATE,
    )

    # Scale each feature view separately - fusion on unmatched scales
    # lets the bigger-magnitude view dominate.
    sr, sh = StandardScaler(), StandardScaler()
    Xr_tr, Xr_te = sr.fit_transform(Xr_tr), sr.transform(Xr_te)
    Xh_tr, Xh_te = sh.fit_transform(Xh_tr), sh.transform(Xh_te)

    # A) raw pixels + SVM (probabilities needed for late fusion)
    clf_a = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
    clf_a.fit(Xr_tr, y_tr)

    # B) handcrafted features + random forest
    clf_b = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
    clf_b.fit(Xh_tr, y_tr)

    # C) EARLY fusion: concatenate scaled features, one SVM
    Xe_tr = np.concatenate([Xr_tr, Xh_tr], axis=1)
    Xe_te = np.concatenate([Xr_te, Xh_te], axis=1)
    clf_c = SVC(kernel="rbf", random_state=RANDOM_STATE)
    clf_c.fit(Xe_tr, y_tr)

    # D) LATE fusion: average predicted probabilities
    proba_a = clf_a.predict_proba(Xr_te)
    proba_b = clf_b.predict_proba(Xh_te)
    pred_d = np.argmax((proba_a + proba_b) / 2, axis=1)

    def scores(pred):
        return accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro")

    acc_a, f1_a = scores(clf_a.predict(Xr_te))
    acc_b, f1_b = scores(clf_b.predict(Xh_te))
    acc_c, f1_c = scores(clf_c.predict(Xe_te))
    acc_d, f1_d = scores(pred_d)

    print(f"\n=== {label} (train {len(y_tr)} / test {len(y_te)}) ===")
    print(f"A  raw pixels + SVM          acc {acc_a:.4f}  macro-F1 {f1_a:.4f}")
    print(f"B  handcrafted + rand forest acc {acc_b:.4f}  macro-F1 {f1_b:.4f}")
    print(f"C  EARLY fusion (concat)+SVM acc {acc_c:.4f}  macro-F1 {f1_c:.4f}")
    print(f"D  LATE fusion (avg proba)   acc {acc_d:.4f}  macro-F1 {f1_d:.4f}")
    return {"A": acc_a, "B": acc_b, "C": acc_c, "D": acc_d}


def main():
    digits = load_digits()
    X_raw = digits.data          # 64 raw pixel features
    y = digits.target
    X_hand = handcrafted_features(X_raw)
    print(f"Samples: {len(y)}, raw features: {X_raw.shape[1]}, handcrafted: {X_hand.shape[1]}")

    run_experiment(X_raw, X_hand, y, test_size=0.25, label="Full training data (75%)")
    run_experiment(X_raw, X_hand, y, test_size=0.90, label="Scarce training data (10%)")


if __name__ == "__main__":
    main()
