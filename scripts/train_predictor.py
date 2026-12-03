"""Task 2 (ours): fit the intent classifier P(branch | features) and evaluate it.

Reads results/intent_data.npz (written by make_dataset.py). Compares three models on
the test tracks, by distance to the fix:
  - prior:  P_BRANCH[stream, type], the simulator's own table, no learning;
  - logistic regression with stream interactions, the simplest learned alternative;
  - neural network with one hidden layer (32 ReLU units): the one we use.
Reports accuracy, log-loss and expected calibration error per band. Saves the network's
weights to results/predictor.npz and the figure results/predictor.png.
"""
import json
import pathlib
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent import sector as sec  # noqa: E402

data = np.load(ROOT / "results" / "intent_data.npz")
X, y = data["X"], data["y"]
is_train = data["split"] == "train"
is_test = data["split"] == "test"
along = data["along"][is_test]          # NM before the fix, negative once past it
y_test = y[is_test]

# Logistic regression is linear in its inputs, so it cannot represent that the effect
# of the type or the speed depends on the stream. Columns 6-8 of X are the stream
# one-hot; multiplying each by the other features adds those interactions explicitly.
stream_onehot = X[:, 6:9]
other_features = X[:, [0, 1, 2, 3, 4, 5, 9]]
X_interactions = np.concatenate([X] + [stream_onehot[:, [s]] * other_features for s in range(3)], axis=1)
logistic = LogisticRegression(C=10, max_iter=3000)
logistic.fit(X_interactions[is_train], y[is_train])

network = MLPClassifier(hidden_layer_sizes=(32,), max_iter=300, early_stopping=True, random_state=0)
network.fit(X[is_train], y[is_train])
np.savez(ROOT / "results" / "predictor.npz", W1=network.coefs_[0], b1=network.intercepts_[0],
         W2=network.coefs_[1], b2=network.intercepts_[1])

probabilities = {
    "prior": np.asarray(sec.P_BRANCH)[data["stream"][is_test], data["kind"][is_test]],
    "logistic": logistic.predict_proba(X_interactions[is_test]),
    "network": network.predict_proba(X[is_test]),
}

BANDS = [(30, 60), (15, 30), (5, 15), (0, 5), (-100, 0)]
report = {}
for model, p in probabilities.items():
    report[model] = {}
    for low, high in BANDS:
        in_band = (along >= low) & (along < high)
        p_true_branch = p[in_band, y_test[in_band]]
        accuracy = np.mean(p[in_band].argmax(axis=1) == y_test[in_band])
        log_loss = np.mean(-np.log(p_true_branch + 1e-9))
        # Expected calibration error: put every predicted probability (3 per row) in a bin
        # (0 to 0.1, ..., 0.9 to 1), compare each bin's mean probability with how often
        # that branch was actually taken, and average the gaps weighted by bin size.
        predicted = p[in_band].ravel()
        happened = (y_test[in_band][:, None] == np.arange(3)).ravel()
        bin_of = np.minimum((predicted * 10).astype(int), 9)
        ece = 0.0
        for b in range(10):
            in_bin = bin_of == b
            if in_bin.any():
                ece += in_bin.mean() * abs(predicted[in_bin].mean() - happened[in_bin].mean())
        report[model][f"{low} to {high} NM"] = {"accuracy": float(accuracy), "log_loss": float(log_loss), "ece": float(ece)}
        print(f"{model:9s} {low:4d} to {high:3d} NM   accuracy {accuracy:.2f}   log-loss {log_loss:.3f}   ECE {ece:.3f}")

(ROOT / "results" / "predictor_report.json").write_text(json.dumps(report, indent=1))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))
band_centers = [45, 22.5, 10, 2.5, -10]
for model, style in [("network", "o-"), ("logistic", "^-"), ("prior", "s--")]:
    ax1.plot(band_centers, [report[model][f"{low} to {high} NM"]["accuracy"] for low, high in BANDS], style, label=model)
    ax2.plot(band_centers, [report[model][f"{low} to {high} NM"]["ece"] for low, high in BANDS], style, label=model)
ax1.set(ylabel="test accuracy", ylim=(0, 1.02))
ax2.set(ylabel="expected calibration error (lower is better)", ylim=(0, None))
for ax in (ax1, ax2):
    ax.set(xlabel="distance before the fix (NM), negative = past it")
    ax.invert_xaxis()
ax1.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / "results" / "predictor.png", dpi=160)
