"""Train and evaluate a three-branch logistic regression model."""
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np
from matplotlib.figure import Figure

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from conflict_intent.predictors import branch_logits  # noqa: E402

RESULTS = ROOT / "results"
DISTANCE_BINS = [
    (30, np.inf, "30+ NM before"),
    (15, 30, "15–30 NM before"),
    (5, 15, "5–15 NM before"),
    (0, 5, "0–5 NM before"),
    (-np.inf, 0, "After the fix"),
]

def train_classifier(features, labels, row_weights):
    """Fit logistic regression and return its weights and training feature statistics."""
    mean = features.mean(axis=0)
    scale = jnp.maximum(features.std(axis=0), 1e-6)
    targets = jax.nn.one_hot(labels, 3)

    def loss(coefficients):
        """Return cross-entropy with a small penalty on the weights."""
        weights, bias = coefficients
        params = dict(mean=mean, scale=scale, weights=weights, bias=bias)
        logits = branch_logits(params, features)
        log_probabilities = jax.nn.log_softmax(logits, axis=-1)
        row_loss = -jnp.sum(targets * log_probabilities, axis=-1)
        cross_entropy = jnp.sum(row_weights * row_loss) / row_weights.sum()
        return cross_entropy + 0.001 * jnp.sum(weights**2)

    def update(_, coefficients):
        """Take one full-batch gradient step."""
        weights, bias = coefficients
        weight_grad, bias_grad = jax.grad(loss)(coefficients)
        return weights - 0.2 * weight_grad, bias - 0.2 * bias_grad

    initial = (jnp.zeros((features.shape[1], 3)), jnp.zeros(3))
    weights, bias = jax.lax.fori_loop(0, 600, update, initial)
    return dict(mean=mean, scale=scale, weights=weights, bias=bias)

def evaluate_classifier(probabilities, labels, distance_to_fix, plot_path=RESULTS / "intent_calibration.png",):
    """Print held-out metrics and plot reliability by distance to the fix."""
    confidence = probabilities.max(axis=-1)
    correct = probabilities.argmax(axis=-1) == labels
    brier = ((probabilities - np.eye(3)[labels]) ** 2).sum(axis=-1)
    print(f"{'Distance to fix':<22} {'Rows':>7} {'Accuracy':>10} {'Brier':>8}")
    print(f"{'All test rows':<22} {len(labels):7d} {correct.mean():10.1%} {brier.mean():8.3f}")

    figure = Figure(figsize=(12, 3.2), layout="constrained")
    axes = figure.subplots(1, len(DISTANCE_BINS), sharex=True, sharey=True)
    confidence_bins = np.minimum((confidence * 10).astype(int), 9)

    for axis, (lower, upper, label) in zip(axes, DISTANCE_BINS):
        selected = (distance_to_fix >= lower) & (distance_to_fix < upper)
        count = int(selected.sum())
        axis.plot([0, 1], [0, 1], "--", color="0.6")
        axis.set(title=f"{label}\n{count:,} rows", xlim=(0.3, 1), ylim=(0, 1))
        if count == 0:
            continue

        accuracy = correct[selected].mean()
        mean_brier = brier[selected].mean()
        print(f"{label:<22} {count:7d} {accuracy:10.1%} {mean_brier:8.3f}")

        for confidence_bin in range(10):
            group = selected & (confidence_bins == confidence_bin)
            if group.any():
                axis.scatter(
                    confidence[group].mean(),
                    correct[group].mean(),
                    color="C0",
                    s=10 + 4 * np.sqrt(group.sum()),
                )

    figure.supxlabel("Mean predicted confidence")
    figure.supylabel("Observed accuracy")
    figure.savefig(plot_path, dpi=160)

def main():
    """Train on the train split, score the test split, and save the model."""
    with np.load(RESULTS / "intent_data.npz") as data:
        features, labels = data["X"], data["y"]
        split = data["split"]
        train, test = split == "train", split == "test"
        row_weights = jnp.where(data["along"][train] >= 0, 2.0, 1.0)
        params = train_classifier(jnp.asarray(features[train]), jnp.asarray(labels[train]), row_weights,)
        # params = train_classifier(jnp.asarray(features[train]), jnp.asarray(labels[train]))
        probabilities = jax.nn.softmax(branch_logits(params, features[test]), axis=-1)
        evaluate_classifier(np.asarray(probabilities), labels[test], data["along"][test])

    np.savez_compressed(RESULTS / "intent_model.npz", **params)

if __name__ == "__main__":
    main()