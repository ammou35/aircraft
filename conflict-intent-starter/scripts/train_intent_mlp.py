"""Train and evaluate a small network for the three route branches."""
import pathlib
import sys

import jax
import jax.numpy as jnp
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from conflict_intent import predictors
from scripts.train_intent import evaluate_classifier

RESULTS = ROOT / "results"
MODEL_PATH = RESULTS / "intent_mlp.npz"

def logits(layers, features):
    """Return three branch scores from standardized features."""
    for weights, bias in layers[:-1]:
        features = jnp.tanh(features @ weights + bias)

    weights, bias = layers[-1]
    return features @ weights + bias

def train_classifier(features, labels, distance_to_fix, key):
    """Fit the network with double weight on pre-fix observations."""
    mean = features.mean(axis=0)
    scale = jnp.maximum(features.std(axis=0), 1e-6)
    features = (features - mean) / scale
    row_weights = jnp.where(distance_to_fix >= 0, 2.0, 1.0)

    sizes = (features.shape[1], 32, 16, 3)
    keys = jax.random.split(key, 3)
    layers = tuple(
        (jax.random.normal(k, (a, b)) / jnp.sqrt(a), jnp.zeros(b))
        for k, a, b in zip(keys, sizes[:-1], sizes[1:])
    )
    zeros = jax.tree.map(jnp.zeros_like, layers)

    def loss(layers, indices):
        """Return weighted cross-entropy with a small weight penalty."""
        scores = logits(layers, features[indices])
        log_probabilities = jax.nn.log_softmax(scores, axis=-1)
        row_loss = -log_probabilities[jnp.arange(indices.size), labels[indices]]
        weights = row_weights[indices]
        penalty = sum(jnp.sum(matrix**2) for matrix, _ in layers)
        return (row_loss * weights).sum() / weights.sum() + 0.0001 * penalty

    def update(step, state):
        """Sample a minibatch and take one Adam step."""
        layers, first, second = state
        batch_key = jax.random.fold_in(key, step + 100)
        indices = jax.random.randint(batch_key, (1024,), 0, features.shape[0])
        gradients = jax.grad(loss)(layers, indices)

        first = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, first, gradients)
        second = jax.tree.map(
            lambda v, g: 0.999 * v + 0.001 * g * g, second, gradients
        )
        rate = 0.002 * jnp.sqrt(1 - 0.999 ** (step + 1)) / (1 - 0.9 ** (step + 1))
        layers = jax.tree.map(
            lambda p, m, v: p - rate * m / (jnp.sqrt(v) + 1e-8),
            layers,
            first,
            second,
        )
        return layers, first, second

    layers, _, _ = jax.lax.fori_loop(0, 2400, update, (layers, zeros, zeros))
    return mean, scale, layers


def load_model(path=MODEL_PATH):
    """Load the saved training statistics and network layers."""
    with np.load(path) as data:
        layers = tuple(
            (data[f"weights_{i}"], data[f"bias_{i}"]) for i in range(3)
        )
        return data["mean"], data["scale"], layers


def learned(params, ep, i):
    """Return the three branch trajectories and their network probabilities."""
    mean, scale, layers = params
    features = (predictors.features(ep, i) - mean) / scale
    probabilities = jax.nn.softmax(logits(layers, features), axis=-1)
    return predictors.branch_modes(ep, i), probabilities


def main():
    """Train, evaluate, and save the network."""
    with np.load(RESULTS / "intent_data.npz") as data:
        features, labels, distances = data["X"], data["y"], data["along"]
        train = data["split"] == "train"
        test = data["split"] == "test"

        mean, scale, layers = jax.jit(train_classifier)(jnp.asarray(features[train]), jnp.asarray(labels[train]), jnp.asarray(distances[train]), jax.random.PRNGKey(21),)

        test_features = (features[test] - mean) / scale
        probabilities = jax.nn.softmax(logits(layers, test_features), axis=-1)
        evaluate_classifier(np.asarray(probabilities), labels[test], distances[test], plot_path=RESULTS / "intent_mlp_calibration.png",)

    params = {}
    for i, (weights, bias) in enumerate(layers):
        params[f"weights_{i}"] = weights
        params[f"bias_{i}"] = bias

    np.savez_compressed(MODEL_PATH, mean=mean, scale=scale, **params)
    print(f"Saved {MODEL_PATH}")

if __name__ == "__main__":
    main()