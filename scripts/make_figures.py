"""Ours: the poster figures, loss of separation and delay against traffic density.

Reads results/intent.json (run_intent.py) and writes
  results/gap.png      task 3: MVP, constant velocity, learned intent, true branch;
  results/hedging.png  task 4: three ways to hedge with the learned predictor.
The first four colors are the explorer's, so that the poster and the page agree.
"""
import json
import pathlib

import matplotlib.pyplot as plt
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
results = json.loads((ROOT / "results" / "intent.json").read_text())
DENSITIES = [6, 12, 18]


def plot(lines, filename):
    """lines: controller name -> (color, line style). One panel for LoS, one for delay."""
    fig, (ax_los, ax_delay) = plt.subplots(1, 2, figsize=(9, 3.6))
    for j, (name, (color, style)) in enumerate(lines.items()):
        x = np.array(DENSITIES) + (j - (len(lines) - 1) / 2) * 0.4    # side by side, not on top of each other
        summaries = [results[f"{n}|{name}"] for n in DENSITIES]
        los = np.array([s["los"] for s in summaries]) * 100
        lower = np.array([s["lo"] for s in summaries]) * 100
        upper = np.array([s["hi"] for s in summaries]) * 100
        ax_los.errorbar(x, los, yerr=[los - lower, upper - los], fmt="o" + style, color=color, lw=2, ms=6, label=name)
        ax_delay.plot(x, [s["delay"] for s in summaries], "o" + style, color=color, lw=2, ms=6)
    ax_los.set(xlabel="intruders", ylabel="episodes with a loss of separation (%)", xticks=DENSITIES)
    ax_delay.set(xlabel="intruders", ylabel="mean delay (s)", xticks=DENSITIES)
    ax_delay.axhline(0, color="#bbbbbb", lw=1)
    for ax in (ax_los, ax_delay):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e1e0db", lw=0.8)
    ax_los.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / filename, dpi=160)


plot({"MVP": ("#8f8d86", "-"),
      "MPPI, constant velocity": ("#eb6834", "-"),
      "MPPI, learned intent": ("#2a78d6", "-"),
      "MPPI, true branch": ("#1baf7a", "-")}, "gap.png")

plot({"MPPI, constant velocity": ("#eb6834", "--"),
      "MPPI, learned intent": ("#2a78d6", "-"),
      "MPPI, learned, most likely branch": ("#8e5fd1", "-"),
      "MPPI, learned, worst case": ("#c2417f", "-"),
      "MPPI, true branch": ("#1baf7a", "--")}, "hedging.png")
