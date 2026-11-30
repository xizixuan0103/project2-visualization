"""Task #4 extension — replay the saved training states as an animation.

The saved states in ``data/learning_states.npz`` were recorded while a small
softmax classifier was trained on the two petal measurements.  Each epoch has a
weight matrix ``(2, 3)`` and a bias vector ``(3,)``; nothing here retrains the
model, we only *replay* the stored parameters through ``tasks.draw_frame``.

Outputs (written to ``outputs/``)
---------------------------------
* ``learning_progress.png`` — eight epochs side by side, with the recorded
  validation accuracy in each title.
* ``learning_animation.gif`` — the same replay at every ``--stride`` epochs.
* ``learning_curves.png`` — train/validation accuracy per epoch.

Run with::

    python extension.py                # full replay
    python extension.py --no-gif       # skip the (slower) animation
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import PillowWriter
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from tasks import CLASS_NAMES, draw_frame

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "outputs"

# Epochs kept for the static contact sheet: start, early, middle, converged.
CONTACT_EPOCHS = (0, 5, 15, 30, 60, 120, 200, 300)


def load_context():
    """Rebuild the exact split/scaler used by ``main.py`` and load the states."""
    iris = load_iris()
    X, y = iris.data[:, 2:4], iris.target            # [petal length, petal width]
    train, _val = train_test_split(np.arange(len(y)), test_size=0.3,
                                   stratify=y, random_state=42)
    scaler = StandardScaler().fit(X[train])          # fitted on the training rows only

    # Same raw grid and flattening order as main.py, so frames are comparable.
    xx, yy = np.meshgrid(np.linspace(0.6, 7.3, 160), np.linspace(-0.1, 2.8, 120))
    grid = np.c_[xx.ravel(), yy.ravel()]

    states = np.load(DATA / "learning_states.npz")
    history = np.genfromtxt(DATA / "learning_history.csv", delimiter=",",
                            names=True)
    return {
        "X": X,
        "y": y,
        "xx": xx,
        "yy": yy,
        "grid": grid,
        "shape": xx.shape,
        "weights": states["weights"],
        "biases": states["biases"],
        "epoch": history["epoch"],
        "train_acc": history["train_accuracy"],
        "val_acc": history["val_accuracy"],
        "scaler": scaler,
    }


def _state(ctx, epoch):
    """Bundle the parameters and the scaler for one epoch."""
    return {
        "weights": ctx["weights"][epoch],
        "biases": ctx["biases"][epoch],
        "scaler": ctx["scaler"],
    }


def plot_progress(ctx, epochs=CONTACT_EPOCHS):
    """Save a contact sheet of decision regions at selected epochs."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.6), layout="constrained",
                             sharex=True, sharey=True)
    for ax, epoch in zip(axes.ravel(), epochs):
        draw_frame(ax, _state(ctx, epoch), ctx["grid"], ctx["shape"],
                   ctx["X"], ctx["y"])
        ax.set_title(f"epoch {int(ctx['epoch'][epoch])} · "
                     f"val acc {ctx['val_acc'][epoch]:.2f}", fontsize=10)
    for ax in axes[0]:
        ax.set_xlabel("")
    fig.suptitle("Replaying saved training states: how the decision regions form",
                 fontsize=13)
    path = OUT / "learning_progress.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("SAVED", path)


def plot_curves(ctx):
    """Save the recorded accuracy history (no recomputation, just the CSV)."""
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(ctx["epoch"], ctx["train_acc"], lw=1.6, label="training accuracy")
    ax.plot(ctx["epoch"], ctx["val_acc"], lw=1.6, ls="--", label="validation accuracy")
    ax.axhline(1 / 3, color="0.5", lw=1, ls=":", label="chance level (1/3)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1.02)
    ax.set_title("Recorded learning history on the petal features")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3)
    path = OUT / "learning_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("SAVED", path)


def make_animation(ctx, stride=5, fps=8):
    """Save the epoch-by-epoch replay as a GIF."""
    fig, ax = plt.subplots(figsize=(6.4, 5.2), layout="constrained")
    path = OUT / "learning_animation.gif"
    epochs = list(range(0, len(ctx["epoch"]), max(1, stride)))
    writer = PillowWriter(fps=fps)
    writer.setup(fig, str(path), dpi=100)
    for epoch in epochs:
        ax.clear()
        draw_frame(ax, _state(ctx, epoch), ctx["grid"], ctx["shape"],
                   ctx["X"], ctx["y"])
        ax.set_title(f"epoch {int(ctx['epoch'][epoch])}   "
                     f"val acc {ctx['val_acc'][epoch]:.3f}", fontsize=11)
        writer.grab_frame()
    writer.finish()
    print(f"  replayed {len(epochs)} epochs …")
    print("SAVED", path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stride", type=int, default=5,
                    help="epochs between animation frames (default: 5)")
    ap.add_argument("--no-gif", action="store_true", help="skip the animation")
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    ctx = load_context()
    plot_progress(ctx)
    plot_curves(ctx)
    if not args.no_gif:
        make_animation(ctx, stride=args.stride)


if __name__ == "__main__":
    main()
