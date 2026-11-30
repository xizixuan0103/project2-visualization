"""Visualization tasks for Project 2 — Iris classifier visualization.

Every function here only *draws*; all fitting, splitting and scaling happens in
``main.py``.  The filled fields are drawn on the raw centimetre grid that
``main.py`` supplies, so the measured flowers (``X``, likewise in centimetres)
can be scattered on top without any inverse transform.

Feature conventions used by the supplied pipeline
-------------------------------------------------
* Task #1 (2-D):  ``X[:, 0]`` = petal length x3, ``X[:, 1]`` = petal width x4.
* Task #2/#3 (3-D): ``X[:, 0]`` = sepal width x2, ``X[:, 1]`` = petal length x3,
  ``X[:, 2]`` = petal width x4.  The binary model is fitted on raw units and its
  ``classes_`` are ``[1, 2]`` (= versicolor, virginica).
"""

from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

#: Species names in the label order used by scikit-learn (0, 1, 2).
CLASS_NAMES = ("setosa", "versicolor", "virginica")

# Light fills for the predicted regions, saturated colours for the real flowers.
REGION_CMAP = ListedColormap(["#d6e9ff", "#ffe3bd", "#cfead3"])
MARKER_CMAP = ListedColormap(["#1f6fb2", "#d97904", "#2b7a3d"])

FEATURE_LABELS_2D = (
    "Petal length $x_3$ (cm)",
    "Petal width $x_4$ (cm)",
)
FEATURE_LABELS_3D = (
    "Sepal width $x_2$ (cm)",
    "Petal length $x_3$ (cm)",
    "Petal width $x_4$ (cm)",
)


def _finish_2d_axes(ax, xx, yy, title):
    """Apply the shared styling of the 2-D panels (limits, labels, grid)."""
    ax.set_xlim(float(xx.min()), float(xx.max()))
    ax.set_ylim(float(yy.min()), float(yy.max()))
    ax.set_xlabel(FEATURE_LABELS_2D[0])
    ax.set_ylabel(FEATURE_LABELS_2D[1])
    ax.set_title(title, fontsize=11)
    ax.grid(True, color="white", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(False)


# ---------------------------------------------------------------------------
# Task #1, slides 43-46 — 2D decision regions
# ---------------------------------------------------------------------------
def plot_regions(ax, xx, yy, region, X, y):
    """Draw the predicted class regions of one fitted 2-D classifier.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    xx, yy : ndarray of shape (ny, nx)
        Raw (centimetre) mesh coordinates used to evaluate the model.
    region : ndarray of shape (ny, nx)
        Predicted class label (0/1/2) for every grid point.
    X : ndarray of shape (n_samples, 2)
        Measured flowers, columns ``[petal length, petal width]`` in cm.
    y : ndarray of shape (n_samples,)
        Measured species labels.

    Notes
    -----
    The filled field answers "what would the model say here?"; the scatter
    answers "what did we actually measure?".  Comparing the two exposes the
    flowers that fall on the wrong-coloured side of the boundary.
    """
    # One colour per class: boundaries sit at half-integers because the region
    # field is categorical (0/1/2) rather than a continuous probability.
    levels = np.arange(-0.5, 3.0, 1.0)
    ax.contourf(xx, yy, region, levels=levels, cmap=REGION_CMAP, alpha=0.95)
    # Dashed lines make the decision borders readable even in printed copies.
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.30",
               linewidths=1.0, linestyles="--")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=MARKER_CMAP, vmin=-0.5, vmax=2.5,
               s=26, edgecolors="white", linewidths=0.7, zorder=3)

    handles = [Patch(facecolor=REGION_CMAP(i), edgecolor="0.30",
                     label=f"{name} (predicted region)")
               for i, name in enumerate(CLASS_NAMES)]
    ax.legend(handles=handles, loc="lower right", fontsize=7.5, framealpha=0.9)
    _finish_2d_axes(ax, xx, yy, "Predicted class regions vs. measured flowers")


# ---------------------------------------------------------------------------
# Task #1, slides 47-49 — probability maps for each classifier
# ---------------------------------------------------------------------------
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    """Draw one probability panel per species with a common 0-1 colour scale.

    Parameters
    ----------
    axes : array of matplotlib.axes.Axes, length 3
        One axes per class, filled left to right.
    xx, yy : ndarray of shape (ny, nx)
        Raw (centimetre) mesh coordinates.
    probabilities : ndarray of shape (ny, nx, n_classes)
        ``predict_proba`` output on the grid; the last axis follows the model's
        ``classes_`` order, which matches ``class_names`` here.
    class_names : sequence of str
        Species names, used for the panel titles and colourbar labels.
    """
    axes = np.atleast_1d(axes).ravel()
    # Identical levels for all panels is what makes the colours comparable.
    levels = np.linspace(0.0, 1.0, 21)
    for k, ax in enumerate(axes):
        p = probabilities[..., k]
        filled = ax.contourf(xx, yy, p, levels=levels, cmap="viridis",
                             vmin=0.0, vmax=1.0)
        # The 0.5 iso-line is where the model becomes undecided between classes.
        ax.contour(xx, yy, p, levels=[0.5], colors="white",
                   linewidths=1.2, linestyles="--")
        cbar = ax.figure.colorbar(filled, ax=ax, fraction=0.040, pad=0.06)
        cbar.set_label(rf"$P(\mathrm{{{class_names[k]}}}\mid x)$", fontsize=7.5,
                       labelpad=2)
        cbar.ax.tick_params(labelsize=7)
        _finish_2d_axes(ax, xx, yy, f"$P(\\mathrm{{{class_names[k]}}}\\mid x)$")


# ---------------------------------------------------------------------------
# Task #2, slides 50-52 — binary decision plane in 3-D
# ---------------------------------------------------------------------------
def plot_boundary_3d(ax, model, X, y):
    """Show the observed flowers and the plane where ``P(virginica) = 0.5``.

    Parameters
    ----------
    ax : matplotlib.axes.Axes (3-D)
    model : fitted ``LogisticRegression``
        Fitted on the 100 non-setosa flowers in **raw** feature units.
    X : ndarray of shape (100, 3)
        Columns ``[sepal width x2, petal length x3, petal width x4]`` in cm.
    y : ndarray of shape (100,)
        Labels 1 (versicolor) and 2 (virginica).

    Notes
    -----
    For a linear binary model the 0.5 contour satisfies ``w . x + b = 0``.
    Solving for the last feature gives the plane height at every (x2, x3):
    ``x4 = -(b + w2 * x2 + w3 * x3) / w4``.  This is a view of the fitted
    geometry, not a new fit; the samples themselves are all training data.
    """
    w = np.asarray(model.coef_, dtype=float).ravel()
    b = float(np.asarray(model.intercept_, dtype=float).ravel()[0])
    x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2]

    pad2 = 0.05 * (x2.max() - x2.min())
    pad3 = 0.05 * (x3.max() - x3.min())
    g2, g3 = np.meshgrid(np.linspace(x2.min() - pad2, x2.max() + pad2, 60),
                         np.linspace(x3.min() - pad3, x3.max() + pad3, 60))
    if abs(w[2]) < 1e-12:  # defensive: no plane if the last weight vanished
        raise ValueError("model has a zero weight on petal width; no x4 plane")
    g4 = -(b + w[0] * g2 + w[1] * g3) / w[2]

    zlim = (float(x4.min()) - 0.1, float(x4.max()) + 0.1)
    # Clip the infinite plane to the drawn z-range so it does not spill out of
    # the axes box and shrink the flowers.
    g4 = np.ma.masked_outside(g4, *zlim)
    ax.plot_surface(g2, g3, g4, color="#8e44ad", alpha=0.30,
                    linewidth=0, antialiased=True, shade=False)

    vers, virg = y == 1, y == 2
    ax.scatter(x2[vers], x3[vers], x4[vers], color="#d97904", s=22,
               edgecolors="white", linewidths=0.5, depthshade=False,
               label="versicolor")
    ax.scatter(x2[virg], x3[virg], x4[virg], color="#2b7a3d", s=22,
               edgecolors="white", linewidths=0.5, depthshade=False,
               label="virginica")

    ax.set_xlabel(FEATURE_LABELS_3D[0], labelpad=8)
    ax.set_ylabel(FEATURE_LABELS_3D[1], labelpad=8)
    ax.set_zlabel(FEATURE_LABELS_3D[2], labelpad=8)
    ax.set_zlim(*zlim)
    ax.view_init(elev=22, azim=-60)
    ax.set_title("Decision plane $P(\\mathrm{virginica})=0.5$\n"
                 "(binary model, raw units)", fontsize=11)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 0.98),
              fontsize=8, frameon=False)


# ---------------------------------------------------------------------------
# Task #3, slide 53 — probability volume in 3-D
# ---------------------------------------------------------------------------
def plot_probability_3d(ax, model, X, y):
    """Colour a 3-D probe grid by ``P(virginica)`` with a fixed 0-1 scale.

    Parameters
    ----------
    ax : matplotlib.axes.Axes (3-D)
    model : fitted binary ``LogisticRegression``
        ``model.classes_ == [1, 2]``, so column 1 of ``predict_proba`` is the
        virginica probability.
    X, y : as in :func:`plot_boundary_3d`.

    Notes
    -----
    The probes are chosen model inputs, not measurements: they only sample the
    function the model has learned.  Keeping ``vmin=0, vmax=1`` for the whole
    volume means colour can be read as a probability anywhere in the cube.
    """
    x2, x3, x4 = X[:, 0], X[:, 1], X[:, 2]
    n = 17  # 17^3 = 4913 probes: dense enough to see the gradient, cheap to draw
    g2, g3, g4 = np.meshgrid(np.linspace(x2.min(), x2.max(), n),
                             np.linspace(x3.min(), x3.max(), n),
                             np.linspace(x4.min(), x4.max(), n),
                             indexing="ij")
    probes = np.c_[g2.ravel(), g3.ravel(), g4.ravel()]
    p_virg = model.predict_proba(probes)[:, 1]  # class order is [versicolor, virginica]

    sc = ax.scatter(probes[:, 0], probes[:, 1], probes[:, 2], c=p_virg,
                    cmap="viridis", vmin=0.0, vmax=1.0, s=7, alpha=0.30,
                    depthshade=False, linewidths=0)

    # The measured flowers are drawn opaque so they stay visible inside the cloud.
    ax.scatter(x2[y == 1], x3[y == 1], x4[y == 1], color="#d97904", s=26,
               edgecolors="black", linewidths=0.5, depthshade=False,
               label="versicolor")
    ax.scatter(x2[y == 2], x3[y == 2], x4[y == 2], color="#2b7a3d", s=26,
               edgecolors="black", linewidths=0.5, depthshade=False,
               label="virginica")

    cbar = ax.figure.colorbar(sc, ax=ax, shrink=0.62, pad=0.10)
    cbar.set_label(r"$P(\mathrm{virginica}\mid x)$", fontsize=9)
    cbar.ax.tick_params(labelsize=8)

    ax.set_xlabel(FEATURE_LABELS_3D[0], labelpad=8)
    ax.set_ylabel(FEATURE_LABELS_3D[1], labelpad=8)
    ax.set_zlabel(FEATURE_LABELS_3D[2], labelpad=8)
    ax.view_init(elev=24, azim=-58)
    ax.set_title("Estimated $P(\\mathrm{virginica})$ over the 3-D feature cube",
                 fontsize=11)
    ax.legend(loc="upper left", fontsize=8)


# ---------------------------------------------------------------------------
# Task #4, slides 54-57 — saved-state replay (extension hook)
# ---------------------------------------------------------------------------
def _softmax(z):
    """Numerically stable row-wise softmax."""
    z = np.asarray(z, dtype=float)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def draw_frame(ax, state, grid, shape, X, y):
    """Draw one saved training state as a 2-D decision-region frame.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    state : dict
        ``{"weights": (2, n_classes), "biases": (n_classes,), "scaler": obj}``
        for one epoch.  ``grid`` is in raw centimetres, so the fitted scaler is
        applied here before the linear layer — no retraining happens.
    grid : ndarray of shape (ny * nx, 2)
        Raw mesh coordinates, columns ``[petal length, petal width]``.
    shape : tuple of int
        ``(ny, nx)`` used to fold the flat predictions back into a field.
    X, y : measured flowers and labels (raw units).
    """
    W = np.asarray(state["weights"], dtype=float)
    b = np.asarray(state["biases"], dtype=float)
    z = state["scaler"].transform(grid) @ W + b
    prob = _softmax(z)
    region = prob.argmax(axis=1).reshape(shape)

    xx = grid[:, 0].reshape(shape)
    yy = grid[:, 1].reshape(shape)
    ax.contourf(xx, yy, region, levels=np.arange(-0.5, 3.0, 1.0),
                cmap=REGION_CMAP, alpha=0.95)
    ax.contour(xx, yy, region, levels=[0.5, 1.5], colors="0.30",
               linewidths=1.0, linestyles="--")
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap=MARKER_CMAP, vmin=-0.5, vmax=2.5,
               s=14, edgecolors="white", linewidths=0.4, zorder=3)
    _finish_2d_axes(ax, xx, yy, "")
