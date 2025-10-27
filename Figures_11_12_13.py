# SPDX-License-Identifier: MIT
# Copyright (c) 2025 Mohamed M. Hammad
#
# Title: Schrödinger Neural Networks in TensorFlow: Reference Implementation and Experiments
# Author: M. M. Hammad (ORCID: 0000-0003-0306-9719)
# Affiliation: Department of Mathematics and Computer Science, Faculty of Science, Damanhour University, Egypt
# Contact: m_hammad@sci.dmu.edu.eg
# Version: 1.0.0
# Date: 2025-10-27
#
# License: MIT (see LICENSE file for details)
# If you use this code in academic work, please cite the project (see CITATION.cff/README).
#
# Acknowledgments: This implementation uses TensorFlow and Matplotlib.
# TensorFlow is licensed under Apache-2.0; Matplotlib under the PSF/BSD-compatible license.
# Color palette inspired by the Okabe–Ito colorblind-friendly scheme.


"""
SNN — Reference Implementation — Evaluating Multimodal Predictions: A Framework for SNN Verification
========================================================

(Figures 11-16 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

This script trains and validates a Schrödinger Neural Network (SNN) that
predicts complex Chebyshev coefficients c_k(x) for a wavefunction

    psi_x(y) = Σ_k c_k(x) * kappa_k * T_k(xi(y))

defined on a bounded domain y in [A, B]. A conditional density p_hat(y|x) is
obtained by analytic (Born) normalization:

    p_hat(y|x) = |psi_x(y)|^2 / sum_k |c_k(x)|^2

Every density row is normalized under the Chebyshev measure on the y-grid.

Reference data come from the analytic inverse model:

    x = y + 0.3 * sin(2 * pi * y) + epsilon
    epsilon ~ Uniform[EPS_MIN, EPS_MAX]

What you get
------------
• Training with analytic normalization (no numeric integrals in the loss).
• Analytic reference conditional (indicator induced by the uniform noise band).
• A comprehensive suite of diagnostic plots:
  - kept (full rows): mode counts, mode trajectories, location error, allocation
  - endpoint-aware (peeled interior): heatmaps, entropy/JS, HPD Jaccard, PIT
• Boundary leakage summary (mass near truncated domain ends).
• All figures saved in OUT_DIR; numeric summaries saved to a .npz in OUT_DIR.

Endpoint peeling (why and how)
------------------------------
Orthogonal polynomial models can be unstable near interval endpoints. For
diagnostics that are sensitive to tails, we optionally "peel" a small fraction
of the y-grid at both ends, set those bands to zero, and renormalize each row
on the remaining interior under Chebyshev weights. This stabilizes visual
comparisons and interior summary metrics. The core model and the "kept" figures
still use full rows.

Reproducibility
---------------
• NumPy and TensorFlow RNGs are seeded via set_seeds.
• Plot styling is centralized in set_plot_style.

Dependencies
------------
NumPy, SciPy, TensorFlow (Keras), Matplotlib, Pandas.

Run
---
Execute this file directly. All artifacts are created under OUT_DIR.
"""

import os
import numpy as np
import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt
from scipy.signal import find_peaks, savgol_filter
from scipy.optimize import linear_sum_assignment
from scipy.stats import kstest
from matplotlib.colors import TwoSlopeNorm
from typing import Tuple

# -------------------------- Global Config --------------------------

SEED = 7
DTYPE = tf.float32
CDTYPE = tf.complex64
OUT_DIR = "snn_analytic_norm_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

A, B = -2.0, 2.0  # domain in y
K = 24            # Chebyshev order (K+1 coefficients)
NY = 401          # grid points in y (for densities, integrations, and plots)

N_TOTAL = 10000
EPS_MIN, EPS_MAX = -0.1, 0.1   # uniform noise band for the inverse-data simulator
EPOCHS = 200
BATCH_TRAIN = 128
BATCH_VAL = 256
LR = 1e-3
REG_COEFF = 1e-5
EPS = 1e-12  # numerical safety constant, used in logs/divisions

# ---- Figure sizes ----
FIGSIZE_SINGLE = (4.5, 2.3)     # single-panel figures
FIGSIZE_COMBO  = (6.2, 2.3)     # 1x2 merged figures
DPI_SAVE       = 220

# ---- Endpoint peeling config (used ONLY for the endpoint-aware plots) ----
PEEL_FRAC = 0.05   # fraction of the y-grid to peel off at each end (e.g., 5%)
SMOOTH_WIN = 5     # odd Savitzky–Golay window for gently smoothing peeled rows (>=3)
SMOOTH_POLY = 2    # polynomial order for Savitzky–Golay
TAPER_LEN = 8      # soft cosine taper length for visualization at the peel edges

# Consistent palette 
PALETTE = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black":  "#000000",
    "gray":   "#7F7F7F",
}

# =============================================================================
# Styling helpers
# =============================================================================

def set_plot_style() -> None:
    """
    Configure Matplotlib for a clean, publication-oriented aesthetic.

    Effects
    -------
    • Enables light grids and sets muted axis colors.
    • Hides legend frames.
    • Sets a consistent color cycle and base font.
    • Sets savefig DPI using the global DPI_SAVE.

    Notes
    -----
    This function mutates matplotlib.rcParams. Call once near program start.
    """
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "axes.titlelocation": "left",
        "axes.titlesize": 8.0,
        "axes.titleweight": "bold",
        "axes.labelsize": 8.0,
        "xtick.labelsize": 8.0,
        "ytick.labelsize": 8.0,
        "grid.color": "#d0d0d0",
        "grid.alpha": 0.7,
        "grid.linestyle": "-",
        "grid.linewidth": 0.6,
        "axes.grid": True,
        "axes.grid.which": "both",
        "xtick.direction": "out",
        "ytick.direction": "out",
        "legend.frameon": False,
        "legend.fontsize": 8.0,
        "savefig.dpi": DPI_SAVE,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,
        "font.family": "DejaVu Sans",
        "axes.prop_cycle": plt.cycler(color=[
            PALETTE["blue"], PALETTE["orange"], PALETTE["green"],
            PALETTE["red"], PALETTE["purple"], PALETTE["yellow"]
        ])
    })


def prettify(ax: plt.Axes) -> plt.Axes:
    """
    Simplify the look of a Matplotlib Axes.

    Parameters
    ----------
    ax
        Target axes.

    Returns
    -------
    ax
        The same axes to allow method chaining.

    Notes
    -----
    • Hides top and right spines.
    • Sets muted spine and tick colors.
    """
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#444444")
    ax.spines["bottom"].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax


def apply_prettify(fig: plt.Figure) -> None:
    """
    Apply prettify to every axes in a figure.

    Parameters
    ----------
    fig
        Figure whose axes will be styled.

    Notes
    -----
    Non-standard axes are skipped.
    """
    for ax in fig.axes:
        try:
            prettify(ax)
        except Exception:
            pass

# =============================================================================
# General utilities and Chebyshev basis
# =============================================================================

def set_seeds(seed: int = SEED) -> None:
    """
    Set NumPy and TensorFlow random seeds for reproducibility.

    Parameters
    ----------
    seed
        Integer seed used for both libraries.

    Notes
    -----
    Full determinism may require additional framework settings; this function
    only seeds the RNGs.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)


def y_to_xi(y: tf.Tensor, a: float = A, b: float = B) -> tf.Tensor:
    """
    Map y in [a, b] to xi in [-1, 1] via an affine transform.

    Parameters
    ----------
    y
        Tensor of y values.
    a, b
        Domain bounds for y.

    Returns
    -------
    Tensor
        Same shape as y, values in [-1, 1].
    """
    return 2.0 * (y - a) / (b - a) - 1.0


def chebyshev_basis_T(xi: tf.Tensor, K_order: int = K) -> tf.Tensor:
    """
    Evaluate Chebyshev T polynomials T_k(xi) up to order K_order.

    Recurrence
    ----------
    T0 = 1
    T1 = xi
    T_{k+1} = 2*xi*T_k - T_{k-1}

    Parameters
    ----------
    xi
        Tensor of xi values in [-1, 1].
    K_order
        Maximum polynomial order K.

    Returns
    -------
    Tensor
        Shape [..., K+1] with columns [T0, T1, ..., TK], dtype float32.
    """
    xi = tf.convert_to_tensor(xi, dtype=DTYPE)
    T0 = tf.ones_like(xi)
    if K_order == 0:
        return tf.expand_dims(T0, axis=-1)
    T1 = xi
    Ts = [T0, T1]
    for _ in range(1, K_order):
        T2 = 2.0 * xi * Ts[-1] - Ts[-2]
        Ts.append(T2)
    return tf.stack(Ts[:K_order+1], axis=-1)


def cheb_kappa(K_order: int = K) -> tf.Tensor:
    """
    Orthonormalization constants kappa_k for Chebyshev-T under Chebyshev measure.

    Values
    ------
    kappa_0 = 1 / sqrt(pi)
    kappa_k = sqrt(2 / pi) for k >= 1

    Parameters
    ----------
    K_order
        Maximum polynomial order K.

    Returns
    -------
    Tensor
        Shape [K+1], dtype float32.
    """
    kappa = np.ones(K_order+1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=DTYPE)


def build_grids(a: float = A, b: float = B, ny: int = NY) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a uniform y-grid and trapezoidal weights.

    Parameters
    ----------
    a, b
        Domain bounds for y.
    ny
        Number of grid points.

    Returns
    -------
    (y_grid, trap_w)
        y_grid: array [NY] uniformly spaced in [a, b].
        trap_w: array [NY] trapezoidal weights that sum to (b - a).

    Notes
    -----
    Chebyshev weights (see chebyshev_weights) are preferred for this script.
    These trapezoidal weights are kept for sanity checks and alternatives.
    """
    y_grid = np.linspace(a, b, ny)
    dy = (b - a) / (ny - 1)
    trap_w = np.ones(ny) * dy
    trap_w[0] = trap_w[-1] = 0.5 * dy
    return y_grid, trap_w


def build_basis_on_grid(y_grid: np.ndarray, K_order: int = K) -> Tuple[np.ndarray, tf.Tensor]:
    """
    Precompute the orthonormal Chebyshev-T basis on a y-grid.

    Parameters
    ----------
    y_grid
        Array of y values.
    K_order
        Maximum polynomial order.

    Returns
    -------
    (Phi_grid, Phi_grid_c)
        Phi_grid: float array [NY, K+1] with entries kappa_k * T_k(xi(y)).
        Phi_grid_c: complex64 tensor with identical numeric values (for SNN).
    """
    xi_grid = 2*(y_grid - A)/(B-A) - 1
    Phi_grid = chebyshev_basis_T(tf.constant(xi_grid, dtype=DTYPE), K_order=K_order).numpy()
    Phi_grid *= cheb_kappa(K_order=K_order).numpy()
    Phi_grid_c = tf.constant(Phi_grid, dtype=CDTYPE)
    return Phi_grid, Phi_grid_c

# =============================================================================
# Chebyshev weights and endpoint peeling
# =============================================================================

def chebyshev_weights(y_grid: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Compute Chebyshev-1 weights proportional to 1 / sqrt(1 - xi(y)^2).

    Parameters
    ----------
    y_grid
        Array of y values in [A, B].
    normalize
        If True, divide by the sum so the weights sum to 1.

    Returns
    -------
    w
        Array [NY] of non-negative weights.

    Notes
    -----
    EPS is used to avoid division by zero near xi = ±1.
    """
    xi = 2*(y_grid - A)/(B - A) - 1
    w = 1.0 / np.sqrt(np.clip(1.0 - xi*xi, 1.0e-12, 1.0))
    if normalize:
        w = w / (w.sum() + EPS)
    return w


def build_peel_mask(y_grid: np.ndarray, frac: float = PEEL_FRAC) -> np.ndarray:
    """
    Construct a boolean mask for the interior after peeling bands at both ends.

    Parameters
    ----------
    y_grid
        Array of y values.
    frac
        Fraction of grid points to remove from each end (e.g., 0.05 for 5%).

    Returns
    -------
    mask
        Boolean array [NY]. True = interior, False = peeled.
    """
    ny = len(y_grid)
    b = max(1, int(frac * ny))
    mask = np.ones(ny, dtype=bool)
    mask[:b] = False
    mask[-b:] = False
    return mask


def peel_and_renormalize_rows(
    mat: np.ndarray,
    w_full: np.ndarray,
    mask: np.ndarray,
    smooth_win: int = SMOOTH_WIN,
    smooth_poly: int = SMOOTH_POLY
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Peel endpoint bands and renormalize each row on the interior.

    Parameters
    ----------
    mat
        Array [Nx, NY]. Each row should already integrate to 1 under w_full.
    w_full
        Array [NY]. Normalized Chebyshev weights on the full grid (sum = 1).
    mask
        Boolean array [NY]. True inside the interior, False on peeled bands.
    smooth_win
        Optional Savitzky–Golay window length (odd integer >= 3). If < 3,
        smoothing is skipped.
    smooth_poly
        Savitzky–Golay polynomial order.

    Returns
    -------
    (peeled, w_interior)
        peeled: array [Nx, NY] with zeros outside the interior; each row
                integrates to 1 under w_interior.
        w_interior: array [NY] of Chebyshev weights restricted to the interior,
                    normalized to sum to 1.

    Notes
    -----
    • After smoothing, rows are re-clipped to be non-negative and re-normalized.
    • This function is used only for endpoint-aware diagnostics.
    """
    w_interior = np.where(mask, w_full, 0.0)
    w_interior = w_interior / (w_interior.sum() + EPS)

    peeled = np.zeros_like(mat)
    for i in range(mat.shape[0]):
        row = np.where(mask, np.maximum(mat[i], EPS), 0.0)
        Z = float(np.sum(row * w_interior) + EPS)
        row = row / Z
        if smooth_win >= 3 and smooth_win % 2 == 1:
            row = savgol_filter(row, window_length=smooth_win, polyorder=smooth_poly, mode="interp")
            row = np.maximum(row, EPS)
            row = row / (np.sum(row * w_interior) + EPS)
        peeled[i] = row
    return peeled, w_interior


def shade_peeled_bands(ax: plt.Axes, y_grid: np.ndarray, mask: np.ndarray, alpha: float = 0.07) -> None:
    """
    Shade the peeled endpoint bands on a heatmap for visual clarity.

    Parameters
    ----------
    ax
        Axes to draw on.
    y_grid
        Y grid.
    mask
        Interior mask (True inside, False on peeled bands).
    alpha
        Transparency of the shaded bands.
    """
    ny = len(y_grid)
    L = np.argmax(mask)                             # first interior index
    R = ny - 1 - np.argmax(mask[::-1])             # last interior index
    ax.axhspan(y_grid[0], y_grid[L], color='k', alpha=alpha)
    ax.axhspan(y_grid[R], y_grid[-1], color='k', alpha=alpha)

# =============================================================================
# SNN model and coefficient utilities
# =============================================================================

def build_model(K_order: int = K, d_in: int = 1) -> tf.keras.Model:
    """
    Build a compact MLP that outputs complex Chebyshev coefficients c_k(x).

    Architecture
    -----------
    Input(d_in) -> Dense(256, gelu) x3 -> Dense(2*(K+1), linear)

    Output layout
    -------------
    Concatenated real and imaginary parts:
    [Re c_0, ..., Re c_K, Im c_0, ..., Im c_K]

    Parameters
    ----------
    K_order
        Maximum polynomial order K.
    d_in
        Input feature dimension (1 for scalar x).

    Returns
    -------
    tf.keras.Model
        Keras Sequential model.
    """
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d_in,)),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(2*(K_order+1), activation=None)
    ])


def coeffs_from_net(net: tf.keras.Model, x_batch: tf.Tensor, K_order: int = K, training: bool = False) -> tf.Tensor:
    """
    Convert network output to complex coefficient vectors.

    Parameters
    ----------
    net
        Trained or untrained model from build_model.
    x_batch
        Input tensor of shape [B, d_in].
    K_order
        Maximum polynomial order K.
    training
        Whether to run the forward pass in training mode.

    Returns
    -------
    Tensor
        Complex tensor of shape [B, K+1] holding c_k(x).
    """
    raw = net(x_batch, training=training)                # [B, 2*(K+1)]
    c_real = raw[..., :K_order+1]
    c_imag = raw[..., K_order+1:]
    return tf.complex(c_real, c_imag)                    # [B, K+1] complex


def psi_on_grid_from_coeffs(c: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate psi_x(y) = sum_k c_k(x) Phi_k(y) on the precomputed y-grid.

    Parameters
    ----------
    c
        Complex coefficients [B, K+1].
    Phi_grid_c
        Complex basis values [NY, K+1] for the global y-grid.

    Returns
    -------
    Tensor
        Complex tensor [B, NY].
    """
    return tf.einsum('bk,nk->bn', c, Phi_grid_c)


def coeff_norm_sq(c: tf.Tensor) -> tf.Tensor:
    """
    Compute Z(x) = sum_k |c_k(x)|^2.

    Parameters
    ----------
    c
        Complex coefficients [B, K+1].

    Returns
    -------
    Tensor
        Real tensor [B] with squared norms.
    """
    return tf.reduce_sum(tf.math.real(c * tf.math.conj(c)), axis=-1)

# =============================================================================
# Data generation and tf.data pipelines
# =============================================================================

def make_inverse_dataset(N: int = N_TOTAL) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Generate synthetic pairs (x, y).

    Data model
    ----------
    y ~ Uniform[-1.5, 1.5]
    x = y + 0.3 * sin(2 * pi * y) + epsilon
    epsilon ~ Uniform[EPS_MIN, EPS_MAX]

    The returned y is clipped to (A, B) to avoid evaluating the basis exactly
    at the endpoints.

    Parameters
    ----------
    N
        Number of samples.

    Returns
    -------
    (X, y)
        X: tensor [N, 1], y: tensor [N]
    """
    y = tf.random.uniform([N,1], minval=-1.5, maxval=1.5, dtype=DTYPE)
    eps = tf.random.uniform([N,1], minval=EPS_MIN, maxval=EPS_MAX, dtype=DTYPE)
    x = y + 0.3*tf.math.sin(2*np.pi*y) + eps
    y_flat = tf.squeeze(y, axis=1)
    y_flat = tf.clip_by_value(y_flat, A+1e-6, B-1e-6)
    X = tf.reshape(tf.squeeze(x, axis=1), [-1,1])
    return X, y_flat


def make_datasets(
    X_all,
    y_all,
    batch_train: int = BATCH_TRAIN,
    batch_val: int = BATCH_VAL,
    split: float = 0.9
):
    """
    Shuffle, split into train/val, and wrap in tf.data pipelines.

    Parameters
    ----------
    X_all, y_all
        Full arrays from make_inverse_dataset.
    batch_train, batch_val
        Batch sizes.
    split
        Fraction of data used for training (rest is validation).

    Returns
    -------
    (X_train, y_train, X_val, y_val, train_ds, val_ds)
        Tensors and datasets ready for training.
    """
    idx = tf.random.shuffle(tf.range(tf.shape(X_all)[0]))
    n_train = int(split*X_all.shape[0])
    train_idx = idx[:n_train]; val_idx = idx[n_train:]
    X_train, y_train = tf.gather(X_all, train_idx), tf.gather(y_all, train_idx)
    X_val, y_val = tf.gather(X_all, val_idx), tf.gather(y_all, val_idx)
    train_ds = tf.data.Dataset.from_tensor_slices((X_train,y_train)).shuffle(8192).batch(batch_train)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val,y_val)).batch(batch_val)
    return X_train, y_train, X_val, y_val, train_ds, val_ds

# =============================================================================
# Training utilities
# =============================================================================

def eval_nll_only(net: tf.keras.Model, xb: tf.Tensor, yb: tf.Tensor) -> tf.Tensor:
    """
    Compute mean negative log-likelihood (NLL) on a batch (no gradients).

    Definition
    ----------
    p_hat(y|x) = |psi_x(y)|^2 / sum_k |c_k(x)|^2

    Parameters
    ----------
    net
        Model from build_model.
    xb
        Inputs [B, 1].
    yb
        Observed y values [B].

    Returns
    -------
    Tensor
        Scalar tensor with mean NLL over the batch.
    """
    c = coeffs_from_net(net, xb, training=False)
    xi = y_to_xi(yb)
    Phi_obs = chebyshev_basis_T(xi, K_order=K) * cheb_kappa(K_order=K)
    psi_obs = tf.reduce_sum(c * tf.cast(Phi_obs, CDTYPE), axis=1)
    num = tf.math.real(psi_obs*tf.math.conj(psi_obs))
    Z = coeff_norm_sq(c) + EPS
    p = num / Z
    nll = -tf.reduce_mean(tf.math.log(p + EPS))
    return nll


def train_model(
    net: tf.keras.Model,
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    Phi_grid_c: tf.Tensor,
    epochs: int = EPOCHS,
    lr: float = LR
):
    """
    Train the SNN with analytic normalization and an L2 penalty on coefficients.

    Loss per sample
    ---------------
    L(x, y) = -log p_hat(y|x) + lambda * sum_k |c_k(x)|^2

    Parameters
    ----------
    net
        Model from build_model.
    train_ds, val_ds
        Batches of (x, y).
    Phi_grid_c
        Complex basis on the global y-grid (not used in the loss here, but
        available for downstream evaluation).
    epochs
        Number of training epochs.
    lr
        Adam learning rate.

    Notes
    -----
    • Variables and optimizer slots are built before tracing the train step.
    • The returned values per step are the total loss and the raw NLL.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    # Build graph variables and optimizer slots once, outside tf.function
    _ = net(tf.zeros([1,1], dtype=DTYPE))
    optimizer.build(net.trainable_variables)

    @tf.function(reduce_retracing=True)
    def _train_step(xb, yb):
        with tf.GradientTape() as tape:
            c = coeffs_from_net(net, xb, training=True)
            xi = y_to_xi(yb)
            Phi_obs = chebyshev_basis_T(xi, K_order=K) * cheb_kappa(K_order=K)
            psi_obs = tf.reduce_sum(c * tf.cast(Phi_obs, CDTYPE), axis=1)
            num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
            Z = coeff_norm_sq(c) + EPS
            p = num / Z
            nll = -tf.reduce_mean(tf.math.log(p + EPS))
            reg = REG_COEFF * tf.reduce_mean(coeff_norm_sq(c))
            loss = nll + reg
        grads = tape.gradient(loss, net.trainable_variables)
        optimizer.apply_gradients(zip(grads, net.trainable_variables))
        return loss, nll

    for epoch in range(1, epochs+1):
        train_losses, train_nlls = [], []
        for xb, yb in train_ds:
            loss, nll = _train_step(xb, yb)
            train_losses.append(loss); train_nlls.append(nll)
        tr_nll = float(tf.reduce_mean(train_nlls))

        val_nlls = []
        for xb, yb in val_ds:
            val_nlls.append(eval_nll_only(net, xb, yb))
        va_nll = float(tf.reduce_mean(val_nlls))

        print(f"Epoch {epoch:02d} | train_nll={tr_nll:.4f}  val_nll={va_nll:.4f}")
    print("Training finished.")

# =============================================================================
# Reference conditional (analytic)
# =============================================================================

def compute_reference_conditionals_analytic(X_grid: np.ndarray, y_grid: np.ndarray) -> np.ndarray:
    """
    Compute the analytic conditional p*(y|x) on a grid.

    Definition
    ----------
    For a fixed x, the unnormalized density over y is:
      indicator( EPS_MIN <= x - (y + 0.3*sin(2*pi*y)) <= EPS_MAX )
    Each row is then normalized under Chebyshev weights.

    Parameters
    ----------
    X_grid
        Array of x values [Nx].
    y_grid
        Array of y values [NY].

    Returns
    -------
    Array
        ref_conditionals with shape [Nx, NY].
    """
    ref_conditionals = []
    xi = 2*(y_grid - A)/(B - A) - 1
    w_cheb = 1.0 / np.sqrt(np.clip(1.0 - xi**2, 1e-12, 1.0))
    for x in X_grid:
        residual = x - (y_grid + 0.3*np.sin(2*np.pi*y_grid))
        density = ((residual >= EPS_MIN) & (residual <= EPS_MAX)).astype(np.float32)
        w = w_cheb / (np.sum(w_cheb) + EPS)
        mass = np.sum(density * w) + EPS
        density = density / mass
        ref_conditionals.append(density)
    return np.array(ref_conditionals)

# =============================================================================
# Mode displacement analysis (index space; full rows)
# =============================================================================

def compute_mode_displacements(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    Phi_grid_c: tf.Tensor,
    snn_net: tf.keras.Model,
    prominence_ref: float = 0.0001,
    prominence_snn: float = 0.4
):
    """
    Measure index-space displacements between reference and SNN peak locations.

    Procedure
    ---------
    For each x in X_eval:
      1) find peak indices in the reference row (prominence_ref),
      2) find peak indices in the SNN row (prominence_snn),
      3) match peaks by Hungarian algorithm on absolute index distance,
      4) if counts differ, pad the smaller set with max cost.

    Parameters
    ----------
    X_eval
        Array of x values [Nx].
    y_grid
        Array of y values [NY] (used only to evaluate SNN density).
    Phi_grid_c
        Complex basis [NY, K+1].
    snn_net
        Trained model.
    prominence_ref, prominence_snn
        Peak detection prominence thresholds.

    Returns
    -------
    list of np.ndarray
        One array per x (possibly empty) with the matched index distances.
    """
    ref_cond = compute_reference_conditionals_analytic(X_eval, y_grid)
    displacements = []

    for i, x in enumerate(X_eval):
        ref_peaks = find_peaks(ref_cond[i], prominence=prominence_ref)[0]
        xb = tf.convert_to_tensor([[x]], dtype=tf.float32)
        c_pred = coeffs_from_net(snn_net, xb)
        psi_pred = psi_on_grid_from_coeffs(c_pred, Phi_grid_c).numpy().flatten()
        Z = coeff_norm_sq(c_pred).numpy().flatten()[0] + EPS
        snn_peaks = find_peaks(np.real(np.abs(psi_pred)**2 / Z), prominence=prominence_snn)[0]

        if len(ref_peaks) > 0 and len(snn_peaks) > 0:
            cost_matrix = np.abs(np.subtract.outer(snn_peaks, ref_peaks))
            row_ind, col_ind = linear_sum_assignment(cost_matrix)
            displacement = cost_matrix[row_ind, col_ind]
            if len(snn_peaks) > len(ref_peaks):
                displacement = np.concatenate([displacement,
                                               np.ones(len(snn_peaks)-len(ref_peaks))*np.max(cost_matrix)])
            elif len(ref_peaks) > len(snn_peaks):
                displacement = np.concatenate([displacement,
                                               np.ones(len(ref_peaks)-len(snn_peaks))*np.max(cost_matrix)])
            displacements.append(displacement)
        else:
            displacements.append(np.array([]))
    return displacements


def summarize_displacements(displacements):
    """
    Summarize a list of per-x displacement arrays with basic statistics.

    Parameters
    ----------
    displacements
        List of arrays (possibly empty) of index distances.

    Returns
    -------
    dict
        Keys: mean_displacement, max_displacement, median_displacement,
        95th_percentile. If all arrays are empty, values are based on [nan].
    """
    all_disp = np.concatenate([d for d in displacements if len(d) > 0]) if any(len(d)>0 for d in displacements) else np.array([np.nan])
    summary = {
        "mean_displacement": np.mean(all_disp),
        "max_displacement": np.max(all_disp),
        "median_displacement": np.median(all_disp),
        "95th_percentile": np.percentile(all_disp, 95)
    }
    return summary

# =============================================================================
# Mode counts and basic plots 
# =============================================================================

def compute_mode_counts_full(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    Phi_grid_c: tf.Tensor,
    snn_net: tf.keras.Model,
    prominence_ref: float = 0.0001,
    prominence_snn: float = 0.4
) -> pd.DataFrame:
    """
    Count the number of modes at each x for reference and SNN (full rows).

    Parameters
    ----------
    X_eval
        Array of x values.
    y_grid
        Y grid.
    Phi_grid_c
        Complex basis [NY, K+1].
    snn_net
        Trained model.
    prominence_ref, prominence_snn
        Peak detection thresholds.

    Returns
    -------
    pd.DataFrame
        Columns: ["X", "Ref_modes", "SNN_modes"].
    """
    ref_cond = compute_reference_conditionals_analytic(X_eval, y_grid)
    mode_counts = []
    for i, x in enumerate(X_eval):
        n_ref = len(find_peaks(ref_cond[i], prominence=prominence_ref)[0])

        xb = tf.convert_to_tensor([[x]], dtype=tf.float32)
        c_pred = coeffs_from_net(snn_net, xb)
        psi_pred = psi_on_grid_from_coeffs(c_pred, Phi_grid_c).numpy().flatten()
        Z = coeff_norm_sq(c_pred).numpy().flatten()[0] + EPS
        snn_density = np.real(np.abs(psi_pred)**2 / Z)
        n_snn = len(find_peaks(snn_density, prominence=prominence_snn)[0])

        mode_counts.append((x, n_ref, n_snn))
    return pd.DataFrame(mode_counts, columns=["X", "Ref_modes", "SNN_modes"])


def plot_mode_counts(df: pd.DataFrame, ax=None, out_dir: str = OUT_DIR, save_when_ax_is_none: bool = True):
    """
    Plot number of modes vs x for reference and SNN.

    Parameters
    ----------
    df
        DataFrame from compute_mode_counts_full.
    ax
        Optional axes. If None, a new figure is created and saved.
    out_dir
        Output directory.
    save_when_ax_is_none
        Save the figure only when creating our own axes.
    """
    created = False
    if ax is None:
        plt.figure(figsize=FIGSIZE_SINGLE)
        ax = plt.gca()
        created = True

    ax.plot(df["X"], df["Ref_modes"], 
            label="Reference Modes", 
            marker='o', 
            markersize=3, 
            lw=1)
    ax.plot(df["X"], df["SNN_modes"], 
            label="SNN Modes", 
            marker='x', 
            markersize=3, 
            lw=1)
    ax.set_xlabel("Input x")
    ax.set_ylabel("Number of Modes")
    ax.set_title("(a) Number of Modes vs x")
    ax.grid(True)
    ax.legend()

    if created and save_when_ax_is_none:
        path = os.path.join(out_dir, "mode_count_vs_X.png")
        plt.tight_layout(); plt.savefig(path, dpi=DPI_SAVE); plt.show()
        print(f"Saved mode count plot to {path}")


def mode_count_error_plot(df_counts: pd.DataFrame, ax=None, out_dir: str = OUT_DIR, save_when_ax_is_none: bool = True):
    """
    Plot absolute mode-count error versus x.

    Parameters
    ----------
    df_counts
        DataFrame from compute_mode_counts_full.
    ax
        Optional axes. If None, a new figure is created and saved.
    out_dir
        Output directory.
    save_when_ax_is_none
        Save the figure only when creating our own axes.

    Returns
    -------
    np.ndarray
        Error vector |SNN_modes - Ref_modes|.
    """
    err = np.abs(df_counts["SNN_modes"] - df_counts["Ref_modes"]).values
    created = False
    if ax is None:
        plt.figure(figsize=FIGSIZE_SINGLE)
        ax = plt.gca()
        created = True

    ax.plot(df_counts["X"], err, 
            label="|Δ mode count|", 
            lw=1)
    ax.set_xlabel("Input x")
    ax.set_ylabel("Count error")
    ax.set_title("(b) Mode Count Error vs x")
    ax.grid(True); ax.legend()

    if created and save_when_ax_is_none:
        path = os.path.join(out_dir, "mode_count_error.png")
        plt.tight_layout()
        plt.savefig(path, dpi=DPI_SAVE)
        plt.show()
        print(f"Saved mode count error plot to {path}")
    return err


def plot_mode_counts_combo(df: pd.DataFrame, out_dir: str = OUT_DIR):
    """
    Two-panel figure: (a) mode counts and (b) count error vs x.

    Parameters
    ----------
    df
        DataFrame from compute_mode_counts_full.
    out_dir
        Output directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_COMBO)
    plot_mode_counts(df, ax=axes[0], out_dir=out_dir, save_when_ax_is_none=False)
    mode_count_error_plot(df, ax=axes[1], out_dir=out_dir, save_when_ax_is_none=False)
    fig.tight_layout()
    apply_prettify(fig)
    path = os.path.join(out_dir, "mode_counts_combo.png")
    fig.savefig(path, dpi=DPI_SAVE)
    plt.show()
    print(f"Saved combined mode counts figure to {path}")

# =============================================================================
# Additional numeric utilities
# =============================================================================

def snn_conditionals_on_grid(
    X_eval: np.ndarray,
    Phi_grid_c: tf.Tensor,
    net: tf.keras.Model,
    y_grid: np.ndarray = None
) -> np.ndarray:
    """
    Evaluate learned conditional p_hat(y|x) over X_eval and the global y-grid.

    Steps
    -----
    1) Compute psi_x(y) on the grid using predicted coefficients.
    2) Convert to density by dividing by sum_k |c_k|^2.
    3) Normalize each row under Chebyshev weights.

    Parameters
    ----------
    X_eval
        Array of x values [Nx].
    Phi_grid_c
        Complex basis [NY, K+1].
    net
        Trained model.
    y_grid
        Y grid [NY].

    Returns
    -------
    np.ndarray
        Matrix [Nx, NY] of normalized densities.
    """
    xb = tf.constant(X_eval.reshape(-1,1), dtype=DTYPE)
    c_pred = coeffs_from_net(net, xb, training=False)               # [N, K+1] complex
    psi_mat = psi_on_grid_from_coeffs(c_pred, Phi_grid_c).numpy()   # [N, NY]
    Z = coeff_norm_sq(c_pred).numpy().reshape(-1,1) + EPS           # [N,1]
    p_hat = np.real(np.abs(psi_mat)**2) / Z                         # [N, NY]

    xi = 2*(y_grid - A)/(B - A) - 1
    w_cheb = 1.0 / np.sqrt(np.clip(1.0 - xi**2, 1.0e-12, 1.0))
    w = w_cheb / (np.sum(w_cheb) + EPS)                             # row-normalizing weights
    mass = np.maximum(p_hat @ w, EPS)[:, None]
    return p_hat / mass


def entropy_column(p_col: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted Shannon entropy for a single row or column.

    Definition
    ----------
    H[p] = - sum_y p(y) * log(p(y)) * w(y)

    Parameters
    ----------
    p_col
        Non-negative values summing to 1 under w.
    w
        Weights that sum to 1.

    Returns
    -------
    float
        Weighted entropy.
    """
    p = np.clip(p_col, EPS, None)
    return float(-np.sum(p * np.log(p) * w))


def kl_div(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted Kullback–Leibler divergence.

    Definition
    ----------
    KL(p || q) = sum_y p(y) * (log(p(y)) - log(q(y))) * w(y)

    Parameters
    ----------
    p, q
        Non-negative arrays supported on the same grid.
    w
        Weights that sum to 1.

    Returns
    -------
    float
        Weighted KL divergence (non-negative).
    """
    p = np.clip(p, EPS, None)
    q = np.clip(q, EPS, None)
    return float(np.sum(p * (np.log(p) - np.log(q)) * w))


def js_div(p: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted Jensen–Shannon divergence.

    Definition
    ----------
    JS(p, q) = 0.5 * KL(p || m) + 0.5 * KL(q || m)
    where m = 0.5 * (p + q)

    Parameters
    ----------
    p, q
        Non-negative arrays.
    w
        Weights that sum to 1.

    Returns
    -------
    float
        Weighted JS divergence in [0, log 2].
    """
    m = 0.5*(p+q)
    return 0.5*kl_div(p, m, w) + 0.5*kl_div(q, m, w)


def hpd_mask(p_col: np.ndarray, w: np.ndarray, gamma: float) -> np.ndarray:
    """
    Highest-Posterior-Density (HPD) mask at credibility gamma.

    Procedure
    ---------
    • Sort indices by descending p.
    • Accumulate p * w until the running sum reaches gamma.
    • Use the threshold at that point to form a level-set mask.

    Parameters
    ----------
    p_col
        Probability row/column (non-negative).
    w
        Weights that sum to 1.
    gamma
        Target coverage in (0, 1).

    Returns
    -------
    np.ndarray
        Boolean mask of the same length as p_col.
    """
    idx = np.argsort(-p_col)
    p_sorted, w_sorted = p_col[idx], w[idx]
    cum = np.cumsum(p_sorted * w_sorted)
    k = np.searchsorted(cum, gamma)
    if k >= len(p_sorted): k = len(p_sorted)-1
    tau = p_sorted[k]
    return p_col >= tau - 1e-14


def jaccard_index(mask1: np.ndarray, mask2: np.ndarray, w: np.ndarray) -> float:
    """
    Weighted Jaccard similarity between two boolean masks.

    Definition
    ----------
    J = weighted_intersection / weighted_union

    Parameters
    ----------
    mask1, mask2
        Boolean arrays.
    w
        Weights that sum to 1.

    Returns
    -------
    float
        Jaccard similarity in [0, 1]. Returns 1 if union has zero weight.
    """
    inter = np.sum((mask1 & mask2) * w)
    union = np.sum((mask1 | mask2) * w)
    if union <= EPS: return 1.0
    return float(inter / union)

# =============================================================================
# Endpoint-aware diagnostics and plots
# =============================================================================

def plot_heatmaps_with_ridges_endpoint(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    ref_mat_full: np.ndarray,
    snn_mat_full: np.ndarray,
    mask: np.ndarray,
    out_dir: str = OUT_DIR,
    prom_ref: float = 1e-4,
    prom_snn: float = 0.4
):
    """
    Endpoint-aware heatmaps with ridge overlays and a peeled difference map.

    Steps
    -----
    • Peel and renormalize rows on the interior (see peel_and_renormalize_rows).
    • Shade peeled bands to indicate ignored regions.
    • Extract ridges (peaks) from peeled rows for overlays.

    Parameters
    ----------
    X_eval
        X grid [Nx].
    y_grid
        Y grid [NY].
    ref_mat_full
        Reference densities [Nx, NY], normalized under full Chebyshev weights.
    snn_mat_full
        SNN densities [Nx, NY], normalized under full Chebyshev weights.
    mask
        Interior mask [NY] (True inside).
    out_dir
        Output directory for figures.
    prom_ref, prom_snn
        Peak prominence thresholds for ridge extraction.
    """
    w_full = chebyshev_weights(y_grid, normalize=True)
    ref_peel, w_in = peel_and_renormalize_rows(ref_mat_full, w_full, mask)
    snn_peel, _    = peel_and_renormalize_rows(snn_mat_full, w_full, mask)

    extent = [X_eval.min(), X_eval.max(), y_grid.min(), y_grid.max()]

    # Reference (peeled)
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(ref_peel.T, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="viridis")
    for j, x in enumerate(X_eval):
        peaks = find_peaks(ref_peel[j], prominence=prom_ref)[0]
        ys = y_grid[peaks]
        if ys.size:
            plt.scatter(np.full_like(ys, x), ys, 
                        s=6, 
                        c="w", 
                        alpha=0.8)
    cbar = plt.colorbar()
    cbar.set_label("p*(y|x) — peeled (renorm interior)")
    ax = plt.gca()
    prettify(ax)
    shade_peeled_bands(ax, y_grid, mask)
    plt.xlabel("Input x")
    plt.ylabel("y")
    plt.title("Reference Conditional (peeled & renormalized)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "heatmap_reference_peeled.png"), dpi=DPI_SAVE)
    plt.show()

    # SNN (peeled)
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(snn_peel.T, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="magma")
    for j, x in enumerate(X_eval):
        peaks = find_peaks(snn_peel[j], prominence=prom_snn)[0]
        ys = y_grid[peaks]
        if ys.size:
            plt.scatter(np.full_like(ys, x), ys, 
                        s=6, 
                        c="w", 
                        alpha=0.8)
    cbar = plt.colorbar()
    cbar.set_label("p̂(y|x) — peeled (renorm interior)")
    ax = plt.gca()
    prettify(ax)
    shade_peeled_bands(ax, y_grid, mask)
    plt.xlabel("Input x")
    plt.ylabel("y")
    plt.title("SNN Conditional (peeled & renormalized)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "heatmap_snn_peeled.png"), dpi=DPI_SAVE)
    plt.show()

    # Difference (peeled)
    diff = (snn_peel - ref_peel).T
    norm = TwoSlopeNorm(vcenter=0.0)
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(diff, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="coolwarm", 
               norm=norm)
    plt.colorbar(label="p̂ - p* (peeled)")
    ax = plt.gca()
    prettify(ax)
    shade_peeled_bands(ax, y_grid, mask)
    plt.xlabel("Input x")
    plt.ylabel("y")
    plt.title("Difference Heatmap (peeled): SNN - Reference")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "heatmap_difference_peeled.png"), dpi=DPI_SAVE)
    plt.show()


def entropy_js_profiles_endpoint(
    X_eval: np.ndarray,
    ref_mat_full: np.ndarray,
    snn_mat_full: np.ndarray,
    y_grid: np.ndarray,
    mask: np.ndarray,
    out_dir: str = OUT_DIR
):
    """
    Compute and plot entropy and JS divergence on the full grid and on the
    peeled interior. Save figures and return arrays plus weight vectors.

    Parameters
    ----------
    X_eval
        X grid [Nx].
    ref_mat_full, snn_mat_full
        Densities [Nx, NY] normalized under full weights.
    y_grid
        Y grid [NY].
    mask
        Interior mask [NY].
    out_dir
        Output directory.

    Returns
    -------
    ((H_ref_full, H_snn_full, JS_full),
     (H_ref_peel, H_snn_peel, JS_peel),
     w_full, w_in)
        Entropy and JS arrays over X_eval, and the full and interior weights.

    Notes
    -----
    The function prints mean JS on full and peeled grids.
    """
    # Full-grid weights
    w_full = chebyshev_weights(y_grid, normalize=True)
    # Peeled rows & interior weights
    ref_peel, w_in = peel_and_renormalize_rows(ref_mat_full, w_full, mask)
    snn_peel, _    = peel_and_renormalize_rows(snn_mat_full, w_full, mask)

    # Entropy profiles (FULL)
    H_ref_full = np.array([entropy_column(ref_mat_full[i], w_full) for i in range(len(X_eval))])
    H_snn_full = np.array([entropy_column(snn_mat_full[i], w_full) for i in range(len(X_eval))])

    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.plot(X_eval, H_ref_full, 
             label="Entropy (Reference, full)")
    plt.plot(X_eval, H_snn_full, 
             label="Entropy (SNN, full)", 
             linestyle="--")
    plt.xlabel("Input x")
    plt.ylabel("Entropy") 
    plt.title("Conditional Entropy Profiles (full)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_profiles_full.png"), dpi=DPI_SAVE)
    plt.show()

    # Entropy profiles (PEELED)
    H_ref_peel = np.array([entropy_column(ref_peel[i], w_in) for i in range(len(X_eval))])
    H_snn_peel = np.array([entropy_column(snn_peel[i], w_in) for i in range(len(X_eval))])

    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.plot(X_eval, H_ref_peel, 
             label="Entropy (Reference, peeled)")
    plt.plot(X_eval, H_snn_peel, 
             label="Entropy (SNN, peeled)", 
             linestyle="--")
    plt.xlabel("Input x")
    plt.ylabel("Entropy")
    plt.title("Conditional Entropy Profiles (peeled)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "entropy_profiles_peeled.png"), dpi=DPI_SAVE)
    plt.show()

    # JS (full vs peeled)
    JS_full = np.array([js_div(ref_mat_full[i], snn_mat_full[i], w_full) for i in range(len(X_eval))])
    JS_peel = np.array([js_div(ref_peel[i], snn_peel[i], w_in) for i in range(len(X_eval))])

    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.plot(X_eval, JS_full, 
             label=f"JS (full)  mean={JS_full.mean():.3f}")
    plt.plot(X_eval, JS_peel, 
             label=f"JS (peeled) mean={JS_peel.mean():.3f}")
    plt.xlabel("Input x")
    plt.ylabel("JS")
    plt.title("Jensen–Shannon vs x (full vs peeled)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "js_profile_full_vs_peeled.png"), dpi=DPI_SAVE)
    plt.show()

    print(f"Mean JS (full):  {JS_full.mean():.6f}")
    print(f"Mean JS (peeled): {JS_peel.mean():.6f}")

    return (H_ref_full, H_snn_full, JS_full), (H_ref_peel, H_snn_peel, JS_peel), w_full, w_in


def jaccard_over_gammas_peeled(
    X_eval: np.ndarray,
    ref_mat_full: np.ndarray,
    snn_mat_full: np.ndarray,
    y_grid: np.ndarray,
    mask: np.ndarray,
    gammas=(0.5, 0.8, 0.95)
):
    """
    Endpoint-aware HPD Jaccard across credibility levels.

    Steps
    -----
    • Peel and renormalize rows on the interior.
    • For each gamma and each x, compute HPD masks under interior weights.
    • Evaluate weighted Jaccard similarity.

    Parameters
    ----------
    X_eval
        X grid [Nx].
    ref_mat_full, snn_mat_full
        Full-row densities [Nx, NY].
    y_grid
        Y grid [NY].
    mask
        Interior mask [NY].
    gammas
        Tuple of credibility levels.

    Returns
    -------
    np.ndarray
        Matrix J of shape [len(gammas), Nx] with Jaccard similarities.
    """
    w_full = chebyshev_weights(y_grid, normalize=True)
    ref_peel, w_in = peel_and_renormalize_rows(ref_mat_full, w_full, mask)
    snn_peel, _    = peel_and_renormalize_rows(snn_mat_full, w_full, mask)

    J = np.zeros((len(gammas), len(X_eval)))
    for gi, g in enumerate(gammas):
        for i in range(len(X_eval)):
            m1 = hpd_mask(ref_peel[i], w_in, g)
            m2 = hpd_mask(snn_peel[i], w_in, g)
            J[gi, i] = jaccard_index(m1, m2, w_in)
    mean_by_gamma = {f"{g:.2f}": float(J[gi].mean()) for gi, g in enumerate(gammas)}
    print("Mean Jaccard (peeled) per gamma:", mean_by_gamma)
    return J


def plot_jaccard_combo_peeled(X_eval: np.ndarray, J: np.ndarray, gammas, y_grid: np.ndarray, mask: np.ndarray, out_dir: str = OUT_DIR):
    """
    Plot peeled HPD Jaccard heatmap (gamma vs x) and the Jaccard-vs-x lines.

    Parameters
    ----------
    X_eval
        X grid.
    J
        Jaccard matrix [len(gammas), Nx].
    gammas
        Sequence of credibility levels.
    y_grid, mask
        Provided for symmetry with other plotting functions (mask is not drawn
        here because the y-axis is not present).
    out_dir
        Output directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_COMBO)

    # Heatmap (gamma vs x)
    ax = axes[0]
    im = ax.imshow(J, 
                   aspect='auto', 
                   origin='lower',
                   extent=[X_eval.min(), X_eval.max(), 0, len(gammas)],
                   cmap='viridis')
    ax.set_yticks(np.arange(len(gammas)) + 0.5)
    ax.set_yticklabels([f"{g:.2f}" for g in gammas])
    ax.set_xlabel("Input x")
    ax.set_ylabel("Credibility gamma")
    ax.set_title("HPD Set Similarity (Jaccard, peeled)")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("Jaccard")
    prettify(ax)

    # Lines
    ax = axes[1]
    for gi, g in enumerate(gammas):
        ax.plot(X_eval, J[gi], 
                label=f"gamma={g:.2f}", 
                lw=1)
    ax.set_xlabel("Input x")
    ax.set_ylabel("Jaccard")
    ax.set_title("HPD Similarity vs x (peeled)")
    ax.grid(True)
    ax.legend()
    prettify(ax)

    fig.tight_layout()
    path = os.path.join(out_dir, "jaccard_combo_peeled.png")
    fig.savefig(path, dpi=DPI_SAVE)
    plt.show()
    print(f"Saved peeled Jaccard figure to {path}")

# =============================================================================
# PIT utilities (full + peeled)
# =============================================================================

def cdf_from_density_column(y_grid: np.ndarray, p_col: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a CDF on the y-grid using Chebyshev-normalized weights (full rows).

    Parameters
    ----------
    y_grid
        Y grid [NY].
    p_col
        Probability values [NY] that sum to 1 under Chebyshev weights.

    Returns
    -------
    (y_grid, cdf)
        y_grid: same as input.
        cdf: array [NY] clipped to [0, 1].
    """
    xi = 2*(y_grid - A)/(B - A) - 1
    w_cheb = 1.0 / np.sqrt(np.clip(1.0 - xi**2, 1e-12, 1.0))
    w = w_cheb / (np.sum(w_cheb) + EPS)
    cdf = np.cumsum(p_col * w)
    cdf = np.clip(cdf, 0.0, 1.0)
    return y_grid, cdf


def interpolate_cdf(y_grid: np.ndarray, cdf_vals: np.ndarray, y: float) -> float:
    """
    Linearly interpolate a discrete CDF at a scalar y. Clamp at endpoints.

    Parameters
    ----------
    y_grid
        Grid abscissas [NY] (ascending).
    cdf_vals
        CDF values [NY].
    y
        Query point.

    Returns
    -------
    float
        Interpolated CDF value in [0, 1].
    """
    idx = np.searchsorted(y_grid, y)
    if idx <= 0: return float(cdf_vals[0])
    if idx >= len(y_grid): return float(cdf_vals[-1])
    x0, x1 = y_grid[idx-1], y_grid[idx]
    y0, y1 = cdf_vals[idx-1], cdf_vals[idx]
    t = (y - x0) / (x1 - x0 + 1e-12)
    return float(y0 + t*(y1 - y0))


def pit_calibration_peeled(
    net: tf.keras.Model,
    X_samp: np.ndarray,
    y_samp: np.ndarray,
    y_grid: np.ndarray,
    Phi_grid_c: tf.Tensor,
    mask: np.ndarray,
    out_dir: str = OUT_DIR
):
    """
    Endpoint-aware PIT (Probability Integral Transform) calibration.

    Steps
    -----
    1) Evaluate the SNN on a dense x-grid.
    2) Peel and renormalize rows on the interior; build interior CDFs.
    3) For each held-out pair (x, y), snap to the nearest x-column and compute
       u = F_hat_x(y) using the interior CDF.
    4) Plot histogram of u and report a KS test vs Uniform(0, 1).

    Parameters
    ----------
    net
        Trained model.
    X_samp, y_samp
        Held-out samples of x and y (same length).
    y_grid
        Global y grid.
    Phi_grid_c
        Complex basis [NY, K+1] (used to evaluate psi).
    mask
        Interior mask [NY].
    out_dir
        Output directory.

    Returns
    -------
    (u_values, (ks_statistic, p_value))
        u_values: np.ndarray of PIT values in [0, 1].
        ks_statistic, p_value: output of scipy.stats.kstest against Uniform(0, 1).
    """
    # Evaluate SNN on a dense x-grid
    X_eval = np.linspace(X_samp.min(), X_samp.max(), 200)
    snn_mat_full = snn_conditionals_on_grid(X_eval, Phi_grid_c, net, y_grid=y_grid)

    # Peel & renormalize
    w_full = chebyshev_weights(y_grid, normalize=True)
    snn_peel, w_in = peel_and_renormalize_rows(snn_mat_full, w_full, mask)

    # PIT values
    u_vals = []
    for x, y in zip(X_samp, y_samp):
        j = int(np.clip(np.searchsorted(X_eval, x), 0, len(X_eval)-1))
        cdf = np.cumsum(snn_peel[j] * w_in)
        cdf = np.clip(cdf, 0.0, 1.0)
        u_vals.append(interpolate_cdf(y_grid, cdf, y))
    u_vals = np.array(u_vals)

    # Histogram & KS
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.hist(u_vals, 
             bins=20, 
             range=(0,1), 
             density=True, 
             alpha=0.8, 
             label="PIT (peeled)")
    plt.hlines(1.0, 0, 1, 
               colors="k", 
               linestyles="--", 
               label="Uniform(0,1)")
    plt.xlabel("u = F_hat_x(Y) (peeled interior)")
    plt.ylabel("Density")
    plt.title("PIT Histogram (peeled)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pit_hist_peeled.png"), dpi=DPI_SAVE)
    plt.show()

    D, pval = kstest(u_vals, 'uniform')
    print(f"PIT (peeled) KS statistic D={D:.4f}, p-value={pval:.3g}")
    return u_vals, (D, pval)

# =============================================================================
# Mode trajectories & allocation
# =============================================================================

def ridge_points_from_column(p_col: np.ndarray, y_grid: np.ndarray, prominence: float = 1e-4) -> np.ndarray:
    """
    Return y-locations of local maxima (ridge points) for a given density row.

    Parameters
    ----------
    p_col
        Probability values over y.
    y_grid
        Y grid.
    prominence
        Peak prominence threshold.

    Returns
    -------
    np.ndarray
        Y-locations of detected peaks.
    """
    peaks = find_peaks(p_col, prominence=prominence)[0]
    return y_grid[peaks]


def plot_heatmaps_with_ridges(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    ref_mat: np.ndarray,
    snn_mat: np.ndarray,
    prom_ref: float = 1e-4,
    prom_snn: float = 0.4,
    out_dir: str = OUT_DIR
):
    """
    Original full-row heatmaps with ridge overlays and difference heatmap.

    Parameters
    ----------
    X_eval, y_grid
        Grids along x and y.
    ref_mat, snn_mat
        Densities [Nx, NY] (full rows).
    prom_ref, prom_snn
        Prominence thresholds.
    out_dir
        Output directory.

    Notes
    -----
    This function is not used by default in main; left for parity.
    """
    ref_img = ref_mat.T
    snn_img = snn_mat.T
    extent = [X_eval.min(), X_eval.max(), y_grid.min(), y_grid.max()]

    # Reference heatmap
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(ref_img, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="viridis")
    for j, x in enumerate(X_eval):
        ys = ridge_points_from_column(ref_mat[j], y_grid, prominence=prom_ref)
        if ys.size:
            plt.scatter(np.full_like(ys, x), ys, 
                        s=6, 
                        c="w", 
                        alpha=0.8)
    plt.colorbar(label="p*(y|x)")
    plt.xlabel("Input x")
    plt.ylabel("y")
    plt.title("Reference Conditional Heatmap with Ridges")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "heatmap_reference_ridges.png"), dpi=DPI_SAVE)
    plt.show()

    # SNN heatmap
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(snn_img, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="magma")
    for j, x in enumerate(X_eval):
        ys = ridge_points_from_column(snn_mat[j], y_grid, prominence=prom_snn)
        if ys.size:
            plt.scatter(np.full_like(ys, x), ys, 
                        s=6, 
                        c="w", 
                        alpha=0.8)
    plt.colorbar(label="p̂(y|x)") 
    plt.xlabel("Input x") 
    plt.ylabel("y")
    plt.title("SNN Conditional Heatmap with Ridges")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "heatmap_snn_ridges.png"), dpi=DPI_SAVE) 
    plt.show()

    # Difference heatmap (SNN - Reference)
    diff = (snn_mat - ref_mat).T
    norm = TwoSlopeNorm(vcenter=0.0)
    plt.figure(figsize=FIGSIZE_SINGLE)
    plt.imshow(diff, 
               origin="lower", 
               aspect="auto", 
               extent=extent, 
               cmap="coolwarm", 
               norm=norm)
    plt.colorbar(label="p̂ - p*")
    plt.xlabel("Input x") 
    plt.ylabel("y")
    plt.title("Difference Heatmap: SNN - Reference")
    plt.tight_layout(); plt.savefig(os.path.join(out_dir, "heatmap_difference.png"), dpi=DPI_SAVE) 
    plt.show()


def mode_locations_and_match(
    y_grid: np.ndarray,
    ref_col: np.ndarray,
    snn_col: np.ndarray,
    prom_ref: float = 1e-4,
    prom_snn: float = 0.4
):
    """
    Extract peak locations and match them to minimize absolute location gaps.

    Parameters
    ----------
    y_grid
        Y grid.
    ref_col, snn_col
        Reference and SNN density rows over y.
    prom_ref, prom_snn
        Prominence thresholds for peak finding.

    Returns
    -------
    (ref_modes_y, snn_modes_y, row_idx, col_idx)
        If either side has no peaks, row_idx and col_idx are None.
    """
    ref_pk = find_peaks(ref_col, prominence=prom_ref)[0]
    snn_pk = find_peaks(snn_col, prominence=prom_snn)[0]
    ref_modes = y_grid[ref_pk]
    snn_modes = y_grid[snn_pk]
    if len(ref_modes)==0 or len(snn_modes)==0:
        return ref_modes, snn_modes, None, None
    C = np.abs(snn_modes.reshape(-1,1) - ref_modes.reshape(1,-1))
    r, c = linear_sum_assignment(C)
    return ref_modes, snn_modes, r, c


def per_input_mode_location_error(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    ref_mat: np.ndarray,
    snn_mat: np.ndarray,
    prom_ref: float = 1e-4,
    prom_snn: float = 0.4,
    out_dir: str = OUT_DIR,
    ax=None,
    save_when_ax_is_none: bool = True
):
    """
    Per-x mean absolute mode-location error (full rows).

    Matching uses mode_locations_and_match on |y_snn - y_ref|.
    Count imbalance is padded with the average matched error (fallback 1.0).

    Parameters
    ----------
    X_eval, y_grid
        Grids.
    ref_mat, snn_mat
        Densities [Nx, NY].
    prom_ref, prom_snn
        Peak finding thresholds.
    out_dir
        Output directory.
    ax
        Optional axes.
    save_when_ax_is_none
        Save only when creating own axes.

    Returns
    -------
    np.ndarray
        Error curve over X_eval.
    """
    E_loc = np.zeros(len(X_eval))
    for j in range(len(X_eval)):
        ref_modes, snn_modes, r, c = mode_locations_and_match(y_grid, ref_mat[j], snn_mat[j],
                                                              prom_ref, prom_snn)
        if r is None:
            E_loc[j] = np.nan
            continue
        errs = np.abs(snn_modes[r] - ref_modes[c])
        if len(snn_modes) > len(ref_modes):
            extra = len(snn_modes) - len(ref_modes)
            errs = np.concatenate([errs, np.full(extra, np.nanmean(errs) if errs.size else 1.0)])
        if len(ref_modes) > len(snn_modes):
            extra = len(ref_modes) - len(snn_modes)
            errs = np.concatenate([errs, np.full(extra, np.nanmean(errs) if errs.size else 1.0)])
        E_loc[j] = np.nanmean(errs) if errs.size else np.nan

    created = False
    if ax is None:
        plt.figure(figsize=FIGSIZE_SINGLE)
        ax = plt.gca()
        created = True

    ax.plot(X_eval, E_loc, 
            label="E_loc (mean |Δy|)", 
            lw=1)
    ax.set_xlabel("Input x")
    ax.set_ylabel("Location error")
    ax.set_title("(b) Mode Location Error vs x")
    ax.grid(True) 
    ax.legend()

    if created and save_when_ax_is_none:
        path = os.path.join(out_dir, "mode_location_error.png")
        plt.tight_layout()
        plt.savefig(path, dpi=DPI_SAVE)
        plt.show()
        print(f"Saved mode location error to {path}")
    return E_loc


def plot_mode_trajectories(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    Phi_grid_c: tf.Tensor,
    snn_net: tf.keras.Model,
    prominence_ref: float = 0.0001,
    prominence_snn: float = 0.4,
    out_dir: str = OUT_DIR,
    ax=None,
    save_when_ax_is_none: bool = True
):
    """
    Plot mode-location trajectories (y vs x) for reference and SNN (full rows).

    Parameters
    ----------
    X_eval, y_grid
        Grids.
    Phi_grid_c
        Complex basis [NY, K+1].
    snn_net
        Trained model.
    prominence_ref, prominence_snn
        Peak finding thresholds.
    out_dir
        Output directory.
    ax
        Optional axes.
    save_when_ax_is_none
        Save only when creating own axes.
    """
    ref_cond = compute_reference_conditionals_analytic(X_eval, y_grid)
    ref_traj, snn_traj = [], []

    for i, x in enumerate(X_eval):
        ref_peaks = find_peaks(ref_cond[i], prominence=prominence_ref)[0]
        ref_traj.append(y_grid[ref_peaks])

        xb = tf.convert_to_tensor([[x]], dtype=tf.float32)
        c_pred = coeffs_from_net(snn_net, xb)
        psi_pred = psi_on_grid_from_coeffs(c_pred, Phi_grid_c).numpy().flatten()
        Z = coeff_norm_sq(c_pred).numpy().flatten()[0] + EPS
        snn_density = np.real(np.abs(psi_pred)**2 / Z)
        snn_peaks = find_peaks(snn_density, prominence=prominence_snn)[0]
        snn_traj.append(y_grid[snn_peaks])

    max_modes = max(max((len(m) for m in ref_traj), default=0),
                    max((len(m) for m in snn_traj), default=0))
    ref_array = np.full((len(X_eval), max_modes), np.nan)
    snn_array = np.full((len(X_eval), max_modes), np.nan)
    for i, (r, s) in enumerate(zip(ref_traj, snn_traj)):
        ref_array[i, :len(r)] = r
        snn_array[i, :len(s)] = s

    created = False
    if ax is None:
        plt.figure(figsize=FIGSIZE_SINGLE)
        ax = plt.gca()
        created = True

    for j in range(max_modes):
        ax.plot(X_eval, ref_array[:, j], 
                '--', 
                alpha=0.7, 
                lw=1, 
                label="Reference modes" if j==0 else "")
        ax.plot(X_eval, snn_array[:, j], 
                '-',  
                alpha=0.7, 
                lw=1, 
                label="SNN modes" if j==0 else "")
    ax.set_xlabel("Input x")
    ax.set_ylabel("Mode Locations (y)")
    ax.set_title("(a) Mode Location Trajectories vs x")
    ax.legend()
    ax.grid(True)

    if created and save_when_ax_is_none:
        path = os.path.join(out_dir, "mode_trajectories.png")
        plt.tight_layout()
        plt.savefig(path, dpi=DPI_SAVE)
        plt.show()
        print(f"Saved mode trajectory plot to: {path}")


def plot_trajectories_location_combo(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    Phi_grid_c: tf.Tensor,
    snn_net: tf.keras.Model,
    ref_mat: np.ndarray,
    snn_mat: np.ndarray,
    prom_ref: float = 1e-4,
    prom_snn: float = 0.4,
    out_dir: str = OUT_DIR
):
    """
    Two-panel figure: (a) mode trajectories and (b) per-x location error.

    Parameters
    ----------
    X_eval, y_grid
        Grids.
    Phi_grid_c
        Complex basis.
    snn_net
        Trained model.
    ref_mat, snn_mat
        Densities [Nx, NY].
    prom_ref, prom_snn
        Peak finding thresholds.
    out_dir
        Output directory.

    Returns
    -------
    np.ndarray
        E_loc from per_input_mode_location_error.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_COMBO)
    plot_mode_trajectories(X_eval, y_grid, Phi_grid_c, snn_net,
                           prominence_ref=prom_ref, prominence_snn=prom_snn,
                           out_dir=out_dir, ax=axes[0], save_when_ax_is_none=False)
    E_loc = per_input_mode_location_error(X_eval, y_grid, ref_mat, snn_mat,
                                          prom_ref=prom_ref, prom_snn=prom_snn,
                                          out_dir=out_dir, ax=axes[1], save_when_ax_is_none=False)
    fig.tight_layout()
    apply_prettify(fig)
    path = os.path.join(out_dir, "trajectories_location_combo.png")
    fig.savefig(path, dpi=DPI_SAVE)
    plt.show()
    print(f"Saved combined trajectories+location-error figure to {path}")
    return E_loc


def allocation_vectors_for_x(
    y_grid: np.ndarray,
    ref_col: np.ndarray,
    snn_col: np.ndarray,
    prom_ref: float = 1e-4
):
    """
    Voronoi-style allocation of mass around reference mode centers (full rows).

    Steps for a fixed x
    -------------------
    1) Detect reference modes and use their y locations as centers.
    2) Assign each y-grid point to its nearest center (absolute distance).
    3) Sum reference and SNN mass in each basin under Chebyshev weights.
    4) Return both mass vectors normalized to sum to 1.

    Parameters
    ----------
    y_grid
        Global y grid.
    ref_col, snn_col
        Reference and SNN rows [NY].
    prom_ref
        Prominence for detecting reference peaks.

    Returns
    -------
    (m_ref, m_snn, ref_mode_locations)
        Mass vectors (np.ndarray) and the reference mode locations (np.ndarray).
        If no reference modes, returns empty arrays.
    """
    ref_pk = find_peaks(ref_col, prominence=prom_ref)[0]
    ref_modes = y_grid[ref_pk]
    if len(ref_modes)==0:
        return np.array([]), np.array([]), []
    centers = ref_modes.reshape(-1,1)

    d = np.abs(y_grid.reshape(1,-1) - centers)
    owners = np.argmin(d, axis=0)

    xi = 2*(y_grid - A)/(B - A) - 1
    w_cheb = 1.0 / np.sqrt(np.clip(1.0 - xi**2, 1e-12, 1.0))
    w = w_cheb / (np.sum(w_cheb) + EPS)

    masses_ref, masses_snn = [], []
    for s in range(len(ref_modes)):
        idx = (owners==s)
        masses_ref.append(float(np.sum(ref_col[idx] * w[idx])))
        masses_snn.append(float(np.sum(snn_col[idx] * w[idx])))
    mr = np.array(masses_ref); ms = np.array(masses_snn)
    mr = mr / (mr.sum() + EPS); ms = ms / (ms.sum() + EPS)
    return mr, ms, ref_modes


def allocation_error_and_plots(
    X_eval: np.ndarray,
    y_grid: np.ndarray,
    ref_mat: np.ndarray,
    snn_mat: np.ndarray,
    prom_ref: float = 1e-4,
    out_dir: str = OUT_DIR
):
    """
    Allocation error vs x plus stacked allocation examples (full rows).

    Definition
    ----------
    Allocation error at x is 0.5 * L1 between the mass vectors over
    reference-defined Voronoi basins.

    Parameters
    ----------
    X_eval, y_grid
        Grids.
    ref_mat, snn_mat
        Densities [Nx, NY].
    prom_ref
        Prominence threshold for reference peaks.
    out_dir
        Output directory.

    Returns
    -------
    np.ndarray
        Allocation error curve over X_eval.
    """
    E_alloc = np.zeros(len(X_eval))
    for j in range(len(X_eval)):
        ar, as_, modes = allocation_vectors_for_x(y_grid, ref_mat[j], snn_mat[j], prom_ref)
        if ar.size==0:
            E_alloc[j] = np.nan
            continue
        E_alloc[j] = 0.5*np.sum(np.abs(as_ - ar))

    # Error curve
    plt.figure(figsize=(5.26, 2.3))
    plt.plot(X_eval, E_alloc, 
             label="E_alloc (TV over true basins)")
    plt.xlabel("Input x")
    plt.ylabel("Allocation error (0..1)")
    plt.title("(b) Mode Mass Allocation Error vs x")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "allocation_error.png"), dpi=DPI_SAVE)
    plt.show()

    # Stacked allocations at selected X (3x5 grid)
    sel_idx = np.linspace(0, len(X_eval)-1, 15, dtype=int)
    fig, axes = plt.subplots(3, 5, figsize=(7,5), sharey=True)
    axes = axes.ravel()
    for ax, j in zip(axes, sel_idx):
        ar, as_, modes = allocation_vectors_for_x(y_grid, ref_mat[j], snn_mat[j], prom_ref)
        if ar.size==0:
            ax.text(0.5,0.5,"No modes", ha='center'); ax.set_axis_off(); continue
        xbar = np.arange(len(ar))
        ax.bar(xbar, ar, 
               alpha=0.7, 
               label="Ref")
        ax.bar(xbar, as_, 
               alpha=0.7, 
               label="SNN")
        ax.set_title(f"x={X_eval[j]:.2f} (modes={len(ar)})", size=7.0)
        ax.set_xlabel("True mode index")
        ax.set_ylim(0,1.0)
    axes[0].set_ylabel("Mass")
    axes[5].set_ylabel("Mass")
    axes[10].set_ylabel("Mass")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2)
    fig.suptitle("(a) Mode Mass Allocation at Representative Inputs", size= 8.0, weight= "bold", ha= "right")
    plt.tight_layout(rect=[0,0,1,0.95])
    apply_prettify(fig)
    fig.savefig(os.path.join(out_dir, "allocation_stacked_examples.png"), dpi=DPI_SAVE)
    plt.show()
    return E_alloc

# =============================================================================
# Main
# =============================================================================

if __name__=="__main__":
    set_seeds()
    set_plot_style()
    y_grid, _ = build_grids()
    Phi_grid, Phi_grid_c = build_basis_on_grid(y_grid)

    # Dataset & model
    X_all, y_all = make_inverse_dataset()
    X_train, y_train, X_val, y_val, train_ds, val_ds = make_datasets(X_all, y_all)
    snn_net = build_model()
    train_model(snn_net, train_ds, val_ds, Phi_grid_c, epochs=EPOCHS)

    # Evaluation grid over inputs
    X_eval = np.linspace(-1.5, 1.5, 200)

    # Conditionals (reference vs learned) on the FULL grid
    ref_mat = compute_reference_conditionals_analytic(X_eval, y_grid)         # (Nx, NY)
    snn_mat = snn_conditionals_on_grid(X_eval, Phi_grid_c, snn_net, y_grid)   # (Nx, NY)

    # ---------- (1) Mode counts & count error (FULL) ----------
    mode_df = compute_mode_counts_full(X_eval, y_grid, Phi_grid_c, snn_net)
    plot_mode_counts_combo(mode_df)  # saves OUT_DIR/mode_counts_combo.png

    # ---------- (2) Mode trajectories + location error (FULL) ----------
    E_loc = plot_trajectories_location_combo(
        X_eval, y_grid, Phi_grid_c, snn_net,
        ref_mat, snn_mat,
        prom_ref=1e-4, prom_snn=0.4
    )

    # ---------- (3) ENDPOINT-AWARE heatmaps (PEELED) ----------
    mask = build_peel_mask(y_grid, frac=PEEL_FRAC)
    plot_heatmaps_with_ridges_endpoint(
        X_eval, y_grid, ref_mat, snn_mat, mask,
        out_dir=OUT_DIR, prom_ref=1e-4, prom_snn=0.4
    )

    # ---------- (4) ENDPOINT-AWARE entropy & JS (FULL vs PEELED) ----------
    (H_ref_full, H_snn_full, JS_full), (H_ref_peel, H_snn_peel, JS_peel), w_full, w_in = \
        entropy_js_profiles_endpoint(X_eval, ref_mat, snn_mat, y_grid, mask, out_dir=OUT_DIR)

    # ---------- (5) ENDPOINT-AWARE HPD Jaccard (PEELED) ----------
    gammas = (0.50, 0.80, 0.95)
    J_mat_peeled = jaccard_over_gammas_peeled(X_eval, ref_mat, snn_mat, y_grid, mask, gammas=gammas)
    plot_jaccard_combo_peeled(X_eval, J_mat_peeled, gammas, y_grid, mask, out_dir=OUT_DIR)

    # ---------- (6) Allocation error vs x + stacked allocations (FULL) ----------
    E_alloc = allocation_error_and_plots(X_eval, y_grid, ref_mat, snn_mat, prom_ref=1e-4)

    # ---------- (7) ENDPOINT-AWARE PIT calibration (PEELED) ----------
    X_val_np = X_val.numpy().reshape(-1)
    y_val_np = y_val.numpy().reshape(-1)
    pit_vals_peeled, ks_peeled = pit_calibration_peeled(snn_net, X_val_np, y_val_np, y_grid, Phi_grid_c, mask, out_dir=OUT_DIR)

    # ---------- (8) Mode displacement (index-based) summary (FULL) ----------
    displacements = compute_mode_displacements(X_eval, y_grid, Phi_grid_c, snn_net)
    disp_summary = summarize_displacements(displacements)
    print("Mode location (index) displacement summary (full):", disp_summary)

    # ---------- (9) Boundary leakage summary ----------
    # fraction of row mass (under full weights) that falls in the peeled bands
    leak_ref = np.array([float(np.sum(ref_mat[i] * (1.0 - mask) * w_full)) for i in range(len(X_eval))])
    leak_snn = np.array([float(np.sum(snn_mat[i] * (1.0 - mask) * w_full)) for i in range(len(X_eval))])
    print(f"Mean boundary leakage (ref): {leak_ref.mean():.6f}")
    print(f"Mean boundary leakage (snn): {leak_snn.mean():.6f}")

    # Quick bar plot
    plt.figure(figsize=(5.0, 3.0))
    labs = ["reference", "snn"]
    vals = [leak_ref.mean(), leak_snn.mean()]
    plt.bar(labs, vals, color=[PALETTE["green"], PALETTE["red"]])
    for i, v in enumerate(vals):
        plt.text(i, v + 0.001, f"{v:.4f}", ha="center", va="bottom", fontsize=10)
    plt.ylabel("mean mass in peeled bands (full rows)")
    plt.title("Boundary Leakage")
    prettify(plt.gca()); plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "boundary_leakage.png"), dpi=DPI_SAVE); plt.show()

    # ---------- Save numeric summaries ----------
    np.savez(os.path.join(OUT_DIR, "summaries_endpoint_aware.npz"),
             X_eval=X_eval, y_grid=y_grid,
             H_ref_full=H_ref_full, H_snn_full=H_snn_full, JS_full=JS_full,
             H_ref_peel=H_ref_peel, H_snn_peel=H_snn_peel, JS_peel=JS_peel,
             J_mat_peeled=J_mat_peeled,
             E_loc=E_loc, E_alloc=E_alloc,
             pit_vals_peeled=pit_vals_peeled, ks_peeled_D=ks_peeled[0], ks_peeled_p=ks_peeled[1],
             leak_ref=leak_ref, leak_snn=leak_snn,
             w_full=w_full, w_interior=w_in, mask=mask.astype(np.uint8))

    print(f"\nAll figures and summaries saved to: {OUT_DIR}")