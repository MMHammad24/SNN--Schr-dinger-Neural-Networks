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
SNN — Reference Implementation - Complex vs Real Coefficients (Analytic Z)
====================================================================================

(Figures 5-6 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

This script trains two versions of an SNN that model conditional densities p(t|x)
via a complex-valued wavefunction expansion in a Chebyshev-1 orthonormal basis:

    ψ_x(ξ) = Σ_k c_k(x) φ_k(ξ),   with   ⟨φ_i, φ_j⟩_{dμ} = δ_{ij},
    dμ(ξ) = dξ / √(1 - ξ²),  ξ ∈ [-1, 1].

Under this basis, the L2 norm is analytic:

    ∫ |ψ_x(ξ)|² dμ(ξ) = Σ_k |c_k(x)|² = ||c(x)||².

Therefore the normalization Z(x) needed for p(t|x) is Z(x) = ||c(x)||² — no numeric
quadrature during training/evaluation. We compare a "complex" model (learns Re/Im parts)
to a "real" model (imaginary part fixed to zero) and visualize/quantify differences.

Outputs (all saved under OUT_DIR):
- Side-by-side heatmaps of p(t|x) for complex vs real models + difference map.
- KL and JS divergence curves across x (integrals w.r.t. Chebyshev measure).
- A grid of PDF slices at 10 x-locations (5×2).
- Individual heatmaps and training-curve plots.
"""

import os
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

# Headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from time import time

# --------------------------
# Global configuration
# --------------------------
SEED = 7
DTYPE = tf.float32          # Real dtype used for grids/tensors
CDTYPE = tf.complex64       # Complex dtype for coefficients/ψ

OUT_DIR = "snn_heat_compare_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Output domain and Chebyshev setup
A, B = -2.0, 2.0            # t-domain bounds (mapped to ξ via affine map)
K = 24                      # Chebyshev degree (K+1 basis functions)
NY = 401                    # number of y-grid points for plots/integration

# Dataset parameters
N_TOTAL = 10000
T_MIN, T_MAX = -1.5, 1.5
EPS_MIN, EPS_MAX = -0.1, 0.1

# Training parameters
EPOCHS = 150
BATCH_TRAIN = 128
BATCH_VAL = 256
LR = 1e-3
REG_COEFF = 1e-5

# --------------------------
# Styling
# --------------------------
PALETTE = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black":  "#000000",
    "gray":   "#7F7F7F"
}

def set_seeds(seed: int = SEED) -> None:
    """
    Set random seeds for NumPy and TensorFlow to improve reproducibility.

    Parameters
    ----------
    seed : int, optional
        Seed value to use for both RNGs. Default: SEED.

    Notes
    -----
    Full determinism is not guaranteed across hardware/OS/TF versions, but
    setting seeds stabilizes results and facilitates debugging.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_plot_style() -> None:
    """
    Configure Matplotlib aesthetics for readability in multi-panel figures.

    Effects
    -------
    - Light background, subtle gridlines for small multiples.
    - Slightly larger fonts for axes titles/labels.
    - Higher savefig DPI for crisp PNGs.
    """
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "axes.titlelocation": "left",
        "axes.titlesize": 9,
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
        "savefig.dpi": 220,
        "lines.linewidth": 1.5,
        "lines.markersize": 5.5,
        "font.family": "DejaVu Sans",
    })


def prettify_axes(ax: plt.Axes) -> plt.Axes:
    """
    Apply a minimal, clean style to a Matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to style.

    Returns
    -------
    matplotlib.axes.Axes
        Same Axes, with top/right spines hidden and darker ticks.
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#444444")
    ax.spines['bottom'].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax


def make_fig(figsize=(8, 5), title=None, xlabel=None, ylabel=None):
    """
    Create a figure+axes with consistent styling and optional labels/titles.

    Parameters
    ----------
    figsize : tuple(float,float)
        Figure size in inches.
    title : str or None
        Figure title placed at the top (left-aligned).
    xlabel, ylabel : str or None
        Axis labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax  : matplotlib.axes.Axes
    """
    fig, ax = plt.subplots(figsize=figsize)
    if title: ax.set_title(title, pad=10)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    return fig, prettify_axes(ax)


def savefig(path: str,
            fig: Optional[plt.Figure] = None,
            dpi: Optional[int] = None,
            bbox_inches: str = "tight") -> None:
    """
    Save a Matplotlib figure to disk and close it to free memory.

    Parameters
    ----------
    path : str
        Output path including extension (e.g., ".png").
    fig : matplotlib.figure.Figure or None
        Figure to save; if None, uses current figure.
    dpi : int or None
        Override dots-per-inch for this save only.
    bbox_inches : {"tight", "standard"}
        Bounding box mode; "tight" minimizes whitespace (default).
    """
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)

# ------------------------------------
# Grids, basis, and Chebyshev measure weights
# ------------------------------------
def build_grids(a: float = A, b: float = B, ny: int = NY, dtype=DTYPE):
    """
    Build a uniform y-grid on [a,b] and trapezoidal-rule dt-weights.

    Parameters
    ----------
    a, b : float
        Domain bounds for t (named y in code).
    ny : int
        Number of grid points (≥2).
    dtype : tf.DType
        TensorFlow dtype for grid/weights.

    Returns
    -------
    y_grid : tf.Tensor, shape (ny,)
        Uniform grid from a to b (inclusive).
    trap_w_dt : tf.Tensor, shape (ny,)
        Trapezoid weights in Lebesgue dt. (Not used for normalization in
        this analytic-Z variant; used for reference and plotting utilities.)
    """
    y_grid = tf.linspace(tf.constant(a, dtype), tf.constant(b, dtype), ny)
    dy = (b - a) / (ny - 1)
    trap_w_dt = tf.ones([ny], dtype=dtype) * dy
    trap_w_dt = tf.tensor_scatter_nd_update(
        trap_w_dt,
        indices=tf.constant([[0], [ny - 1]], dtype=tf.int32),
        updates=tf.constant([0.5 * dy, 0.5 * dy], dtype=dtype)
    )
    return y_grid, trap_w_dt


def y_to_xi(y: tf.Tensor, a: float = A, b: float = B) -> tf.Tensor:
    """
    Affine map from y ∈ [a,b] to the Chebyshev domain ξ ∈ [-1,1].

    Returns
    -------
    tf.Tensor
        ξ = (2*(y - a)/(b - a)) - 1
    """
    return (2.0 * (y - a) / (b - a)) - 1.0


def chebyshev_measure_weights(y_grid: tf.Tensor,
                              trap_w_dt: tf.Tensor,
                              a: float = A,
                              b: float = B,
                              dtype=DTYPE) -> tf.Tensor:
    """
    Compute quadrature weights for integrating w.r.t. the Chebyshev-1 measure.

    We want ∫ f(ξ) dμ(ξ), with  dμ(ξ) = dξ / √(1-ξ²).
    Using a uniform y-grid and the affine map ξ(y) along with the trapezoid rule in y,
    the weights become:

        ∫ f(ξ) dμ ≈ Σ_n f(ξ_n) * w_μ[n],
        w_μ[n] = (2/(b-a)) * trap_w_dt[n] / √(1 - ξ_n²).

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform y-grid.
    trap_w_dt : tf.Tensor, shape (NY,)
        Trapezoid weights in dt.
    a, b : float
        y-domain bounds for the map to ξ.
    dtype : tf.DType
        Output dtype.

    Returns
    -------
    tf.Tensor, shape (NY,)
        Weights for integrating functions of ξ with respect to dμ.
    """
    xi = y_to_xi(y_grid, a=a, b=b)
    factor = tf.constant(2.0 / (b - a), dtype=dtype)
    denom = tf.sqrt(tf.maximum(1e-12, 1.0 - tf.square(xi)))
    return trap_w_dt * factor / denom  # shape [NY]


def chebyshev_basis_T(xi: tf.Tensor, K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Evaluate Chebyshev polynomials of the first kind {T_0,...,T_K} at given ξ.

    Parameters
    ----------
    xi : tf.Tensor
        Values in [-1,1] where the basis is evaluated (any shape).
    K_order : int
        Maximum degree K.
    dtype : tf.DType
        Output dtype.

    Returns
    -------
    tf.Tensor, shape (..., K_order+1)
        Stack of T_k(ξ) along the last dimension.

    Notes
    -----
    Uses recurrence:  T_{k+1}(ξ) = 2ξT_k(ξ) − T_{k−1}(ξ).
    """
    xi = tf.convert_to_tensor(xi, dtype=dtype)
    T0 = tf.ones_like(xi, dtype=dtype)
    if K_order == 0:
        return tf.expand_dims(T0, axis=-1)
    T1 = xi
    Ts = [T0, T1]
    for _ in range(1, K_order):
        T2 = 2.0 * xi * Ts[-1] - Ts[-2]
        Ts.append(T2)
    return tf.stack(Ts[:K_order + 1], axis=-1)


def cheb_kappa(K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Orthonormalization constants for Chebyshev-1 basis under dμ(ξ)=dξ/√(1-ξ²).

    Returns
    -------
    tf.Tensor, shape (K_order+1,)
        kappa_0 = 1/√π,  kappa_k = √(2/π)  for k ≥ 1.
    """
    kappa = np.ones(K_order + 1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=dtype)


def build_basis_on_grid(y_grid: tf.Tensor,
                        K_order: int = K,
                        dtype=DTYPE,
                        cdtype=CDTYPE,
                        a: float = A,
                        b: float = B):
    """
    Build the scaled Chebyshev-1 basis Φ_k(y) on a y-grid, in real and complex form.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform grid on [a,b].
    K_order : int
        Maximum Chebyshev degree.
    dtype : tf.DType
        Real dtype for real-valued basis.
    cdtype : tf.DType
        Complex dtype for complex-cast basis (used with complex coefficients).
    a, b : float
        Domain bounds.

    Returns
    -------
    Phi_grid : tf.Tensor, shape (NY, K_order+1)
        Real-valued basis columns Φ_k(y) = kappa_k * T_k(ξ(y)).
    Phi_grid_c : tf.Tensor, shape (NY, K_order+1)
        Complex-cast copy for use with complex coefficients.
    """
    xi_grid = y_to_xi(y_grid, a=a, b=b)
    Phi_grid = chebyshev_basis_T(xi_grid, K_order=K_order, dtype=dtype) * cheb_kappa(K_order=K_order, dtype=dtype)
    Phi_grid_c = tf.cast(Phi_grid, cdtype)
    return Phi_grid, Phi_grid_c

# ------------------------------------
# Data
# ------------------------------------
def make_inverse_dataset(N: int = N_TOTAL,
                         t_min: float = T_MIN,
                         t_max: float = T_MAX,
                         a: float = A,
                         b: float = B):
    """
    Generate (X, t) pairs for the toy inverse problem:

        x = t + 0.3 sin(2πt) + ε,
        t ~ Uniform[t_min, t_max],  ε ~ Uniform[EPS_MIN, EPS_MAX].

    Parameters
    ----------
    N : int
        Number of samples.
    t_min, t_max : float
        Range from which t is sampled.
    a, b : float
        Clip bounds for t to ensure support lies inside [a,b].

    Returns
    -------
    X : tf.Tensor, shape (N,1)
        Observed inputs x.
    t_flat : tf.Tensor, shape (N,)
        Latent t values, clipped to (a,b) for numerical safety near edges.
    """
    t = tf.random.uniform([N, 1], minval=t_min, maxval=t_max, dtype=DTYPE)
    eps = tf.random.uniform([N, 1], minval=EPS_MIN, maxval=EPS_MAX, dtype=DTYPE)
    x = t + 0.3 * tf.math.sin(2.0 * np.pi * t) + eps
    t_flat = tf.squeeze(t, axis=1)
    t_flat = tf.clip_by_value(t_flat, a + 1e-6, b - 1e-6)
    X = tf.reshape(tf.squeeze(x, axis=1), [-1, 1])
    return X, t_flat


def make_datasets(X_all: tf.Tensor,
                  y_all: tf.Tensor,
                  batch_train: int = BATCH_TRAIN,
                  batch_val: int = BATCH_VAL,
                  split: float = 0.9):
    """
    Split full dataset into train/validation and create tf.data pipelines.

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        All x observations.
    y_all : tf.Tensor, shape (N,)
        All t targets.
    batch_train, batch_val : int
        Batch sizes for train/val.
    split : float
        Fraction of data for training (remainder for validation).

    Returns
    -------
    (X_train, y_train, X_val, y_val, train_ds, val_ds)
        Train/val tensors and corresponding datasets.

    Notes
    -----
    Training dataset is shuffled; validation isn't.
    """
    idx = tf.random.shuffle(tf.range(tf.shape(X_all)[0]))
    n_train = int(split * X_all.shape[0])
    train_idx = idx[:n_train]
    val_idx = idx[n_train:]
    X_train, y_train = tf.gather(X_all, train_idx), tf.gather(y_all, train_idx)
    X_val, y_val = tf.gather(X_all, val_idx), tf.gather(y_all, val_idx)
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(8192).batch(batch_train)
    val_ds = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_val)
    return (X_train, y_train, X_val, y_val, train_ds, val_ds)

# ------------------------------------
# Models (complex vs real coefficients)
# ------------------------------------
def build_model(K_order: int = K, d_in: int = 1, coeff_type: str = "complex") -> tf.keras.Model:
    """
    Build an MLP that predicts Chebyshev coefficients c_k(x).

    Parameters
    ----------
    K_order : int
        Maximum Chebyshev index K (K+1 coefficients).
    d_in : int
        Input dimensionality (1 for scalar x).
    coeff_type : {"complex","real"}
        - "complex": output 2*(K+1) reals interpreted as Re/Im parts.
        - "real":    output (K+1) reals; imaginary parts are zero.

    Returns
    -------
    tf.keras.Model
        Keras Sequential network with three GELU hidden layers.
    """
    units = 2 * (K_order + 1) if coeff_type == "complex" else (K_order + 1)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d_in,)),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(units, activation=None)
    ])


def make_coeffs_fn(coeff_type: str, K_order: int = K) -> Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor]:
    """
    Factory for a function that maps (net, x_batch, training) → complex coefficients.

    Parameters
    ----------
    coeff_type : {"complex","real"}
        Type of coefficient parameterization.
    K_order : int
        Maximum Chebyshev index.

    Returns
    -------
    Callable
        A function taking (net, x_batch, training=False) and returning a
        complex tensor of shape [B, K+1] with dtype CDTYPE.
    """
    if coeff_type == "complex":
        def coeffs_fn(net, x_batch, training=False):
            raw = net(x_batch, training=training)  # [B, 2*(K+1)]
            c_real = raw[..., :K_order + 1]
            c_imag = raw[..., K_order + 1:]
            return tf.complex(c_real, c_imag)
        return coeffs_fn
    elif coeff_type == "real":
        def coeffs_fn(net, x_batch, training=False):
            raw = net(x_batch, training=training)  # [B, (K+1)]
            return tf.cast(raw, CDTYPE)  # imag=0
        return coeffs_fn
    else:
        raise ValueError("coeff_type must be 'complex' or 'real'.")

# ------------------------------------
# Core SNN ops (analytic normalization)
# ------------------------------------
def psi_on_grid_from_coeffs(c_complex: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate ψ_x(y) on the y-grid for a batch of inputs.

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B,K+1), complex
        Complex Chebyshev coefficients per batch element.
    Phi_grid_c : tf.Tensor, shape (NY,K+1), complex
        Complex basis Φ on the y-grid.

    Returns
    -------
    tf.Tensor, shape (B, NY), complex
        ψ values across the y-grid for each batch element.
    """
    return tf.einsum('bk,nk->bn', c_complex, Phi_grid_c)


def coeff_norm_sq(c_complex: tf.Tensor) -> tf.Tensor:
    """
    Analytic Born normalization: Z(x) = ||c(x)||² = Σ_k |c_k|².

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B,K+1), complex

    Returns
    -------
    tf.Tensor, shape (B,), real
        Squared ℓ2-norm per batch element (exact normalization constants).
    """
    return tf.reduce_sum(tf.math.real(c_complex * tf.math.conj(c_complex)), axis=-1)  # [B]

# ------------------------------------
# Optimizer warm-up to avoid tf.function var-creation error
# ------------------------------------
def warmup_optimizer(optimizer: tf.keras.optimizers.Optimizer, model: tf.keras.Model) -> None:
    """
    Eagerly create model variables and optimizer slots to avoid graph-time creation.

    Why
    ---
    Creating new variables inside a @tf.function-compiled train step raises an error.
    We prevent that by:
      1) Running a dummy forward pass to ensure model variables exist.
      2) Applying a no-op update (zero gradients) to build optimizer slot variables.

    Parameters
    ----------
    optimizer : tf.keras.optimizers.Optimizer
    model : tf.keras.Model
    """
    _ = model(tf.zeros((1, 1), dtype=DTYPE))
    zero_grads = [tf.zeros_like(v) for v in model.trainable_variables]
    optimizer.apply_gradients(zip(zero_grads, model.trainable_variables))

# ------------------------------------
# Training steps (analytic Z)
# ------------------------------------
@tf.function
def train_step(net: tf.keras.Model,
               coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
               xb: tf.Tensor,
               yb: tf.Tensor,
               Phi_grid_c: tf.Tensor,
               trap_w_unused: tf.Tensor,  # kept for API compatibility
               optimizer: tf.keras.optimizers.Optimizer,
               reg_coeff: float = REG_COEFF):
    """
    One optimization step minimizing NLL with analytic normalization.

    Objective
    ---------
    Given p(t|x) ∝ |ψ_x(t)|² / ||c(x)||², minimize:

        loss = -E[ log |ψ_x(t_obs)|² − log ||c(x)||² ] + reg_coeff * E[||c||²]

    Implementation details
    ----------------------
    - ψ_x(t_obs) is computed by evaluating the Chebyshev basis at ξ(t_obs).
    - Z(x) = ||c||² is exact; add small epsilons for numerical safety.
    - L2 regularization on coefficient energy helps avoid degenerate ψ.

    Parameters
    ----------
    net : tf.keras.Model
        SNN mapping x → coefficients (via coeffs_fn).
    coeffs_fn : Callable
        Produces complex coefficients from the network outputs.
    xb : tf.Tensor, shape (B,1)
        Mini-batch inputs.
    yb : tf.Tensor, shape (B,)
        Mini-batch targets.
    Phi_grid_c : tf.Tensor
        Unused for this loss but kept for signature parity with other variants.
    trap_w_unused : tf.Tensor
        Unused; included for API compatibility.
    optimizer : tf.keras.optimizers.Optimizer
        Optimizer (e.g., Adam).
    reg_coeff : float
        Weight for coefficient-energy regularization.

    Returns
    -------
    loss : tf.Tensor, scalar
        Total loss (NLL + reg).
    nll : tf.Tensor, scalar
        Negative log-likelihood term.
    """
    with tf.GradientTape() as tape:
        c_complex = coeffs_fn(net, xb, training=True)   # [B, K+1]

        xi = y_to_xi(yb)
        Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
        psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)   # [B]
        num = tf.math.real(psi_obs * tf.math.conj(psi_obs))                    # |ψ|²

        Z = coeff_norm_sq(c_complex) + 1e-12
        p = num / Z
        nll = -tf.reduce_mean(tf.math.log(p + 1e-12))

        reg = reg_coeff * tf.reduce_mean(coeff_norm_sq(c_complex))
        loss = nll + reg

    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    return loss, nll


@tf.function
def eval_step(net: tf.keras.Model,
              coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
              xb: tf.Tensor,
              yb: tf.Tensor,
              Phi_grid_c: tf.Tensor,
              trap_w_unused: tf.Tensor):
    """
    Compute validation NLL over a mini-batch without updating weights.

    Returns
    -------
    nll : tf.Tensor, scalar
        Mean negative log-likelihood for the batch.
    """
    c_complex = coeffs_fn(net, xb, training=False)
    xi = y_to_xi(yb)
    Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
    psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)
    num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
    Z = coeff_norm_sq(c_complex) + 1e-12
    p = num / Z
    nll = -tf.reduce_mean(tf.math.log(p + 1e-12))
    return nll


def train_model(net: tf.keras.Model,
                coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
                train_ds: tf.data.Dataset,
                val_ds: tf.data.Dataset,
                Phi_grid_c: tf.Tensor,
                trap_w_unused: tf.Tensor,
                epochs: int = EPOCHS,
                lr: float = LR) -> Dict[str, Sequence[float]]:
    """
    Train the SNN and record per-epoch traces for loss/NLL on train/val sets.

    Parameters
    ----------
    net : tf.keras.Model
        Model to optimize.
    coeffs_fn : Callable
        Produces complex coefficients from the model outputs.
    train_ds, val_ds : tf.data.Dataset
        Datasets yielding (x, t) batches.
    Phi_grid_c, trap_w_unused :
        Unused in this analytic-Z loop; included for API compatibility.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate for Adam.

    Returns
    -------
    history : Dict[str, Sequence[float]]
        Lists per epoch for keys 'train_loss', 'train_nll', 'val_nll'.

    Notes
    -----
    - Uses an optimizer warm-up to prevent variable-creation errors in tf.function.
    - No early stopping here (kept minimal to focus on model comparison).
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    # Ensure model vars and optimizer slots exist before tf.function steps
    warmup_optimizer(optimizer, net)

    history = {"train_loss": [], "train_nll": [], "val_nll": []}
    t0 = time()
    for epoch in range(1, epochs + 1):
        train_losses, train_nlls = [], []

        # ---- training ----
        for xb, yb in train_ds:
            loss, nll = train_step(net, coeffs_fn, xb, yb, Phi_grid_c, trap_w_unused, optimizer)
            train_losses.append(loss); train_nlls.append(nll)
        tr_loss = tf.reduce_mean(train_losses); tr_nll = tf.reduce_mean(train_nlls)

        # ---- validation ----
        val_nlls = []
        for xb, yb in val_ds:
            vnll = eval_step(net, coeffs_fn, xb, yb, Phi_grid_c, trap_w_unused)
            val_nlls.append(vnll)
        va_nll = tf.reduce_mean(val_nlls)

        # log
        history["train_loss"].append(float(tr_loss.numpy()))
        history["train_nll"].append(float(tr_nll.numpy()))
        history["val_nll"].append(float(va_nll.numpy()))
        print(f"Epoch {epoch:02d} | train_loss={tr_loss:.4f}  train_nll={tr_nll:.4f}  val_nll={va_nll:.4f}")

    print(f"Training finished in {(time() - t0):.1f}s")
    return history

# ------------------------------------
# Heat matrix & diagnostics (analytic Z)
# ------------------------------------
def compute_heat_matrix(net: tf.keras.Model,
                        coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
                        x_grid: np.ndarray,
                        Phi_grid_c: tf.Tensor,
                        trap_w_unused: tf.Tensor,
                        batch_size: int = 64) -> np.ndarray:
    """
    Compute heat matrix H[y_i, x_j] = p(y_i | x_j) = p_μ(ξ(y_i)|x_j) using analytic normalization.

    For each x_j:
      1) Get c(x_j) from the network.
      2) Evaluate ψ_x(y) across y-grid: ψ = Σ_k c_k Φ_k(y).
      3) Form density column: p(·|x_j) = |ψ|² / ||c||².

    Parameters
    ----------
    net : tf.keras.Model
        Trained model.
    coeffs_fn : Callable
        Produces complex coefficients from the model outputs.
    x_grid : np.ndarray, shape (Nx,)
        Locations in input space where to evaluate PDFs.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis on the y-grid.
    trap_w_unused : tf.Tensor
        Unused in analytic-Z method.
    batch_size : int
        Chunk size for evaluating x_grid to limit memory usage.

    Returns
    -------
    heat : np.ndarray, shape (NY, Nx)
        Column-stacked PDFs (each normalized w.r.t. dμ via ||c||²).
    """
    ny = Phi_grid_c.shape[0]
    heat = np.zeros((ny, len(x_grid)), dtype=np.float32)
    for i in range(0, len(x_grid), batch_size):
        batch = x_grid[i:i+batch_size].reshape(-1,1).astype(np.float32)
        batch_tf = tf.convert_to_tensor(batch, dtype=DTYPE)
        c_batch = coeffs_fn(net, batch_tf, training=False)                  # [B,K+1]
        psi_batch = psi_on_grid_from_coeffs(c_batch, Phi_grid_c).numpy()    # [B,NY]
        dens_batch = np.real(psi_batch * np.conj(psi_batch))                # [B,NY]
        Zs = coeff_norm_sq(c_batch).numpy().reshape(-1, 1) + 1e-12          # [B,1]
        heat[:, i:i+batch.shape[0]] = (dens_batch / Zs).T
    return heat

# Divergence diagnostics 
# ---------------------------------
PEEL   = 1e-3   # peel a tiny belt near |xi|=1 to avoid weight singularity
KL_EPS = 1e-6   # numerical floor in KL/JS to tame log-ratios


def kl_divergence_cols_safe(P, Q, weights_mu, xi, peel=1e-3, eps=1e-6):
    """
    Column-wise Kullback–Leibler divergence D_KL(P || Q) under the Chebyshev-1 measure dμ,
    using an endpoint peel (mask) and per-column re-normalization on the masked grid.

    This routine is designed for heat matrices where each column is a density w.r.t. dμ
    but was evaluated on a uniform y-grid and then mapped to ξ ∈ [-1, 1]. Because the dμ
    weights behave like 1/sqrt(1-ξ^2) and blow up at |ξ|≈1, we:
      1) mask out a thin belt near the endpoints: |ξ| > 1 - peel,
      2) re-normalize P and Q on the masked grid using the masked dμ weights, and
      3) compute D_KL with those masked weights.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Column-stacked densities p(t|x_j) with respect to the Chebyshev measure dμ,
        typically the heat_ matrices. Columns correspond to different x_j, rows
        correspond to y/ξ grid points.
    Q : np.ndarray, shape (NY, Nx)
        Same shape/meaning as P, representing the reference density per column.
    weights_mu : np.ndarray, shape (NY,)
        Quadrature weights that approximate integration w.r.t. dμ on the shared y-grid.
        These should be produced by chebyshev_measure_weights(y_grid, trap_w_dt, ...)
        and must correspond to the same vertical grid used to build P and Q.
    xi : np.ndarray, shape (NY,)
        The Chebyshev-domain coordinates for the vertical grid, xi = y_to_xi(y_grid).
        Used to form the endpoint mask |xi| <= 1 - peel.
    peel : float, optional (default: 1e-3)
        Thickness of the endpoint belt (in ξ-space) to exclude from the integral to
        avoid the 1/sqrt(1-ξ^2) singularity. Typical values are 1e-3 to 1e-2.
        Larger peel ⇒ more stability but slightly more bias (since we discard mass
        near the endpoints).
    eps : float, optional (default: 1e-6)
        Numerical floor used to clip densities before taking logs and to protect
        the masked re-normalization (division) from zero.

    Returns
    -------
    np.ndarray, shape (Nx,)
        Column-wise D_KL(P || Q) in nats, computed under dμ on the masked grid.
        When P and Q place mass in disjoint regions (after masking), values can be large.

    Notes
    -----
    * The function re-normalizes P and Q after masking so that each column integrates
      to 1 under the masked dμ weights. This makes the divergence comparable across x
      even if the peel removes a small amount of mass near the endpoints.
    * The integral is approximated via the supplied weights_mu on the discrete grid.
    * If either P or Q is extremely spiky or nearly zero where the other has support,
      D_KL may still be large even with the peel in place.
    * Units are nats (natural logarithm).

    See Also
    --------
    js_divergence_cols_safe : Safe JS divergence (and directional KLs) with the same masking scheme.
    """

    # 1) mask out the endpoint belt
    mask = (np.abs(xi) <= 1.0 - peel)

    wm = weights_mu[mask]
    Pm = np.clip(P[mask, :], eps, None)
    Qm = np.clip(Q[mask, :], eps, None)

    # 2) re-normalize each column under the masked dμ weights
    ZP = np.einsum('iy,i->y', Pm, wm)
    ZQ = np.einsum('iy,i->y', Qm, wm)
    Pm /= (ZP + eps)
    Qm /= (ZQ + eps)

    # 3) KL under masked weights
    return np.sum(Pm * (np.log(Pm) - np.log(Qm)) * wm[:, None], axis=0)


def js_divergence_cols_safe(P, Q, weights_mu, xi, peel=1e-3, eps=1e-6):
    """
    Column-wise Jensen–Shannon divergence under dμ with endpoint peel and masked re-normalization.

    This is a symmetric, smoothed divergence that remains finite even when supports
    don’t perfectly match (bounded by ln 2 ≈ 0.693 nats). Internally it calls the same
    safe KL routine with the peel mask and masked re-normalization.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Column-stacked densities p(t|x_j) w.r.t. dμ (e.g., complex model heat matrix).
    Q : np.ndarray, shape (NY, Nx)
        Same shape/meaning as `P` (e.g., real model heat matrix).
    weights_mu : np.ndarray, shape (NY,)
        Chebyshev-measure quadrature weights on the shared vertical grid.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the vertical grid, `xi = y_to_xi(y_grid)`.
    peel : float, optional (default: 1e-3)
        Endpoint mask thickness in ξ; see `kl_divergence_cols_safe`.
    eps : float, optional (default: 1e-6)
        Numerical floor for stability; see `kl_divergence_cols_safe`.

    Returns
    -------
    JS : np.ndarray, shape (Nx,)
        Column-wise Jensen–Shannon divergence in nats, computed under dμ on the masked grid.
        Bounded in [0, ln 2].
    KL_PQ : np.ndarray, shape (Nx,)
        Column-wise D_KL(P || Q) (safe) for reference/diagnostics.
    KL_QP : np.ndarray, shape (Nx,)
        Column-wise D_KL(Q || P) (safe) for reference/diagnostics.

    Notes
    -----
    * We form M = 0.5 (P + Q) and compute JS(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M),
      with each KL computed via kl_divergence_cols_safe so that the same peel and
      masked re-normalization apply consistently.
    * Units are nats. The theoretical upper bound ln 2 is useful as a sanity check.

    See Also
    --------
    kl_divergence_cols_safe : Directional KL with the same masking/normalization.
    """

    KL_PQ = kl_divergence_cols_safe(P, Q, weights_mu, xi, peel=peel, eps=eps)
    KL_QP = kl_divergence_cols_safe(Q, P, weights_mu, xi, peel=peel, eps=eps)

    # JS(P,Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M), M = 0.5(P+Q)
    # Do it safely too (peel + renorm internally via the helper)
    M = 0.5 * (P + Q)
    KL_PM = kl_divergence_cols_safe(P, M, weights_mu, xi, peel=peel, eps=eps)
    KL_QM = kl_divergence_cols_safe(Q, M, weights_mu, xi, peel=peel, eps=eps)
    JS = 0.5 * (KL_PM + KL_QM)
    return JS, KL_PQ, KL_QP


# ------------------------------------
# Plotting utilities
# ------------------------------------
def plot_training_curves(history: Dict[str, Sequence[float]], tag: str) -> None:
    """
    Save a training-curve figure (loss + NLL traces).

    Parameters
    ----------
    history : dict
        Contains 'train_loss', 'train_nll', 'val_nll'.
    tag : str
        Label appended to filename (e.g., 'complex' or 'real').
    """
    fig, ax = make_fig((8,5), title=f"Training progress ({tag})", xlabel="Epoch", ylabel="Loss / NLL")
    ax.plot(history["train_loss"], 
            label="Train loss (NLL+Reg)", 
            color=PALETTE["blue"])
    ax.plot(history["train_nll"],  
            label="Train NLL",          
            color=PALETTE["green"])
    ax.plot(history["val_nll"],    
            label="Val NLL",            
            color=PALETTE["orange"])
    best_epoch = int(np.argmin(history["val_nll"]))
    best_val = history["val_nll"][best_epoch]
    ax.scatter([best_epoch], 
               [best_val], 
               color=PALETTE["red"], 
               zorder=5)
    ax.annotate(f"Best val NLL: {best_val:.3f} @ epoch {best_epoch+1}",
                xy=(best_epoch, best_val),
                xytext=(best_epoch+2, best_val+0.05),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
                fontsize=8.0, 
                color=PALETTE["red"])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, f"train_curves_{tag}.png"), fig)


def plot_heatmaps_side_by_side(y_grid: tf.Tensor,
                               x_grid: np.ndarray,
                               heat_complex: np.ndarray,
                               heat_real: np.ndarray) -> None:
    """
    Plot side-by-side heatmaps of p(t|x) for complex vs real models + save diff map.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        y-grid for the vertical axis.
    x_grid : np.ndarray, shape (Nx,)
        Shared x-grid across both heatmaps.
    heat_complex, heat_real : np.ndarray, shape (NY, Nx)
        Column-stacked densities (w.r.t. dμ) from both models.
    """
    y_np = y_grid.numpy()
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')

    vmax = np.quantile(np.concatenate([heat_complex.ravel(), heat_real.ravel()]), 0.995)
    vmin = 0.0

    # Side-by-side heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(6.64, 2.5), sharey=True)
    for ax in axes: prettify_axes(ax)
    hm0 = axes[0].contourf(Xg, Yg, heat_complex, 
                           levels=60, 
                           cmap="viridis", 
                           vmin=vmin, 
                           vmax=vmax)
    axes[0].set_title("(a) Complex coefficients: $p(t\\mid x)$ (dμ)")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("t")
    cb0 = fig.colorbar(hm0, ax=axes[0], pad=0.015)
    cb0.set_label("density (dμ)")

    hm1 = axes[1].contourf(Xg, Yg, heat_real, 
                           levels=60, 
                           cmap="viridis", 
                           vmin=vmin, 
                           vmax=vmax)
    axes[1].set_title("(b) Real coefficients: $p(t\\mid x)$ (dμ)")
    axes[1].set_xlabel("x")
    cb1 = fig.colorbar(hm1, ax=axes[1], pad=0.015)
    cb1.set_label("density (dμ)")

    savefig(os.path.join(OUT_DIR, "heat_side_by_side.png"), fig)

    # Difference map (complex − real)
    diff = heat_complex - heat_real
    vmax_diff = np.max(np.abs(diff)) * 0.98
    fig, ax = make_fig((9,4.8), 
                       title="Difference map: complex − real (dμ)", 
                       xlabel="x", 
                       ylabel="t")
    hm = ax.contourf(Xg, 
                     Yg, 
                     diff, 
                     levels=60, 
                     cmap="coolwarm", 
                     vmin=-vmax_diff, 
                     vmax=vmax_diff)
    cb = fig.colorbar(hm, ax=ax, pad=0.015); cb.set_label("Δ density (dμ)")
    savefig(os.path.join(OUT_DIR, "heat_difference.png"), fig)


def plot_divergence_curves(x_grid: np.ndarray,
                           heat_complex: np.ndarray,
                           heat_real: np.ndarray,
                           weights_mu: np.ndarray,
                           xi: np.ndarray,
                           peel: float = PEEL,
                           eps: float = KL_EPS) -> None:

    """
    Compute and plot safe divergence diagnostics across x (KL in both directions and JS),
    using a peeled belt near |ξ|=1 and masked re-normalization under dμ.

    The figure is saved to OUT_DIR/divergence_curves.png and basic summary stats
    (min/median/max) are printed to stdout. Curves are in nats. A dashed horizontal
    line at ln(2) is drawn as the theoretical upper bound for JS.

    Parameters
    ----------
    x_grid : np.ndarray, shape (Nx,)
        The x locations corresponding to the columns of the heat matrices.
    heat_complex : np.ndarray, shape (NY, Nx)
        Column-stacked densities p(t|x) w.r.t. dμ for the complex-coefficient model.
    heat_real : np.ndarray, shape (NY, Nx)
        Column-stacked densities p(t|x) w.r.t. dμ for the real-coefficient model.
    weights_mu : np.ndarray, shape (NY,)
        Chebyshev-measure quadrature weights matching the vertical grid of the heatmaps.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the vertical grid (from y_to_xi(y_grid)), used to
        construct the endpoint mask |xi| <= 1 - peel.
    peel : float, optional (default: PEEL)
        Endpoint belt thickness excluded from the integral (stability vs. bias trade-off).
    eps : float, optional (default: KL_EPS)
        Numerical floor used inside the divergence computations.

    Returns
    -------
    None
        The function has side effects only: prints summary stats and writes a PNG.
    """

    # Compute JS + directional KLs (column-wise)
    js, kl_c_r, kl_r_c = js_divergence_cols_safe(
        heat_complex, heat_real, weights_mu, xi, peel=peel, eps=eps
    )

    # Quick sanity log
    ln2 = np.log(2.0)
    print(f"[Divergences | peel={peel}, eps={eps}]")
    print("  KL(complex||real): min/med/max =",
          float(np.min(kl_c_r)), float(np.median(kl_c_r)), float(np.max(kl_c_r)))
    print("  KL(real||complex): min/med/max =",
          float(np.min(kl_r_c)), float(np.median(kl_r_c)), float(np.max(kl_r_c)))
    print("  JS: min/med/max =",
          float(np.min(js)), float(np.median(js)), float(np.max(js)),
          f"(theoretical upper bound: ln2 ≈ {ln2:.3f})")

    # Plot
    fig, ax = make_fig((9,4.5),
        title=f"Divergence diagnostics across x (Chebyshev measure; peel={peel}, eps={eps})",
        xlabel="x", 
        ylabel="divergence (nats)"
        )
    ax.plot(x_grid, 
            kl_c_r, 
            label="KL(complex || real)", 
            color=PALETTE["blue"])
    ax.plot(x_grid, 
            kl_r_c, 
            label="KL(real || complex)", 
            color=PALETTE["orange"])
    ax.plot(x_grid, 
            js,      
            label="JS(complex, real)",  
            color=PALETTE["green"])
    ax.axhline(np.log(2.0), 
               linestyle="--", 
               linewidth=1.0, 
               color="#666666", 
               alpha=0.7,
               label="JS upper bound (ln 2)")
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, "divergence_curves.png"), fig)


# ===== 5x2 grid of PDF slices (10 x-positions) =====
def plot_pdf_slices(y_grid: tf.Tensor,
                    x_grid: np.ndarray,
                    heat_complex: np.ndarray,
                    heat_real: np.ndarray,
                    n_rows: int = 5,
                    n_cols: int = 2) -> None:
    """
    Draw a 5×2 grid of PDF slices at evenly spaced x-locations (10 total panels).

    Each subplot overlays complex vs real PDFs p(t|x_j) evaluated on the y-grid,
    with a unified y-limit across panels for fair comparison. All densities are
    with respect to the Chebyshev measure dμ.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        y-grid (vertical axis).
    x_grid : np.ndarray, shape (Nx,)
        Shared x-grid; 8 evenly spaced indices are selected.
    heat_complex, heat_real : np.ndarray, shape (NY, Nx)
        Column-stacked densities from both models.
    n_rows, n_cols : int
        Grid layout for the PDF slice figure.
    """
    ny, nx = heat_complex.shape
    assert heat_real.shape == (ny, nx), "heat_real shape must match heat_complex"

    y_np = y_grid.numpy()
    n_panels = n_rows * n_cols
    xs_idx = np.linspace(0, nx - 1, n_panels, dtype=int)

    # Determine a common ymax across panels for consistent scaling
    ymax = 0.0
    for j in xs_idx:
        ymax = max(ymax,
                   float(np.max(heat_complex[:, j])),
                   float(np.max(heat_real[:, j])))
    ymax = ymax * 1.05 if ymax > 0 else 1.0

    fig, axes = plt.subplots(n_rows, 
                             n_cols, 
                             figsize=(6.22, 5.4), 
                             sharex=True, 
                             sharey=True)
    axes = axes.ravel()

    for ax, j in zip(axes, xs_idx):
        prettify_axes(ax)
        ax.plot(y_np, 
                heat_complex[:, j], 
                label="complex", 
                color=PALETTE["blue"])
        ax.plot(y_np, 
                heat_real[:, j],    
                label="real",    
                color=PALETTE["orange"])
        ax.fill_between(y_np, 
                        heat_complex[:, j], 
                        alpha=0.10, 
                        color=PALETTE["blue"])
        ax.fill_between(y_np, 
                        heat_real[:, j],    
                        alpha=0.10, 
                        color=PALETTE["orange"])
        ax.set_title(f"x = {x_grid[j]:.3f}")
        ax.set_ylim(0.0, ymax)

    # Axis labels on outer edges only
    for r in range(n_rows):
        axes[r*n_cols].set_ylabel("density (dμ)")
    for c in range(n_cols):
        axes[(n_rows-1)*n_cols + c].set_xlabel("t")

    # Shared legend placed in the first subplot
    axes[0].legend(loc="upper right", fontsize=8.0)

    fig.suptitle("PDF slices (complex vs real) at 10 x-locations — analytic normalization (dμ)",
                 x=0.06, y=0.97, ha="left", fontsize=9.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(os.path.join(OUT_DIR, "pdf_slices_compare_grid_5x2.png"), fig)

# ------------------------------------
# Optional data overview plots
# ------------------------------------
def plot_data_overview(X_all: tf.Tensor, y_all: tf.Tensor) -> None:
    """
    Save two quick scatter plots that illustrate the simulated dataset:

    - (t → x) forward mapping: t on x-axis, resulting x on y-axis.
    - (x → t) inverse view: x on x-axis, t on y-axis.

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        Observed x values.
    y_all : tf.Tensor, shape (N,)
        True t values.
    """
    X_all_np = X_all.numpy().reshape(-1)
    y_all_np = y_all.numpy().reshape(-1)

    # t vs x (forward)
    fig, ax = make_fig((7, 5), 
                       title="Generated data — forward mapping", 
                       xlabel="t (true)", 
                       ylabel="x (observed)")
    ax.scatter(y_all_np, 
               X_all_np, 
               s=6, 
               alpha=0.35, 
               color=PALETTE["blue"], 
               edgecolor="none")
    ax.set_title("Generated data — forward mapping\n$x = t + 0.3\\sin(2\\pi t) + \\varepsilon$", loc="left", pad=10)
    savefig(os.path.join(OUT_DIR, "data_t_vs_x.png"), fig)

    # x vs t (inverse)
    fig, ax = make_fig((7, 5), 
                       title="Inverse view — target vs observation", 
                       xlabel="x (observed)", 
                       ylabel="t (true)")
    ax.scatter(X_all_np, 
               y_all_np, 
               s=6, 
               alpha=0.35, 
               color=PALETTE["orange"], 
               edgecolor="none")
    savefig(os.path.join(OUT_DIR, "data_x_vs_t.png"), fig)

# ------------------------------------
# Main
# ------------------------------------
def main():
    """
    Orchestrate the complex-vs-real SNN comparison with analytic normalization.

    Steps
    -----
    1) Seed RNGs and set plotting style.
    2) Build the y-grid, Chebyshev-1 measure weights, and basis on the grid.
    3) Generate the synthetic inverse problem dataset and split into train/val.
    4) Train a COMPLEX-coefficient model; compute and save its heat matrix.
    5) Train a REAL-coefficient model; compute and save its heat matrix.
    6) Plot side-by-side heatmaps, a difference map, divergence curves, and
       a 5×2 grid of PDF slices; also save individual heatmaps.

    Outputs
    -------
    PNG figures and NPY arrays saved under OUT_DIR.
    """
    set_seeds(SEED)
    set_plot_style()

    # Grids and basis
    y_grid, trap_w_dt = build_grids(a=A, b=B, ny=NY, dtype=DTYPE)
    mu_w = chebyshev_measure_weights(y_grid, trap_w_dt, a=A, b=B, dtype=DTYPE)  # for KL/JS only
    Phi_grid, Phi_grid_c = build_basis_on_grid(y_grid, K_order=K, dtype=DTYPE, cdtype=CDTYPE, a=A, b=B)
    
    # Chebyshev coordinates for peel mask
    xi_np = y_to_xi(y_grid).numpy()

    # Data
    X_all, y_all = make_inverse_dataset(N=N_TOTAL, t_min=T_MIN, t_max=T_MAX, a=A, b=B)
    X_train, y_train, X_val, y_val, train_ds, val_ds = make_datasets(X_all, y_all, batch_train=BATCH_TRAIN, batch_val=BATCH_VAL, split=0.9)
    plot_data_overview(X_all, y_all)

    # X-grid for heatmaps (cover observed range)
    x_min, x_max = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
    nx = 201
    x_grid = np.linspace(x_min, x_max, nx, dtype=np.float32)

    # -------- Complex model --------
    print("\n=== Training COMPLEX-coefficients model (analytic Z) ===")
    set_seeds(SEED)
    net_c = build_model(K_order=K, d_in=1, coeff_type="complex")
    coeffs_fn_c = make_coeffs_fn("complex", K_order=K)
    hist_c = train_model(net_c, coeffs_fn_c, train_ds, val_ds, Phi_grid_c, trap_w_dt, epochs=EPOCHS, lr=LR)
    plot_training_curves(hist_c, tag="complex")
    print("Computing heat matrix (complex)...")
    heat_c = compute_heat_matrix(net_c, coeffs_fn_c, x_grid, Phi_grid_c, trap_w_dt, batch_size=64)
    np.save(os.path.join(OUT_DIR, "heat_complex.npy"), heat_c)

    # -------- Real model --------
    print("\n=== Training REAL-coefficients model (analytic Z) ===")
    tf.keras.backend.clear_session()
    set_seeds(SEED)
    net_r = build_model(K_order=K, d_in=1, coeff_type="real")
    coeffs_fn_r = make_coeffs_fn("real", K_order=K)
    hist_r = train_model(net_r, coeffs_fn_r, train_ds, val_ds, Phi_grid_c, trap_w_dt, epochs=EPOCHS, lr=LR)
    plot_training_curves(hist_r, tag="real")
    print("Computing heat matrix (real)...")
    heat_r = compute_heat_matrix(net_r, coeffs_fn_r, x_grid, Phi_grid_c, trap_w_dt, batch_size=64)
    np.save(os.path.join(OUT_DIR, "heat_real.npy"), heat_r)

    # -------- Comparisons & plots --------
    print("\n=== Plotting heatmap comparisons ===")
    plot_heatmaps_side_by_side(y_grid, x_grid, heat_c, heat_r)

    # Divergences across x (Chebyshev measure weights)
    # plot_divergence_curves(x_grid, heat_c, heat_r, mu_w.numpy())
    plot_divergence_curves(x_grid, 
                           heat_c, 
                           heat_r, 
                           mu_w.numpy(), 
                           xi_np, 
                           peel=PEEL, 
                           eps=KL_EPS)

    # 5x2 grid of PDF slices
    plot_pdf_slices(y_grid, x_grid, heat_c, heat_r, n_rows=5, n_cols=2)

    # Save individual heatmaps too (uniform color scale)
    y_np = y_grid.numpy()
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')
    vmax = np.quantile(np.concatenate([heat_c.ravel(), heat_r.ravel()]), 0.995)

    fig, ax = make_fig((9,4.8), title="Complex coefficients heatmap (dμ)", xlabel="x", ylabel="t")
    hm = ax.contourf(Xg, Yg, heat_c, levels=60, cmap="viridis", vmin=0.0, vmax=vmax)
    cb = fig.colorbar(hm, ax=ax, pad=0.015); cb.set_label("density (dμ)")
    savefig(os.path.join(OUT_DIR, "heat_complex.png"), fig)

    fig, ax = make_fig((9,4.8), title="Real coefficients heatmap (dμ)", xlabel="x", ylabel="t")
    hm = ax.contourf(Xg, Yg, heat_r, levels=60, cmap="viridis", vmin=0.0, vmax=vmax)
    cb = fig.colorbar(hm, ax=ax, pad=0.015); cb.set_label("density (dμ)")
    savefig(os.path.join(OUT_DIR, "heat_real.png"), fig)

    print("\nDone. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()