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

'''
SNN — Reference Implementation - Compare SNN heat maps for complex Chebyshev coefficients 
across K in {10,15,20,25,30,35} (Analytic Z)
============================================================================

(Figures 7-8 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

*** Analytic Born normalization ***
 If {φ_k} is orthonormal w.r.t. the Chebyshev measure
   dμ(ξ) = w(ξ) dξ ,  w(ξ) = 1/sqrt(1-ξ^2),  ξ ∈ [-1,1],
 then for ψ_x(ξ) = Σ_k c_k(x) φ_k(ξ) we have
     ∫ |ψ_x(ξ)|^2 dμ(ξ) = Σ_k |c_k(x)|^2 = ||c(x)||_2^2 .
 Hence Z(x) = ||c(x)||^2 (exact), and
     p(ξ|x) = |ψ_x(ξ)|^2 / ||c(x)||^2   is normalized w.r.t. dμ.

 Consequences for the implementation:
 - Training NLL uses analytic Z(x)=||c||^2 (no quadrature).
 - Heat columns (densities over t) are normalized by ||c||^2 (not by a sum
   against grid weights). Their discrete integrals are computed with
   Chebyshev-measure-consistent weights when needed (e.g., JS divergence).
 - For any integration on the y-grid, we approximate ∫ g(ξ) dμ(ξ) using
   trapezoid in ξ times w(ξ) (see chebyshev_measure_weights()).
'''

import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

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
DTYPE = tf.float32        # primary real dtype for tensors (grids, inputs, etc.)
CDTYPE = tf.complex64     # complex dtype for Chebyshev coefficients and ψ

OUT_DIR = "snn_heat_compare_K_sweep"
os.makedirs(OUT_DIR, exist_ok=True)

# Output domain and Chebyshev setup
A, B = -2.0, 2.0          # y (a.k.a. t) domain; mapped to ξ∈[-1,1] via y_to_xi
NY = 401                  # number of y-grid points for plotting and quadrature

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
EARLY_STOP_PATIENCE = 20
EARLY_STOP_MIN_DELTA = 1e-4

# Sweep of K (number of Chebyshev basis functions minus 1)
K_LIST = [10, 15, 20, 25, 30, 35]
K_REF = 35  # reference for diffs/divergences

# --- Divergence safety knobs ---
PEEL   = 1e-3   # mask out |xi| > 1 - PEEL (removes endpoint belt)
KL_EPS = 1e-6   # numerical floor for division/logs and renormalization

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
K_COLORS = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"],
            PALETTE["red"], PALETTE["purple"], PALETTE["yellow"]]


def set_seeds(seed: int = SEED) -> None:
    """
    Set NumPy and TensorFlow RNG seeds for partial reproducibility.

    Parameters
    ----------
    seed : int
        Seed applied to both NumPy and TensorFlow.

    Notes
    -----
    Exact reproducibility may still vary across hardware/TF versions,
    but fixed seeds help stabilize runs and comparisons across K.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_plot_style() -> None:
    """
    Configure Matplotlib defaults for publication-style figures.

    Effects
    -------
    - White background, subtle grid, readable fonts.
    - Slightly thicker lines and markers for clarity when downscaled.
    - Increased DPI for crisp raster outputs.
    """
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "axes.edgecolor": "#333333",
        "axes.labelcolor": "#222222",
        "axes.titlelocation": "left",
        "axes.titlesize": 9.0,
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
        "lines.linewidth": 1.0,
        "lines.markersize": 5.5,
        "font.family": "DejaVu Sans",
    })


def prettify_axes(ax: plt.Axes) -> plt.Axes:
    """
    Apply a clean visual style to an axes object.

    Parameters
    ----------
    ax : matplotlib.axes.Axes

    Returns
    -------
    matplotlib.axes.Axes
        The same axes, with top/right spines hidden and darker ticks.
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#444444")
    ax.spines['bottom'].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax


def make_fig(figsize=(8, 5), title: Optional[str] = None,
             xlabel: Optional[str] = None, ylabel: Optional[str] = None):
    """
    Create a figure+axes with consistent styling and optional labels.

    Parameters
    ----------
    figsize : tuple(float, float)
        Figure size in inches.
    title : str or None
        Figure title (left aligned).
    xlabel, ylabel : str or None
        Axis labels.

    Returns
    -------
    fig : matplotlib.figure.Figure
    ax  : matplotlib.axes.Axes
    """
    fig, ax = plt.subplots(figsize=figsize)
    if title:
        ax.set_title(title, pad=10)
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    return fig, prettify_axes(ax)


def savefig(path: str, fig: Optional[plt.Figure] = None,
            dpi: Optional[int] = None, bbox_inches: str = "tight") -> None:
    """
    Save a Matplotlib figure and close it to free memory.

    Parameters
    ----------
    path : str
        Output file path with extension (e.g., .png).
    fig : Figure or None
        Figure to save; if None, uses the current figure.
    dpi : int or None
        Optional per-save DPI override.
    bbox_inches : {"tight","standard"}
        Tight bounding box reduces extra whitespace.
    """
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)

# ------------------------------------
# Grids & Chebyshev basis
# ------------------------------------
def build_grids(a: float = A, b: float = B, ny: int = NY, dtype=DTYPE):
    """
    Build a uniform plotting grid y∈[a,b] and plain trapezoid weights in dy.

    Parameters
    ----------
    a, b : float
        Interval endpoints for y (alias for t).
    ny : int
        Number of grid points (≥2).
    dtype : tf.DType
        Tensor dtype for the returned tensors.

    Returns
    -------
    y_grid : tf.Tensor, shape (ny,)
        Uniform grid from a to b (inclusive).
    trap_w_dy : tf.Tensor, shape (ny,)
        Trapezoid weights in dy (Lebesgue). **Not** used for normalization
        in this analytic-Z implementation; kept for diagnostics/plotting.

    Notes
    -----
    Analytic normalization uses ||c||² under Chebyshev measure; when we
    integrate w.r.t. dμ on the ξ-grid, we will construct measure-consistent
    weights via chebyshev_measure_weights.
    """
    y_grid = tf.linspace(tf.constant(a, dtype), tf.constant(b, dtype), ny)
    dy = (b - a) / (ny - 1)
    trap_w_dy = tf.ones([ny], dtype=dtype) * dy
    trap_w_dy = tf.tensor_scatter_nd_update(
        trap_w_dy,
        indices=tf.constant([[0], [ny - 1]], dtype=tf.int32),
        updates=tf.constant([0.5 * dy, 0.5 * dy], dtype=dtype)
    )
    return y_grid, trap_w_dy


def y_to_xi(y: tf.Tensor, a: float = A, b: float = B) -> tf.Tensor:
    """
    Affine map y∈[a,b] → ξ∈[-1,1].

    Returns
    -------
    tf.Tensor
        ξ = (2*(y-a)/(b-a)) - 1
    """
    return (2.0 * (y - a) / (b - a)) - 1.0


def chebyshev_basis_T(xi: tf.Tensor, K_order: int, dtype=DTYPE) -> tf.Tensor:
    """
    Evaluate Chebyshev polynomials of the first kind T_0..T_K at ξ.

    Parameters
    ----------
    xi : tf.Tensor
        Points (any shape) in [-1,1] where the basis is evaluated.
    K_order : int
        Maximum degree K (returns K+1 polynomials).
    dtype : tf.DType
        Real dtype of the outputs.

    Returns
    -------
    tf.Tensor, shape (..., K_order+1)
        Stack of T_k(ξ) along the last dimension.

    Notes
    -----
    Recurrence: T_0(ξ)=1, T_1(ξ)=ξ,
                T_{k+1}(ξ) = 2ξT_k(ξ) − T_{k−1}(ξ).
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


def cheb_kappa(K_order: int, dtype=DTYPE) -> tf.Tensor:
    """
    Orthonormalization constants for Chebyshev-1 basis under dμ(ξ)=dξ/√(1-ξ²).

    Returns
    -------
    tf.Tensor, shape (K_order+1,)
        kappa_0 = 1/√π;  kappa_k = √(2/π) for k≥1.
    """
    kappa = np.ones(K_order + 1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=dtype)


def build_basis_on_grid(y_grid: tf.Tensor, K_order: int, dtype=DTYPE,
                        cdtype=CDTYPE, a: float = A, b: float = B):
    """
    Build the scaled Chebyshev basis on the y-grid (real + complex views).

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform grid in y.
    K_order : int
        Chebyshev degree K (K+1 columns).
    dtype : tf.DType
        Real dtype of the real-valued basis.
    cdtype : tf.DType
        Complex dtype for a complex-cast copy.
    a, b : float
        Domain endpoints for y.

    Returns
    -------
    Phi_grid : tf.Tensor, shape (NY, K+1)
        Real basis matrix with columns Φ_k(y) = κ_k T_k(ξ(y)).
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex-cast of `Phi_grid`, used to multiply complex coefficients.
    """
    xi_grid = y_to_xi(y_grid, a=a, b=b)
    Phi_grid = chebyshev_basis_T(xi_grid, K_order=K_order, dtype=dtype) * cheb_kappa(K_order=K_order, dtype=dtype)
    Phi_grid_c = tf.cast(Phi_grid, cdtype)
    return Phi_grid, Phi_grid_c


def chebyshev_measure_weights(y_grid: tf.Tensor, a: float = A, b: float = B, dtype=DTYPE) -> tf.Tensor:
    """
    Construct quadrature weights approximating ∫ g(ξ) dμ(ξ) on the induced ξ-grid.

    Definitions
    -----------
    ξ = 2*(y-a)/(b-a) - 1  in [-1,1]
    dξ = 2/(b-a) dy
    dμ(ξ) = w(ξ) dξ,  w(ξ) = 1 / √(1-ξ²)

    Implementation
    --------------
    We approximate ∫ g(ξ) dμ(ξ) by:
        Σ_n g(ξ_n) * [ trapezoid_weight_in_ξ(n) * w(ξ_n) ].

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform y-grid defining an induced uniform ξ-grid.
    a, b : float
        y-domain endpoints (for the affine map).
    dtype : tf.DType

    Returns
    -------
    tf.Tensor, shape (NY,)
        Weights to be used when integrating columns of heat maps w.r.t. dμ.
    """
    xi = y_to_xi(y_grid, a=a, b=b)
    ny = int(xi.shape[0])
    dxi = 2.0 / float(ny - 1)
    # Trapezoid weights in ξ
    w_trap_xi = tf.ones([ny], dtype=dtype) * dxi
    w_trap_xi = tf.tensor_scatter_nd_update(
        w_trap_xi,
        indices=tf.constant([[0], [ny - 1]], dtype=tf.int32),
        updates=tf.constant([0.5 * dxi, 0.5 * dxi], dtype=dtype)
    )
    # Chebyshev weight w(ξ) = 1/√(1-ξ²) (guarded against roundoff)
    w_cheb = 1.0 / tf.sqrt(tf.clip_by_value(1.0 - xi * xi, 1e-12, 1.0))
    return w_trap_xi * w_cheb

# ------------------------------------
# Data
# ------------------------------------
def make_inverse_dataset(N: int = N_TOTAL,
                         t_min: float = T_MIN,
                         t_max: float = T_MAX,
                         a: float = A,
                         b: float = B):
    """
    Generate a synthetic inverse-problem dataset:

        x = t + 0.3 sin(2πt) + ε,
        t ~ Uniform[t_min, t_max],
        ε ~ Uniform[EPS_MIN, EPS_MAX].

    Parameters
    ----------
    N : int
        Number of samples to generate.
    t_min, t_max : float
        Range for latent t.
    a, b : float
        Clip bounds for t to avoid edge singularities in ξ mapping.

    Returns
    -------
    X : tf.Tensor, shape (N,1)
        Observed x values.
    t_flat : tf.Tensor, shape (N,)
        True latent t values (clipped to (a,b) for numerical safety).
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
    Split full dataset into train/validation tensors and tf.data pipelines.

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        All observed x values.
    y_all : tf.Tensor, shape (N,)
        All latent t targets.
    batch_train, batch_val : int
        Batch sizes for train/val datasets.
    split : float
        Fraction for training set (e.g., 0.9 means 90% train, 10% val).

    Returns
    -------
    (X_train, y_train, X_val, y_val, train_ds, val_ds)
        Train/val tensors and corresponding datasets.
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
# Complex SNN model: build + coeffs
# ------------------------------------
def build_model_complex(K_order: int, d_in: int = 1) -> tf.keras.Model:
    """
    Build an MLP that maps x → Chebyshev coefficients c_k(x) (complex-valued).

    Parameters
    ----------
    K_order : int
        Chebyshev degree K (produces K+1 coefficients).
    d_in : int
        Input dimensionality (1 for scalar x).

    Returns
    -------
    tf.keras.Model
        Sequential model with three GELU hidden layers and linear output of
        size 2*(K+1) (concatenated Re and Im parts).
    """
    units = 2 * (K_order + 1)  # (Re, Im)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d_in,)),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(units, activation=None)
    ])


def make_coeffs_fn_complex(K_order: int) -> Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor]:
    """
    Factory returning a function that extracts complex coefficients from a network.

    Parameters
    ----------
    K_order : int
        Chebyshev degree K.

    Returns
    -------
    Callable
        A function (net, x_batch, training=False) → complex tensor of shape [B, K+1].
        The first K+1 outputs are interpreted as Re{c_k}, the remaining K+1 as Im{c_k}.
    """
    def coeffs_fn(net, x_batch, training=False):
        raw = net(x_batch, training=training)  # [B, 2*(K+1)]
        c_real = raw[..., :K_order + 1]
        c_imag = raw[..., K_order + 1:]
        return tf.complex(c_real, c_imag)
    return coeffs_fn

# ------------------------------------
# Core SNN ops (analytic normalization)
# ------------------------------------
def psi_on_grid_from_coeffs(c_complex: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate ψ_x(y) across the y-grid for a batch of inputs.

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B, K+1), complex
        Complex Chebyshev coefficients for each batch element.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex basis matrix on the y-grid.

    Returns
    -------
    tf.Tensor, shape (B, NY), complex
        ψ values for each batch element across y-grid.
    """
    return tf.einsum('bk,nk->bn', c_complex, Phi_grid_c)


def coeff_norm_sq(c_complex: tf.Tensor) -> tf.Tensor:
    """
    Analytic Born normalization under Chebyshev measure:

        Z(x) = ||c(x)||² = Σ_k |c_k(x)|².

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B, K+1), complex

    Returns
    -------
    tf.Tensor, shape (B,), real
        Squared ℓ2-norm per batch element (exact normalization).
    """
    return tf.reduce_sum(tf.math.real(c_complex * tf.math.conj(c_complex)), axis=-1)  # [B]

# ------------------------------------
# Optimizer warm-up to avoid tf.function var-creation error
# ------------------------------------
def warmup_optimizer(optimizer: tf.keras.optimizers.Optimizer, model: tf.keras.Model) -> None:
    """
    Pre-build model variables and optimizer slot variables to avoid graph-time creation.

    Steps
    -----
    1) Run a dummy forward pass to create model variables.
    2) Apply a zero-gradient update to create optimizer slots.

    Parameters
    ----------
    optimizer : tf.keras.optimizers.Optimizer
    model : tf.keras.Model
    """
    _ = model(tf.zeros((1, 1), dtype=DTYPE))  # build model vars
    zero_grads = [tf.zeros_like(v) for v in model.trainable_variables]
    optimizer.apply_gradients(zip(zero_grads, model.trainable_variables))

# ------------------------------------
# Train/eval step factories per K
# ------------------------------------
def make_train_eval_steps(K_order: int):
    """
    Create @tf.function-compiled training and evaluation steps bound to a given K.

    Parameters
    ----------
    K_order : int
        Chebyshev degree K associated with this training run.

    Returns
    -------
    train_step : Callable
        Performs one optimization step and returns (loss, nll).
    eval_step : Callable
        Computes validation NLL for a batch without updating weights.

    Notes
    -----
    Both steps implement the analytic normalization p(t|x) ∝ |ψ|² / ||c||².
    """
    @tf.function
    def train_step(net: tf.keras.Model,
                   coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
                   xb: tf.Tensor,
                   yb: tf.Tensor,
                   Phi_grid_c: tf.Tensor,
                   trap_w_mu_unused: tf.Tensor,   # kept for interface; not used in analytic normalization
                   optimizer: tf.keras.optimizers.Optimizer,
                   reg_coeff: float = REG_COEFF):
        """
        One training step minimizing NLL with analytic Z(x)=||c||² plus L2 regularization.

        Returns
        -------
        loss : tf.Tensor (scalar)
        nll  : tf.Tensor (scalar)
        """
        with tf.GradientTape() as tape:
            c_complex = coeffs_fn(net, xb, training=True)   # [B, K+1]

            # Likelihood numerator: |ψ(yb)|^2 using basis at observed yb
            xi = y_to_xi(yb)
            Phi_obs = chebyshev_basis_T(xi, K_order=K_order, dtype=DTYPE) * cheb_kappa(K_order=K_order, dtype=DTYPE)
            psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)
            num = tf.math.real(psi_obs * tf.math.conj(psi_obs))  # [B]

            # Analytic normalization Z(x) = ||c||^2 (exact under dμ)
            Z = coeff_norm_sq(c_complex) + 1e-12
            p = num / Z

            nll = -tf.reduce_mean(tf.math.log(p + 1e-12))

            # Quadratic regularization on coefficients to discourage energy blow-up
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
                  trap_w_mu_unused: tf.Tensor):
        """
        Validation step computing NLL with analytic normalization (no weight updates).
        """
        c_complex = coeffs_fn(net, xb, training=False)
        xi = y_to_xi(yb)
        Phi_obs = chebyshev_basis_T(xi, K_order=K_order, dtype=DTYPE) * cheb_kappa(K_order=K_order, dtype=DTYPE)
        psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)
        num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
        Z = coeff_norm_sq(c_complex) + 1e-12
        p = num / Z
        nll = -tf.reduce_mean(tf.math.log(p + 1e-12))
        return nll

    return train_step, eval_step

# ------------------------------------
# Training loop with early stopping
# ------------------------------------
def train_model(net: tf.keras.Model,
                coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
                train_ds: tf.data.Dataset,
                val_ds: tf.data.Dataset,
                Phi_grid_c: tf.Tensor,
                trap_w_mu: tf.Tensor,
                train_step_fn,
                eval_step_fn,
                epochs: int = EPOCHS,
                lr: float = LR) -> Dict[str, Sequence[float]]:
    """
    Train a model with analytic normalization and early stopping on val NLL.

    Parameters
    ----------
    net : tf.keras.Model
        Network mapping x → raw parameters interpreted by `coeffs_fn`.
    coeffs_fn : Callable
        Converts network outputs into complex coefficients of shape [B, K+1].
    train_ds, val_ds : tf.data.Dataset
        Datasets yielding (xb, yb) mini-batches.
    Phi_grid_c : tf.Tensor
        Complex basis on the y-grid (not directly used in training step, but
        kept for extensibility/signature consistency).
    trap_w_mu : tf.Tensor
        Measure-consistent weights (not used inside the step; kept for API).
    train_step_fn, eval_step_fn : Callable
        Functions returned by `make_train_eval_steps(K)` bound to the degree K.
    epochs : int
        Maximum number of epochs.
    lr : float
        Learning rate for Adam.

    Returns
    -------
    history : Dict[str, Sequence[float]]
        Keys: 'train_loss', 'train_nll', 'val_nll' (per epoch).

    Notes
    -----
    - Uses optimizer warm-up to avoid tf.function variable-creation errors.
    - Early stopping stops training when val NLL fails to improve by
      EARLY_STOP_MIN_DELTA for EARLY_STOP_PATIENCE epochs.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    warmup_optimizer(optimizer, net)

    history = {"train_loss": [], "train_nll": [], "val_nll": []}
    best_val = np.inf
    patience = 0

    t0 = time()
    for epoch in range(1, epochs + 1):
        train_losses, train_nlls = [], []
        for xb, yb in train_ds:
            loss, nll = train_step_fn(net, coeffs_fn, xb, yb, Phi_grid_c, trap_w_mu, optimizer)
            train_losses.append(loss); train_nlls.append(nll)
        tr_loss = tf.reduce_mean(train_losses); tr_nll = tf.reduce_mean(train_nlls)

        val_nlls = []
        for xb, yb in val_ds:
            vnll = eval_step_fn(net, coeffs_fn, xb, yb, Phi_grid_c, trap_w_mu)
            val_nlls.append(vnll)
        va_nll = tf.reduce_mean(val_nlls)

        history["train_loss"].append(float(tr_loss.numpy()))
        history["train_nll"].append(float(tr_nll.numpy()))
        history["val_nll"].append(float(va_nll.numpy()))
        print(f"Epoch {epoch:02d} | train_loss={tr_loss:.4f}  train_nll={tr_nll:.4f}  val_nll={va_nll:.4f}")

        # Early stopping bookkeeping
        if best_val - va_nll.numpy() > EARLY_STOP_MIN_DELTA:
            best_val = va_nll.numpy()
            patience = 0
        else:
            patience += 1
            if patience >= EARLY_STOP_PATIENCE:
                print(f"Early stopping at epoch {epoch} (best val_nll={best_val:.4f}).")
                break

    print(f"Training finished in {(time() - t0):.1f}s (best val_nll={best_val:.4f})")
    return history

# ------------------------------------
# Heat matrix & diagnostics
# ------------------------------------
def compute_heat_matrix(net: tf.keras.Model,
                        coeffs_fn: Callable[[tf.keras.Model, tf.Tensor, bool], tf.Tensor],
                        x_grid: np.ndarray,
                        Phi_grid_c: tf.Tensor,
                        trap_w_mu_unused: tf.Tensor,
                        batch_size: int = 64) -> np.ndarray:
    """
    Compute heat matrix H[y_i, x_j] = p(y_i | x_j) with analytic normalization.

    For each x_j:
      1) Extract c(x_j) via coeffs_fn(net, x_j).
      2) Evaluate ψ_x(y) = Σ_k c_k Φ_k(y) across the y-grid.
      3) Form the density column p(·|x_j) = |ψ|² / ||c||² (exact under dμ).

    Parameters
    ----------
    net : tf.keras.Model
        Trained network.
    coeffs_fn : Callable
        Function mapping (net, x_batch) → complex coefficients (B, K+1).
    x_grid : np.ndarray, shape (Nx,)
        Grid of x values at which to evaluate the conditional PDFs.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex basis on the y-grid.
    trap_w_mu_unused : tf.Tensor
        Unused (kept for API compatibility).
    batch_size : int
        Size of x batches for evaluation (controls memory usage).

    Returns
    -------
    heat : np.ndarray, shape (NY, Nx)
        Column-stacked PDFs p(t|x_j) for each x_j (w.r.t. Chebyshev measure).
    """
    ny = Phi_grid_c.shape[0]
    heat = np.zeros((ny, len(x_grid)), dtype=np.float32)
    for i in range(0, len(x_grid), batch_size):
        batch = x_grid[i:i+batch_size].reshape(-1, 1).astype(np.float32)
        batch_tf = tf.convert_to_tensor(batch, dtype=DTYPE)
        c_batch = coeffs_fn(net, batch_tf, training=False)                 # [B,K+1]
        psi_batch = psi_on_grid_from_coeffs(c_batch, Phi_grid_c).numpy()   # [B,NY]
        dens_batch = np.real(psi_batch * np.conj(psi_batch))               # [B,NY]
        Zs = coeff_norm_sq(c_batch).numpy().reshape(-1, 1) + 1e-12         # [B,1]
        heat[:, i:i+batch.shape[0]] = (dens_batch / Zs).T
    return heat


def kl_divergence_cols_safe(P: np.ndarray,
                            Q: np.ndarray,
                            weights_mu: np.ndarray,
                            xi: np.ndarray,
                            peel: float = PEEL,
                            eps: float = KL_EPS) -> np.ndarray:
    """
    Column-wise KL(P || Q) under Chebyshev measure with endpoint peel and
    masked renormalization.

    Purpose
    -------
    The Chebyshev-1 measure dμ(ξ) = dξ / √(1-ξ²) has integrable singularities
    at ξ = ±1. When densities are sampled on a uniform y-grid and evaluated
    via ξ(y), finite-resolution/approximation effects can inject spurious mass
    near |ξ|≈1. This routine:
      1) Masks out a narrow endpoint belt |ξ| > 1 - peel.
      2) Renormalizes P and Q per column under the masked dμ-weights.
      3) Computes KL on the masked domain with those renormalized columns.

    Parameters
    ----------
    P, Q : (NY, Nx)
        Column-stacked densities w.r.t. dμ (e.g., your heat matrices).
    weights_mu : (NY,)
        Quadrature weights that approximate integration w.r.t. dμ on the
        vertical grid (from chebyshev_measure_weights).
    xi : (NY,)
        Chebyshev coordinates corresponding to the vertical grid: xi = y_to_xi(y_grid).
    peel : float
        Endpoint belt thickness to exclude (0 < peel << 1). Mask is |xi| <= 1 - peel.
    eps : float
        Numerical floor to avoid log(0)/division-by-zero and for renormalization.

    Returns
    -------
    kl : (Nx,)
        Column-wise KL(P || Q) on the masked domain, with per-column
        renormalization under the masked dμ-weights.
    """
    # 1) mask out the endpoint belt
    mask = (np.abs(xi) <= 1.0 - peel)

    wm = weights_mu[mask]                   # (Nmask,)
    Pm = np.clip(P[mask, :], eps, None)     # (Nmask, Nx)
    Qm = np.clip(Q[mask, :], eps, None)     # (Nmask, Nx)

    # 2) re-normalize each column under masked dμ weights
    ZP = np.einsum('iy,i->y', Pm, wm)      # (Nx,)
    ZQ = np.einsum('iy,i->y', Qm, wm)      # (Nx,)
    Pm = Pm / (ZP + eps)
    Qm = Qm / (ZQ + eps)

    # 3) KL under masked weights
    return np.sum(Pm * (np.log(Pm) - np.log(Qm)) * wm[:, None], axis=0)


def js_divergence_cols_safe(P: np.ndarray,
                            Q: np.ndarray,
                            weights_mu: np.ndarray,
                            xi: np.ndarray,
                            peel: float = PEEL,
                            eps: float = KL_EPS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Column-wise Jensen–Shannon divergence (and its two directional KL parts)
    under Chebyshev measure with endpoint peel and masked renormalization.

    Parameters
    ----------
    P, Q : (NY, Nx)
        Column-stacked densities w.r.t. dμ (same grid and measure).
    weights_mu : (NY,)
        dμ quadrature weights along the vertical axis.
    xi : (NY,)
        Chebyshev coordinates for the vertical grid (xi = y_to_xi(y_grid)).
    peel : float
        Endpoint belt thickness: mask is |xi| <= 1 - peel.
    eps : float
        Numerical floor.

    Returns
    -------
    JS : (Nx,)
        Column-wise Jensen–Shannon divergence.
    KL_PQ : (Nx,)
        Column-wise KL(P || Q) (safe).
    KL_QP : (Nx,)
        Column-wise KL(Q || P) (safe).

    Notes
    -----
    Uses the same peel+renorm strategy for the intermediate mixture M=0.5(P+Q).
    """
    KL_PQ = kl_divergence_cols_safe(P, Q, weights_mu, xi, peel=peel, eps=eps)
    KL_QP = kl_divergence_cols_safe(Q, P, weights_mu, xi, peel=peel, eps=eps)

    # JS(P,Q) = 0.5 KL(P||M) + 0.5 KL(Q||M),  M = 0.5(P+Q)
    M = 0.5 * (P + Q)
    KL_PM = kl_divergence_cols_safe(P, M, weights_mu, xi, peel=peel, eps=eps)
    KL_QM = kl_divergence_cols_safe(Q, M, weights_mu, xi, peel=peel, eps=eps)
    JS = 0.5 * (KL_PM + KL_QM)
    return JS, KL_PQ, KL_QP


# ------------------------------------
# Plotting utilities for the sweep
# ------------------------------------
def plot_training_curves(history: Dict[str, Sequence[float]], tag: str) -> None:
    """
    Plot and save training curves (loss, NLL) for a given K tag.

    Parameters
    ----------
    history : dict
        Contains 'train_loss', 'train_nll', 'val_nll' lists (per epoch).
    tag : str
        Label appended to the filename (typically K as a string).
    """
    fig, ax = make_fig((8, 5), 
                       title=f"Training progress (K={tag})", 
                       xlabel="Epoch", 
                       ylabel="Loss / NLL")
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
    ax.annotate(f"Best val NLL: {best_val:.3f} @ {best_epoch+1}",
                xy=(best_epoch, best_val), 
                xytext=(best_epoch+2, best_val+0.05),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.2),
                fontsize=8.0, 
                color=PALETTE["red"])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, f"train_curves_K{tag}.png"), fig)


def plot_heat_grid(y_grid: tf.Tensor,
                   x_grid: np.ndarray,
                   heat_dict: Dict[int, np.ndarray]) -> None:
    """
    Plot a 2×3 grid of heatmaps showing p(t|x) for each K, with a shared colorbar.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Vertical grid (t-axis).
    x_grid : np.ndarray, shape (Nx,)
        Horizontal grid (x-axis).
    heat_dict : Dict[int, np.ndarray]
        Maps K → heat matrix (NY × Nx).
    """
    # Uniform color scale across all Ks
    all_vals = np.concatenate([H.ravel() for H in heat_dict.values()])
    vmax = np.quantile(all_vals, 0.995)
    vmin = 0.0

    y_np = y_grid.numpy()
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')

    fig, axes = plt.subplots(2, 3, 
                             figsize=(5.54, 2.8), 
                             sharex=True, 
                             sharey=True)
    axes = axes.ravel()

    last_hm = None
    for idx, K in enumerate(sorted(heat_dict.keys())):
        ax = axes[idx]
        prettify_axes(ax)
        hm = ax.contourf(Xg, Yg, heat_dict[K], 
                         levels=60, 
                         cmap="viridis",
                         vmin=vmin, 
                         vmax=vmax)
        last_hm = hm
        ax.set_title(f"K = {K}")
        if idx % 3 == 0:
            ax.set_ylabel("t")
        if idx >= 3:
            ax.set_xlabel("x")

    fig.tight_layout(rect=[0, 0, 0.92, 1])
    cbar_ax = fig.add_axes([0.935, 0.15, 0.02, 0.7])
    cbar = fig.colorbar(last_hm, cax=cbar_ax)
    cbar.set_label("p(t | x)  (dμ)")

    fig.suptitle("Posterior density heat maps across K (complex coefficients; analytic normalization)",
                 x=0.06, y=1.02, ha="left", fontsize=9.0, fontweight="bold")
    savefig(os.path.join(OUT_DIR, "heat_grid_all_K.png"), fig)


def plot_diff_grid(y_grid: tf.Tensor,
                   x_grid: np.ndarray,
                   heat_dict: Dict[int, np.ndarray],
                   K_ref: int = K_REF) -> None:
    """
    Plot difference maps (K − K_ref) for all K≠K_ref in a 2×3 grid.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
    x_grid : np.ndarray, shape (Nx,)
    heat_dict : Dict[int, np.ndarray]
        K → heat matrix (NY × Nx).
    K_ref : int
        Reference K against which differences are computed.
    """
    y_np = y_grid.numpy()
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')
    ref = heat_dict[K_ref]
    Ks = [K for K in sorted(heat_dict.keys()) if K != K_ref]
    diffs = [heat_dict[K] - ref for K in Ks]
    vmax = 0.98 * np.max(np.abs(np.concatenate([D.ravel() for D in diffs])))

    rows = 2; cols = 3
    fig, axes = plt.subplots(rows, cols, 
                             figsize=(15, 8), 
                             sharex=True, 
                             sharey=True)
    axes = axes.ravel()
    hm = None
    for i in range(rows * cols):
        ax = axes[i]
        prettify_axes(ax)
        if i < len(Ks):
            K = Ks[i]
            diff = heat_dict[K] - ref
            hm = ax.contourf(Xg, Yg, diff, 
                             levels=60, 
                             cmap="coolwarm", 
                             vmin=-vmax, 
                             vmax=vmax)
            ax.set_title(f"(K={K}) − (K={K_ref})")
            if i % 3 == 0:
                ax.set_ylabel("t")
            if i >= 3:
                ax.set_xlabel("x")
        else:
            ax.axis("off")
    if hm is not None:
        cbar = fig.colorbar(hm, ax=[a for a in axes if a.has_data()], pad=0.02, fraction=0.04)
        cbar.set_label("Δ density (dμ)")
    fig.suptitle(f"Difference maps vs. K={K_ref}", 
                 x=0.06, y=1.02, ha="left", fontsize=15, fontweight="bold")
    fig.tight_layout()
    savefig(os.path.join(OUT_DIR, "heat_diff_vs_Kref.png"), fig)

def plot_js_curves_and_bars_safe(x_grid: np.ndarray,
                                 heat_dict: Dict[int, np.ndarray],
                                 weights_mu: np.ndarray,
                                 xi: np.ndarray,
                                 K_ref: int = K_REF,
                                 peel: float = PEEL,
                                 eps: float = KL_EPS) -> None:
    """
    Plot per-x JS divergence curves (K vs K_ref) and a bar chart of mean JS,
    using endpoint peeling and masked renormalization under dμ.

    Parameters
    ----------
    x_grid : (Nx,)
        X locations for the horizontal axis.
    heat_dict : Dict[int, (NY, Nx)]
        Map K → heat matrix (densities w.r.t. dμ).
    weights_mu : (NY,)
        Vertical-axis quadrature weights for dμ.
    xi : (NY,)
        Chebyshev coordinates of the vertical grid (xi = y_to_xi(y_grid)).
    K_ref : int
        Reference K for divergence comparisons.
    peel : float
        Endpoint belt thickness (mask |xi| > 1 - peel).
    eps : float
        Numerical floor for clipping and renormalization.

    Saves
    -----
    - js_divergence_vs_x.png
    - js_divergence_mean_bar.png
    """
    ref = heat_dict[K_ref]
    Ks_sorted = sorted(heat_dict.keys())

    # Curves
    fig, ax = make_fig(
        (10, 5.2),
        title=f"JS divergence vs x (safe; dμ, peel={peel}, eps={eps}) — vs K={K_ref}",
        xlabel="x", ylabel="JS (nats)"
    )
    mean_js = []
    for i, K in enumerate(Ks_sorted):
        if K == K_ref:
            continue
        JS, _, _ = js_divergence_cols_safe(heat_dict[K], ref, weights_mu, xi, peel=peel, eps=eps)
        ax.plot(x_grid, JS, 
                label=f"K={K}", 
                linewidth=1.8, 
                color=K_COLORS[i % len(K_COLORS)])
        mean_js.append((K, float(np.mean(JS))))
    ax.legend(ncol=3, loc="upper left")
    savefig(os.path.join(OUT_DIR, "js_divergence_vs_x.png"), fig)

    # Bar chart of mean JS across x
    Ks_bar = [k for k, _ in mean_js]
    means = [m for _, m in mean_js]
    fig, ax = make_fig(
        (8, 4.5),
        title=f"Mean JS divergence vs K (safe; vs K={K_ref}, dμ, peel={peel})",
        xlabel="K", ylabel="mean JS (nats)"
    )
    ax.bar([str(k) for k in Ks_bar],
           means,
           color=[K_COLORS[Ks_sorted.index(k) % len(K_COLORS)] for k in Ks_bar])
    savefig(os.path.join(OUT_DIR, "js_divergence_mean_bar.png"), fig)


def plot_pdf_slices_across_K(y_grid: tf.Tensor,
                             x_grid: np.ndarray,
                             heat_dict: Dict[int, np.ndarray],
                             n_slices: int = None,   # ignored (kept for API parity)
                             n_rows: int = 5,
                             n_cols: int = 2) -> None:
    """
    Plot a 5×2 grid (10 panels) of PDF slices over t at evenly spaced x positions.

    Each subplot overlays p(t|x_j) for all K in heat_dict at the same x_j,
    enabling a qualitative comparison of sharpness/multimodality across K.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Vertical y-grid (t-axis).
    x_grid : np.ndarray, shape (Nx,)
        Horizontal x-grid; indices chosen evenly across its span.
    heat_dict : Dict[int, np.ndarray]
        Map of K → heat matrix (NY × Nx).
    n_slices : int or None
        Unused placeholder (we always choose n_rows*n_cols slices).
    n_rows, n_cols : int
        Figure layout.
    """
    y_np = y_grid.numpy()
    nx = len(x_grid)
    Ks_sorted = sorted(heat_dict.keys())

    # Choose 10 evenly spaced x-locations
    n_panels = n_rows * n_cols
    xs_idx = np.linspace(0, nx - 1, n_panels, dtype=int)

    # Determine a common y-limit across panels for fair visual comparison
    ymax = 0.0
    for j in xs_idx:
        for K in Ks_sorted:
            ymax = max(ymax, float(np.max(heat_dict[K][:, j])))
    ymax = ymax * 1.05 if ymax > 0 else 1.0

    fig, axes = plt.subplots(n_rows, n_cols, 
                             figsize=(5.76, 5.7), 
                             sharex=True, 
                             sharey=True)
    axes = axes.ravel()

    for ax, j in zip(axes, xs_idx):
        prettify_axes(ax)
        for i, K in enumerate(Ks_sorted):
            ax.plot(y_np, heat_dict[K][:, j],
                    label=f"K={K}", 
                    linewidth=1.0,
                    color=K_COLORS[i % len(K_COLORS)])
        ax.set_title(f"x = {x_grid[j]:.3f}")
        ax.set_ylim(0.0, ymax)

    # Axis labels only on outer edges
    for r in range(n_rows):
        axes[r * n_cols].set_ylabel("density (dμ)")
    for c in range(n_cols):
        axes[(n_rows - 1) * n_cols + c].set_xlabel("t")

    # Single legend in the first subplot
    axes[0].legend(ncol=3, fontsize=6.5, loc="upper right")

    fig.suptitle("PDF slices across K at 10 x-locations (5×2 grid) — analytic normalization (dμ)",
                 x=0.06, y=0.97, ha="left", fontsize=9.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(os.path.join(OUT_DIR, "pdf_slices_all_K_grid_5x2.png"), fig)

# ------------------------------------
# Optional data overview plots
# ------------------------------------
def plot_data_overview(X_all: tf.Tensor, y_all: tf.Tensor) -> None:
    """
    Save two quick scatter plots illustrating the simulated dataset:

    1) Forward view (t → x): plots (t, x).
    2) Inverse view  (x → t): plots (x, t).

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        All observed x values.
    y_all : tf.Tensor, shape (N,)
        All latent t values.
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
    ax.scatter(X_all_np, y_all_np, 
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
    Run a sweep over Chebyshev degrees K and compare SNN heat maps.

    Workflow
    --------
    1) Seed RNGs and set plot style.
    2) Build a fixed y-grid and Chebyshev-measure weights (for diagnostics).
    3) Generate the synthetic inverse-problem dataset and split into train/val.
    4) For each K in K_LIST:
         - Build basis Φ(y) for that K.
         - Build model and coefficient extractor.
         - Compile per-K train/eval steps (analytic normalization).
         - Train with early stopping and save training curves.
         - Compute and save the heat matrix p(t|x) on a shared x-grid.
    5) Plot comparisons across K:
         - Grid of heatmaps (uniform color scale).
         - Difference maps vs. K_REF.
         - JS divergence curves and mean bars.
         - 5×2 grid of PDF slices at 10 x-locations.
    6) Save a text summary of best validation NLL per K.

    Outputs
    -------
    Figures (.png) and NPY arrays written to OUT_DIR.
    """
    set_seeds(SEED)
    set_plot_style()

    # Fixed y-grid (t-grid) and Chebyshev-measure weights (for integrals like JS)
    y_grid, _ = build_grids(a=A, b=B, ny=NY, dtype=DTYPE)
    trap_w_mu = chebyshev_measure_weights(y_grid, a=A, b=B, dtype=DTYPE)
    trap_w_mu_np = trap_w_mu.numpy()

    # Data
    X_all, y_all = make_inverse_dataset(N=N_TOTAL, t_min=T_MIN, t_max=T_MAX, a=A, b=B)
    X_train, y_train, X_val, y_val, train_ds, val_ds = make_datasets(X_all, y_all, batch_train=BATCH_TRAIN, batch_val=BATCH_VAL, split=0.9)
    plot_data_overview(X_all, y_all)

    # X-grid for heatmaps (cover observed range)
    x_min, x_max = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
    nx = 201
    x_grid = np.linspace(x_min, x_max, nx, dtype=np.float32)

    # Train/evaluate per K
    heat_by_K: Dict[int, np.ndarray] = {}
    valnll_by_K: Dict[int, float] = {}

    for idx, K_order in enumerate(K_LIST):
        print(f"\n=== Training COMPLEX-coefficients model (K={K_order}) — analytic normalization ===")
        tf.keras.backend.clear_session()
        set_seeds(SEED)

        # Basis on y-grid for this K
        _, Phi_grid_c = build_basis_on_grid(y_grid, K_order=K_order, dtype=DTYPE, cdtype=CDTYPE, a=A, b=B)

        # Model & coeffs
        net = build_model_complex(K_order=K_order, d_in=1)
        coeffs_fn = make_coeffs_fn_complex(K_order=K_order)

        # Per-K train/eval step functions (analytic Z)
        train_step_fn, eval_step_fn = make_train_eval_steps(K_order)

        # Train
        history = train_model(net, coeffs_fn, train_ds, val_ds, Phi_grid_c, trap_w_mu,
                              train_step_fn, eval_step_fn,
                              epochs=EPOCHS, lr=LR)

        # Save training curves and best val
        plot_training_curves(history, tag=str(K_order))
        best_val = min(history["val_nll"])
        valnll_by_K[K_order] = best_val

        # Heat matrix
        print(f"Computing heat matrix (K={K_order})...")
        heat = compute_heat_matrix(net, coeffs_fn, x_grid, Phi_grid_c, trap_w_mu, batch_size=64)
        heat_by_K[K_order] = heat
        np.save(os.path.join(OUT_DIR, f"heat_K{K_order}.npy"), heat)

    # --- Plots across K ---
    print("\n=== Plotting comparisons across K ===")
    plot_heat_grid(y_grid, x_grid, heat_by_K)
    plot_diff_grid(y_grid, x_grid, heat_by_K, K_ref=K_REF)

    # Prepare xi (Chebyshev coords for the vertical grid) for safe KL/JS
    xi_np = y_to_xi(y_grid, a=A, b=B).numpy()
    trap_w_mu_np = trap_w_mu_np  # already defined above in main

    # Safe (peeled) JS/KL across x
    plot_js_curves_and_bars_safe(
        x_grid, heat_by_K, trap_w_mu_np, xi_np,
        K_ref=K_REF, peel=PEEL, eps=KL_EPS
    )

    plot_pdf_slices_across_K(y_grid, x_grid, heat_by_K, n_slices=5)

    # Save a simple table of best val NLL per K
    Ks_sorted = sorted(valnll_by_K.keys())
    vals = [valnll_by_K[K] for K in Ks_sorted]
    with open(os.path.join(OUT_DIR, "val_nll_summary.txt"), "w") as f:
        for K, v in zip(Ks_sorted, vals):
            f.write(f"K={K:2d}  best_val_nll={v:.6f}\n")

    print("\nDone. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()