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
SNN — Reference Implementation - Multimodal Comparison with Analytic Normalization
====================================================================================

(Figure 3 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

This script trains one SNN per inverse problem (four total) and compares the learned
conditional densities p(t | x) across problems in a compact 2×4 figure:

Row 1 (four panels):   Problem scatter (x vs. t) with the noise-free forward curve.
Row 2 (four panels):   SNN heatmaps p(t | x) (w.r.t. Chebyshev measure dμ).

Key idea — Analytic normalization (Born rule under orthonormal basis)
---------------------------------------------------------------------
We expand the complex wavefunction ψ_x(ξ) = Σ_k c_k(x) φ_k(ξ) in a Chebyshev-based
orthonormal basis {φ_k} on ξ ∈ [-1,1] with respect to the Chebyshev measure dμ(ξ) =
w(ξ) dξ, where w(ξ) = 1/√(1-ξ²). Orthonormality yields:

    ∫ |ψ_x(ξ)|² dμ(ξ) = Σ_k |c_k(x)|² = ||c(x)||²  (exact).

Thus the normalization constant is analytic: Z(x) = ||c(x)||². The model density
with respect to dμ is:

    p(ξ | x) = |ψ_x(ξ)|² / ||c(x)||².

Benefits:
- No numeric quadrature is needed during training to get Z(x).
- Heatmap columns are already normalized by ||c||² (no per-column re-normalization).

Visualization notes
-------------------
When you look at the heatmap, each pixel’s location along the vertical axis is placed at 
an evenly spaced value of y (for example, (-2.00,-1.98,-1.96,...,2.00)). That makes 
the image easy to read because the axis ticks correspond to a uniform, physical coordinate y. 
However, the color we paint onto that pixel is not the ordinary density per unit y. 
Instead, we first convert that y position to a Chebyshev coordinate

ξ(y) = 2*(y - A)/(B - A) - 1∈ [-1,1]

and then evaluate the Chebyshev-measure density

p_μ(ξ|x) = |ψ_x(ξ)|^2 / ||c(x)||^2

at ξ=ξ(y). So the color encodes the value of p_μ(ξ(y)|x) (a density with respect to 
(dμ(ξ)=dξ/(sqrt(1-ξ^2)), while the pixel’s vertical position is still laid out uniformly in y.

Why do this? 
The model’s basis functions are orthonormal under the Chebyshev measure, which makes p_μ the 
natural object to compute and normalize (its integral under dμ is exactly 1 via |c(x)|^2). 
Plotting on a uniform y-grid keeps the axes intuitive and makes panels directly comparable to 
data or other y-based plots. But it also means:

* Colorbar meaning. The colorbar reflects p_μ (density per unit Chebyshev measure), not per unit y. 
  We label it “w.r.t. (dμ)” to avoid mixing it up with a standard Lebesgue dy density.

* Visual sampling. Because y-->ξ(y) is linear, we are just sampling the Chebyshev density at those 
  mapped points. The spacing of samples is uniform in y, not in ξ.

* Correct integration. If you want probabilities or divergences from the heatmap columns, use 
  Chebyshev-consistent weights: integrate over the ξ-grid (or over y but multiply each row by 
  w(ξ)=1/sqrt(1-ξ^2) and the Jacobian dξ/dy=2/(B-A). Numerically, that means a trapezoid 
  (or similar) rule in ξ times w(ξ).

* Converting to a y-density. If you truly need the ordinary density per unit y,
  
  p_y(y|x) = p_μ(ξ(y)|x) * (1/sqrt(1-ξ(y)^2)) * (2/(B-A)),
  
  i.e., multiply the plotted quantity by the Chebyshev weight and the linear Jacobian.

* Endpoint behavior.Since (w(ξ)=1/sqrt(1-ξ^2)) grows near (ξ=+1,-1) (i.e., near (y=A,B)), the measure “packs” 
  more probability weight toward the ends. The heatmap color might look modest near the edges even though 
  those regions can contribute more under (dμ) that’s expected because the color is (p_μ), not (p_y).

Outputs
-------
- A per-problem training-curve PNG.
- A single 2×4 comparison figure PNG.

"""

import os
from typing import Callable, Dict, Optional, Sequence, Tuple, List

import numpy as np
import tensorflow as tf

# Headless plotting (safe in servers/CI)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from time import time

# --------------------------
# Global configuration
# --------------------------
SEED = 7
DTYPE = tf.float32          # Real dtype for grids/inputs
CDTYPE = tf.complex64       # Complex dtype for coefficients/ψ

OUT_DIR = "snn_multimodal_compare_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Output domain and Chebyshev setup
A, B = -2.0, 2.0     # t-domain bounds for output
K = 35               # Chebyshev degree K (K+1 coefficients)
NY = 401             # y-grid points for evaluation/plots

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

# Plotting palette (Okabe–Ito)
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

# ------------------------------------
# Utilities: seeds, style, saving
# ------------------------------------
def set_seeds(seed: int = SEED) -> None:
    """
    Set random seeds for NumPy and TensorFlow to improve reproducibility.

    Parameters
    ----------
    seed : int, optional
        Seed value to use for both NumPy and TensorFlow RNGs. Default: SEED.

    Notes
    -----
    Full determinism is not guaranteed across hardware/OS/TF versions, but
    setting seeds stabilizes results and assists in debugging/regression tests.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_plot_style() -> None:
    """
    Configure Matplotlib aesthetics for clean, consistent figures.

    Effects
    -------
    - Light background, subtle grid, readable fonts.
    - Slightly larger label/title sizes suited for compact multi-panel plots.
    - savefig DPI set high to produce crisp PNGs.
    """
    plt.rcParams.update({
        "figure.facecolor": "#ffffff",
        "axes.facecolor":   "#ffffff",
        "axes.edgecolor":   "#333333",
        "axes.labelcolor":  "#222222",
        "axes.titlelocation":"left",
        "axes.titlesize":   9.0,
        "axes.titleweight": "bold",
        "axes.labelsize":   8.0,
        "xtick.labelsize":  8.0,
        "ytick.labelsize":  8.0,
        "grid.color":       "#d0d0d0",
        "grid.alpha":       0.6,
        "grid.linestyle":   "-",
        "grid.linewidth":   0.6,
        "axes.grid":        True,
        "axes.grid.which":  "both",
        "xtick.direction":  "out",
        "ytick.direction":  "out",
        "legend.frameon":   False,
        "legend.fontsize":  8.0,
        "savefig.dpi":      300,
        "lines.linewidth":  1.8,
        "lines.markersize": 4.0,
        "font.family":      "DejaVu Sans",
    })


def prettify_axes(ax: plt.Axes) -> plt.Axes:
    """
    Apply lightweight styling to a Matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        The axes to style.

    Returns
    -------
    matplotlib.axes.Axes
        Same axes, with top/right spines hidden and tick colors darkened.
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#444444")
    ax.spines['bottom'].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax


def savefig(path: str,
            fig: Optional[plt.Figure] = None,
            dpi: Optional[int] = None,
            bbox_inches: str = "tight") -> None:
    """
    Save a Matplotlib figure and close it to free memory.

    Parameters
    ----------
    path : str
        Destination path, including file extension (e.g., ".png").
    fig : matplotlib.figure.Figure, optional
        Figure to save. If None, uses current active figure.
    dpi : int, optional
        Override dots-per-inch for this save call.
    bbox_inches : {"tight", "standard"}, optional
        Bounding box mode; "tight" reduces excess whitespace (default).

    Notes
    -----
    Closes the figure after saving — important in loops to avoid memory growth.
    """
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)

# ------------------------------------
# Grids & Chebyshev basis
# ------------------------------------
def build_grids(a: float = A, b: float = B, ny: int = NY, dtype=DTYPE) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Build a uniform y-grid on [a,b] and trapezoidal-rule weights.

    Parameters
    ----------
    a, b : float
        Domain bounds of the output coordinate y (physics t).
    ny : int
        Number of grid points (≥2).
    dtype : tf.DType
        TensorFlow dtype for the grid and weights.

    Returns
    -------
    y_grid : tf.Tensor, shape (ny,)
        Uniform grid from a to b (inclusive).
    trap_w : tf.Tensor, shape (ny,)
        Trapezoidal weights that sum to (b - a).

    Notes
    -----
    Endpoint weights are halved per the trapezoidal rule.
    These weights are not used in training in this analytic Z variant, but the
    grid is used to visualize ψ and p(t|x) on a fixed set of y.
    """
    y_grid = tf.linspace(tf.constant(a, dtype), tf.constant(b, dtype), ny)
    dy = (b - a) / (ny - 1)
    trap_w = tf.ones([ny], dtype=dtype) * dy
    trap_w = tf.tensor_scatter_nd_update(
        trap_w,
        indices=tf.constant([[0], [ny - 1]], dtype=tf.int32),
        updates=tf.constant([0.5 * dy, 0.5 * dy], dtype=dtype)
    )
    return y_grid, trap_w


def y_to_xi(y: tf.Tensor, a: float = A, b: float = B) -> tf.Tensor:
    """
    Affine map from y ∈ [a,b] to ξ ∈ [-1,1] for Chebyshev-domain evaluation.

    Parameters
    ----------
    y : tf.Tensor
        Points in [a,b].
    a, b : float
        Domain bounds.

    Returns
    -------
    tf.Tensor
        ξ = (2*(y - a)/(b - a)) - 1.
    """
    return (2.0 * (y - a) / (b - a)) - 1.0


def chebyshev_basis_T(xi: tf.Tensor, K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Evaluate Chebyshev polynomials of the first kind {T_0,...,T_K} at ξ.

    Parameters
    ----------
    xi : tf.Tensor
        Points in [-1,1] (any shape).
    K_order : int
        Maximum degree K.
    dtype : tf.DType
        Output dtype.

    Returns
    -------
    tf.Tensor
        Stack of T_k(ξ) with shape (..., K_order+1).

    Notes
    -----
    Uses recurrence:  T_{k+1} = 2 ξ T_k − T_{k−1}.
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
    Scaling factors to approximate L2-orthonormalization under Chebyshev weight.

    Parameters
    ----------
    K_order : int
        Maximum degree K.
    dtype : tf.DType
        Output dtype.

    Returns
    -------
    tf.Tensor, shape (K_order+1,)
        kappa_0 = 1/√π, kappa_k = √(2/π) for k ≥ 1.

    Rationale
    ---------
    Keeps basis columns well-scaled numerically; together with Chebyshev measure
    this mirrors orthonormality so that ∫|ψ|² dμ = Σ|c_k|² holds exactly.
    """
    kappa = np.ones(K_order + 1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=dtype)


def build_basis_on_grid(y_grid: tf.Tensor,
                        K_order: int = K,
                        dtype=DTYPE,
                        cdtype=CDTYPE,
                        a: float = A,
                        b: float = B) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Construct scaled Chebyshev basis Φ_k(y) and its complex-cast on a y-grid.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform grid on [a,b].
    K_order : int
        Maximum degree for Chebyshev basis.
    dtype : tf.DType
        Real dtype for real-valued basis.
    cdtype : tf.DType
        Complex dtype for complex-cast basis.
    a, b : float
        Domain bounds.

    Returns
    -------
    Phi_grid : tf.Tensor, shape (NY, K_order+1)
        Real-valued basis columns Φ_k(y) = kappa_k * T_k(ξ(y)).
    Phi_grid_c : tf.Tensor, shape (NY, K_order+1)
        Complex-cast copy for multiplying with complex coefficients.
    """
    xi_grid = y_to_xi(y_grid, a=a, b=b)
    Phi_grid = chebyshev_basis_T(xi_grid, K_order=K_order, dtype=dtype) * cheb_kappa(K_order=K_order, dtype=dtype)
    Phi_grid_c = tf.cast(Phi_grid, cdtype)
    return Phi_grid, Phi_grid_c

# ------------------------------------
# Forward models (multimodal inverse problems)
# ------------------------------------
def fwd_p1(t: tf.Tensor, eps: tf.Tensor) -> tf.Tensor:
    """
    Problem P1: Winged sine (2π and 6π harmonics) — rich multivalued inverse.

    Forward map
    -----------
    x = t + 0.60 sin(2π t) + 0.25 sin(6π t) + ε

    Parameters
    ----------
    t : tf.Tensor, shape (N,1)
        True latent variable.
    eps : tf.Tensor, shape (N,1)
        Additive noise.

    Returns
    -------
    tf.Tensor, shape (N,1)
        Observations x.
    """
    return t + 0.60 * tf.math.sin(2.0 * np.pi * t) + 0.25 * tf.math.sin(6.0 * np.pi * t) + eps


def fwd_p2(t: tf.Tensor, eps: tf.Tensor) -> tf.Tensor:
    """
    Problem P2: Single 3π harmonic.

    x = t + 0.45 sin(3π t) + ε
    """
    return t + 0.45 * tf.math.sin(3.0 * np.pi * t) + eps


def fwd_p3(t: tf.Tensor, eps: tf.Tensor) -> tf.Tensor:
    """
    Problem P3: Mixed 2π and 4π harmonics.

    x = t + 0.35 sin(2π t) + 0.15 sin(4π t) + ε
    """
    return t + 0.35 * tf.math.sin(2.0 * np.pi * t) + 0.15 * tf.math.sin(4.0 * np.pi * t) + eps


def fwd_p4(t: tf.Tensor, eps: tf.Tensor) -> tf.Tensor:
    """
    Problem P4: Modulated 5π with 1π envelope — strong folds, bounded x-range.

    x = t + 0.50 sin(5π t) + 0.20 sin(π t) + ε
    """
    return t + 0.50 * tf.math.sin(5.0 * np.pi * t) + 0.20 * tf.math.sin(1.0 * np.pi * t) + eps


PROBLEMS = [
    ("P1", fwd_p1),
    ("P2", fwd_p2),
    ("P3", fwd_p3),
    ("P4", fwd_p4),
]

# ------------------------------------
# Data generation
# ------------------------------------
def make_inverse_dataset_for_problem(fwd_fn: Callable[[tf.Tensor, tf.Tensor], tf.Tensor],
                                     N: int = N_TOTAL,
                                     t_min: float = T_MIN,
                                     t_max: float = T_MAX,
                                     a: float = A,
                                     b: float = B) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Generate (X, t) pairs for a specific forward model fwd_fn.

    Forward model
    -------------
    x = fwd_fn(t, ε), where
    t ~ Uniform[t_min, t_max],  ε ~ Uniform[EPS_MIN, EPS_MAX]

    Parameters
    ----------
    fwd_fn : Callable
        Function taking (t, eps) and returning x of shape (N,1).
    N : int
        Number of samples.
    t_min, t_max : float
        Range to sample t from.
    a, b : float
        Clip bounds to keep t strictly inside [a, b] used by basis/plots.

    Returns
    -------
    X : tf.Tensor, shape (N,1)
        Observed inputs x.
    t_flat : tf.Tensor, shape (N,)
        True latent variable (clipped to (a,b) for safety).

    Notes
    -----
    Slight clipping (±1e-6) helps avoid numerical issues near endpoints.
    """
    t = tf.random.uniform([N, 1], minval=t_min, maxval=t_max, dtype=DTYPE)
    eps = tf.random.uniform([N, 1], minval=EPS_MIN, maxval=EPS_MAX, dtype=DTYPE)
    x = fwd_fn(t, eps)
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
    Split into training/validation sets and create tf.data pipelines.

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        All inputs x.
    y_all : tf.Tensor, shape (N,)
        All targets t.
    batch_train : int
        Training batch size.
    batch_val : int
        Validation batch size.
    split : float
        Fraction for training set (remainder is validation).

    Returns
    -------
    (X_train, y_train, X_val, y_val, train_ds, val_ds)

    Notes
    -----
    - Training set is shuffled; validation set is not.
    - A shuffle buffer of 8192 balances randomness and memory usage.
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
# Complex SNN model & coeffs
# ------------------------------------
def build_model_complex(K_order: int = K, d_in: int = 1) -> tf.keras.Model:
    """
    Construct an MLP mapping x ↦ [Re c_0..K, Im c_0..K] (total 2*(K+1) outputs).

    Architecture
    ------------
    Input(d_in) → Dense(256,GELU) × 3 → Dense(2*(K+1), linear)

    Parameters
    ----------
    K_order : int
        Maximum Chebyshev index K (produces K+1 complex coefficients).
    d_in : int
        Input dimensionality (1 for scalar x).

    Returns
    -------
    tf.keras.Model
        Keras Sequential network predicting complex coefficient parts.
    """
    units = 2 * (K_order + 1)  # (Re, Im)
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d_in,)),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(256, activation='gelu'),
        tf.keras.layers.Dense(units, activation=None)
    ])


def coeffs_from_net_complex(net: tf.keras.Model,
                            x_batch: tf.Tensor,
                            K_order: int = K,
                            training: bool = False) -> tf.Tensor:
    """
    Convert raw network outputs to complex coefficients c_k(x).

    Parameters
    ----------
    net : tf.keras.Model
        Model returning a vector of length 2*(K+1).
    x_batch : tf.Tensor, shape (B, d_in)
        Input mini-batch.
    K_order : int
        Maximum Chebyshev index K.
    training : bool
        Forward-pass flag (relevant if the model had Dropout/BN).

    Returns
    -------
    tf.Tensor, shape (B, K+1), dtype=CDTYPE
        Complex coefficients [c_0, ..., c_K].
    """
    raw = net(x_batch, training=training)  # [B, 2*(K+1)]
    c_real = raw[..., :K_order + 1]
    c_imag = raw[..., K_order + 1:]
    return tf.complex(c_real, c_imag)

# ------------------------------------
# Core SNN ops (analytic normalization)
# ------------------------------------
def psi_on_grid_from_coeffs(c_complex: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate ψ_x(y) on a y-grid for a batch of inputs.

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B, K+1), complex
        Complex coefficients per batch element.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex-cast basis on the y-grid.

    Returns
    -------
    tf.Tensor, shape (B, NY), complex
        ψ values for each batch element over y-grid points.

    Implementation
    --------------
    ψ = c @ Φ^T  realized as einsum('bk,nk->bn').
    """
    return tf.einsum('bk,nk->bn', c_complex, Phi_grid_c)


def coeff_norm_sq(c_complex: tf.Tensor) -> tf.Tensor:
    """
    Compute ||c||² = Σ_k |c_k|² for each batch element.

    Parameters
    ----------
    c_complex : tf.Tensor, shape (B, K+1), complex
        Coefficient vectors.

    Returns
    -------
    tf.Tensor, shape (B,), real
        Squared ℓ2-norm per batch element (normalization constants Z(x)).
    """
    return tf.reduce_sum(tf.math.real(c_complex * tf.math.conj(c_complex)), axis=-1)

# ------------------------------------
# Optimizer warm-up
# ------------------------------------
def warmup_optimizer(optimizer: tf.keras.optimizers.Optimizer, model: tf.keras.Model) -> None:
    """
    Warm-up a freshly created optimizer/model pair.

    Why
    ---
    Some optimizers benefit from an initial 'apply_gradients' to create internal
    state tensors for each variable. We:
      1) Run a dummy forward to ensure variables are created.
      2) Apply zero gradients to initialize optimizer slots.

    Parameters
    ----------
    optimizer : tf.keras.optimizers.Optimizer
        The optimizer to warm up.
    model : tf.keras.Model
        The model whose variables will be used.
    """
    _ = model(tf.zeros((1, 1), dtype=DTYPE))  # build model vars
    zero_grads = [tf.zeros_like(v) for v in model.trainable_variables]
    optimizer.apply_gradients(zip(zero_grads, model.trainable_variables))

# ------------------------------------
# Train/eval steps — Analytic Z
# ------------------------------------
@tf.function
def train_step(net: tf.keras.Model,
               xb: tf.Tensor,
               yb: tf.Tensor,
               Phi_grid_c: tf.Tensor,
               trap_w_unused: tf.Tensor,
               optimizer: tf.keras.optimizers.Optimizer,
               reg_coeff: float = REG_COEFF) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    One optimization step over a mini-batch with analytic normalization.

    Objective
    ---------
    Maximize likelihood under p(t|x) ∝ |ψ_x(t)|² / ||c(x)||², or equivalently
    minimize NLL:

        loss = -E[ log |ψ_x(t_obs)|² - log ||c(x)||² ] + reg_coeff * E[||c||²]

    Implementation details
    ----------------------
    - ψ_x(t_obs) is computed analytically by evaluating the basis at ξ(t_obs).
    - Z(x) = ||c||² is computed exactly (no numeric quadrature).
    - A small epsilon (1e-12) is added for numerical stability.

    Parameters
    ----------
    net : tf.keras.Model
        SNN predicting complex coefficient parts.
    xb : tf.Tensor, shape (B,1)
        Mini-batch of inputs x.
    yb : tf.Tensor, shape (B,)
        Mini-batch of targets t.
    Phi_grid_c : tf.Tensor
        Unused here for the NLL; kept for API symmetry (used in other variants).
    trap_w_unused : tf.Tensor
        Unused in this analytic normalization version.
    optimizer : tf.keras.optimizers.Optimizer
        Optimizer instance (e.g., Adam).
    reg_coeff : float
        Weight for coefficient-energy regularization.

    Returns
    -------
    loss : tf.Tensor, scalar
        Total batch loss (NLL + reg).
    nll : tf.Tensor, scalar
        Negative log-likelihood term only.
    """
    with tf.GradientTape() as tape:
        # Predict complex coefficients c(x)
        c_complex = coeffs_from_net_complex(net, xb, K_order=K, training=True)

        # Evaluate basis at the observed outputs yb (mapped to ξ)
        xi = y_to_xi(yb)
        Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)

        # ψ_x(t_obs) = Σ_k c_k Φ_k(t_obs)
        psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)

        # Likelihood pieces
        num = tf.math.real(psi_obs * tf.math.conj(psi_obs))            # |ψ|²
        Z = coeff_norm_sq(c_complex) + 1e-12                           # ||c||²
        p = num / Z                                                    # p(t|x) w.r.t. dμ
        nll = -tf.reduce_mean(tf.math.log(p + 1e-12))

        # Regularization on coefficient energy
        reg = reg_coeff * tf.reduce_mean(coeff_norm_sq(c_complex))

        loss = nll + reg

    # Backprop and update
    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    return loss, nll


@tf.function
def eval_step(net: tf.keras.Model,
              xb: tf.Tensor,
              yb: tf.Tensor,
              Phi_grid_c: tf.Tensor,
              trap_w_unused: tf.Tensor) -> tf.Tensor:
    """
    Compute validation NLL for a mini-batch (no gradient updates).

    Parameters
    ----------
    net : tf.keras.Model
        Trained/partially-trained SNN.
    xb : tf.Tensor, shape (B,1)
        Validation inputs.
    yb : tf.Tensor, shape (B,)
        Validation targets.
    Phi_grid_c : tf.Tensor
        Unused; kept for signature symmetry.
    trap_w_unused : tf.Tensor
        Unused in this variant.

    Returns
    -------
    nll : tf.Tensor, scalar
        Mean negative log-likelihood over the batch.
    """
    c_complex = coeffs_from_net_complex(net, xb, K_order=K, training=False)

    xi = y_to_xi(yb)
    Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)

    psi_obs = tf.reduce_sum(c_complex * tf.cast(Phi_obs, CDTYPE), axis=1)
    num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
    Z = coeff_norm_sq(c_complex) + 1e-12
    p = num / Z
    nll = -tf.reduce_mean(tf.math.log(p + 1e-12))
    return nll


def train_model(net: tf.keras.Model,
                train_ds: tf.data.Dataset,
                val_ds: tf.data.Dataset,
                Phi_grid_c: tf.Tensor,
                trap_w_unused: tf.Tensor,
                epochs: int = EPOCHS,
                lr: float = LR) -> Dict[str, Sequence[float]]:
    """
    Train an SNN and record training/validation traces with early stopping.

    Parameters
    ----------
    net : tf.keras.Model
        Model to optimize.
    train_ds : tf.data.Dataset
        Batches of (x, t) for training.
    val_ds : tf.data.Dataset
        Batches of (x, t) for validation.
    Phi_grid_c : tf.Tensor
        Unused in analytic-Z version; kept for consistent API.
    trap_w_unused : tf.Tensor
        Unused in analytic-Z version.
    epochs : int
        Maximum number of epochs to run.
    lr : float
        Learning rate for Adam.

    Returns
    -------
    history : Dict[str, Sequence[float]]
        Lists per epoch for 'train_loss', 'train_nll', 'val_nll'.

    Notes
    -----
    - Uses a simple patience-based early stopping on val_nll.
    - Warmups the optimizer to initialize slots before the main loop.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    warmup_optimizer(optimizer, net)

    history = {"train_loss": [], "train_nll": [], "val_nll": []}
    best_val = np.inf
    patience = 0
    t0 = time()

    for epoch in range(1, epochs + 1):
        # ---- Training epoch ----
        train_losses, train_nlls = [], []
        for xb, yb in train_ds:
            loss, nll = train_step(net, xb, yb, Phi_grid_c, trap_w_unused, optimizer)
            train_losses.append(loss)
            train_nlls.append(nll)
        tr_loss = tf.reduce_mean(train_losses)
        tr_nll = tf.reduce_mean(train_nlls)

        # ---- Validation ----
        val_nlls = []
        for xb, yb in val_ds:
            vnll = eval_step(net, xb, yb, Phi_grid_c, trap_w_unused)
            val_nlls.append(vnll)
        va_nll = tf.reduce_mean(val_nlls)

        # Record and log
        history["train_loss"].append(float(tr_loss.numpy()))
        history["train_nll"].append(float(tr_nll.numpy()))
        history["val_nll"].append(float(va_nll.numpy()))
        print(f"Epoch {epoch:02d} | train_loss={tr_loss:.4f}  train_nll={tr_nll:.4f}  val_nll={va_nll:.4f}")

        # Early stopping check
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
# Heat matrix (analytic Z)
# ------------------------------------
def compute_heat_matrix(net: tf.keras.Model,
                        x_grid: np.ndarray,
                        Phi_grid_c: tf.Tensor,
                        trap_w_unused: tf.Tensor,
                        batch_size: int = 64) -> np.ndarray:
    """
    Compute heat matrix H[y, x_j] = p(y | x_j) = p_μ(ξ(y)|x_j) over a shared x-grid (analytic Z).

    Parameters
    ----------
    net : tf.keras.Model
        Trained SNN.
    x_grid : np.ndarray, shape (Nx,)
        Points in input space where PDFs are evaluated.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis on y-grid for ψ evaluation.
    trap_w_unused : tf.Tensor
        Unused in analytic-Z version.
    batch_size : int
        Chunk size for efficient evaluation.

    Returns
    -------
    heat : np.ndarray, shape (NY, Nx)
        Each column is a normalized density with respect to dμ: |ψ|²/||c||².

    Notes
    -----
    Column normalization is exact via Z=||c||²; no numeric integration required.
    """
    ny = Phi_grid_c.shape[0]
    heat = np.zeros((ny, len(x_grid)), dtype=np.float32)

    for i in range(0, len(x_grid), batch_size):
        # Prepare a batch of x values
        batch = x_grid[i:i+batch_size].reshape(-1,1).astype(np.float32)
        batch_tf = tf.convert_to_tensor(batch, dtype=DTYPE)

        # Predict coefficients and evaluate ψ on the y-grid
        c_batch = coeffs_from_net_complex(net, batch_tf, K_order=K, training=False)      # [B,K+1]
        psi_batch = psi_on_grid_from_coeffs(c_batch, Phi_grid_c).numpy()                 # [B,NY]
        dens_batch = np.real(psi_batch * np.conj(psi_batch))                             # [B,NY]

        # Analytic normalization by ||c||²
        Zs = coeff_norm_sq(c_batch).numpy().reshape(-1, 1) + 1e-12                       # [B,1]
        heat[:, i:i+batch.shape[0]] = (dens_batch / Zs).T

    return heat


def check_column_normalization_dmu_on_ygrid(
    heat: np.ndarray,
    y_grid: tf.Tensor,
    a: float = A,
    b: float = B,
    trap_w: Optional[tf.Tensor] = None,
    peel: int = 4,
    tol: float = 1e-2,
    eps: float = 1e-12
) -> np.ndarray:
    """
    Approximate ∫ p_μ(ξ(y)|x) dμ using the y-grid, but drop peel endpoints
    on each side to avoid the 1/sqrt(1-ξ^2) endpoint singularity.

    Parameters
    ----------
    heat : (NY, Nx)
        Columns are p_μ(ξ(y_i)|x_j).
    y_grid : tf.Tensor, shape (NY,)
        Uniform y-grid.
    trap_w : tf.Tensor, optional
        Trapezoid dy-weights; rebuilt if None.
    peel : int
        Number of nodes to discard at each boundary (≥1 recommended).
    tol : float
        Tolerance for the max deviation.
    eps : float
        Safety epsilon to bound w(ξ).

    Returns
    -------
    col_sums : np.ndarray, shape (Nx,)
        Estimated integrals (~1 if resolution is sufficient).
    """
    y = y_grid.numpy().astype(np.float64)
    ny = y.shape[0]
    if trap_w is None:
        dy = (b - a) / (ny - 1)
        tw = np.full(ny, dy, dtype=np.float64)
        tw[0] = tw[-1] = 0.5 * dy
    else:
        tw = trap_w.numpy().astype(np.float64)

    xi = (2.0 * (y - a) / (b - a)) - 1.0
    w_mu = 1.0 / np.sqrt(np.maximum(1.0 - xi * xi, eps))
    comp_w = w_mu * (2.0 / (b - a)) * tw  # dμ on y-grid

    # Drop a small boundary layer to avoid singular nodes
    s = slice(peel, ny - peel)
    comp_w_inner = comp_w[s]
    heat_inner = heat[s, :]  # (NY - 2*peel, Nx)

    col_sums = np.einsum('iy,i->y', heat_inner.astype(np.float64), comp_w_inner)

    min_sum = float(col_sums.min())
    max_sum = float(col_sums.max())
    max_dev = float(np.max(np.abs(col_sums - 1.0)))
    print("\n[y-grid dμ normalization check (endpoint-peeled)]")
    print(f"  peel={peel}  min(sum)={min_sum:.8f}, max(sum)={max_sum:.8f}, max|sum-1|={max_dev:.2e} (tol={tol})")
    print("  " + ("OK: within tolerance." if max_dev <= tol else "WARN: exceeds tolerance."))
    return col_sums


# ------------------------------------
# Plotting helpers
# ------------------------------------
def plot_training_curves(history: Dict[str, Sequence[float]], tag: str) -> None:
    """
    Save a compact training-curve plot for one problem.

    Parameters
    ----------
    history : dict
        Contains lists for 'train_loss', 'train_nll', 'val_nll'.
    tag : str
        Short identifier (e.g., 'P1'); used in output filename.
    """
    fig, ax = plt.subplots(figsize=(5.0, 2.61))
    ax = prettify_axes(ax)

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
    ax.scatter([best_epoch], [best_val], 
               color=PALETTE["red"], 
               zorder=5)
    ax.annotate(f"best val NLL {best_val:.3f} @ {best_epoch+1}",
                xy=(best_epoch, best_val),
                xytext=(best_epoch+2, best_val+0.05),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.0),
                fontsize=8.0, 
                color=PALETTE["red"])

    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss / NLL")
    ax.legend(loc="best")

    savefig(os.path.join(OUT_DIR, f"train_curves_{tag}.png"), fig)


def _panel_label(ax: plt.Axes, txt: str) -> None:
    """
    Draw a bold panel tag like (a) in the upper-left of an Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    txt : str
        Panel tag text (e.g., (a)).
    """
    ax.text(0.02, 0.98, txt, transform=ax.transAxes, ha="left", va="top",
            fontsize=8.0, fontweight="bold", color="#222222")


def plot_problem_and_snn_2x4(datasets_info: List[Tuple[str, tf.Tensor, tf.Tensor]],
                             problems: List[Tuple[str, Callable[[tf.Tensor, tf.Tensor], tf.Tensor]]],
                             y_grid: tf.Tensor,
                             x_grid: np.ndarray,
                             heat_by_problem: Dict[str, np.ndarray]) -> None:
    """
    Create the 2×4 figure comparing problems and SNN densities.

    Layout
    ------
    Top row (4 panels):   Scatter of (x,t) with noise-free forward curve.
    Bottom row (4 panels):Contour heatmaps of p(t|x) (w.r.t. dμ), shared colorbar.

    Parameters
    ----------
    datasets_info : list of (name, X_all, y_all)
        Raw datasets for plotting the problem scatter panels.
    problems : list of (name, fwd_fn)
        Forward functions, used to plot the deterministic x(t) curve (ε=0).
    y_grid : tf.Tensor
        y-grid used for plotting (passed to share axis extents).
    x_grid : np.ndarray
        Shared x-grid used for all heatmaps (ensures comparable extents).
    heat_by_problem : dict name -> np.ndarray
        Precomputed heat matrices p(t|x) for each problem.

    Notes
    -----
    - Color scale is unified across all bottom-row heatmaps using the
      99.5th percentile to avoid single-panel outliers dictating the scale.
    - The colorbar label explicitly notes that densities are w.r.t. dμ.
    """
    # Uniform color scale across bottom-row heatmaps (robust to outliers)
    all_vals = np.concatenate([H.ravel() for H in heat_by_problem.values()])
    vmax = np.quantile(all_vals, 0.995)
    vmin = 0.0

    y_np = y_grid.numpy()
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')

    fig, axes = plt.subplots(2, 4, figsize=(5.56, 2.61), sharex=False, sharey=True)
    for ax in axes.ravel():
        prettify_axes(ax)

    # Map names to their arrays for quick lookup
    name_to_data = {n: (X.numpy().reshape(-1), y.numpy().reshape(-1))
                    for (n, X, y) in [(n, X_all, y_all) for (n, X_all, y_all) in datasets_info]}
    name_to_fwd = {n: f for (n, f) in problems}

    # Panel labels
    labels = list("abcdefgh")

    # Global x-limits for neat alignment
    x_min = min(float(np.min(X)) for X, _ in name_to_data.values())
    x_max = max(float(np.max(X)) for X, _ in name_to_data.values())

    # --- Row 1: problem visuals ---
    for j, (name, fwd_fn) in enumerate(problems):
        ax = axes[0, j]
        X, t = name_to_data[name]

        # Thin large scatters for legibility in small panels
        if X.size > 8000:
            idx = np.random.default_rng(SEED).choice(X.size, size=8000, replace=False)
            Xp, tp = X[idx], t[idx]
        else:
            Xp, tp = X, t

        ax.scatter(Xp, tp, 
                   s=2.2, 
                   alpha=0.25, 
                   color=PALETTE["purple"], 
                   edgecolor="none")

        # Deterministic forward curve (ε = 0)
        t_line = tf.linspace(tf.constant(T_MIN, DTYPE), tf.constant(T_MAX, DTYPE), 1200)
        x_line = fwd_fn(tf.reshape(t_line, (-1,1)), tf.zeros_like(tf.reshape(t_line, (-1,1))))
        x_line = tf.squeeze(x_line).numpy()
        ax.plot(x_line, t_line.numpy(), 
                linewidth=0.5, 
                color=PALETTE["black"])

        ax.set_xlim(x_min, x_max)
        if j == 0:
            ax.set_ylabel("t")

        _panel_label(ax, f"({labels[j]})")

    # --- Row 2: SNN densities ---
    last_hm = None
    for j, (name, _) in enumerate(problems):
        ax = axes[1, j]
        hm = ax.contourf(Xg, Yg, 
                         heat_by_problem[name], 
                         levels=60, 
                         cmap="viridis", 
                         vmin=vmin, 
                         vmax=vmax)
        last_hm = hm
        if j == 0:
            ax.set_ylabel("t")
        ax.set_xlabel("x")
        _panel_label(ax, f"({labels[4 + j]})")

    # Shared colorbar on the right spanning both rows
    fig.tight_layout(rect=[0, 0, 0.92, 1])
    cbar_ax = fig.add_axes([0.935, 0.12, 0.02, 0.76])
    cbar = fig.colorbar(last_hm, cax=cbar_ax)
    cbar.set_label("p(t | x)  (w.r.t. dμ)")

    savefig(os.path.join(OUT_DIR, "problems_vs_snn_2x4_8x4.png"), fig)

# ------------------------------------
# Main
# ------------------------------------
def main() -> None:
    """
    End-to-end orchestration:
      1) Configure RNG/plotting.
      2) Build shared y-grid and basis.
      3) Generate datasets for all problems (to derive a shared x-grid).
      4) Train one SNN per problem with analytic normalization.
      5) Compute heatmaps on the shared x-grid; save .npy dumps.
      6) Produce a compact 2×4 comparison figure; save training curves.

    Side effects
    ------------
    - Saves PNG figures and .npy heat matrices in OUT_DIR.
    - Prints per-epoch training logs and early-stopping notices.
    """
    set_seeds(SEED)
    set_plot_style()

    # Fixed y-grid & basis, shared across ALL problems
    y_grid, trap_w_unused = build_grids(a=A, b=B, ny=NY, dtype=DTYPE)
    _, Phi_grid_c = build_basis_on_grid(y_grid, K_order=K, dtype=DTYPE, cdtype=CDTYPE, a=A, b=B)

    # 1) Generate datasets for each problem; collect x-ranges for a SHARED x-grid
    datasets: Dict[str, Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.data.Dataset, tf.data.Dataset]] = {}
    datasets_info_for_plot: List[Tuple[str, tf.Tensor, tf.Tensor]] = []
    x_mins, x_maxs = [], []

    for name, fwd_fn in PROBLEMS:
        set_seeds(SEED)  # repeatable dataset per problem
        X_all, y_all = make_inverse_dataset_for_problem(fwd_fn, N=N_TOTAL, t_min=T_MIN, t_max=T_MAX, a=A, b=B)
        X_train, y_train, X_val, y_val, train_ds, val_ds = make_datasets(X_all, y_all, batch_train=BATCH_TRAIN, batch_val=BATCH_VAL, split=0.9)

        datasets[name] = (X_all, y_all, X_train, y_train, train_ds, val_ds)
        datasets_info_for_plot.append((name, X_all, y_all))
        x_mins.append(float(tf.reduce_min(X_all)))
        x_maxs.append(float(tf.reduce_max(X_all)))

    # Shared x-grid spanning all problems (ensures comparable heatmap axes)
    x_min, x_max = float(np.min(x_mins)), float(np.max(x_maxs))
    nx = 201
    x_grid = np.linspace(x_min, x_max, nx, dtype=np.float32)

    # 2) Train one SNN per problem and compute heat maps on the SHARED x-grid
    heat_by_problem: Dict[str, np.ndarray] = {}

    for name, _ in PROBLEMS:
        print(f"\n=== Training SNN for problem: {name} — analytic normalization ===")
        tf.keras.backend.clear_session()
        set_seeds(SEED)

        X_all, y_all, X_train, y_train, train_ds, val_ds = datasets[name]

        net = build_model_complex(K_order=K, d_in=1)
        history = train_model(net, train_ds, val_ds, Phi_grid_c, trap_w_unused, epochs=EPOCHS, lr=LR)
        plot_training_curves(history, tag=name.replace(" ", "_"))

        print(f"Computing heat matrix for {name} ...")
        heat = compute_heat_matrix(net, x_grid, Phi_grid_c, trap_w_unused, batch_size=64)
        heat_by_problem[name] = heat
        np.save(os.path.join(OUT_DIR, f"heat_{name.replace(' ','_')}.npy"), heat)

        _ = check_column_normalization_dmu_on_ygrid(heat=heat, 
                                                    y_grid=y_grid, 
                                                    a=A, 
                                                    b=B, 
                                                    trap_w=trap_w_unused, 
                                                    peel=4, # try 3–8 if needed 
                                                    tol=1e-2)

    # 3) Single figure: 2×4 compact comparison
    print("\n=== Plotting 2x4 publication figure ===")
    plot_problem_and_snn_2x4(datasets_info_for_plot, PROBLEMS, y_grid, x_grid, heat_by_problem)

    print("\nDone. Outputs saved to:", OUT_DIR)


if __name__ == "__main__":
    main()