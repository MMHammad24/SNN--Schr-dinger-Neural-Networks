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
SNN — Reference Implementation — λ-Sweep + Endpoint-Safe Diagnostics with Analytic Normalization
================================================================================================

(Figures 9-10 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

This script trains an SNN that parameterizes ψ_x(ξ) in a Chebyshev-T
orthonormal basis under the Chebyshev measure dμ(ξ)=dξ/√(1-ξ²) on [-1,1]:

    ψ_x(ξ) = Σ_k c_k(x) φ_k(ξ),   with   ⟨φ_i, φ_j⟩_{dμ} = δ_ij.

Consequently,

    ∫ |ψ_x(ξ)|² dμ(ξ) = Σ_k |c_k(x)|²  = ||c(x)||²  (exact, grid-free).

We minimize NLL with analytic normalization Z(x)=||c||² plus optional
penalties:
  - Kinetic (spectral) energy:  E_kin = Σ_k k² |c_k|²
  - Potential energy:           E_pot = ∫ V(t) |ψ_x(t)|² dμ(t)

A λ-sweep compares runs across 6 settings in LAMBDA_LIST. All
diagnostics that integrate over t use endpoint-safe versions that
peel a small belt near |ξ|=1 (where the Chebyshev weight diverges),
apply masked re-normalization under dμ, and then compute:
  - KL(P||Q), KL(Q||P), and JS(P,Q)
  - Posterior entropy H[p(.|x)]
  - Roughness ∫ (∂p/∂t)² dμ
  - Potential expectation E[V] = ∫ V p dμ
  - Boundary mass (mass within the peeled belt)

Outputs (saved under OUT_DIR):
- 3×2 heatmap grid across λ (shared color scale)
- Overlay PDF slices (8 panels, multiple λ)
- Endpoint-safe JS curves to a baseline + mean bars
- Entropy, roughness, potential expectation curves vs x
- Boundary mass curves + mean bars
- Training curves per run and bar summaries of final val metrics
"""

from __future__ import annotations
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
DTYPE = tf.float32
CDTYPE = tf.complex64

OUT_DIR = "snn_penalty_sweep_endpoint_safe_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Domain & basis
A, B = -2.0, 2.0          # Physical t-domain; mapped to ξ∈[-1,1]
K = 24                    # Chebyshev order (K+1 coeffs)
NY = 401                  # y-grid points for plotting/integration

# Dataset
N_TOTAL = 10000
T_MIN, T_MAX = -1.5, 1.5
EPS_MIN, EPS_MAX = -0.1, 0.1

# Training
EPOCHS = 150
BATCH_TRAIN = 128
BATCH_VAL = 256
LR = 1e-3
REG_COEFF = 1e-5          # tiny L2 on coeffs (optional)
EARLY_STOP = True
EARLY_PATIENCE = 25
EARLY_MIN_DELTA = 1e-4

# Endpoint handling for all integrals/diagnostics
PEEL = 1e-3               # belt width near |ξ|=1 to peel away
KL_EPS = 1e-8             # floor for logs/divisions in KL/JS
NORMALIZE_COLUMNS_TO_MASK = True  # renormalize columns to integrate to 1 over peeled region

# Potential config: harmonic by default V(t)=0.5*ω²*t²
OMEGA = 1.0
def potential_fn(t: tf.Tensor) -> tf.Tensor:
    """
    Potential function used in the potential-energy penalty.

    Parameters
    ----------
    t : tf.Tensor
        Positions in the physical domain (same dtype as y-grid).

    Returns
    -------
    tf.Tensor
        V(t) = 0.5 * ω² * t² evaluated elementwise.
    """
    return 0.5 * (OMEGA**2) * (t**2) # shape [...,]

# ---- Sweep configuration ----
# Choose which λ to vary; the other penalty stays fixed.
SWEEP_KIND = "potential"    # or "energy"
LAMBDA_LIST = [0.0, 1e-6, 1e-4, 0.1, 0.5, 1]
FIXED_LAMBDA_OTHER = 0.001   # if SWEEP_KIND=="energy": this is λ_pot; else it is λ_kin

# Palette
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
COLORS6 = [PALETTE["blue"], PALETTE["orange"], PALETTE["green"],
           PALETTE["red"], PALETTE["purple"], PALETTE["gray"]]

# --------------------------
# Utilities & style
# --------------------------
def set_seeds(seed: int = SEED) -> None:
    """
    Set NumPy and TensorFlow RNG seeds for reproducibility within a run.

    Parameters
    ----------
    seed : int
        Seed value applied to both `np.random` and `tf.random`.

    Notes
    -----
    Exact bitwise reproducibility is not guaranteed across TF versions
    or different hardware backends, but seeding reduces run-to-run variance.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)

def set_plot_style() -> None:
    """
    Configure Matplotlib rcParams for clean, publication-friendly figures.

    Effects
    -------
    - Light grid with subtle contrast.
    - Slightly thicker lines and larger labels for readability.
    - High DPI for crisp saved figures.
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
        "lines.linewidth": 1.5,
        "lines.markersize": 5.5,
        "font.family": "DejaVu Sans",
    })

def prettify(ax: plt.Axes) -> plt.Axes:
    """
    Apply a minimal, clean style to axes.

    Parameters
    ----------
    ax : plt.Axes
        Axes to style.

    Returns
    -------
    plt.Axes
        The same axes with muted spines and darker tick colors.
    """
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#444444"); ax.spines['bottom'].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax

def make_fig(sz: Tuple[float, float]=(8,5),
             title: Optional[str]=None,
             xlabel: Optional[str]=None,
             ylabel: Optional[str]=None) -> Tuple[plt.Figure, plt.Axes]:
    """
    Create a figure+axes with consistent styling and optional title/labels.

    Parameters
    ----------
    sz : (float, float)
        Figure size in inches.
    title : str, optional
        Title text (left-aligned).
    xlabel, ylabel : str, optional
        Axis labels.

    Returns
    -------
    (fig, ax) : (plt.Figure, plt.Axes)
    """
    fig, ax = plt.subplots(figsize=sz)
    if title: ax.set_title(title, pad=10)
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    return fig, prettify(ax)

def savefig(path: str,
            fig: Optional[plt.Figure] = None,
            dpi: Optional[int] = None,
            bbox_inches: str = "tight") -> None:
    """
    Save a Matplotlib figure and close it to free GPU/CPU memory.

    Parameters
    ----------
    path : str
        Output path including extension (e.g., ".png").
    fig : plt.Figure, optional
        Figure to save; if None uses the current figure.
    dpi : int, optional
        DPI override for this save only.
    bbox_inches : {"tight","standard"}
        Bounding box behavior; "tight" trims whitespace.
    """
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches=bbox_inches)
    plt.close(fig)

# ------------------------------------
# Grids & Chebyshev basis (orthonormal wrt dμ)
# ------------------------------------
def build_grids(a: float=A, b: float=B, ny: int=NY, dtype=DTYPE) -> tf.Tensor:
    """
    Build a uniform y-grid on [a,b].

    Parameters
    ----------
    a, b : float
        Interval endpoints.
    ny : int
        Number of grid points (≥2).
    dtype : tf.DType
        dtype of returned tensor (float32 recommended).

    Returns
    -------
    tf.Tensor, shape (ny,)
        Uniform grid y_n from a to b inclusive.
    """
    y_grid = tf.linspace(tf.constant(a, dtype), tf.constant(b, dtype), ny)
    return y_grid

def y_to_xi(y: tf.Tensor, a: float=A, b: float=B) -> tf.Tensor:
    """
    Affine map from y∈[a,b] to ξ∈[-1,1].

    Parameters
    ----------
    y : tf.Tensor
        Input coordinates in [a,b].
    a, b : float
        Domain endpoints.

    Returns
    -------
    tf.Tensor
        ξ = (2(y-a)/(b-a)) - 1.
    """
    return (2.0 * (y - a) / (b - a)) - 1.0

def chebyshev_basis_T(xi: tf.Tensor, K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Evaluate first-kind Chebyshev polynomials T_0..T_K at ξ.

    Parameters
    ----------
    xi : tf.Tensor
        Points in [-1,1]; any broadcastable shape.
    K_order : int
        Maximum degree K (returns K+1 polynomials).
    dtype : tf.DType
        Real dtype for output.

    Returns
    -------
    tf.Tensor, shape (..., K+1)
        Stack of T_k(ξ) along the last dimension.

    Notes
    -----
    Recurrence:
        T_0(ξ)=1, T_1(ξ)=ξ,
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

def cheb_kappa(K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Orthonormalization constants {κ_k} for the Chebyshev-1 basis w.r.t. dμ.

    Parameters
    ----------
    K_order : int
        Maximum degree K.
    dtype : tf.DType

    Returns
    -------
    tf.Tensor, shape (K+1,)
        κ_0 = 1/√π, κ_k = √(2/π) for k≥1.
    """
    kappa = np.ones(K_order + 1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=dtype)

def build_basis_on_grid(y_grid: tf.Tensor,
                        K_order: int = K,
                        dtype=DTYPE,
                        cdtype=CDTYPE,
                        a: float=A,
                        b: float=B) -> tf.Tensor:
    """
    Construct the scaled orthonormal Chebyshev basis Φ_k(y)=κ_k T_k(ξ(y)) on the grid.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform grid on [a,b].
    K_order : int
        Maximum degree K (returns K+1 columns).
    dtype : tf.DType
        Real dtype for intermediate basis.
    cdtype : tf.DType
        Complex dtype for returned basis (for multiplying complex coeffs).
    a, b : float
        Domain endpoints (used in y→ξ map).

    Returns
    -------
    tf.Tensor, shape (NY, K+1), complex
        Complex-cast basis matrix Φ_grid_c evaluated at y_grid.
    """
    xi_grid = y_to_xi(y_grid, a=a, b=b)
    Phi_grid = chebyshev_basis_T(xi_grid, K_order=K_order, dtype=dtype) * cheb_kappa(K_order=K_order, dtype=dtype)
    return tf.cast(Phi_grid, cdtype)  # [NY, K+1] complex

def chebyshev_measure_weights(y_grid: tf.Tensor,
                              a: float=A, b: float=B,
                              dtype=DTYPE) -> tf.Tensor:
    """
    Build quadrature weights that approximate ∫ g(ξ) dμ(ξ) on the induced ξ grid.

    Definitions
    -----------
    ξ(y) = 2*(y-a)/(b-a) - 1
    dμ(ξ) = dξ / √(1-ξ²)

    Approximation
    -------------
    ∫ g(ξ) dμ(ξ) ≈ Σ_n g(ξ_n) * w_n, where
      w_n = (trapezoid weight in ξ) * (1/√(1-ξ_n²)).

    Implementation details
    ----------------------
    - We form a uniform ξ-grid from the uniform y-grid.
    - Trapezoid weights in ξ are multiplied by the Chebyshev weight.
    - A small clip protects against roundoff near |ξ|≈1.

    Parameters
    ----------
    y_grid : tf.Tensor
        Uniform y-grid.
    a, b : float
        Domain endpoints (for the affine map).
    dtype : tf.DType

    Returns
    -------
    tf.Tensor, shape (NY,)
        Measure-consistent weights usable for expectations w.r.t. dμ.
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

    # Chebyshev-1 weight w(ξ)=1/√(1-ξ²). Guard against tiny negatives via clip.
    w_cheb = 1.0 / tf.sqrt(tf.clip_by_value(1.0 - xi * xi, 1e-12, 1.0))
    return w_trap_xi * w_cheb  # approximates ∫ g(ξ) dμ via sum g(ξ_i)*w_i

# ------------------------------------
# Data (inverse problem)
# ------------------------------------
def make_inverse_dataset(N: int=N_TOTAL,
                         t_min: float=T_MIN,
                         t_max: float=T_MAX,
                         a: float=A,
                         b: float=B) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Sample a synthetic inverse mapping dataset:
        x = t + 0.3 sin(2πt) + ε,
        t ~ Uniform[t_min,t_max], ε ~ Uniform[EPS_MIN, EPS_MAX].

    Parameters
    ----------
    N : int
        Number of samples.
    t_min, t_max : float
        Range for the latent t.
    a, b : float
        Clipping bounds for t to avoid singularities at ξ±1.

    Returns
    -------
    X : tf.Tensor, shape (N,1)
        Observed x values.
    t_flat : tf.Tensor, shape (N,)
        True latent t values (clipped to (a,b) for numerical stability).
    """
    t = tf.random.uniform([N, 1], minval=t_min, maxval=t_max, dtype=DTYPE)
    eps = tf.random.uniform([N, 1], minval=EPS_MIN, maxval=EPS_MAX, dtype=DTYPE)
    x = t + 0.3 * tf.math.sin(2.0 * np.pi * t) + eps
    t_flat = tf.squeeze(t, axis=1)
    t_flat = tf.clip_by_value(t_flat, a + 1e-6, b - 1e-6)  # clamp to domain
    X = tf.reshape(tf.squeeze(x, axis=1), [-1, 1])
    return X, t_flat

def make_datasets(X_all: tf.Tensor,
                  y_all: tf.Tensor,
                  batch_train: int=BATCH_TRAIN,
                  batch_val: int=BATCH_VAL,
                  split: float=0.9) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor, tf.Tensor, tf.data.Dataset, tf.data.Dataset]:
    """
    Shuffle/split arrays into train/validation, and create tf.data pipelines.

    Parameters
    ----------
    X_all : tf.Tensor, shape (N,1)
        All observed x samples.
    y_all : tf.Tensor, shape (N,)
        All target t samples.
    batch_train, batch_val : int
        Batch sizes for training and validation.
    split : float
        Fraction of samples used for training (e.g., 0.9 for 90/10 split).

    Returns
    -------
    (X_train, y_train, X_val, y_val, train_ds, val_ds)
        Tensors for convenience + batched datasets.
    """
    idx = tf.random.shuffle(tf.range(tf.shape(X_all)[0]))
    n_train = int(split * X_all.shape[0])
    train_idx = idx[:n_train]; val_idx = idx[n_train:]
    X_train, y_train = tf.gather(X_all, train_idx), tf.gather(y_all, train_idx)
    X_val, y_val     = tf.gather(X_all, val_idx),   tf.gather(y_all, val_idx)
    train_ds = tf.data.Dataset.from_tensor_slices((X_train, y_train)).shuffle(8192).batch(batch_train)
    val_ds   = tf.data.Dataset.from_tensor_slices((X_val, y_val)).batch(batch_val)
    return (X_train, y_train, X_val, y_val, train_ds, val_ds)

# ------------------------------------
# Model, coeffs & core ops
# ------------------------------------
def build_model(K_order: int = K, d_in: int = 1) -> tf.keras.Model:
    """
    Build an MLP that maps x → complex Chebyshev coefficients c_k(x).

    Architecture
    ------------
    Input(d_in) → Dense(256,GELU) × 3 → Dense(2*(K+1), linear)

    Output packing
    --------------
    The final linear layer packs the real and imaginary parts concatenated:
      [Re c_0..Re c_K, Im c_0..Im c_K]

    Parameters
    ----------
    K_order : int
        Degree K (there are K+1 coefficients).
    d_in : int
        Input dimension (1 for scalar x).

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
        tf.keras.layers.Dense(2 * (K_order + 1), activation=None)
    ])

def coeffs_from_net(net: tf.keras.Model, x_batch: tf.Tensor, training: bool = False) -> tf.Tensor:
    """
    Convert network outputs into complex coefficient vectors.

    Parameters
    ----------
    net : tf.keras.Model
        Model returned by `build_model`.
    x_batch : tf.Tensor, shape (B, d_in)
        Input batch.
    training : bool
        Whether to run the model in training mode (affects dropout/bn if used).

    Returns
    -------
    tf.Tensor, shape (B, K+1), complex
        Complex coefficients c_k(x) for k=0..K.
    """
    raw = net(x_batch, training=training)  # [B, 2*(K+1)]
    half = raw.shape[-1] // 2
    c_real = raw[..., :half]
    c_imag = raw[..., half:half+half]
    return tf.complex(c_real, c_imag)  # [B, K+1]

def psi_on_grid_from_coeffs(c: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate ψ_x(y) for a batch using ψ_x(y) = Σ_k c_k(x) Φ_k(y).

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex
        Coefficients for each batch item.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis matrix evaluated on the y-grid.

    Returns
    -------
    tf.Tensor, shape (B, NY), complex
        ψ_x(y_n) for each batch and grid index.
    """
    # Einstein summation: (batch,k)·(n,k) → (batch,n)
    return tf.einsum('bk,nk->bn', c, Phi_grid_c)  # [B,NY]

def coeff_norm_sq(c: tf.Tensor) -> tf.Tensor:
    """
    Analytic normalization constant Z(x)=||c(x)||² = Σ_k |c_k(x)|².

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex

    Returns
    -------
    tf.Tensor, shape (B,), real
        Per-sample squared ℓ2 norm of coefficients.
    """
    return tf.reduce_sum(tf.math.real(c * tf.math.conj(c)), axis=-1)  # [B]

# ----- Energy (smoothness) penalty -----
_KIDX = tf.constant(np.arange(K + 1), dtype=DTYPE)  # [K+1]
_K2 = tf.square(_KIDX)  # [K+1]
def coeff_energy(c: tf.Tensor) -> tf.Tensor:
    """
    Spectral kinetic-energy surrogate: E_kin(x) = Σ_k k² |c_k(x)|².

    Interpretation
    --------------
    Penalizes high-frequency Chebyshev modes; akin to an H¹-seminorm
    on ψ_x with respect to the Chebyshev basis.

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex

    Returns
    -------
    tf.Tensor, shape (B,)
        Energy per batch item.
    """
    power = tf.math.real(c * tf.math.conj(c))          # [B, K+1] = |c_k|²
    return tf.einsum('bk,k->b', power, _K2)            # Σ_k k² |c_k|²

# ----- Potential energy penalty -----
def potential_energy_from_c(c: tf.Tensor,
                            Phi_grid_c: tf.Tensor,
                            y_grid: tf.Tensor,
                            w_mu: tf.Tensor,
                            V_fn: Callable[[tf.Tensor], tf.Tensor]) -> tf.Tensor:
    """
    Compute the potential-energy expectation:
        E_pot(x) = ∫ V(t) |ψ_x(t)|² dμ(t)

    Implementation details
    ----------------------
    - ψ_x(t) obtained analytically from coefficients and basis.
    - Density |ψ|² is normalized by exact Z(x)=||c||² prior to integration.
    - Integration uses Chebyshev-measure-consistent weights `w_mu`.

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex
        Coefficients for a batch of inputs x.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex basis matrix on y-grid.
    y_grid : tf.Tensor, shape (NY,)
        Physical grid (t-grid).
    w_mu : tf.Tensor, shape (NY,)
        Quadrature weights approximating dμ.
    V_fn : Callable
        Potential function V(t).

    Returns
    -------
    tf.Tensor, shape (B,)
        Potential energy per batch item.
    """
    psi = psi_on_grid_from_coeffs(c, Phi_grid_c)     # [B, NY]
    dens = tf.math.real(psi * tf.math.conj(psi))     # [B, NY] = |ψ|²
    V = V_fn(y_grid)                                 # [NY]
    # Normalize density under dμ using analytic Z
    Z = coeff_norm_sq(c) + 1e-12                     # [B]
    pdf = dens / tf.expand_dims(Z, axis=1)           # [B, NY]
    # Weighted integral over t with dμ weights
    return tf.einsum('bn,n,n->b', pdf, V, w_mu)      # [B]

# ------------------------------------
# Optimizer warm-up (prevents tf.function var-creation)
# ------------------------------------
def warmup_optimizer(optimizer: tf.keras.optimizers.Optimizer, model: tf.keras.Model) -> None:
    """
    Build model variables and optimizer slots eagerly.

    Why?
    ----
    When training steps are `@tf.function`-compiled, creating new variables
    inside the graph raises an error. A dummy forward pass followed by a
    zero-gradient update creates all necessary variables/slots ahead of time.

    Parameters
    ----------
    optimizer : tf.keras.optimizers.Optimizer
        The optimizer used for training.
    model : tf.keras.Model
        The model to be warmed up.
    """
    _ = model(tf.zeros((1, 1), dtype=DTYPE))  # build model vars
    zero_grads = [tf.zeros_like(v) for v in model.trainable_variables]
    optimizer.apply_gradients(zip(zero_grads, model.trainable_variables))

# ------------------------------------
# Training with penalties (analytic normalization)
# ------------------------------------
@tf.function
def train_step(net: tf.keras.Model,
               xb: tf.Tensor,
               yb: tf.Tensor,
               Phi_grid_c: tf.Tensor,
               y_grid: tf.Tensor,
               w_mu: tf.Tensor,
               optimizer: tf.keras.optimizers.Optimizer,
               lambda_energy: tf.Tensor,
               lambda_pot: tf.Tensor,
               reg_coeff: float = REG_COEFF):
    """
    One optimization step: NLL (analytic normalization) + penalties + tiny L2.

    Loss
    ----
    loss = NLL
           + λ_kin * E_kin(xb)
           + λ_pot * E_pot(xb)
           + reg_coeff * ||c||² (small ridge)

    Parameters
    ----------
    net : tf.keras.Model
        Coefficient network.
    xb, yb : tf.Tensor
        Mini-batch inputs (x) and targets (t).
    Phi_grid_c : tf.Tensor
        Complex basis on the y-grid (for E_pot).
    y_grid : tf.Tensor
        y-grid for quadrature.
    w_mu : tf.Tensor
        Chebyshev-measure weights for quadrature.
    optimizer : tf.keras.optimizers.Optimizer
        Optimizer instance (e.g. Adam).
    lambda_energy, lambda_pot : tf.Tensor
        Penalty strengths.
    reg_coeff : float
        Small L2 penalty on coefficients.

    Returns
    -------
    (loss, nll, e_kin, e_pot) : tuple of tf.Tensor scalars
        Batch-averaged metrics for logging.
    """
    with tf.GradientTape() as tape:
        c = coeffs_from_net(net, xb, training=True)  # [B,K+1]

        # Likelihood numerator: |ψ(y_b)|² at observed y_b (targets)
        xi = y_to_xi(yb)
        Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
        psi_obs = tf.reduce_sum(c * tf.cast(Phi_obs, CDTYPE), axis=1)                 # [B]
        num = tf.math.real(psi_obs * tf.math.conj(psi_obs))                           # [B]

        # Analytic normalization (exact under dμ)
        Z = coeff_norm_sq(c) + 1e-12
        p = num / Z
        nll = -tf.reduce_mean(tf.math.log(p + 1e-12))

        # Penalties
        e_kin_b = coeff_energy(c)                          # [B]
        e_kin = tf.reduce_mean(e_kin_b)

        e_pot_b = potential_energy_from_c(c, Phi_grid_c, y_grid, w_mu, potential_fn)  # [B]
        e_pot = tf.reduce_mean(e_pot_b)

        # Small quadratic regularization on coefficients
        reg = reg_coeff * tf.reduce_mean(coeff_norm_sq(c))

        loss = nll + lambda_energy * e_kin + lambda_pot * e_pot + reg

    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    return loss, nll, e_kin, e_pot

@tf.function
def eval_step(net: tf.keras.Model,
              xb: tf.Tensor,
              yb: tf.Tensor,
              Phi_grid_c: tf.Tensor,
              y_grid: tf.Tensor,
              w_mu: tf.Tensor,
              lambda_energy: tf.Tensor,
              lambda_pot: tf.Tensor):
    """
    Validation step computing the same metrics as train_step, but without updates.
    """
    c = coeffs_from_net(net, xb, training=False)
    xi = y_to_xi(yb)
    Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
    psi_obs = tf.reduce_sum(c * tf.cast(Phi_obs, CDTYPE), axis=1)
    num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
    Z = coeff_norm_sq(c) + 1e-12
    p = num / Z
    nll = -tf.reduce_mean(tf.math.log(p + 1e-12))
    e_kin = tf.reduce_mean(coeff_energy(c))
    e_pot = tf.reduce_mean(potential_energy_from_c(c, Phi_grid_c, y_grid, w_mu, potential_fn))
    loss = nll + lambda_energy * e_kin + lambda_pot * e_pot + REG_COEFF * tf.reduce_mean(coeff_norm_sq(c))
    return loss, nll, e_kin, e_pot

def train_model(net: tf.keras.Model,
                train_ds: tf.data.Dataset,
                val_ds: tf.data.Dataset,
                Phi_grid_c: tf.Tensor,
                y_grid: tf.Tensor,
                w_mu: tf.Tensor,
                lambda_energy: float = 0.0,
                lambda_pot: float = 0.0,
                epochs: int = EPOCHS,
                lr: float = LR) -> Dict[str, List[float]]:
    """
    Train the SNN with analytic normalization and penalty terms.

    Parameters
    ----------
    net : tf.keras.Model
        The coefficient network.
    train_ds, val_ds : tf.data.Dataset
        Datasets yielding (x_batch, y_batch).
    Phi_grid_c : tf.Tensor
        Complex basis on the y-grid (for E_pot).
    y_grid : tf.Tensor
        y-grid for quadrature.
    w_mu : tf.Tensor
        Chebyshev-measure quadrature weights.
    lambda_energy, lambda_pot : float
        Penalty strengths for kinetic and potential terms.
    epochs : int
        Maximum number of epochs.
    lr : float
        Learning rate for Adam.

    Returns
    -------
    history : Dict[str, List[float]]
        Per-epoch metrics for train/val: loss, nll, ekin, epot.

    Notes
    -----
    - Calls warmup_optimizer to pre-create optimizer slots.
    - Supports early stopping on validation loss.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    # Warm up optimizer to pre-create slot variables (prevents tf.function error)
    warmup_optimizer(optimizer, net)

    lamE = tf.constant(lambda_energy, dtype=DTYPE)
    lamV = tf.constant(lambda_pot, dtype=DTYPE)

    hist = {"loss": [], "nll": [], "ekin": [], "epot": [], "val_loss": [], "val_nll": [], "val_ekin": [], "val_epot": []}
    best_val = np.inf; patience = 0

    t0 = time()
    for epoch in range(1, epochs + 1):
        # ---- Train ----
        losses, nlls, ekins, epots = [], [], [], []
        for xb, yb in train_ds:
            loss, nll, ek, ev = train_step(net, xb, yb, Phi_grid_c, y_grid, w_mu, optimizer, lamE, lamV, REG_COEFF)
            losses.append(loss); nlls.append(nll); ekins.append(ek); epots.append(ev)
        tr_loss = tf.reduce_mean(losses); tr_nll = tf.reduce_mean(nlls)
        tr_ek   = tf.reduce_mean(ekins);  tr_ev  = tf.reduce_mean(epots)

        # ---- Validate ----
        vlosses, vnlls, vekins, vepots = [], [], [], []
        for xb, yb in val_ds:
            l, n, ek, ev = eval_step(net, xb, yb, Phi_grid_c, y_grid, w_mu, lamE, lamV)
            vlosses.append(l); vnlls.append(n); vekins.append(ek); vepots.append(ev)
        va_loss = tf.reduce_mean(vlosses); va_nll = tf.reduce_mean(vnlls)
        va_ek   = tf.reduce_mean(vekins);  va_ev  = tf.reduce_mean(vepots)

        # ---- Log ----
        hist["loss"].append(float(tr_loss)); hist["nll"].append(float(tr_nll))
        hist["ekin"].append(float(tr_ek));   hist["epot"].append(float(tr_ev))
        hist["val_loss"].append(float(va_loss)); hist["val_nll"].append(float(va_nll))
        hist["val_ekin"].append(float(va_ek));   hist["val_epot"].append(float(va_ev))

        print(f"Epoch {epoch:03d} | tr: loss={tr_loss:.4f} nll={tr_nll:.4f} ekin={tr_ek:.4f} epot={tr_ev:.4f} "
              f"| val: loss={va_loss:.4f} nll={va_nll:.4f} ekin={va_ek:.4f} epot={va_ev:.4f}")

        # ---- Early stopping ----
        if EARLY_STOP:
            if best_val - va_loss.numpy() > EARLY_MIN_DELTA:
                best_val = va_loss.numpy(); patience = 0
            else:
                patience += 1
                if patience >= EARLY_PATIENCE:
                    print(f"Early stopping at epoch {epoch} (best val_loss={best_val:.4f})")
                    break

    print(f"Training finished in {(time()-t0):.1f}s")
    return hist

# ------------------------------------
# Endpoint-safe helpers & diagnostics
# ------------------------------------
def peel_mask(xi: np.ndarray, peel: float) -> np.ndarray:
    """
    Boolean mask for the interior band |ξ| ≤ 1 − peel.

    Parameters
    ----------
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the y-grid.
    peel : float
        Belt width to exclude near endpoints |ξ|=1.

    Returns
    -------
    np.ndarray, dtype=bool
        True in the kept interior region; False in peeled belts.
    """
    return (np.abs(xi) <= 1.0 - peel)

def normalize_columns_to_mask(pdf: np.ndarray,
                              w_mu: np.ndarray,
                              mask: np.ndarray,
                              eps: float = 1e-12) -> np.ndarray:
    """
    Column-wise renormalization so that masked integral equals 1.

    Parameters
    ----------
    pdf : np.ndarray, shape (NY, Nx)
        Densities (w.r.t. dμ) to renormalize.
    w_mu : np.ndarray, shape (NY,)
        dμ weights on rows.
    mask : np.ndarray, shape (NY,)
        True entries specify interior region used for renormalization.
    eps : float
        Numerical floor to avoid division by zero.

    Returns
    -------
    np.ndarray, shape (NY, Nx)
        Renormalized densities.
    """
    wm = w_mu[mask]                        # [Nmask]
    mass = np.einsum('iy,i->y', pdf[mask, :], wm)  # [Nx]
    scale = 1.0 / (mass + eps)             # [Nx]
    return pdf * scale[np.newaxis, :]

def kl_divergence_cols_safe(P: np.ndarray,
                            Q: np.ndarray,
                            w_mu: np.ndarray,
                            xi: np.ndarray,
                            peel: float = PEEL,
                            eps: float = KL_EPS) -> np.ndarray:
    """
    Column-wise KL(P||Q) under dμ with endpoint peel + masked renormalization.

    Parameters
    ----------
    P, Q : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ (e.g., heat matrices), columns are p(.|x_j).
    w_mu : np.ndarray, shape (NY,)
        Chebyshev-measure weights for vertical integration.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the grid, xi = y_to_xi(y_grid).
    peel : float
        Peel away a belt near |ξ|=1 to avoid weight blow-up.
    eps : float
        Clip floor to avoid log(0)/division-by-zero.

    Returns
    -------
    np.ndarray, shape (Nx,)
        Endpoint-safe KL(P||Q) for each x-column.
    """
    mask = peel_mask(xi, peel)
    wm = w_mu[mask]
    Pm = np.clip(P[mask, :], eps, None)
    Qm = np.clip(Q[mask, :], eps, None)

    # Re-normalize each column under the masked dμ weights
    ZP = np.einsum('iy,i->y', Pm, wm)
    ZQ = np.einsum('iy,i->y', Qm, wm)
    Pm /= (ZP + eps)
    Qm /= (ZQ + eps)

    # KL under masked weights
    return np.sum(Pm * (np.log(Pm) - np.log(Qm)) * wm[:, None], axis=0)

def js_divergence_cols_safe(P: np.ndarray,
                            Q: np.ndarray,
                            w_mu: np.ndarray,
                            xi: np.ndarray,
                            peel: float = PEEL,
                            eps: float = KL_EPS) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Column-wise Jensen–Shannon divergence JS(P,Q) and directional KL parts.

    Parameters
    ----------
    P, Q : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ.
    w_mu : np.ndarray, shape (NY,)
        Chebyshev-measure weights for vertical integration.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the grid.
    peel : float
        Peel belt near the endpoints |ξ|=1.
    eps : float
        Floor for log/divisions.

    Returns
    -------
    (JS, KL_PQ, KL_QP) : tuple of np.ndarray, each shape (Nx,)
        Endpoint-safe divergences per x-column.
    """
    KL_PQ = kl_divergence_cols_safe(P, Q, w_mu, xi, peel=peel, eps=eps)
    KL_QP = kl_divergence_cols_safe(Q, P, w_mu, xi, peel=peel, eps=eps)

    # JS(P,Q) = 0.5*KL(P||M) + 0.5*KL(Q||M), M = 0.5(P+Q)
    M = 0.5 * (P + Q)
    KL_PM = kl_divergence_cols_safe(P, M, w_mu, xi, peel=peel, eps=eps)
    KL_QM = kl_divergence_cols_safe(Q, M, w_mu, xi, peel=peel, eps=eps)
    JS = 0.5 * (KL_PM + KL_QM)
    return JS, KL_PQ, KL_QP

def entropy_cols_safe(P: np.ndarray,
                      w_mu: np.ndarray,
                      xi: np.ndarray,
                      peel: float = PEEL,
                      eps: float = KL_EPS) -> np.ndarray:
    """
    Endpoint-safe posterior entropy H[p(.|x)] for each x-column.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ.
    w_mu : np.ndarray, shape (NY,)
        dμ weights.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates.
    peel : float
        Peeling belt.
    eps : float
        Floor for log/divisions.

    Returns
    -------
    np.ndarray, shape (Nx,)
        Entropy per x, H = -∫ p log p dμ computed on the interior mask with
        masked renormalization applied beforehand.
    """
    mask = peel_mask(xi, peel)
    wm = w_mu[mask]
    Pm = np.clip(P[mask, :], eps, None)
    Z = np.einsum('iy,i->y', Pm, wm)
    Pm /= (Z + eps)
    return -np.sum(Pm * np.log(Pm) * wm[:, None], axis=0)

def roughness_cols_safe(P: np.ndarray,
                        y_grid: np.ndarray,
                        w_mu: np.ndarray,
                        xi: np.ndarray,
                        peel: float = PEEL) -> np.ndarray:
    """
    Endpoint-safe roughness ∫ (∂p/∂t)² dμ for each x-column.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ.
    y_grid : np.ndarray, shape (NY,)
        Physical grid in t.
    w_mu : np.ndarray, shape (NY,)
        dμ weights.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates.
    peel : float
        Peeling belt near endpoints.

    Returns
    -------
    np.ndarray, shape (Nx,)
        Roughness per x on the interior mask with masked renormalization.
    """
    # finite differences in t (rows)
    dy = float(y_grid[1] - y_grid[0])
    dpdt = np.zeros_like(P)
    dpdt[1:-1, :] = (P[2:, :] - P[:-2, :]) / (2.0 * dy)
    dpdt[0,  :] = (P[1, :] - P[0, :]) / dy
    dpdt[-1, :] = (P[-1, :] - P[-2, :]) / dy

    # normalize P on mask then compute ∫(∂p/∂t)^2 dμ on mask
    mask = peel_mask(xi, peel)
    Pn = normalize_columns_to_mask(P, w_mu, mask)
    dpdt_mask = dpdt[mask, :]
    wm = w_mu[mask]
    return np.sum((dpdt_mask ** 2) * wm[:, None], axis=0)

def potential_expectation_cols_safe(P: np.ndarray,
                                    V_grid: np.ndarray,
                                    w_mu: np.ndarray,
                                    xi: np.ndarray,
                                    peel: float = PEEL,
                                    eps: float = KL_EPS) -> np.ndarray:
    """
    Endpoint-safe E[V] = ∫ V(t) p(t|x) dμ(t) per x-column.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ.
    V_grid : np.ndarray, shape (NY,)
        Potential evaluated on the y-grid.
    w_mu : np.ndarray, shape (NY,)
        dμ weights.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates.
    peel : float
        Peeling belt.
    eps : float
        Floor for renormalization.

    Returns
    -------
    np.ndarray, shape (Nx,)
        E[V] per x computed on the interior mask with masked renormalization.
    """
    mask = peel_mask(xi, peel)
    wm = w_mu[mask]
    V = V_grid[mask]
    Pn = normalize_columns_to_mask(np.clip(P, eps, None), w_mu, mask, eps=eps)
    return np.sum(Pn[mask, :] * V[:, None] * wm[:, None], axis=0)

def boundary_mass_cols(P: np.ndarray,
                       w_mu: np.ndarray,
                       xi: np.ndarray,
                       peel: float = PEEL) -> np.ndarray:
    """
    Probability mass in the peeled belts (near endpoints) per x-column.

    Parameters
    ----------
    P : np.ndarray, shape (NY, Nx)
        Densities w.r.t. dμ.
    w_mu : np.ndarray, shape (NY,)
        dμ weights.
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates.
    peel : float
        Belt width defining the boundary region.

    Returns
    -------
    np.ndarray, shape (Nx,)
        Mass in { |ξ| > 1 - peel } per x-column.
    """
    mask_interior = peel_mask(xi, peel)
    mask_belt = ~mask_interior
    wb = w_mu[mask_belt]
    # We use unscaled P here (true density under dμ); this directly measures
    # mass leaking into the near-singular belt.
    return np.sum(P[mask_belt, :] * wb[:, None], axis=0)

# ------------------------------------
# Heat matrix & helpers
# ------------------------------------
def compute_heat_matrix(net: tf.keras.Model,
                        x_grid: np.ndarray,
                        Phi_grid_c: tf.Tensor,
                        w_mu: np.ndarray,
                        xi: np.ndarray,
                        peel: float = PEEL,
                        batch_size: int = 64,
                        normalize_to_mask: bool = NORMALIZE_COLUMNS_TO_MASK) -> np.ndarray:
    """
    Build heat map H[n, j] = p(t_n | x_j) using analytic normalization,
    with optional masked renormalization to mitigate endpoint effects.

    Steps (per x_j)
    ---------------
    1) Get coefficients c(x_j) and ψ_x(y_n) = Σ_k c_k Φ_k(y_n).
    2) Form pdf = |ψ|² / ||c||² (exact under dμ).
    3) Optionally re-normalize so that ∑_{mask} pdf * w_μ = 1 (“masked 1”),
       which stabilizes discrete integrations against the Chebyshev weight.

    Parameters
    ----------
    net : tf.keras.Model
        Trained coefficient network.
    x_grid : np.ndarray, shape (Nx,)
        X-positions where columns are evaluated.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis on the y-grid.
    w_mu : np.ndarray, shape (NY,)
        Chebyshev-measure weights (used for optional masked renorm).
    xi : np.ndarray, shape (NY,)
        Chebyshev coordinates for the y-grid.
    peel : float
        Peel width determining the interior mask.
    batch_size : int
        Batch size for vectorized inference.
    normalize_to_mask : bool
        If True, re-scales each column so that its *masked* dμ-integral is 1.

    Returns
    -------
    np.ndarray, shape (NY, Nx)
        Column-stacked conditional densities p(t|x).
    """
    ny = Phi_grid_c.shape[0]
    heat = np.zeros((ny, len(x_grid)), dtype=np.float32)
    mask = peel_mask(xi, peel)
    w_mu_np = np.asarray(w_mu, dtype=np.float64)

    for i in range(0, len(x_grid), batch_size):
        batch = x_grid[i:i+batch_size].reshape(-1,1).astype(np.float32)
        c = coeffs_from_net(net, tf.convert_to_tensor(batch, dtype=DTYPE), training=False)  # [B,K+1]
        psi = psi_on_grid_from_coeffs(c, Phi_grid_c).numpy()                                 # [B,NY]
        dens = np.real(psi * np.conj(psi))                                                  # [B,NY]
        Zs = coeff_norm_sq(c).numpy().reshape(-1,1) + 1e-12
        pdf = dens / Zs                                                                      # [B,NY]
        pdf = pdf.T                                                                          # [NY,B]

        if normalize_to_mask:
            # Enforce ∑_{mask} pdf * w_mu = 1 for each column
            wm = w_mu_np[mask]                                                               # [Nmask]
            colZ = (pdf[mask, :] * wm[:, None]).sum(axis=0) + 1e-12
            pdf = pdf / colZ[np.newaxis, :]

        heat[:, i:i+batch.shape[0]] = pdf

    return heat

# ------------------------------------
# Plotting utilities
# ------------------------------------
def plot_training_curves(history: Dict[str, Sequence[float]], tag: str) -> None:
    """
    Save training/validation curves (loss, NLL, E_kin, E_pot) for the given run.

    Parameters
    ----------
    history : Dict[str, Sequence[float]]
        Per-epoch metric lists produced by `train_model`.
    tag : str
        Descriptor used in the title and output filename.
    """
    fig, ax = make_fig((8.7,5.1), f"Training curves ({tag})", "Epoch", "value")
    ax.plot(history["loss"], label="train loss", color=PALETTE["blue"])
    ax.plot(history["nll"],  label="train nll",  color=PALETTE["green"])
    ax.plot(history["ekin"], label="train E_kin", color=PALETTE["purple"])
    ax.plot(history["epot"], label="train E_pot", color=PALETTE["red"])
    ax.plot(history["val_loss"], '--', label="val loss", color=PALETTE["blue"])
    ax.plot(history["val_nll"],  '--', label="val nll",  color=PALETTE["green"])
    ax.plot(history["val_ekin"], '--', label="val E_kin", color=PALETTE["purple"])
    ax.plot(history["val_epot"], '--', label="val E_pot", color=PALETTE["red"])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, f"train_curves_{tag}.png"), fig)

def plot_heatmaps_grid_six(y_grid: np.ndarray,
                           x_grid: np.ndarray,
                           heats: List[np.ndarray],
                           labels: List[str],
                           fname: str) -> None:
    """
    Plot a 3×2 grid of heatmaps with a shared colorbar and uniform scaling.

    Parameters
    ----------
    y_grid : np.ndarray, shape (NY,)
        Vertical axis (t).
    x_grid : np.ndarray, shape (Nx,)
        Horizontal axis (x).
    heats : list of np.ndarray
        Six heat matrices (NY×Nx).
    labels : list of str
        Per-panel titles (e.g., different λ values).
    fname : str
        Output filename.
    """
    y_np = y_grid
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')
    v_all = np.concatenate([h.ravel() for h in heats])
    vmin, vmax = 0.0, float(np.quantile(v_all, 0.995))

    fig, axes = plt.subplots(3, 2, figsize=(6.09, 5.1), sharex=True, sharey=True)
    axes = axes.ravel()
    last_hm = None
    for i, (H, ttl) in enumerate(zip(heats, labels)):
        ax = prettify(axes[i])
        hm = ax.contourf(Xg, Yg, H, 
                         levels=60, 
                         cmap="viridis", 
                         vmin=vmin, 
                         vmax=vmax)
        last_hm = hm
        ax.set_title(ttl)
        if i % 2 == 0: ax.set_ylabel("t")
        if i >= 4: ax.set_xlabel("x")

    fig.tight_layout(rect=[0,0,0.92,1])
    cax = fig.add_axes([0.935, 0.15, 0.02, 0.7])
    cb = fig.colorbar(last_hm, cax=cax)
    cb.set_label("p(t|x)  (dμ)")
    fig.suptitle("Heat maps across λ", 
                 x=0.06, y=1.02, ha="left", fontsize=9, fontweight="bold")
    savefig(os.path.join(OUT_DIR, fname), fig)

def plot_pdf_slices_overlay(y_grid: np.ndarray,
                            x_grid: np.ndarray,
                            heats: List[np.ndarray],
                            labels: List[str],
                            n_rows: int = 4,
                            n_cols: int = 2,
                            fname: str = "pdf_slices_overlay_4x2.png") -> None:
    """
    Plot a grid of 1D PDF slices p(t|x_j) at evenly spaced x_j, overlaying runs.

    Parameters
    ----------
    y_grid : np.ndarray
        t-grid.
    x_grid : np.ndarray
        x-grid; indices for slices are chosen uniformly across its span.
    heats : list of np.ndarray
        Heatmaps for each run (NY×Nx).
    labels : list of str
        Legend labels (e.g., λ settings).
    n_rows, n_cols : int
        Grid layout (n_rows*n_cols panels).
    fname : str
        Output filename.
    """
    y_np = y_grid; ny, nx = heats[0].shape
    n_panels = n_rows * n_cols
    xs_idx = np.linspace(0, nx - 1, n_panels, dtype=int)
    ymax = 0.0
    for j in xs_idx:
        for H in heats:
            ymax = max(ymax, float(np.max(H[:, j])))
    ymax *= 1.05 if ymax > 0 else 1.0

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6.34, 5.3), sharex=True, sharey=True)
    axes = axes.ravel()
    for ax, j in zip(axes, xs_idx):
        prettify(ax)
        for i, (H, lab) in enumerate(zip(heats, labels)):
            ax.plot(y_np, H[:, j], 
                    label=lab, 
                    linewidth=1.0, 
                    color=COLORS6[i % len(COLORS6)])
        ax.set_title(f"x = {x_grid[j]:.3f}")
        ax.set_ylim(0.0, ymax)
    for r in range(n_rows):
        axes[r*n_cols].set_ylabel("density (dμ)")
    for c in range(n_cols):
        axes[(n_rows-1)*n_cols + c].set_xlabel("t")
    fig.legend(labels, 
               ncol=2, 
               loc='lower center', 
               bbox_to_anchor=(0.5, -0.1),
               fontsize=8)
    
    fig.suptitle("PDF slices across λ", 
                 x=0.06, y=0.97, ha="left", fontsize=9.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    savefig(os.path.join(OUT_DIR, fname), fig)

def plot_js_to_baseline_safe(x_grid: np.ndarray,
                             heats: List[np.ndarray],
                             labels: List[str],
                             w_mu: np.ndarray,
                             xi: np.ndarray,
                             baseline_idx: int = 0,
                             peel: float = PEEL,
                             eps: float = KL_EPS,
                             fname_curves: str = "js_vs_x_to_baseline_safe.png",
                             fname_bars: str   = "js_mean_bars_safe.png") -> None:
    """
    Endpoint-safe JS(p_λ || p_base) vs x for each run, plus mean-JS bars.

    Parameters
    ----------
    x_grid : np.ndarray
        x-locations.
    heats : List[np.ndarray]
        Heatmaps (NY×Nx) for runs.
    labels : list of str
        Legend labels per run.
    w_mu : np.ndarray
        dμ weights.
    xi : np.ndarray
        Chebyshev coordinates.
    baseline_idx : int
        Index of baseline run used as Q in JS(P||Q).
    peel : float
        Peel width near endpoints.
    eps : float
        Numerical floor.
    fname_curves, fname_bars : str
        Output filenames.
    """
    base = heats[baseline_idx]
    means = []

    fig, ax = make_fig((10.2, 4.9),
        title=f"Endpoint-safe JS vs x to baseline (idx {baseline_idx})",
        xlabel="x", 
        ylabel="JS (nats)")
    for i, (H, lab) in enumerate(zip(heats, labels)):
        JS, _, _ = js_divergence_cols_safe(H, base, w_mu, xi, peel=peel, eps=eps)
        means.append(float(np.mean(JS)))
        ax.plot(x_grid, JS, 
                label=lab, 
                color=COLORS6[i % len(COLORS6)])
    ax.axhline(np.log(2.0), 
               linestyle="--", 
               linewidth=1.0, 
               color="#666666", 
               alpha=0.7,
               label="JS upper bound (ln 2)")
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, fname_curves), fig)

    fig, ax = make_fig((9.5, 4.7), "Mean JS to baseline (peeled)", "λ index", "mean JS")
    bars = ax.bar(np.arange(len(labels)), means, color=PALETTE["orange"])
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels([str(i) for i in range(len(labels))])
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10.5)
    savefig(os.path.join(OUT_DIR, fname_bars), fig)

def plot_entropy_vs_x_safe(x_grid: np.ndarray,
                           heats: List[np.ndarray],
                           labels: List[str],
                           w_mu: np.ndarray,
                           xi: np.ndarray,
                           peel: float = PEEL,
                           eps: float = KL_EPS,
                           fname: str = "entropy_vs_x_safe.png") -> None:
    """
    Plot endpoint-safe entropy curves vs x for multiple runs.

    Parameters
    ----------
    x_grid : np.ndarray
        x-locations.
    heats : list of np.ndarray
        Heat maps (NY×Nx).
    labels : list of str
        Legend labels per run.
    w_mu, xi : np.ndarray
        dμ weights and Chebyshev coordinates.
    peel, eps : float
        Peel width and numerical floor.
    fname : str
        Output filename.
    """
    fig, ax = make_fig((10.2,4.9), "Posterior entropy vs x (endpoint-safe)", "x", "H[p(.|x)]")
    for i, (H, lab) in enumerate(zip(heats, labels)):
        ent = entropy_cols_safe(H, w_mu, xi, peel=peel, eps=eps)
        ax.plot(x_grid, ent, 
                label=lab, 
                color=COLORS6[i % len(COLORS6)])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, fname), fig)

def plot_roughness_vs_x_safe(y_grid: np.ndarray,
                             x_grid: np.ndarray,
                             heats: List[np.ndarray],
                             labels: List[str],
                             w_mu: np.ndarray,
                             xi: np.ndarray,
                             peel: float = PEEL,
                             fname: str = "roughness_vs_x_safe.png") -> None:
    """
    Plot endpoint-safe roughness ∫(∂p/∂t)^2 dμ vs x for each run.

    Parameters
    ----------
    y_grid, x_grid : np.ndarray
        t- and x- grids.
    heats : list of np.ndarray
        Heat maps.
    labels : list of str
        Legend labels.
    w_mu, xi : np.ndarray
        dμ weights and Chebyshev coordinates.
    peel : float
        Peel width for endpoint belt.
    fname : str
        Output filename.
    """
    fig, ax = make_fig((10.2,4.9), "Spatial roughness ∫(∂p/∂t)^2 dμ vs x (peeled)", "x", "roughness")
    for i, (H, lab) in enumerate(zip(heats, labels)):
        rough = roughness_cols_safe(H, y_grid, w_mu, xi, peel=peel)
        ax.plot(x_grid, 
                rough, 
                label=lab, 
                color=COLORS6[i % len(COLORS6)])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, fname), fig)

def plot_potential_expectation_vs_x_safe(heats: List[np.ndarray],
                                         V_grid: np.ndarray,
                                         w_mu: np.ndarray,
                                         x_grid: np.ndarray,
                                         labels: List[str],
                                         xi: np.ndarray,
                                         peel: float = PEEL,
                                         fname: str = "potential_expectation_vs_x_safe.png") -> None:
    """
    Plot endpoint-safe E[V] vs x for each run.

    Parameters
    ----------
    heats : list of np.ndarray
        Heat maps (NY×Nx).
    V_grid : np.ndarray, shape (NY,)
        Potential on grid.
    w_mu : np.ndarray, shape (NY,)
        dμ weights.
    x_grid : np.ndarray
        x-locations.
    labels : list of str
        Legend labels.
    xi : np.ndarray
        Chebyshev coordinates.
    peel : float
        Peel width near endpoints.
    fname : str
        Output filename.
    """
    fig, ax = make_fig((10.2,4.9), "Potential energy expectation E[V] vs x (peeled)", "x", "E[V]")
    for i, (H, lab) in enumerate(zip(heats, labels)):
        E = potential_expectation_cols_safe(H, V_grid, w_mu, xi, peel=peel, eps=KL_EPS)
        ax.plot(x_grid, E, 
                label=lab, 
                color=COLORS6[i % len(COLORS6)])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, fname), fig)

def plot_boundary_mass(x_grid: np.ndarray,
                       heats: List[np.ndarray],
                       labels: List[str],
                       w_mu: np.ndarray,
                       xi: np.ndarray,
                       peel: float = PEEL,
                       fname_curves: str = "boundary_mass_vs_x.png",
                       fname_bars: str   = "boundary_mass_mean_bars.png") -> None:
    """
    Plot boundary mass (probability in peeled belts) vs x and mean bars.

    Parameters
    ----------
    x_grid : np.ndarray
        x-locations.
    heats : list of np.ndarray
        Heat maps (NY×Nx).
    labels : list of str
        Legend labels.
    w_mu, xi : np.ndarray
        dμ weights and Chebyshev coordinates.
    peel : float
        Peel width near endpoints.
    fname_curves, fname_bars : str
        Output filenames.
    """
    fig, ax = make_fig((10.2,4.9), f"Boundary mass vs x (belt |ξ|>1-{peel:g})", "x", "mass")
    means = []
    for i, (H, lab) in enumerate(zip(heats, labels)):
        mass = boundary_mass_cols(H, w_mu, xi, peel=peel)
        means.append(float(np.mean(mass)))
        ax.plot(x_grid, mass, 
                label=lab, 
                color=COLORS6[i % len(COLORS6)])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, fname_curves), fig)

    fig, ax = make_fig((9.5, 4.7), "Mean boundary mass (peeled belts)", "λ index", "mean mass")
    bars = ax.bar(np.arange(len(labels)), means, color=PALETTE["red"])
    ax.set_xticks(np.arange(len(labels))); ax.set_xticklabels([str(i) for i in range(len(labels))])
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=10.5)
    savefig(os.path.join(OUT_DIR, fname_bars), fig)

# ------------------------------------
# Main
# ------------------------------------
def main():
    """
    Run a λ-sweep adding spectral (kinetic) and/or potential penalties to an
    analytically normalized SNN, produce heat maps, and export endpoint-safe
    diagnostics.

    Workflow
    --------
    1) Seed RNGs and set figure style.
    2) Construct y-grid, Chebyshev basis Φ_k(y), and dμ weights; compute ξ.
    3) Generate synthetic (x,t) data and split into train/val datasets.
    4) For each λ in LAMBDA_LIST (for the chosen SWEEP_KIND):
         - Train the SNN with penalties (analytic normalization).
         - Save training curves.
         - Evaluate and save the heat map p(t|x) on a shared x-grid with
           masked column renormalization for endpoint stability.
    5) Plot summary figures:
         - 3×2 grid of heatmaps (shared color scale).
         - 4×2 grid of PDF slices at 8 x-locations (overlay across λ).
         - Endpoint-safe: JS to baseline, entropy, roughness, E[V], boundary mass.

    Outputs
    -------
    All figures (.png) and intermediate arrays (.npy) are saved to OUT_DIR.
    """
    set_seeds(SEED); set_plot_style()

    # Grids, basis, weights
    y_grid_tf = build_grids(A, B, NY, DTYPE)
    y_grid = y_grid_tf.numpy()
    Phi_grid_c = build_basis_on_grid(y_grid_tf, K, DTYPE, CDTYPE, A, B)  # [NY,K+1]
    w_mu_tf = chebyshev_measure_weights(y_grid_tf, a=A, b=B, dtype=DTYPE)   # [NY]
    w_mu = w_mu_tf.numpy()
    xi = y_to_xi(y_grid_tf).numpy()
    V_grid = potential_fn(y_grid_tf).numpy()

    # Data & datasets
    X_all, y_all = make_inverse_dataset(N_TOTAL, T_MIN, T_MAX, A, B)
    _, _, _, _, train_ds, val_ds = make_datasets(X_all, y_all, BATCH_TRAIN, BATCH_VAL, split=0.9)

    # Shared x-grid for heatmaps (cover observed range)
    x_min, x_max = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
    nx = 201
    x_grid = np.linspace(x_min, x_max, nx, dtype=np.float32)

    # Sweep
    print(f"\n=== λ-sweep ({SWEEP_KIND}) with values: {LAMBDA_LIST} ===\n")
    heats: List[np.ndarray] = []
    histories: List[Dict[str, List[float]]] = []
    labels: List[str] = []

    for lam in LAMBDA_LIST:
        tf.keras.backend.clear_session()
        set_seeds(SEED)

        net = build_model(K, d_in=1)
        if SWEEP_KIND == "energy":
            lamE, lamV = float(lam), float(FIXED_LAMBDA_OTHER)
            tag = f"$λ_{{kin}}$={lam:.1e}  $λ_{{pot}}$={lamV:.1e}"
        else:
            lamE, lamV = float(FIXED_LAMBDA_OTHER), float(lam)
            tag = f"$λ_{{kin}}$={lamE:.1e}  $λ_{{pot}}$={lam:.1e}"

        print(f"Training with {tag} ...")
        hist = train_model(net, train_ds, val_ds, Phi_grid_c, y_grid_tf, w_mu_tf,
                           lambda_energy=lamE, lambda_pot=lamV, epochs=EPOCHS, lr=LR)
        plot_training_curves(hist, tag=tag)

        print("Computing heat matrix (endpoint-stable columns)...")
        heat = compute_heat_matrix(net, x_grid, Phi_grid_c, w_mu, xi, peel=PEEL,
                                   batch_size=64, normalize_to_mask=NORMALIZE_COLUMNS_TO_MASK)
        heats.append(heat); histories.append(hist); labels.append(tag)
        np.save(os.path.join(OUT_DIR, f"heat_lambda_{len(labels)-1}.npy"), heat)
        print("Done.\n")

    # 3x2 grid of heatmaps with shared color scale (first 6 runs expected)
    plot_heatmaps_grid_six(y_grid, x_grid, heats[:6], labels[:6], fname="heatmaps_grid_3x2.png")

    # Overlay PDF slices across λ
    plot_pdf_slices_overlay(y_grid, x_grid, heats[:6], labels[:6],
                            n_rows=4, n_cols=2, fname="plot_pdf_slices_overlay_4x2.png")

    # ===== Endpoint-safe diagnostics =====
    plot_js_to_baseline_safe(x_grid, heats, labels, w_mu, xi,
                             baseline_idx=0, peel=PEEL, eps=KL_EPS,
                             fname_curves="plot_js_vs_x_to_baseline_safe.png",
                             fname_bars="plot_js_mean_bars_safe.png")

    plot_entropy_vs_x_safe(x_grid, heats, labels, w_mu, xi,
                           peel=PEEL, eps=KL_EPS,
                           fname="plot_entropy_vs_x_safe.png")

    plot_roughness_vs_x_safe(y_grid, x_grid, heats, labels,
                             w_mu, xi, peel=PEEL,
                             fname="plot_roughness_vs_x_safe.png")

    plot_potential_expectation_vs_x_safe(heats, V_grid, w_mu, x_grid, labels,
                                         xi, peel=PEEL,
                                         fname="plot_potential_expectation_vs_x_safe.png")

    plot_boundary_mass(x_grid, heats, labels, w_mu, xi, peel=PEEL,
                       fname_curves="plot_boundary_mass_vs_x.png",
                       fname_bars="plot_boundary_mass_mean_bars.png")

    # Compact overlay of final val metrics:
    final_val = [(h["val_loss"][-1], h["val_nll"][-1], h["val_ekin"][-1], h["val_epot"][-1]) for h in histories]
    idx = np.arange(len(labels))
    fig, ax = make_fig((10.8,4.9), "Final validation metrics by λ", "λ index", "value")
    w = 0.18
    ax.bar(idx-1.5*w, [v[0] for v in final_val], width=w, label="val loss", color=PALETTE["blue"])
    ax.bar(idx-0.5*w, [v[1] for v in final_val], width=w, label="val nll",  color=PALETTE["green"])
    ax.bar(idx+0.5*w, [v[2] for v in final_val], width=w, label="val E_kin", color=PALETTE["purple"])
    ax.bar(idx+1.5*w, [v[3] for v in final_val], width=w, label="val E_pot", color=PALETTE["red"])
    ax.set_xticks(idx); ax.set_xticklabels([str(i) for i in range(len(labels))])
    ax.legend(loc="best")
    savefig(os.path.join(OUT_DIR, "final_val_metrics_bars.png"), fig)

    print("\nDone. Outputs saved to:", OUT_DIR)

if __name__ == "__main__":
    main()