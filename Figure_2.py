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
SNN — Reference Implementation - Trapezoidal Rule (Normalization) 

(Figure 2 in arXiv paper "Schrödinger Neural Network and Uncertainty Quantification: Quantum Machine")

This self-contained script builds and trains a Schrödinger Neural Network (SNN) that
represents conditional probability densities p(t | x) via a complex-valued wavefunction
ψ_x(t) expanded in a (scaled) Chebyshev T_k basis. The squared magnitude |ψ_x(t)|^2
defines an (unnormalized) density over the output domain t ∈ [A, B]; the script uses
numerical quadrature (trapezoidal rule on a uniform grid) to compute the normalization
constant Z(x) and form p(t | x) = |ψ_x(t)|^2 / Z(x).

Pipeline overview
-----------------
1) Build the output grid t (named y in code) and corresponding trapezoidal weights.
2) Construct the Chebyshev basis T_k(ξ) on ξ ∈ [-1, 1] with L2-normalization factors
   kappa_k so that basis functions are numerically well-scaled.
3) Generate an inverse-problem dataset from x = t + 0.3*sin(2πt) + ε with uniform
   noise ε ∈ [EPS_MIN, EPS_MAX], where t ∈ [T_MIN, T_MAX].
4) Define and train an SNN that predicts complex Chebyshev coefficients c_k(x) = a_k(x) + i b_k(x).
   The network outputs 2*(K+1) real values that are combined into complex coefficients.
5) Compute the posterior field p(t | x) on a grid of x for visualization.
6) Produce a single 3×2 figure with panels:
   (a) Training curves: total loss (NLL+reg), train NLL, val NLL
   (b) Heatmap of p(t|x) with training data overlay
   (c) Real/imag parts of ψ(t) at a probe x
   (d) Posterior samples vs. SNN PDF at an entropy-selected x
   (e) Coefficient magnitudes |c_k| at the probe x
   (f) Coefficient phases arg(c_k) at the probe x

Notation
--------
- y: output domain coordinate (physics-style t), discretized as a uniform grid on [A,B].
- ξ: affine map of y to the Chebyshev domain [-1,1]; ξ = (2*(y - A)/(B - A)) - 1.
- Φ_k(y): scaled Chebyshev basis function kappa_k * T_k(ξ(y)), stacked as columns (Φ_grid).
- ψ_x(y) = Σ_k c_k(x) Φ_k(y): wavefunction predicted by the SNN for input x.
- p(t|x) ~ |ψ_x(t)|^2, normalized by trapezoidal quadrature to integrate to 1 on [A,B].

Implementation notes
--------------------
- Complex arithmetic is implemented with tf.complex64 for efficiency.
- Numerical stability: tiny epsilons (1e-12) are added before logs/divisions.
- Regularization: L2 penalty on coefficient energy Σ_k |c_k|^2 helps avoid overfitting.
- Vectorization: einsum and batched operations are used for speed.

Outputs
-------
- Directory OUT_DIR (default "snn_3x2_outputs") is created if needed.
- Composite figure saved to OUT_DIR/figure_3x2_composite.png.
"""


# -----------------------------------------------------------------------------
# Measure & Grid Conventions (Important)
# -----------------------------------------------------------------------------
# Chebyshev polynomials T_k are defined on the canonical variable ξ ∈ [-1, 1].
# In this implementation, we do NOT work on a raw ξ-grid. Instead:
#   1) We build a UNIFORM grid in the physical output variable y ∈ [A, B].
#   2) We map that y-grid into ξ via the linear bijection ξ(y) = 2*(y - A)/(B - A) - 1.
#   3) We evaluate basis functions at ξ(y) and keep the samples indexed by y.
#
# Consequence:
#   - psi_grid[b, n] = ψ_{x_b}(y_n) is the wavefunction sampled at y_n.
#   - dens_grid[b, n] = |ψ_{x_b}(y_n)|^2 is the density sampled at y_n.
#
# Normalization:
#   - We want p(y | x) to integrate to 1 with respect to Lebesgue dy.
#   - Therefore we approximate ∫_A^B |ψ_x(y)|^2 dy using TRAPEZOIDAL weights in y.
#     Z(x) ≈ Σ_n |ψ_x(y_n)|^2 * trap_w[n].
#   - This is exactly what norm_const_from_coeffs() computes.
#
# Change-of-variables check (why this is mathematically consistent):
#   If you normalized in ξ instead, Z_ξ = ∫ |ψ_x(ξ)|^2 dξ, then Z_ξ = (2/(B - A)) * Z_y.
#   The Jacobian 2/(B - A) cancels when forming p(y|x) from p(ξ|x), so the final
#   density in y is the SAME either way—as long as you're consistent.
#
# Alternative measures (not used here):
#   - If you wanted orthogonality under the Chebyshev weighted measure dμ(ξ) =
#     w(ξ) dξ with w(ξ) = (1 - ξ^2)^(-1/2), you'd integrate with composite weights:
#       trap_w * w(ξ(y)) * (2/(B - A)).
#   - This script intentionally uses Lebesgue dy for clarity and generality.
# -----------------------------------------------------------------------------


import os
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import tensorflow as tf

# Matplotlib 
import matplotlib
matplotlib.use("Agg")  # Headless rendering for scripts/servers
import matplotlib.pyplot as plt

# --------------------------
# Global configuration
# --------------------------
SEED = 7
DTYPE = tf.float32     # Real dtype for inputs, grids, and real-valued ops
CDTYPE = tf.complex64  # Complex dtype for wavefunction coefficients and ψ

OUT_DIR = "snn_3x2_outputs"
os.makedirs(OUT_DIR, exist_ok=True)

# Output domain and Chebyshev setup
A, B = -2.0, 2.0       # y-domain (t-domain) bounds
K = 24                 # Maximum Chebyshev index (K+1 basis functions)
NY = 401               # Number of uniform y-grid points for quadrature and plots

# Dataset parameters
N_TOTAL = 10000
T_MIN, T_MAX = -1.5, 1.5
EPS_MIN, EPS_MAX = -0.1, 0.1

# Training parameters
EPOCHS = 150
BATCH_TRAIN = 128
BATCH_VAL = 256
LR = 1e-3
REG_COEFF = 1e-5       # L2 penalty on coefficient energy

# Okabe–Ito palette (colorblind-friendly)
PALETTE: Dict[str, str] = {
    "blue":   "#0072B2",
    "orange": "#E69F00",
    "green":  "#009E73",
    "red":    "#D55E00",
    "purple": "#CC79A7",
    "yellow": "#F0E442",
    "black":  "#000000",
    "gray":   "#7F7F7F",
}

# --------------------------
# Utilities & styling
# --------------------------
def set_seeds(seed: int = SEED) -> None:
    """
    Set NumPy and TensorFlow RNG seeds for reproducibility.

    Parameters
    ----------
    seed : int, optional
        Random seed to use for all libraries that support it. Default is SEED.

    Notes
    -----
    Reproducibility across hardware/platforms is not guaranteed in TF,
    but setting seeds improves determinism of pseudo-random components.
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)


def set_plot_style() -> None:
    """
    Configure Matplotlib aesthetics for cleaner, publication-friendly plots.

    Notes
    -----
    - Sets fonts, grid styles, and colors for a light background theme.
    - Keeps default figure DPI set by savefig unless overridden.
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
        "lines.linewidth": 1.8,
        "lines.markersize": 5.0,
        "font.family": "DejaVu Sans",
    })


def prettify_axes(ax: plt.Axes) -> plt.Axes:
    """
    Apply lightweight styling to a single Matplotlib Axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes object to style.

    Returns
    -------
    matplotlib.axes.Axes
        The same Axes with updated spine visibility and tick colors.

    Notes
    -----
    Top/right spines are hidden for a cleaner look; tick colors are darkened.
    """
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color("#444444")
    ax.spines['bottom'].set_color("#444444")
    ax.tick_params(colors="#333333")
    return ax


def savefig(path: str, fig: Optional[plt.Figure] = None, dpi: Optional[int] = None) -> None:
    """
    Save the current or provided Matplotlib figure to disk and close it.

    Parameters
    ----------
    path : str
        Destination file path (including extension, e.g., .png).
    fig : matplotlib.figure.Figure, optional
        Figure to save. If None, uses the current active figure.
    dpi : int, optional
        Override dots-per-inch setting for this save only.

    Notes
    -----
    Uses bbox_inches='tight' to reduce whitespace. Closes the figure to
    free memory in long-running scripts.
    """
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)

# --------------------------
# Chebyshev tools & grids
# --------------------------

def build_grids(a: float = A, b: float = B, ny: int = NY, dtype=DTYPE) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Build a uniform y-grid on [a, b] and trapezoidal-rule weights.

    The returned trap_w approximates integration with respect to dy:
        ∫_a^b g(y) dy  ≈  Σ_n g(y_n) * trap_w[n].

    Even though Chebyshev T_k lives on ξ ∈ [-1, 1], we will evaluate T_k at ξ(y)
    and keep values indexed by y. Hence pairing with dy-weights is the correct
    normalization for a density p(y|x).

    Parameters
    ----------
    a, b : float
        Domain bounds such that y ∈ [a, b].
    ny : int
        Number of grid points. Must be ≥ 2 for trapezoidal rule.
    dtype : tf.DType
        TensorFlow dtype for y-grid and weights.

    Returns
    -------
    y_grid : tf.Tensor, shape (ny,)
        Equally spaced points from a to b inclusive.
    trap_w : tf.Tensor, shape (ny,)
        Trapezoidal quadrature weights summing to (b - a).

    Notes
    -----
    - The trapezoidal rule uses half-weights at the endpoints.
    - These weights are later used to normalize |ψ|^2 and compute expectations.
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
    Affine map y → ξ(y) = 2*(y - a)/(b - a) - 1.

    Note: We DO NOT integrate in ξ in this script; we integrate in y with trap_w.
    Therefore we don't need to explicitly multiply by the Jacobian dξ/dy = 2/(b - a)
    anywhere—normalization is done directly in y.

    Parameters
    ----------
    y : tf.Tensor
        Points on [a, b].
    a, b : float
        Domain bounds.

    Returns
    -------
    tf.Tensor
        Mapped points ξ = (2*(y - a)/(b - a)) - 1.
    """
    return (2.0 * (y - a) / (b - a)) - 1.0


def chebyshev_basis_T(xi: tf.Tensor, K_order: int = K, dtype=DTYPE) -> tf.Tensor:
    """
    Evaluate Chebyshev polynomials of the first kind {T_0, ..., T_K} at ξ.

    Parameters
    ----------
    xi : tf.Tensor, shape (...,)
        Points in [-1, 1] where the basis is evaluated.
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
    Uses the recurrence T_{k+1}(ξ) = 2 ξ T_k(ξ) - T_{k-1}(ξ).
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
    Provide L2-normalization-like scaling factors for Chebyshev T_k basis.

    Parameters
    ----------
    K_order : int
        Maximum degree K.
    dtype : tf.DType
        Output dtype.

    Returns
    -------
    tf.Tensor, shape (K_order+1,)
        Scaling coefficients kappa_k, with kappa_0 = 1/√π and kappa_k = √(2/π) for k ≥ 1.

    Rationale
    ---------
    The scaling mirrors orthonormality on [-1,1] under the Chebyshev weight (1/√(1-ξ^2)),
    but here it primarily serves to keep columns of the basis similarly scaled for
    stable learning. Exact orthogonality is not required because we normalize |ψ|^2
    numerically.
    """
    kappa = np.ones(K_order + 1, dtype=np.float32) * np.sqrt(2.0 / np.pi)
    kappa[0] = 1.0 / np.sqrt(np.pi)
    return tf.constant(kappa, dtype=dtype)


def build_basis_on_grid(
    y_grid: tf.Tensor,
    K_order: int = K,
    dtype=DTYPE,
    cdtype=CDTYPE,
    a: float = A,
    b: float = B
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Build the scaled Chebyshev basis on a given y-grid.

    Although T_k is defined on ξ ∈ [-1, 1], here we COMPOSE with ξ(y):
        Φ_k(y) = κ_k * T_k( ξ(y) ).
    The arrays we return are thus functions of y, sampled at the y-grid nodes.

    This is why later 'psi_grid' and 'dens_grid' are on the y-grid and can be
    integrated using trapezoidal dy-weights to obtain Z(x) = ∫ |ψ_x(y)|^2 dy.

    Parameters
    ----------
    y_grid : tf.Tensor, shape (NY,)
        Uniform grid on [a, b].
    K_order : int
        Maximum Chebyshev degree.
    dtype : tf.DType
        Real dtype for the real-valued basis.
    cdtype : tf.DType
        Complex dtype for the complex-valued basis used with complex coefficients.
    a, b : float
        Domain bounds.

    Returns
    -------
    Phi_grid : tf.Tensor, shape (NY, K_order+1)
        Real-valued basis Φ_k(y) stacked column-wise.
    Phi_grid_c : tf.Tensor, shape (NY, K_order+1)
        Complex-casted basis for use with complex coefficients.

    Notes
    -----
    Φ_k(y) = kappa_k * T_k(ξ(y)). The complex copy avoids repeated casting.
    """
    xi_grid = y_to_xi(y_grid, a=a, b=b)
    Phi_grid = chebyshev_basis_T(xi_grid, K_order=K_order, dtype=dtype) * cheb_kappa(K_order=K_order, dtype=dtype) # (NY, K+1) ∘ broadcast (K+1,)
    Phi_grid_c = tf.cast(Phi_grid, cdtype)
    return Phi_grid, Phi_grid_c

# --------------------------
# SNN model & helpers
# --------------------------
def build_model(K_order: int = K, d_in: int = 1) -> tf.keras.Model:
    """
    Create a simple MLP that maps x ↦ [Re c_0, ..., Re c_K, Im c_0, ..., Im c_K].

    Parameters
    ----------
    K_order : int
        Maximum Chebyshev degree; output size is 2*(K_order+1).
    d_in : int
        Dimensionality of input x (1 here).

    Returns
    -------
    tf.keras.Model
        Keras Sequential model with GELU activations.

    Notes
    -----
    The model intentionally has no output activation so coefficients are unconstrained.
    The learned representation forms a complex-valued wavefunction via c_k(x).
    """
    return tf.keras.Sequential([
        tf.keras.layers.Input(shape=(d_in,)),
        tf.keras.layers.Dense(256, activation="gelu"),
        tf.keras.layers.Dense(256, activation="gelu"),
        tf.keras.layers.Dense(256, activation="gelu"),
        tf.keras.layers.Dense(2 * (K_order + 1), activation=None),
    ])


def coeffs_from_net(net: tf.keras.Model, x_batch: tf.Tensor,
                    K_order: int = K, training: bool = False) -> tf.Tensor:
    """
    Convert raw network outputs into complex coefficient vectors c(x).

    Parameters
    ----------
    net : tf.keras.Model
        Trained or untrained MLP mapping x to 2*(K+1) reals.
    x_batch : tf.Tensor, shape (B, d_in)
        Batch of inputs.
    K_order : int
        Maximum Chebyshev degree.
    training : bool
        Forward pass flag (affects Dropout/BN if present; here only Dense layers).

    Returns
    -------
    tf.Tensor, shape (B, K_order+1), dtype=CDTYPE
        Complex coefficients c_k = Re + i Im for each input in the batch.
    """
    raw = net(x_batch, training=training)
    c_real = raw[..., :K_order + 1]
    c_imag = raw[..., K_order + 1:]
    return tf.complex(c_real, c_imag)



def psi_on_grid_from_coeffs(c: tf.Tensor, Phi_grid_c: tf.Tensor) -> tf.Tensor:
    """
    Evaluate ψ_x(y) on the y-grid for a batch of inputs.

    Shapes:
      - c:         (B, K+1)     complex coefficients for each input x_b
      - Phi_grid:  (NY, K+1)    basis columns Φ_k(y_n) sampled at y_n
      - psi_grid:  (B, NY)      ψ_{x_b}(y_n) for all b, n

    Because Φ_k(y) = κ_k T_k(ξ(y)), psi_grid is explicitly a function of y,
    sampled at y-grid nodes. It is NOT a raw ξ-grid evaluation.

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex
        Complex Chebyshev coefficients for each input.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis evaluated on the y-grid.

    Returns
    -------
    tf.Tensor, shape (B, NY), complex
        Wavefunction values ψ_x(y_n) for each batch element and grid point.

    Notes
    -----
    Implements ψ = c @ Φ^T. Using einsum('bk,nk->bn') for clarity and speed.
    """
    return tf.einsum('bk,nk->bn', c, Phi_grid_c)


def norm_const_from_coeffs(c: tf.Tensor, Phi_grid_c: tf.Tensor, trap_w: tf.Tensor) -> tf.Tensor:
    """
    Compute normalization constants Z(x) = ∫_A^B |ψ_x(y)|^2 dy via trapezoidal rule.

    Why this is correct here:
      - dens_grid[b, n] = |ψ_{x_b}(y_n)|^2 are samples on the y-grid.
      - trap_w[n] are trapezoidal weights for dy on [A, B].
      - Therefore: Z(x_b) ≈ Σ_n |ψ_{x_b}(y_n)|^2 * trap_w[n] ≈ ∫ |ψ_{x_b}(y)|^2 dy.

    Change-of-variables sanity check:
      If you normalized in ξ instead, with Z_ξ = ∫ |ψ_x(ξ)|^2 dξ, then
          Z_ξ = (2/(B - A)) * Z_y.
      When forming p_y(y|x) from p_ξ(ξ|x), the Jacobian dξ/dy = 2/(B - A) cancels,
      yielding the same p_y(y|x). Hence integrating in y is fully consistent.

    Alternative measures (not used in this file):
      - Lebesgue in ξ: use weights  (2/(B - A)) * trap_w.
      - Chebyshev-weighted dμ(ξ) = w(ξ) dξ with w(ξ)=(1-ξ^2)^(-1/2):
            xi_grid = y_to_xi(y_grid)
            jac     = 2.0 / (B - A)
            w_mu    = 1.0 / tf.sqrt(1.0 - tf.square(xi_grid))
            w_comp  = trap_w * w_mu * jac
            Z_mu    = einsum('bn,n->b', dens_grid, w_comp)
      Choose ONE measure and keep it consistent across Z and p.

    Parameters
    ----------
    c : tf.Tensor, shape (B, K+1), complex
        Complex Chebyshev coefficients.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Basis on y-grid.
    trap_w : tf.Tensor, shape (NY,), real
        Trapezoidal weights on y-grid.

    Returns
    -------
    tf.Tensor, shape (B,), real
        Normalization constants Z for each batch element.

    Notes
    -----
    - ψ is evaluated on the grid, squared magnitude is integrated with weights.
    - Small epsilons should be added by callers where division occurs.
    """
    psi_grid = psi_on_grid_from_coeffs(c, Phi_grid_c)
    dens_grid = tf.math.real(psi_grid * tf.math.conj(psi_grid))
    Z = tf.einsum('bn,n->b', dens_grid, trap_w)
    return Z


def pdf_on_grid_for_x_scalar(net: tf.keras.Model,
                             x_single: float,
                             Phi_grid_c: tf.Tensor,
                             trap_w: tf.Tensor) -> np.ndarray:
    """
    Returns p(y | x_single) sampled on the y-grid:

      - We evaluate ψ at y-grid nodes, square to get dens(y_n) = |ψ(y_n)|^2,
        compute Z = Σ_n dens(y_n) * trap_w[n], then return dens / Z.

      - Because both dens and trap_w live in y, the discrete PDF integrates to ~1:
            Σ_n p(y_n|x) * trap_w[n] ≈ 1.

    Parameters
    ----------
    net : tf.keras.Model
        Trained SNN model.
    x_single : float
        Scalar input x.
    Phi_grid_c : tf.Tensor
        Complex basis on y-grid.
    trap_w : tf.Tensor
        Trapezoidal weights on y-grid.

    Returns
    -------
    np.ndarray, shape (NY,)
        Normalized density values p(t|x_single) on the grid.

    Notes
    -----
    Adds a small epsilon in normalization denominator for numerical stability.
    """
    x_tf = tf.convert_to_tensor(np.array([x_single], dtype=np.float32).reshape(1, -1), dtype=DTYPE)
    c = coeffs_from_net(net, x_tf, training=False)
    psi = psi_on_grid_from_coeffs(c, Phi_grid_c)[0]
    dens = tf.math.real(psi * tf.math.conj(psi)).numpy()
    Z = np.sum(dens * trap_w.numpy())
    return dens / (Z + 1e-12)

# --------------------------
# Data generation & datasets
# --------------------------
def make_inverse_dataset(N: int = N_TOTAL,
                         t_min: float = T_MIN,
                         t_max: float = T_MAX,
                         a: float = A,
                         b: float = B) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Generate an inverse-problem dataset (X, t) with a nonlinear forward map.

    Forward model
    -------------
    x = t + 0.3 * sin(2π t) + ε,   ε ~ Uniform[EPS_MIN, EPS_MAX],
    with t ~ Uniform[t_min, t_max].

    Parameters
    ----------
    N : int
        Total number of samples to generate.
    t_min, t_max : float
        Range for t (true latent variable) sampling.
    a, b : float
        Hard clip bounds for t to ensure it lives inside the output domain [a,b]
        used by the basis and quadrature.

    Returns
    -------
    X : tf.Tensor, shape (N, 1)
        Observations x.
    t_flat : tf.Tensor, shape (N,)
        True t values (clipped to (a, b) for numerical consistency).

    Notes
    -----
    Clipping avoids evaluating the basis slightly beyond [a,b] due to noise
    or chosen t-range. A tiny margin (1e-6) keeps t within open interval.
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
    X_all : tf.Tensor, shape (N, 1)
        All inputs x.
    y_all : tf.Tensor, shape (N,)
        All targets t.
    batch_train : int
        Batch size for training dataset.
    batch_val : int
        Batch size for validation dataset.
    split : float
        Fraction of data used for training (remainder for validation).

    Returns
    -------
    X_train, y_train, X_val, y_val, train_ds, val_ds : tuple
        Train/val splits (tensors) and their batched tf.data.Dataset objects.

    Notes
    -----
    - Training dataset is shuffled; validation is not shuffled.
    - A modest shuffle buffer (8192) balances randomness and memory usage.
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

# --------------------------
# Training loop
# --------------------------
@tf.function
def train_step(net, xb, yb, Phi_grid_c, trap_w, optimizer, reg_coeff=REG_COEFF):
    """
    One optimization step over a mini-batch for maximum-likelihood training.

    Objective
    ---------
    Minimize negative log-likelihood (NLL) under the model p(t|x) ∝ |ψ_x(t)|^2,
    plus an L2 penalty on coefficient energy to regularize:

        loss = -E_{(x,t)} [ log p(t|x) ] + reg_coeff * E_x [ Σ_k |c_k(x)|^2 ]

    Implementation details
    ----------------------
    - ψ_x(t_obs) is computed analytically via the basis at the observed t values.
    - Z(x) is computed numerically on the fixed y-grid with trapezoidal weights.
    - The per-sample likelihood is p = |ψ_x(t_obs)|^2 / Z(x).
    - Small epsilon (1e-12) is added to p and Z(x) for numerical stability.

    Parameters
    ----------
    net : tf.keras.Model
        The SNN model.
    xb : tf.Tensor, shape (B, 1)
        Mini-batch inputs.
    yb : tf.Tensor, shape (B,)
        Mini-batch targets (true t).
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex basis on the y-grid for computing Z(x).
    trap_w : tf.Tensor, shape (NY,)
        Trapezoidal weights on the y-grid.
    optimizer : tf.keras.optimizers.Optimizer
        Optimizer (e.g., Adam).
    reg_coeff : float
        Coefficient for L2 regularization on c.

    Returns
    -------
    loss : tf.Tensor, scalar
        Total loss (NLL + regularization) averaged over the batch.
    nll : tf.Tensor, scalar
        Negative log-likelihood term only.

    Notes
    -----
    Uses tf.GradientTape for autodiff and applies gradients in-place.
    """
    with tf.GradientTape() as tape:
        # Predict complex coefficients c(x) for each sample
        c = coeffs_from_net(net, xb, training=True)

        # Evaluate basis at observed y= t_obs (vectorized): Φ_obs has shape (B, K+1)
        xi = y_to_xi(yb)
        Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
        Phi_obs_c = tf.cast(Phi_obs, CDTYPE)

        # ψ_x(t_obs) = Σ_k c_k Φ_k(t_obs) (elementwise over batch)
        psi_obs = tf.reduce_sum(c * Phi_obs_c, axis=1)

        # Numerator: |ψ_x(t_obs)|^2
        num = tf.math.real(psi_obs * tf.math.conj(psi_obs))

        # Denominator: Z(x) = ∫ |ψ_x(y)|^2 dy via grid
        Z = norm_const_from_coeffs(c, Phi_grid_c, trap_w) + 1e-12

        # Likelihood and NLL
        p = num / Z
        nll = -tf.reduce_mean(tf.math.log(p + 1e-12))

        # Regularize coefficient energy to discourage pathological ψ
        reg = reg_coeff * tf.reduce_mean(tf.reduce_sum(tf.math.real(c * tf.math.conj(c)), axis=1))

        loss = nll + reg

    # Backprop and optimizer step
    grads = tape.gradient(loss, net.trainable_variables)
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    return loss, nll


@tf.function
def eval_step(net, xb, yb, Phi_grid_c, trap_w):
    """
    Compute validation NLL on a mini-batch without weight updates.

    Parameters
    ----------
    net : tf.keras.Model
        The SNN model.
    xb : tf.Tensor, shape (B, 1)
        Mini-batch inputs.
    yb : tf.Tensor, shape (B,)
        Mini-batch targets.
    Phi_grid_c : tf.Tensor
        Complex basis on y-grid.
    trap_w : tf.Tensor
        Trapezoidal weights on y-grid.

    Returns
    -------
    nll : tf.Tensor, scalar
        Negative log-likelihood averaged over the batch.
    """
    c = coeffs_from_net(net, xb, training=False)

    xi = y_to_xi(yb)
    Phi_obs = chebyshev_basis_T(xi, K_order=K, dtype=DTYPE) * cheb_kappa(K_order=K, dtype=DTYPE)
    Phi_obs_c = tf.cast(Phi_obs, CDTYPE)

    psi_obs = tf.reduce_sum(c * Phi_obs_c, axis=1)
    num = tf.math.real(psi_obs * tf.math.conj(psi_obs))
    Z = norm_const_from_coeffs(c, Phi_grid_c, trap_w) + 1e-12
    p = num / Z
    nll = -tf.reduce_mean(tf.math.log(p + 1e-12))
    return nll


def train_model(net: tf.keras.Model,
                train_ds: tf.data.Dataset,
                val_ds: tf.data.Dataset,
                Phi_grid_c: tf.Tensor,
                trap_w: tf.Tensor,
                epochs: int = EPOCHS,
                lr: float = LR) -> Dict[str, Sequence[float]]:
    """
    Run the training loop over multiple epochs with on-the-fly validation.

    Parameters
    ----------
    net : tf.keras.Model
        SNN model to train.
    train_ds : tf.data.Dataset
        Batches of (x, t) for training.
    val_ds : tf.data.Dataset
        Batches of (x, t) for validation.
    Phi_grid_c : tf.Tensor
        Complex basis on y-grid for normalization.
    trap_w : tf.Tensor
        Trapezoidal weights on y-grid.
    epochs : int
        Number of training epochs.
    lr : float
        Learning rate for Adam optimizer.

    Returns
    -------
    history : dict of str -> list[float]
        Traces for "train_loss", "train_nll", and "val_nll" per epoch.

    Notes
    -----
    - Prints a concise log line per epoch.
    - No early stopping; best epoch is annotated later in the plot.
    """
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    history = {"train_loss": [], "train_nll": [], "val_nll": []}

    for epoch in range(1, epochs + 1):
        # Accumulate train metrics for the epoch
        train_losses, train_nlls = [], []
        for xb, yb in train_ds:
            loss, nll = train_step(net, xb, yb, Phi_grid_c, trap_w, optimizer)
            train_losses.append(loss)
            train_nlls.append(nll)
        tr_loss = float(tf.reduce_mean(train_losses).numpy())
        tr_nll = float(tf.reduce_mean(train_nlls).numpy())

        # Validation NLL
        val_nlls = []
        for xb, yb in val_ds:
            vnll = eval_step(net, xb, yb, Phi_grid_c, trap_w)
            val_nlls.append(vnll)
        va_nll = float(tf.reduce_mean(val_nlls).numpy())

        # Log & record
        history["train_loss"].append(tr_loss)
        history["train_nll"].append(tr_nll)
        history["val_nll"].append(va_nll)
        print(f"Epoch {epoch:03d} | train_loss={tr_loss:.4f}  train_nll={tr_nll:.4f}  val_nll={va_nll:.4f}")

    return history


def check_normalization_at_random_x(net, Phi_grid_c, trap_w, X_all, num_x=20, tol=1e-3, seed=0):
    """
    Validate per-x normalization of the model PDF on the y-grid for a small random subset of x.

    This routine samples up to num_x input values from X_all, computes the model PDF
    p(y|x) on the fixed y-grid via pdf_on_grid_for_x_scalar, and checks that the
    trapezoidal integral over y satisfies
        Σ_n p(y_n | x) * trap_w[n] ≈ 1.
    Results are printed with a simple OK/WARN flag per x and a worst-case summary.

    Parameters
    ----------
    net : tf.keras.Model
        Trained (or at least initialized) SNN that maps x ↦ complex Chebyshev coefficients.
    Phi_grid_c : tf.Tensor, shape (NY, K+1), dtype=complex
        Complex-cast Chebyshev basis evaluated on the uniform y-grid; used internally
        by pdf_on_grid_for_x_scalar to compute ψ and its normalization constant.
    trap_w : tf.Tensor, shape (NY,), dtype=float
        Trapezoidal quadrature weights on the y-grid (Lebesgue dy). Must sum to (B−A).
    X_all : tf.Tensor, shape (N, 1)
        Collection of observed inputs x from which random test points are drawn.
    num_x : int, optional (default=20)
        Maximum number of random x values to test. Will be capped by the size of X_all.
    tol : float, optional (default=1e-3)
        Absolute tolerance for |Σ p·trap_w − 1| to be reported as OK vs WARN.
    seed : int, optional (default=0)
        Seed for NumPy's random number generator to make the selection reproducible.

    Returns
    -------
    None
        This function prints a human-readable report:
          - One line per tested x: value of the integral, its deviation from 1, and OK/WARN.
          - A final line summarizing the worst deviation encountered.

    Notes
    -----
    - Because pdf_on_grid_for_x_scalar already normalizes using the same trap_w,
      deviations should be small and stem from floating-point/finite-grid effects.
    - Large deviations may indicate a mismatch of grids/weights, numerical instability
      (e.g., extremely sharp ψ), or changes to the normalization measure.
    """
    xs = X_all.numpy().reshape(-1)
    rng = np.random.default_rng(seed)
    picks = rng.choice(xs, size=min(num_x, xs.shape[0]), replace=False)

    tw = trap_w.numpy()
    rows = []
    for x in picks:
        pdf = pdf_on_grid_for_x_scalar(net, float(x), Phi_grid_c, trap_w)  # shape (NY,)
        s = float(np.sum(pdf * tw))  # ≈ 1
        rows.append((float(x), s, abs(s - 1.0)))

    # Pretty print
    print("\nNormalization check at random x:")
    for j, (x, s, dev) in enumerate(rows, 1):
        flag = "OK" if dev <= tol else "WARN"
        print(f"  #{j}: x={x:+.6f}  sum={s:.8f}  |sum-1|={dev:.2e}  [{flag}]")

    worst = max(rows, key=lambda r: r[2])
    print(f"\nWorst case |sum-1| = {worst[2]:.2e} at x={worst[0]:+.6f}  (tol={tol})")


# --------------------------
# Posterior field & sampling
# --------------------------
def compute_heat_matrix(net: tf.keras.Model,
                        x_grid: np.ndarray,
                        Phi_grid_c: tf.Tensor,
                        trap_w: tf.Tensor,
                        batch_size: int = 64) -> np.ndarray:
    """
    Builds a matrix H[y, x] where each column is p(y | x_j) over the y-grid.

    For each x-batch:
      - Evaluate ψ on the y-grid, dens = |ψ|^2.
      - Compute Z(x_j) = Σ_n dens[j, n] * trap_w[n] (trapezoidal in y).
      - Normalize each column by its Z(x_j) so columns integrate to ~1 under dy.

    Parameters
    ----------
    net : tf.keras.Model
        Trained SNN model.
    x_grid : np.ndarray, shape (Nx,)
        Points in input space where we evaluate p(·|x).
    Phi_grid_c : tf.Tensor, shape (NY, K+1), complex
        Complex Chebyshev basis on the y-grid.
    trap_w : tf.Tensor, shape (NY,)
        Trapezoidal weights for normalization along y.
    batch_size : int
        Batch size for x-grid evaluation.

    Returns
    -------
    heat : np.ndarray, shape (NY, Nx)
        Each column is a normalized PDF p(y | x_grid[j]) over y_grid.

    Notes
    -----
    - Normalization is performed per x by dividing |ψ|^2 by Z(x).
    - Computation is chunked over x_grid to limit memory usage.
    """
    ny = Phi_grid_c.shape[0]
    heat = np.zeros((ny, len(x_grid)), dtype=np.float32)

    for i in range(0, len(x_grid), batch_size):
        batch = x_grid[i:i+batch_size].reshape(-1, 1).astype(np.float32)
        batch_tf = tf.convert_to_tensor(batch, dtype=DTYPE)

        # c(x) for the current chunk
        c_batch = coeffs_from_net(net, batch_tf, training=False)

        # ψ_x(y) on the y-grid for each x in the chunk
        psi_batch = psi_on_grid_from_coeffs(c_batch, Phi_grid_c).numpy()
        dens_batch = np.real(psi_batch * np.conj(psi_batch))

        # Normalize each row (per x) using trapezoidal integral along y
        Zs = np.einsum('bn,n->b', dens_batch, trap_w.numpy())
        dens_batch = (dens_batch.T / (Zs + 1e-12)).T

        heat[:, i:i+batch.shape[0]] = dens_batch.T

    return heat


def sample_from_pdf(pdf: np.ndarray,
                    y_grid: np.ndarray,
                    trap_w: np.ndarray,
                    n_samples: int = 1000,
                    rng: Optional[np.random.RandomState] = None) -> np.ndarray:
    """
    Draw samples from a 1D density defined on a discrete grid using inverse CDF.

    Parameters
    ----------
    pdf : np.ndarray, shape (NY,)
        Density values on the y_grid (not necessarily normalized by dy).
    y_grid : np.ndarray, shape (NY,)
        Grid points associated with pdf.
    trap_w : np.ndarray, shape (NY,)
        Trapezoidal weights (dy except at endpoints).
    n_samples : int
        Number of samples to draw.
    rng : np.random.RandomState, optional
        Random number generator; a default RNG with seed 0 is used if None.

    Returns
    -------
    samples : np.ndarray, shape (n_samples,)
        Approximate samples from the PDF via piecewise-linear inverse CDF.

    Notes
    -----
    - Builds a CDF via cumulative sum of (pdf * trap_w), normalizes it to [0,1],
      then inverts by interpolation of uniform draws.
    - If the CDF is degenerate (e.g., all zeros/NaNs), fall back to uniform choice
      over grid points as a safeguard (rare if pdf is valid).
    """
    pdf = np.asarray(pdf, dtype=np.float64)
    y_grid = np.asarray(y_grid, dtype=np.float64)
    trap_w = np.asarray(trap_w, dtype=np.float64)
    if rng is None:
        rng = np.random.RandomState(0)

    cdf = np.cumsum(pdf * trap_w)
    if cdf[-1] <= 0 or np.isnan(cdf[-1]):
        return rng.choice(y_grid, size=n_samples)

    cdf = cdf / cdf[-1]
    u = rng.rand(n_samples)
    return np.interp(u, cdf, y_grid)

# --------------------------
# 3×2 Composite Figure
# --------------------------
def make_3x2_grid_figure(history: Dict[str, Sequence[float]],
                         net: tf.keras.Model,
                         X_all: tf.Tensor,
                         y_all: tf.Tensor,
                         y_grid: tf.Tensor,
                         Phi_grid_c: tf.Tensor,
                         trap_w: tf.Tensor,
                         heat: Optional[np.ndarray] = None,
                         x_grid: Optional[np.ndarray] = None,
                         out_path: str = None) -> str:
    """
    Create and save the 3×2 composite figure summarizing training and posterior behavior.

    Panels
    ------
    (a) Training curves: total loss (NLL+Reg), train NLL, val NLL, with best val marker.
    (b) Heatmap of p(t|x) across x_grid with overlaid (x, t) training points.
    (c) Real and imaginary parts of ψ(t) at a chosen probe x.
    (d) Histogram of posterior samples vs. SNN PDF at an entropy-selected x.
    (e) Stem plot of coefficient magnitudes |c_k| at the same probe x.
    (f) Stem plot of coefficient phases arg(c_k) at the same probe x.

    Parameters
    ----------
    history : dict
        Training traces with keys "train_loss", "train_nll", "val_nll".
    net : tf.keras.Model
        Trained SNN model.
    X_all : tf.Tensor, shape (N, 1)
        All input observations (used for extent of x-grid and overlay).
    y_all : tf.Tensor, shape (N,)
        All true t values (used only for panel (b) overlay).
    y_grid : tf.Tensor, shape (NY,)
        Uniform y-grid used for evaluation and plotting.
    Phi_grid_c : tf.Tensor
        Complex basis on y-grid for ψ evaluation and normalization.
    trap_w : tf.Tensor
        Trapezoidal weights on y-grid.
    heat : np.ndarray, optional, shape (NY, Nx)
        Precomputed heat matrix p(y|x). If None, it will be computed.
    x_grid : np.ndarray, optional, shape (Nx,)
        X-grid corresponding to `heat`. If None, it will be computed.
    out_path : str, optional
        Path for saving the composite figure. Defaults into OUT_DIR.

    Returns
    -------
    out_path : str
        The path where the figure is saved.

    Notes
    -----
    - Selects one “probe” x near the left-of-center of the x-range for ψ and c_k.
    - Selects an “entropy-maximizing” x (largest H[p(·|x)]) for the sampling panel.
    - Normalizes columns of heat before entropy computation as a safety check.
    """
    set_plot_style()
    if out_path is None:
        out_path = os.path.join(OUT_DIR, "figure_3x2_composite.png")

    def label(ax, tag):
        """Add a bold panel label like '(a)' to the upper-left corner."""
        ax.text(0.01, 0.98, f"({tag})", 
                transform=ax.transAxes,
                ha="left", 
                va="top", 
                fontsize=8.0, 
                fontweight="bold",
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#f8f8f8", edgecolor="#dddddd"))

    def ensure_heat_local(h, xg):
        """
        Compute heat/x_grid if not provided, using the span of X_all.
        """
        if h is not None and xg is not None:
            return h, xg
        xmin, xmax = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
        xg = np.linspace(xmin, xmax, 201, dtype=np.float32)
        h = compute_heat_matrix(net, xg, Phi_grid_c, trap_w, batch_size=64)
        return h, xg

    def pick_probe_x(xmin, xmax):
        """
        Choose a moderately left-of-center x to avoid boundary artifacts in ψ.
        """
        xs = np.linspace(xmin, xmax, 7, dtype=np.float32)
        return float(xs[2])

    y_np = y_grid.numpy()
    tw_np = trap_w.numpy()
    x_min, x_max = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
    heat, x_grid = ensure_heat_local(heat, x_grid)

    # Choose probe x for (c),(e),(f)
    x_probe = pick_probe_x(x_min, x_max)

    # High-entropy x for (d): normalize columns defensively before entropy
    col_Z = np.einsum('ij,i->j', heat, tw_np) + 1e-12
    pdf_norm = heat / col_Z
    ent_cols = -np.sum(pdf_norm * (np.log(pdf_norm + 1e-12)) * tw_np[:, None], axis=0)
    j_high_entropy = int(np.argmax(ent_cols))
    x_hist = float(x_grid[j_high_entropy]) if np.isfinite(ent_cols[j_high_entropy]) else x_probe

    # ψ and coefficients at x_probe
    x_probe_tf = tf.convert_to_tensor(np.array([[x_probe]], dtype=np.float32), dtype=DTYPE)
    c_probe = coeffs_from_net(net, x_probe_tf, training=False)[0].numpy()
    psi_probe = (Phi_grid_c.numpy() @ c_probe)

    # PDF & samples at x_hist
    pdf_hist = pdf_on_grid_for_x_scalar(net, x_hist, Phi_grid_c, trap_w)
    Z = np.sum(pdf_hist * tw_np)
    pdf_hist = (pdf_hist / (Z + 1e-12)) if Z > 0 else (np.ones_like(pdf_hist) / (np.sum(tw_np) + 1e-12))

    rng = np.random.RandomState(42)
    samples = sample_from_pdf(pdf_hist, y_np, tw_np, n_samples=1200, rng=rng)

    mean_s = float(np.sum(pdf_hist * y_np * tw_np))
    cdf_vals = np.cumsum(pdf_hist * tw_np); cdf_vals /= (cdf_vals[-1] + 1e-12)
    median_s = float(np.interp(0.5, cdf_vals, y_np))

    # Figure & axes (3 rows × 2 cols)
    fig, axes = plt.subplots(3, 2, figsize=(6.8, 6.8))
    axes = np.asarray(axes).reshape(3, 2)

    # (a) Training curves
    ax = prettify_axes(axes[0, 0])
    ax.plot(history["train_loss"], 
            label="Train loss (NLL+Reg)", 
            color=PALETTE["blue"])
    ax.plot(history["train_nll"],  
            label="Train NLL",            
            color=PALETTE["green"])
    ax.plot(history["val_nll"],    
            label="Val NLL",              
            color=PALETTE["orange"])
    be = int(np.argmin(history["val_nll"]))
    bv = history["val_nll"][be]
    ax.scatter([be], [bv], 
               color=PALETTE["red"], 
               zorder=5)
    ax.annotate(f"best val NLL = {bv:.3f} @ {be+1}",
                xy=(be, bv), 
                xytext=(be-110, bv+0.3),
                arrowprops=dict(arrowstyle="->", color=PALETTE["red"], lw=1.0),
                fontsize=8.0, 
                color=PALETTE["red"])
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss / NLL")
    ax.set_title("Training curves")
    ax.legend(loc="best", fontsize=8.0)
    label(ax, "a")

    # (b) Posterior density with training data overlay
    ax = prettify_axes(axes[0, 1])
    Xg, Yg = np.meshgrid(x_grid, y_np, indexing='xy')
    hm = ax.contourf(Xg, Yg, heat, 
                     levels=60, 
                     cmap="viridis", 
                     alpha=0.92)

    # Thin the overlay scatter for clarity
    X_np = X_all.numpy().reshape(-1)
    y_np_all = y_all.numpy().reshape(-1)
    Np = min(len(X_np), len(y_np_all))
    step = max(1, Np // 2000)
    ax.scatter(X_np[::step], y_np_all[::step], 
               c=PALETTE["yellow"], 
               s=4, 
               alpha=0.4,
               edgecolor="k", 
               linewidth=0.2, 
               label="data (thinned)")
    cbar = fig.colorbar(hm, ax=ax, pad=0.01); cbar.set_label("p(t | x)")
    ax.set_xlabel("x (observed)"); ax.set_ylabel("t (true)")
    ax.set_title("Posterior density and data overlay")
    ax.legend(loc="upper left", fontsize=8.0)
    label(ax, "b")

    # (c) Wavefunction components ψ(t) for x_probe
    ax = prettify_axes(axes[1, 0])
    ax.plot(y_np, np.real(psi_probe), 
            label="Re ψ", 
            color=PALETTE["green"])
    ax.plot(y_np, np.imag(psi_probe), 
            label="Im ψ", 
            color=PALETTE["purple"])
    ax.set_xlabel("t"); ax.set_ylabel("ψ(t)")
    ax.set_title(f"Wavefunction components at x={x_probe:.3f}")
    ax.legend(loc="best", fontsize=8.0)
    label(ax, "c")

    # (d) Posterior samples + PDF at x_hist
    ax = prettify_axes(axes[1, 1])
    ax.hist(samples, bins=60, 
            density=True, 
            alpha=0.5, 
            label="samples (n=1200)",
            color=PALETTE["purple"], 
            edgecolor="k", 
            linewidth=0.2)
    ax.plot(y_np, pdf_hist, 
            lw=2.0, 
            label="SNN PDF", 
            color=PALETTE["orange"])
    ax.axvline(mean_s,   
               color=PALETTE["green"], 
               linestyle='--', 
               lw=1.4, 
               label=f"mean={mean_s:.3f}")
    ax.axvline(median_s, 
               color=PALETTE["blue"],  
               linestyle=':',  
               lw=1.4, 
               label=f"median={median_s:.3f}")
    # Rug plot to show sample support
    y_rug = -0.02 * max(1e-6, np.max(pdf_hist))
    ax.axhline(y=y_rug * 0.5, 
               color='#444444', 
               linewidth=0.4, 
               alpha=0.5)
    ax.plot(samples, 
            np.full_like(samples, y_rug), 
            '|', 
            color='#444444', 
            markersize=6, 
            alpha=0.6)
    ax.set_xlabel("t"); ax.set_ylabel("Density")
    ax.set_title(f"Posterior samples and PDF at x={x_hist:.3f}")
    ax.legend(loc="upper right", fontsize=8.0)
    label(ax, "d")

    # (e) Coefficient magnitudes |c_k| for x_probe
    ax = prettify_axes(axes[2, 0])
    k_idx = np.arange(c_probe.shape[0])
    markerline, stemlines, baseline = ax.stem(k_idx, np.abs(c_probe), basefmt='C3--')
    plt.setp(stemlines, 
             color=PALETTE["blue"], 
             linewidth=1.1)
    plt.setp(markerline, 
             markerfacecolor=PALETTE["blue"], 
             markeredgecolor="none")
    ax.set_xlabel("k") 
    ax.set_ylabel(r"$|c_k|$")
    ax.set_title(f"Coefficient magnitudes at x={x_probe:.3f}")
    label(ax, "e")

    # (f) Coefficient phases arg(c_k) for x_probe
    ax = prettify_axes(axes[2, 1])
    markerline, stemlines, baseline = ax.stem(k_idx, np.angle(c_probe), basefmt='C3--')
    plt.setp(stemlines, 
             color=PALETTE["orange"], 
             linewidth=1.1)
    plt.setp(markerline, 
             markerfacecolor=PALETTE["orange"], 
             markeredgecolor="none")
    ax.set_xlabel("k") 
    ax.set_ylabel("phase (rad)")
    ax.set_title(f"Coefficient phases at x={x_probe:.3f}")
    label(ax, "f")

    plt.tight_layout()
    savefig(out_path, fig=fig, dpi=220)
    print("Saved 3x2 composite figure to:", out_path)
    return out_path

def check_normalization_heat_columns(heat, trap_w, tol=1e-3):
    """
    Validate column-wise normalization of a precomputed heat matrix p(y|x) on the y-grid.

    Given a heat matrix whose columns represent PDFs over y for different x values, this
    routine integrates each column with the trapezoidal weights and reports aggregate
    statistics on how close the integrals are to 1.

    Parameters
    ----------
    heat : np.ndarray, shape (NY, Nx)
        Matrix of densities over the y-grid; each column heat[:, j] is p(y | x_j).
        Typically produced by compute_heat_matrix, which already normalizes per column.
    trap_w : tf.Tensor, shape (NY,), dtype=float
        Trapezoidal quadrature weights on the y-grid (Lebesgue dy). Must correspond to
        the same y-grid used to build heat.
    tol : float, optional (default=1e-3)
        Absolute tolerance used to contextualize the maximum deviation from 1.

    Returns
    -------
    None
        Prints a summary with:
          - min and max of the column integrals Σ_i heat[i, j] * trap_w[i],
          - the maximum absolute deviation max_j |Σ_i heat[i, j] * trap_w[i] − 1|.

    Notes
    -----
    - If compute_heat_matrix produced heat, sums should already be very close to 1.
    - Deviations outside tolerance may indicate a mismatch between the y-grid used to
      generate heat and the trap_w provided here, or numerical issues from extremely
      sharp densities on a coarse grid.
    """
    tw = trap_w.numpy()
    col_sums = np.einsum('iy,i->y', heat, tw)  # one sum per x-column
    max_dev  = float(np.max(np.abs(col_sums - 1.0)))
    min_sum, max_sum = float(col_sums.min()), float(col_sums.max())
    print("\nHeat-matrix column normalization:")
    print(f"  min(sum)={min_sum:.8f}, max(sum)={max_sum:.8f}, max |sum-1|={max_dev:.2e} (tol={tol})")


# --------------------------
# Main
# --------------------------
def main():
    """
    Orchestrate the end-to-end SNN workflow and produce the composite figure.

    Steps
    -----
    1) Seed RNGs and set plotting style.
    2) Build y-grid and trapezoidal weights; build Chebyshev basis on the grid.
    3) Generate inverse dataset (X_all, y_all) and split into train/val datasets.
    4) Build the SNN model and train for EPOCHS.
    5) Compute heat matrix p(t|x) on a uniform x-grid.
    6) Create and save the 3×2 composite figure summarizing results.

    Outputs
    -------
    - Figure file under OUT_DIR named "figure_3x2_composite.png".

    Notes
    -----
    Adjust global constants at the top of the file to control experiment size,
    training duration, and figure styling. This function does not return values;
    it writes artifacts to disk and logs training progress to stdout.
    """
    set_seeds(SEED)
    set_plot_style()

    # Grids & basis
    y_grid, trap_w = build_grids(A, B, NY, DTYPE)
    _, Phi_grid_c = build_basis_on_grid(y_grid, K, DTYPE, CDTYPE, A, B)

    # Data
    X_all, y_all = make_inverse_dataset(N_TOTAL, T_MIN, T_MAX, A, B)
    _, _, _, _, train_ds, val_ds = make_datasets(X_all, y_all, BATCH_TRAIN, BATCH_VAL, split=0.9)

    # Model
    net = build_model(K, d_in=1)

    # Train
    history = train_model(net, train_ds, val_ds, Phi_grid_c, trap_w, epochs=EPOCHS, lr=LR)

    # Heat matrix on an x-grid for panel (b) and entropy selection for (d)
    x_min, x_max = float(tf.reduce_min(X_all)), float(tf.reduce_max(X_all))
    x_grid = np.linspace(x_min, x_max, 201, dtype=np.float32)
    heat = compute_heat_matrix(net, x_grid, Phi_grid_c, trap_w, batch_size=64)

    # Composite figure
    out_path = os.path.join(OUT_DIR, "figure_3x2_composite.png")
    make_3x2_grid_figure(history, net, X_all, y_all, y_grid, Phi_grid_c, trap_w,
                         heat=heat, x_grid=x_grid, out_path=out_path)

    # check normalization at random x
    check_normalization_at_random_x(net, Phi_grid_c, trap_w, X_all, num_x=20, tol=1e-3, seed=7)
    
    # check normalization heat columns
    check_normalization_heat_columns(heat, trap_w, tol=1e-3)

if __name__ == "__main__":
    main()