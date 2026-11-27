"""Stage I, K = 3: the symmetric ternary path.

At three levels the bank does not fit a codebook; every row is quantized to ``mu_i + alpha_i * t_ij`` with
``t_ij in {-1, 0, +1}`` (the Euclidean-to-manifold ternary quantizer of arXiv:2606.13054, Algorithm 3):

  warm start  -- coordinate descent on (mu, alpha, T) under the Frobenius weight-domain objective;
  relocation  -- T frozen, the per-row 2x2 normal equations for (mu, alpha) solved in closed form under the
                 routed-input second moment S = sum_b x_b x_b^T, with moment regularization and a fallback to
                 the warm-start values for degenerate rows.

The bank stores the codes as ``t + 1`` in {0, 1, 2}, so they decode with the same ``code - (K - 1) / 2`` rule as
every symmetric level.
"""

from typing import Tuple

import torch


@torch.no_grad()
def ternary_threshold(Wc: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
    """TWN-style row threshold. Wc: [n, m] centered residual (W - mu). delta: [n] per-row threshold."""
    d = delta[:, None]
    T = torch.zeros_like(Wc)
    T = torch.where(Wc > d, torch.ones_like(T), T)
    T = torch.where(Wc < -d, -torch.ones_like(T), T)
    return T


@torch.no_grad()
def support_aware_ls(Wc: torch.Tensor, T: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """alpha_i = sum_j T_ij Wc_ij / sum_j |T_ij| (zeros excluded)."""
    num = torch.sum(T * Wc, dim=1)
    den = torch.sum(torch.abs(T), dim=1) + eps
    return num / den


def _delta_from(Wc: torch.Tensor) -> torch.Tensor:
    """Delta_i ~= 0.75/m * sum_j |W_ij - mu_i|."""
    return 0.75 * Wc.abs().mean(dim=1)


@torch.no_grad()
def euclidean_warm_start(
    W: torch.Tensor, iters: int = 15
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stabilizes a ternary pattern T^(0) and the Euclidean initialization (mu^(0), alpha^(0)).

    Per-iteration update order: mu-update (residual-mean correction), then alpha-update using the *old* T
    (support-aware least squares), then T-update using the new mu.
    """
    mu = W.mean(dim=1)
    Wc = W - mu[:, None]
    delta = _delta_from(Wc)
    T = ternary_threshold(Wc, delta)
    alpha = support_aware_ls(Wc, T)

    for _ in range(int(iters)):
        R = W - mu[:, None] - alpha[:, None] * T   # residual under (old mu, old alpha, current T)
        mu = mu + R.mean(dim=1)                     # mu-update
        Wc = W - mu[:, None]
        alpha = support_aware_ls(Wc, T)              # alpha-update, uses the *old* T
        delta = _delta_from(Wc)
        T = ternary_threshold(Wc, delta)              # T-update, uses the new mu

    return T, mu, alpha


@torch.no_grad()
def manifold_relocation(
    W: torch.Tensor,
    T0: torch.Tensor,
    S: torch.Tensor,
    mu0: torch.Tensor,
    alpha0: torch.Tensor,
    reg_lambda: float = 1e-4,
    degenerate_tau: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Freeze T = T0 and solve the per-row 2x2 normal equations

        [t_i S t_i^T   t_i S 1] [alpha_i]   [t_i S w_i^T]
        [1^T S t_i^T   1^T S 1] [mu_i   ] = [1^T S w_i^T]

    in closed form via Cramer's rule, with the moment-regularized S and a fallback to the Euclidean warm-start
    values for rows whose 2x2 system is (near-)singular.

    W: [n, m] original weights. T0: [n, m] frozen ternary pattern. S: [m, m] routed-input second moment.
    """
    m = W.shape[1]

    eps = reg_lambda * torch.diagonal(S).mean().clamp_min(1e-20)
    S = S + eps * torch.eye(m, device=S.device, dtype=S.dtype)

    St = S @ T0.t()                     # [m, n], column i = S t_i^T
    S1 = S.sum(dim=1)                   # [m],   S @ 1  (S is symmetric)
    Sw = S @ W.t()                      # [m, n], column i = S w_i^T

    a = (T0 * St.t()).sum(dim=1)        # t_i S t_i^T, per row
    b = (T0 * S1[None, :]).sum(dim=1)   # t_i S 1
    c = S1.sum()                        # 1^T S 1 (scalar, same for every row)
    d = (T0 * Sw.t()).sum(dim=1)        # t_i S w_i^T
    e = (W * S1[None, :]).sum(dim=1)    # 1^T S w_i^T

    D = a * c - b.pow(2)                # Gram determinant

    # S is PSD, so [t_i, 1] form a Gram matrix under the S-inner-product and 0 <= D <= a*c (Cauchy-Schwarz):
    # D is only meaningfully nonsingular relative to the system's own scale. An absolute threshold passes rows of
    # experts with few but high-magnitude routed inputs even when D/(a*c) is tiny, and Cramer's rule then inflates
    # alpha/mu far beyond the row's weights. Comparing D against a*c is scale-invariant and still catches the
    # dead-expert case S = 0 (a = c = D = 0).
    safe = D > degenerate_tau * (a * c).clamp_min(0)
    D_safe = torch.where(safe, D, torch.ones_like(D))

    alpha_cf = (d * c - b * e) / D_safe
    mu_cf = (a * e - b * d) / D_safe

    alpha_star = torch.where(safe, alpha_cf, alpha0)
    mu_star = torch.where(safe, mu_cf, mu0)

    return mu_star, alpha_star


@torch.no_grad()
def fit_ternary(
    weight: torch.Tensor, moment: torch.Tensor, euclidean_iters: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stored codes (uint8 in {0, 1, 2}), mu and alpha of one expert matrix at K = 3."""
    codes, mu0, alpha0 = euclidean_warm_start(weight, iters=euclidean_iters)
    mu, alpha = manifold_relocation(weight, codes, moment, mu0, alpha0)
    stored_codes = (codes + 1.0).round().to(torch.uint8)
    return stored_codes, mu, alpha
