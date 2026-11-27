"""Stage I, K >= 4: the row-affine scalar codebook of one routed expert matrix.

For a weight matrix W [out, in] and the second moment S of its routed BF16 inputs, every requested level count K
gets ``W_ij ~ mu_i + alpha_i * c[q_ij]`` with one K-entry codebook c per matrix:

  1. histogram   rows are centred and scaled, and the normalized weights are pooled into a histogram whose point
                 masses are alpha_i^2 * S_jj (a normalized error is multiplied by alpha_i in the weight domain);
  2. codebook    the exact weighted 1-D k-means solution on that histogram, from one dynamic program run at the
                 largest K and backtracked for every smaller K; centroids are normalized to zero mean and unit
                 variance under their cluster priors, which fixes the affine gauge against (mu, alpha);
  3. codes       coordinate descent on hard codes and the row affine pair (Euclidean objective);
  4. relocation  the per-row 2x2 closed form for (mu, alpha) under the regularized S, codes fixed.

The bank format carries a Kronecker rotation pair per expert matrix (``rotation_left`` [n1, n1] and
``rotation_right`` [n2, n2] with n1 * n2 = in); this pipeline always stores the identity, and the decode and the
relocation apply it exactly as stored.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class CodebookFit:
    codes: torch.Tensor
    codebook: torch.Tensor
    codebook_priors: torch.Tensor
    mu: torch.Tensor
    alpha: torch.Tensor
    rotation_left: torch.Tensor
    rotation_right: torch.Tensor


def kronecker_factorize(d: int) -> tuple[int, int]:
    """(d1, d2) with d1 * d2 == d and d2 the largest divisor of d not above sqrt(d)."""
    assert d >= 1
    a = math.isqrt(d)
    while a > 1 and d % a != 0:
        a -= 1
    d2 = a
    d1 = d // d2
    return d1, d2


def _weighted_interval_sse(
    prefix_mass: np.ndarray,
    prefix_first: np.ndarray,
    prefix_second: np.ndarray,
    starts: np.ndarray,
    end: int,
) -> np.ndarray:
    """Weighted SSE of intervals ``[starts, end)`` in O(len(starts))."""
    mass = prefix_mass[end] - prefix_mass[starts]
    first = prefix_first[end] - prefix_first[starts]
    second = prefix_second[end] - prefix_second[starts]
    return np.maximum(0.0, second - first * first / np.maximum(mass, 1e-300))


@torch.no_grad()
def activation_weighted_histogram(
    weight: torch.Tensor,
    moment: torch.Tensor,
    *,
    bins: int,
    clip_quantile: float,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool row-normalized weights into a diagonal-moment-weighted histogram (non-empty bins only).

    A normalized error is multiplied by ``alpha_i`` when mapped back to the original weight domain, hence each
    point has mass ``alpha_i**2 * diag(moment)[j]`` rather than merely ``diag(moment)[j]``.
    """
    if weight.ndim != 2:
        raise ValueError("weight must be a 2-D [out_features, in_features] tensor")
    if moment.shape != (weight.shape[1], weight.shape[1]):
        raise ValueError("moment shape must be [in_features, in_features]")
    if int(bins) < 2:
        raise ValueError("bins must be at least two")
    if not 0.0 <= float(clip_quantile) < 0.5:
        raise ValueError("clip_quantile must be in [0, 0.5)")

    w = weight.float()
    mu = w.mean(dim=1)
    centered = w - mu[:, None]
    alpha = centered.square().mean(dim=1).sqrt().clamp_min(eps)
    normalized = centered / alpha[:, None]
    flat = normalized.reshape(-1)
    if clip_quantile > 0:
        bounds = torch.quantile(
            flat,
            torch.tensor(
                [clip_quantile, 1.0 - clip_quantile],
                device=flat.device,
                dtype=flat.dtype,
            ),
        )
        lower, upper = bounds[0], bounds[1]
    else:
        lower, upper = flat.min(), flat.max()
    if not bool(torch.isfinite(lower) & torch.isfinite(upper)):
        raise FloatingPointError("non-finite normalized-weight histogram range")
    if float((upper - lower).abs()) <= eps:
        lower, upper = lower - 1.0, upper + 1.0

    diagonal = torch.diagonal(moment.float()).clamp_min(0)
    if not bool((diagonal > 0).any()):
        diagonal = torch.ones_like(diagonal)
    point_mass = alpha.square()[:, None] * diagonal[None, :]
    # A common positive rescaling leaves the DP partition unchanged and keeps
    # its prefix sums in a numerically friendly range.
    point_mass = point_mass / point_mass.mean().clamp_min(eps)

    clamped = flat.clamp(lower, upper)
    width = (upper - lower) / float(bins)
    indices = torch.floor((clamped - lower) / width).long().clamp_(0, bins - 1)
    mass = torch.zeros(int(bins), device=w.device, dtype=torch.float64)
    mass.scatter_add_(0, indices, point_mass.reshape(-1).double())
    bin_centers = lower.double() + (torch.arange(bins, device=w.device, dtype=torch.float64) + 0.5) * width.double()
    keep = mass > 0
    return bin_centers[keep].float(), mass[keep].float()


def dp_codebooks_all_levels(centers: torch.Tensor, masses: torch.Tensor, levels) -> dict:
    """Exact weighted 1-D k-means of the histogram for every requested K from one DP run at max(levels).

    The DP uses the monotone-optimum divide-and-conquer optimization and is exact for the supplied histogram. Row
    k of the DP depends only on rows below k, so back[k, n] for k < k_max is what a run with K = k would produce;
    each level is backtracked separately. Returns {K: (normalized ordered centroids, cluster priors)}.
    """
    x = centers.detach().double().cpu().numpy()
    w = masses.detach().double().cpu().numpy()
    keep = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[keep], w[keep]
    k_max = int(max(levels))
    if x.size < k_max:
        raise ValueError(f"histogram has {x.size} non-empty bins, fewer than K={k_max}")
    order = np.argsort(x, kind="stable")
    x, w = x[order], w[order]
    n = int(x.size)
    p0 = np.concatenate(([0.0], np.cumsum(w, dtype=np.float64)))
    p1 = np.concatenate(([0.0], np.cumsum(w * x, dtype=np.float64)))
    p2 = np.concatenate(([0.0], np.cumsum(w * x * x, dtype=np.float64)))
    previous = np.full(n + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0
    back = np.full((k_max + 1, n + 1), -1, dtype=np.int32)
    for k in range(1, k_max + 1):
        current = np.full(n + 1, np.inf, dtype=np.float64)

        def solve(left: int, right: int, opt_left: int, opt_right: int) -> None:
            if left > right:
                return
            middle = (left + right) // 2
            lo = max(k - 1, opt_left)
            hi = min(middle - 1, opt_right)
            candidates = np.arange(lo, hi + 1, dtype=np.int64)
            values = previous[candidates] + _weighted_interval_sse(p0, p1, p2, candidates, middle)
            best_offset = int(np.argmin(values))
            best = int(candidates[best_offset])
            current[middle] = float(values[best_offset])
            back[k, middle] = best
            solve(left, middle - 1, opt_left, best)
            solve(middle + 1, right, best, opt_right)

        solve(k, n, k - 1, n - 1)
        previous = current

    out_device = centers.device
    out_dtype = centers.dtype if centers.is_floating_point() else torch.float32
    result = {}
    for level in levels:
        segments = []
        end = n
        for k in range(int(level), 0, -1):
            start = int(back[k, end])
            if start < 0:
                raise RuntimeError("failed to backtrack 1-D k-means DP")
            segments.append((start, end))
            end = start
        segments.reverse()
        codebook = []
        cluster_mass = []
        for start, end in segments:
            mass = p0[end] - p0[start]
            codebook.append((p1[end] - p1[start]) / mass)
            cluster_mass.append(mass)
        codebook_np = np.asarray(codebook, dtype=np.float64)
        prior_np = np.asarray(cluster_mass, dtype=np.float64)
        prior_np /= prior_np.sum()
        # Fix the affine gauge between the shared codebook and the per-row mu/alpha.
        mean = float(np.sum(prior_np * codebook_np))
        variance = float(np.sum(prior_np * (codebook_np - mean) ** 2))
        if not np.isfinite(variance) or variance <= 1e-20:
            raise FloatingPointError("degenerate codebook variance")
        codebook_np = (codebook_np - mean) / np.sqrt(variance)
        result[int(level)] = (
            torch.as_tensor(codebook_np, device=out_device, dtype=out_dtype),
            torch.as_tensor(prior_np, device=out_device, dtype=out_dtype),
        )
    return result


@torch.no_grad()
def euclidean_code_assignment(
    weight: torch.Tensor,
    codebook: torch.Tensor,
    *,
    iters: int = 5,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coordinate descent for hard codes and row affine parameters."""
    mu = weight.mean(dim=1)
    alpha = (weight - mu[:, None]).square().mean(dim=1).sqrt().clamp_min(eps)
    codebook = codebook.to(device=weight.device, dtype=weight.dtype)
    codes = torch.zeros_like(weight, dtype=torch.long)
    levels = torch.zeros_like(weight)
    for _ in range(max(1, int(iters))):
        normalized = (weight - mu[:, None]) / alpha[:, None]
        codes = (normalized.unsqueeze(-1) - codebook.view(1, 1, -1)).abs().argmin(dim=-1)
        levels = codebook[codes]
        level_mean = levels.mean(dim=1)
        weight_mean = weight.mean(dim=1)
        centered_level = levels - level_mean[:, None]
        denominator = centered_level.square().sum(dim=1).clamp_min(eps)
        alpha = (
            (centered_level * (weight - weight_mean[:, None])).sum(dim=1)
            / denominator
        ).clamp_min(eps)
        mu = weight_mean - alpha * level_mean
    normalized = (weight - mu[:, None]) / alpha[:, None]
    codes = (normalized.unsqueeze(-1) - codebook.view(1, 1, -1)).abs().argmin(dim=-1)
    levels = codebook[codes]
    return codes, levels, mu, alpha


def inverse_rotate_rows(
    rotated: torch.Tensor, left: torch.Tensor, right: torch.Tensor
) -> torch.Tensor:
    shape = rotated.shape
    reshaped = rotated.reshape(shape[0], left.shape[0], right.shape[0])
    return torch.matmul(left.transpose(0, 1), torch.matmul(reshaped, right.transpose(0, 1))).reshape(shape)


@torch.no_grad()
def activation_aware_relocation(
    original_weight: torch.Tensor,
    level_values: torch.Tensor,
    moment: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    mu0: torch.Tensor,
    alpha0: torch.Tensor,
    *,
    reg_lambda: float,
    degenerate_tau: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 2x2 relocation of (mu, alpha) for fixed codes, with the error measured in the original basis.

    The offset and level bases are mapped back through the stored rotation pair before the solve, so the result is
    the one the decode (which applies the same pair) reproduces. Rows whose system is degenerate keep (mu0, alpha0).
    """
    width = int(original_weight.shape[1])
    epsilon = reg_lambda * torch.diagonal(moment).mean().clamp_min(1e-20)
    regularized = moment + epsilon * torch.eye(
        width, device=moment.device, dtype=moment.dtype
    )
    level_basis = inverse_rotate_rows(level_values, left, right)
    offset_basis = inverse_rotate_rows(
        torch.ones((1, width), device=original_weight.device, dtype=original_weight.dtype),
        left,
        right,
    )[0]

    s_level = regularized @ level_basis.t()
    s_offset = regularized @ offset_basis
    s_weight = regularized @ original_weight.t()
    a = (level_basis * s_level.t()).sum(dim=1)
    b = (level_basis * s_offset[None, :]).sum(dim=1)
    c = (offset_basis * s_offset).sum()
    d = (level_basis * s_weight.t()).sum(dim=1)
    e = (original_weight * s_offset[None, :]).sum(dim=1)
    determinant = a * c - b.square()
    safe = determinant > degenerate_tau * (a * c).clamp_min(0)
    denominator = torch.where(safe, determinant, torch.ones_like(determinant))
    alpha = torch.where(safe, (d * c - b * e) / denominator, alpha0)
    mu = torch.where(safe, (a * e - b * d) / denominator, mu0)
    return mu, alpha


@torch.no_grad()
def fit_codebook_levels(
    weight: torch.Tensor,
    moment: torch.Tensor | None,
    levels,
    *,
    device,
    histogram_bins: int,
    histogram_clip_quantile: float,
    assignment_iters: int,
    reg_lambda: float,
    degenerate_tau: float,
) -> dict[int, CodebookFit]:
    """Fit one expert matrix at every K in ``levels``; the histogram and the DP are shared across levels.

    ``moment`` None (an expert no calibration token was routed to) means S = 0: uniform histogram masses and the
    warm-start affine pair.
    """
    source = weight.float().to(device)
    if moment is None:
        metric = torch.zeros((source.shape[1], source.shape[1]), device=device, dtype=torch.float32)
    else:
        metric = moment.to(device).float()
    centers, masses = activation_weighted_histogram(
        source, metric, bins=histogram_bins, clip_quantile=histogram_clip_quantile
    )
    codebooks = dp_codebooks_all_levels(centers, masses, levels)
    n1, n2 = kronecker_factorize(int(source.shape[1]))
    left = torch.eye(n1, device=source.device, dtype=source.dtype)
    right = torch.eye(n2, device=source.device, dtype=source.dtype)
    fits = {}
    for level in levels:
        codebook, priors = codebooks[int(level)]
        codes, level_values, mu0, alpha0 = euclidean_code_assignment(source, codebook, iters=assignment_iters)
        mu, alpha = activation_aware_relocation(
            source, level_values, metric, left, right, mu0, alpha0,
            reg_lambda=reg_lambda, degenerate_tau=degenerate_tau,
        )
        fits[int(level)] = CodebookFit(
            codes=codes.to(torch.uint8), codebook=codebook, codebook_priors=priors,
            mu=mu, alpha=alpha, rotation_left=left, rotation_right=right,
        )
    return fits


@torch.no_grad()
def decode_codebook_experts(
    codes: torch.Tensor,
    codebook: torch.Tensor,
    mu: torch.Tensor,
    alpha: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
) -> torch.Tensor:
    """Decode a batch of experts back to the native basis.

    Shapes: ``codes=[experts,out,in]``, ``codebook=[experts,K]``, ``mu/alpha=[experts,out]`` and the rotation
    factors ``[experts,n1,n1]`` / ``[experts,n2,n2]``.
    """
    if codes.ndim != 3:
        raise ValueError("codes must have shape [experts,out,in]")
    experts, rows, width = codes.shape
    if codebook.ndim != 2 or codebook.shape[0] != experts:
        raise ValueError("batched codebook shape must be [experts,K]")
    flat_codes = codes.long().reshape(experts, -1)
    levels = torch.gather(codebook, 1, flat_codes).reshape(experts, rows, width)
    rotated = mu[:, :, None] + alpha[:, :, None] * levels
    n1, n2 = int(left.shape[-1]), int(right.shape[-1])
    if n1 * n2 != width:
        raise ValueError("rotation factor dimensions do not match weight width")
    matrices = rotated.reshape(experts, rows, n1, n2)
    native = torch.matmul(left.transpose(-1, -2)[:, None], matrices)
    native = torch.matmul(native, right.transpose(-1, -2)[:, None])
    return native.reshape(experts, rows, width)
