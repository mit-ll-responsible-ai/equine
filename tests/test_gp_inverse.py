# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
import torch

import equine as eq


def test_the_inverse_of_the_precision_matrix_is_exactly_symmetric(monkeypatch) -> None:
    """With torch.cholesky_inverse returning a result that differs from its transpose
    in the last bits (as on CUDA), the inverse of a symmetric positive-definite matrix
    is exactly symmetric and still its inverse."""
    inverse = torch.cholesky_inverse

    def rounded(u: torch.Tensor) -> torch.Tensor:
        inv = inverse(u)
        eps = torch.finfo(inv.dtype).eps
        skew = torch.triu(torch.ones_like(inv), 1) * inv.abs().max() * eps
        return inv + skew - skew.mT

    monkeypatch.setattr(torch, "cholesky_inverse", rounded)
    torch.manual_seed(0)
    a = torch.randn(16, 16, dtype=torch.float64)
    a = a @ a.T + 16 * torch.eye(16, dtype=torch.float64)
    inv = eq.equine_gp._inverse_via_cholesky(a)
    assert torch.equal(inv, inv.mT)
    torch.testing.assert_close(inv @ a, torch.eye(16, dtype=torch.float64))
