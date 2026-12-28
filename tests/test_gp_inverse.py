# Copyright 2024, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
import pytest
import torch

import equine as eq


@pytest.mark.parametrize("size", [1, 16, 170, 265, 512])
def test_every_inverse_of_a_precision_matrix_is_exact_and_symmetric(size):
    """Each of 20 calls returns an exactly symmetric matrix whose product with the
    precision matrix lies within 1e-9 of the identity."""
    torch.manual_seed(size)
    k = torch.randn(2 * size, size, dtype=torch.float64)
    identity = torch.eye(size, dtype=torch.float64)
    a = k.T @ k + identity
    for _ in range(20):
        inverse = eq.equine_gp._inverse_via_cholesky(a)
        assert torch.equal(inverse, inverse.mT)
        torch.testing.assert_close(inverse @ a, identity, rtol=0, atol=1e-9)
