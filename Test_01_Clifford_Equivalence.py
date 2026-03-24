from __future__ import annotations

"""
Test_01 — Clifford Equivalence

This script verifies that the algebra defined by the gamma matrices
is equivalent to the Clifford algebra Cl(1,3).

It performs the following checks:

1. Clifford anticommutation relations
2. Linear independence of generators
3. Metric signature consistency
4. Basis dimension (should be 16)
5. Non-commutativity of generators

If all checks pass, the algebra is confirmed to be a valid matrix
realisation of Cl(1,3).
"""

import itertools
from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

@dataclass(frozen=True)
class CliffordCheckResult:
    """
    Store the result of a single Clifford algebra check.

    Attributes
    ----------
    passed : bool
        Whether the test succeeded.
    message : str
        Explanation of the result.
    """
    passed: bool
    message: str


# ------------------------------------------------------------------
# Gamma matrix construction
# ------------------------------------------------------------------

def build_gamma_matrices() -> dict[int, np.ndarray]:
    """
    Construct the standard Dirac representation of gamma matrices
    for Cl(1,3) with signature (+,-,-,-).

    Returns
    -------
    dict[int, np.ndarray]
        Mapping mu -> gamma_mu (4x4 complex matrices)
    """
    i2 = np.eye(2, dtype=complex)
    o2 = np.zeros((2, 2), dtype=complex)

    # Pauli matrices
    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)

    # Dirac gamma matrices
    gamma0 = np.block([[i2, o2], [o2, -i2]])
    gamma1 = np.block([[o2, sigma1], [-sigma1, o2]])
    gamma2 = np.block([[o2, sigma2], [-sigma2, o2]])
    gamma3 = np.block([[o2, sigma3], [-sigma3, o2]])

    return {0: gamma0, 1: gamma1, 2: gamma2, 3: gamma3}


def minkowski_metric() -> np.ndarray:
    """
    Return the Minkowski metric tensor:

        diag(1, -1, -1, -1)
    """
    return np.diag([1, -1, -1, -1]).astype(complex)


# ------------------------------------------------------------------
# Basic algebra operations
# ------------------------------------------------------------------

def anticommutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute {A, B} = AB + BA."""
    return a @ b + b @ a


def commutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute [A, B] = AB - BA."""
    return a @ b - b @ a


def is_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Compare two matrices numerically within tolerance.
    """
    return np.allclose(a, b, atol=tol, rtol=0)


# ------------------------------------------------------------------
# Clifford algebra validation checks
# ------------------------------------------------------------------

def check_clifford_relations(
    gammas: dict[int, np.ndarray], eta: np.ndarray
) -> CliffordCheckResult:
    """
    Verify the defining Clifford relation:

        {gamma_mu, gamma_nu} = 2 eta_{mu nu} I

    This is the core defining property of Cl(1,3).
    """
    identity = np.eye(4, dtype=complex)

    for mu, nu in itertools.product(range(4), repeat=2):
        lhs = anticommutator(gammas[mu], gammas[nu])
        rhs = 2 * eta[mu, nu] * identity

        if not is_close(lhs, rhs):
            return CliffordCheckResult(
                passed=False,
                message=(
                    f"Failed Clifford relation for mu={mu}, nu={nu}: "
                    f"{{gamma_{mu}, gamma_{nu}}} != 2 eta_{mu}{nu} I"
                ),
            )

    return CliffordCheckResult(
        passed=True,
        message="All defining Clifford relations are satisfied.",
    )


def check_linear_independence(gammas: dict[int, np.ndarray]) -> CliffordCheckResult:
    """
    Check that the gamma matrices are linearly independent.

    This ensures they form a valid generating set for the algebra.
    """
    flattened = [g.reshape(-1) for g in gammas.values()]
    matrix = np.column_stack(flattened)

    rank = np.linalg.matrix_rank(matrix)

    if rank != 4:
        return CliffordCheckResult(
            passed=False,
            message=f"Gamma matrices are not linearly independent. Rank = {rank}.",
        )

    return CliffordCheckResult(
        passed=True,
        message="Gamma matrices are linearly independent.",
    )


def check_signature(gammas: dict[int, np.ndarray]) -> CliffordCheckResult:
    """
    Verify metric signature:

        gamma_0^2 = +I
        gamma_i^2 = -I  for i = 1,2,3

    This confirms consistency with Minkowski spacetime.
    """
    identity = np.eye(4, dtype=complex)

    if not is_close(gammas[0] @ gammas[0], identity):
        return CliffordCheckResult(
            passed=False,
            message="gamma_0^2 does not equal +I.",
        )

    for i in range(1, 4):
        if not is_close(gammas[i] @ gammas[i], -identity):
            return CliffordCheckResult(
                passed=False,
                message=f"gamma_{i}^2 does not equal -I.",
            )

    return CliffordCheckResult(
        passed=True,
        message="Metric signature matches Cl(1,3).",
    )


def check_basis_dimension(gammas: dict[int, np.ndarray]) -> CliffordCheckResult:
    """
    Construct the full Clifford basis and verify that its dimension is 16.

    For Cl(1,3), the basis consists of:

    - 1 scalar
    - 4 vectors
    - 6 bivectors
    - 4 trivectors
    - 1 pseudoscalar

    Total = 16
    """
    identity = np.eye(4, dtype=complex)

    basis = [identity]

    # Vectors
    basis.extend(gammas[i] for i in range(4))

    # Bivectors
    basis.extend(gammas[mu] @ gammas[nu]
                 for mu in range(4)
                 for nu in range(mu + 1, 4))

    # Trivectors
    basis.extend(
        gammas[a] @ gammas[b] @ gammas[c]
        for a, b, c in itertools.combinations(range(4), 3)
    )

    # Pseudoscalar
    basis.append(gammas[0] @ gammas[1] @ gammas[2] @ gammas[3])

    # Flatten and check rank
    flattened = [b.reshape(-1) for b in basis]
    matrix = np.column_stack(flattened)

    rank = np.linalg.matrix_rank(matrix)

    if rank != 16:
        return CliffordCheckResult(
            passed=False,
            message=f"Constructed Clifford basis has rank {rank}, not 16.",
        )

    return CliffordCheckResult(
        passed=True,
        message="Constructed Clifford basis has the expected dimension 16.",
    )


def check_noncommutativity(gammas: dict[int, np.ndarray]) -> CliffordCheckResult:
    """
    Verify that distinct gamma matrices do not commute.

    This confirms that the algebra is genuinely non-commutative.
    """
    zero = np.zeros((4, 4), dtype=complex)

    for mu, nu in itertools.combinations(range(4), 2):
        if is_close(commutator(gammas[mu], gammas[nu]), zero):
            return CliffordCheckResult(
                passed=False,
                message=f"gamma_{mu} and gamma_{nu} commute unexpectedly.",
            )

    return CliffordCheckResult(
        passed=True,
        message="Distinct generators are non-commuting, as expected.",
    )


# ------------------------------------------------------------------
# Main test runner
# ------------------------------------------------------------------

def run_test_01() -> None:
    """
    Execute Test_01: Clifford Equivalence.

    Runs all validation checks and prints a structured report.
    """
    gammas = build_gamma_matrices()
    eta = minkowski_metric()

    checks = [
        ("Clifford relations", check_clifford_relations(gammas, eta)),
        ("Linear independence", check_linear_independence(gammas)),
        ("Metric signature", check_signature(gammas)),
        ("Basis dimension", check_basis_dimension(gammas)),
        ("Non-commutativity", check_noncommutativity(gammas)),
    ]

    print("=== Test_01: Clifford Equivalence ===")
    print("Checking whether the algebra is equivalent to Cl(1,3)...\n")

    all_passed = True

    for name, result in checks:
        all_passed &= result.passed
        status = "PASS" if result.passed else "FAIL"

        print(f"{name}: {status}")
        print(f"  {result.message}\n")

    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")

    if all_passed:
        print(
            "\nConclusion: The constructed algebra is consistent with a concrete "
            "matrix realisation of Cl(1,3)."
        )
    else:
        print(
            "\nConclusion: Clifford equivalence has not been established. "
            "Review the failed checks above."
        )


if __name__ == "__main__":
    run_test_01()