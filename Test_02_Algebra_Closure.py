from __future__ import annotations

"""
Test_02 — Algebra Closure

This script verifies that the Clifford algebra Cl(1,3) constructed
from the gamma matrices is closed under multiplication.

The test proceeds in four stages:

1. Pairwise generator closure
2. Random element multiplication
3. Higher-order products (triple products)
4. Nilpotent operator closure

The goal is to confirm that all algebraic operations remain
within the span of the Clifford basis.
"""

import itertools
from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------

@dataclass(frozen=True)
class CheckResult:
    """
    Store the result of an algebra closure test.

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
    Construct the Dirac gamma matrices for Cl(1,3).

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

    # Dirac representation
    gamma0 = np.block([[i2, o2], [o2, -i2]])
    gamma1 = np.block([[o2, sigma1], [-sigma1, o2]])
    gamma2 = np.block([[o2, sigma2], [-sigma2, o2]])
    gamma3 = np.block([[o2, sigma3], [-sigma3, o2]])

    return {0: gamma0, 1: gamma1, 2: gamma2, 3: gamma3}


# ------------------------------------------------------------------
# Clifford basis construction
# ------------------------------------------------------------------

def build_clifford_basis(gammas: dict[int, np.ndarray]) -> list[np.ndarray]:
    """
    Construct the full Clifford basis for Cl(1,3).

    The basis consists of:
    - 1 scalar
    - 4 vectors
    - 6 bivectors
    - 4 trivectors
    - 1 pseudoscalar

    Total dimension = 16
    """
    identity = np.eye(4, dtype=complex)
    basis: list[np.ndarray] = [identity]

    # Grade 1 (vectors)
    basis.extend(gammas[i] for i in range(4))

    # Grade 2 (bivectors)
    basis.extend(
        gammas[mu] @ gammas[nu]
        for mu, nu in itertools.combinations(range(4), 2)
    )

    # Grade 3 (trivectors)
    basis.extend(
        gammas[a] @ gammas[b] @ gammas[c]
        for a, b, c in itertools.combinations(range(4), 3)
    )

    # Grade 4 (pseudoscalar)
    basis.append(gammas[0] @ gammas[1] @ gammas[2] @ gammas[3])

    return basis


# ------------------------------------------------------------------
# Linear algebra utilities
# ------------------------------------------------------------------

def matrix_rank_of_columns(matrices: list[np.ndarray], tol: float = 1e-10) -> int:
    """
    Compute the rank of a set of matrices treated as column vectors.
    """
    cols = [m.reshape(-1) for m in matrices]
    mat = np.column_stack(cols)
    return np.linalg.matrix_rank(mat, tol=tol)


def in_basis_span(
    candidate: np.ndarray,
    basis: list[np.ndarray],
    tol: float = 1e-10,
) -> bool:
    """
    Determine whether a matrix lies in the span of the Clifford basis.

    Strategy:
    - Compare rank of basis vs basis + candidate
    - If rank does not increase → candidate is in span
    """
    rank_basis = matrix_rank_of_columns(basis, tol=tol)
    rank_extended = matrix_rank_of_columns(basis + [candidate], tol=tol)

    return rank_extended == rank_basis


# ------------------------------------------------------------------
# Random algebra element generation
# ------------------------------------------------------------------

def random_clifford_element(
    basis: list[np.ndarray],
    rng: np.random.Generator,
    coeff_low: int = -3,
    coeff_high: int = 4,
) -> np.ndarray:
    """
    Construct a random Clifford algebra element.

    The element is an integer linear combination of basis elements.
    """
    coeffs = rng.integers(coeff_low, coeff_high, size=len(basis))

    result = np.zeros_like(basis[0], dtype=complex)

    for coeff, b in zip(coeffs, basis):
        result = result + coeff * b

    return result


# ------------------------------------------------------------------
# Nilpotent operator construction
# ------------------------------------------------------------------

def build_nilpotent_operator(
    gammas: dict[int, np.ndarray],
    E: float,
    p1: float,
    p2: float,
    p3: float,
    m: float,
) -> np.ndarray:
    """
    Construct the working NCP operator:

        Psi = gamma_0 E + gamma_i p_i + m I

    This is the matrix representation used for testing closure.
    """
    identity = np.eye(4, dtype=complex)

    return (
        E * gammas[0]
        + p1 * gammas[1]
        + p2 * gammas[2]
        + p3 * gammas[3]
        + m * identity
    )


# ------------------------------------------------------------------
# Closure tests
# ------------------------------------------------------------------

def check_generator_products_close(
    gammas: dict[int, np.ndarray],
    basis: list[np.ndarray],
) -> CheckResult:
    """
    Verify closure under pairwise generator multiplication.

    All products gamma_mu gamma_nu must lie in the basis span.
    """
    for mu, nu in itertools.product(range(4), repeat=2):
        product = gammas[mu] @ gammas[nu]

        if not in_basis_span(product, basis):
            return CheckResult(
                passed=False,
                message=f"Product gamma_{mu} gamma_{nu} is not in the basis span.",
            )

    return CheckResult(
        passed=True,
        message="All generator products lie in the Clifford basis span.",
    )


def check_random_element_products_close(
    basis: list[np.ndarray],
    samples: int = 25,
    seed: int = 42,
) -> CheckResult:
    """
    Verify closure under multiplication of random algebra elements.
    """
    rng = np.random.default_rng(seed)

    for idx in range(samples):
        a = random_clifford_element(basis, rng)
        b = random_clifford_element(basis, rng)

        product = a @ b

        if not in_basis_span(product, basis):
            return CheckResult(
                passed=False,
                message=f"Random product test failed at sample {idx}.",
            )

    return CheckResult(
        passed=True,
        message=f"All {samples} random products remain in the basis span.",
    )


def check_higher_order_products_close(
    basis: list[np.ndarray],
    samples: int = 15,
    seed: int = 123,
) -> CheckResult:
    """
    Verify closure under triple products A B C.
    """
    rng = np.random.default_rng(seed)

    for idx in range(samples):
        a = random_clifford_element(basis, rng)
        b = random_clifford_element(basis, rng)
        c = random_clifford_element(basis, rng)

        product = a @ b @ c

        if not in_basis_span(product, basis):
            return CheckResult(
                passed=False,
                message=f"Higher-order product failed at sample {idx}.",
            )

    return CheckResult(
        passed=True,
        message=f"All {samples} higher-order products remain in the span.",
    )


def check_nilpotent_operator_in_algebra(
    gammas: dict[int, np.ndarray],
    basis: list[np.ndarray],
) -> CheckResult:
    """
    Verify that Psi and Psi^2 remain within the algebra.

    This confirms that the working operator does not leave the algebraic space.
    """
    test_points = [
        (5.0, 3.0, 0.0, 0.0, 4.0),
        (10.0, 6.0, 2.0, 1.0, 7.0),
        (13.0, 3.0, 4.0, 12.0, 0.0),
        (9.0, 1.0, 2.0, 2.0, 8.0),
    ]

    for idx, (E, p1, p2, p3, m) in enumerate(test_points):
        psi = build_nilpotent_operator(gammas, E, p1, p2, p3, m)
        psi_sq = psi @ psi

        if not in_basis_span(psi, basis):
            return CheckResult(
                passed=False,
                message=f"Psi leaves algebra at test point {idx}.",
            )

        if not in_basis_span(psi_sq, basis):
            return CheckResult(
                passed=False,
                message=f"Psi^2 leaves algebra at test point {idx}.",
            )

    return CheckResult(
        passed=True,
        message="Psi and Psi^2 remain within the algebra for all test cases.",
    )


# ------------------------------------------------------------------
# Main runner
# ------------------------------------------------------------------

def run_test_02() -> None:
    """
    Execute Test_02: Algebra Closure.
    """
    gammas = build_gamma_matrices()
    basis = build_clifford_basis(gammas)

    checks = [
        ("Generator product closure", check_generator_products_close(gammas, basis)),
        ("Random element closure", check_random_element_products_close(basis)),
        ("Higher-order closure", check_higher_order_products_close(basis)),
        ("Nilpotent operator closure", check_nilpotent_operator_in_algebra(gammas, basis)),
    ]

    print("=== Test_02: Algebra Closure ===")
    print("Checking whether the algebra is closed under multiplication...\n")

    all_passed = True

    for name, result in checks:
        all_passed &= result.passed
        status = "PASS" if result.passed else "FAIL"

        print(f"{name}: {status}")
        print(f"  {result.message}\n")

    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")

    if all_passed:
        print(
            "\nConclusion: The algebra is closed under multiplication and "
            "stable under repeated composition."
        )
    else:
        print(
            "\nConclusion: Algebra closure has not been established. "
            "Review failed checks."
        )


if __name__ == "__main__":
    run_test_02()