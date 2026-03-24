from __future__ import annotations

"""
Test_03 — Nilpotent Operator Verification

This script verifies the algebraic behaviour of the working nilpotent-style
operator used in the Nilpotent Consistency Project (NCP).

Important note
--------------
This script works in a concrete gamma-matrix representation of Cl(1,3).

To obtain clean reduction of Psi^2 to a scalar multiple of the identity,
the mass term is represented using gamma^5 rather than the identity matrix.

That is, we define:

    Psi = E * gamma_0 + p1 * gamma_1 + p2 * gamma_2 + p3 * gamma_3 + m * gamma5

with:

    gamma5 = i * gamma_0 * gamma_1 * gamma_2 * gamma_3

This ensures that the mass term anticommutes with the gamma^mu terms,
so the square reduces as expected.

The script checks four things:

1. Psi lies in the Clifford algebra span
2. Psi^2 lies in the Clifford algebra span
3. Psi^2 reduces to the expected scalar form
4. Psi becomes nilpotent when the on-shell condition is satisfied

For this representation, the nilpotent condition is:

    E^2 - p^2 + m^2 = 0

where:

    p^2 = p1^2 + p2^2 + p3^2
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
    Store the result of a single test.

    Attributes
    ----------
    passed : bool
        Whether the test succeeded.
    message : str
        Explanation of the outcome.
    """
    passed: bool
    message: str


# ------------------------------------------------------------------
# Gamma matrix construction
# ------------------------------------------------------------------

def build_gamma_matrices() -> dict[int, np.ndarray]:
    """
    Construct the standard Dirac representation of the gamma matrices
    for Cl(1,3) with metric signature (+,-,-,-).

    Returns
    -------
    dict[int, np.ndarray]
        Mapping mu -> gamma_mu (4x4 complex matrices)
    """
    i2 = np.eye(2, dtype=complex)
    o2 = np.zeros((2, 2), dtype=complex)

    # Standard Pauli matrices
    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)

    # Dirac gamma matrices in block form
    gamma0 = np.block([[i2, o2], [o2, -i2]])
    gamma1 = np.block([[o2, sigma1], [-sigma1, o2]])
    gamma2 = np.block([[o2, sigma2], [-sigma2, o2]])
    gamma3 = np.block([[o2, sigma3], [-sigma3, o2]])

    return {0: gamma0, 1: gamma1, 2: gamma2, 3: gamma3}


def build_gamma5(gammas: dict[int, np.ndarray]) -> np.ndarray:
    """
    Construct gamma^5 from the gamma matrices:

        gamma5 = i * gamma0 * gamma1 * gamma2 * gamma3

    Properties
    ----------
    In this representation, gamma5:

    - anticommutes with each gamma^mu
    - squares to +I

    Returns
    -------
    np.ndarray
        The 4x4 complex matrix gamma5.
    """
    return 1j * gammas[0] @ gammas[1] @ gammas[2] @ gammas[3]


# ------------------------------------------------------------------
# Clifford basis construction
# ------------------------------------------------------------------

def build_clifford_basis(gammas: dict[int, np.ndarray]) -> list[np.ndarray]:
    """
    Construct the canonical 16-element basis for Cl(1,3).

    The basis contains:

    - 1 scalar
    - 4 vectors
    - 6 bivectors
    - 4 trivectors
    - 1 pseudoscalar

    Total dimension = 16

    Returns
    -------
    list[np.ndarray]
        List of 16 basis matrices.
    """
    identity = np.eye(4, dtype=complex)
    basis: list[np.ndarray] = [identity]

    # Grade 1: vectors
    basis.extend(gammas[i] for i in range(4))

    # Grade 2: bivectors
    basis.extend(
        gammas[mu] @ gammas[nu]
        for mu, nu in itertools.combinations(range(4), 2)
    )

    # Grade 3: trivectors
    basis.extend(
        gammas[a] @ gammas[b] @ gammas[c]
        for a, b, c in itertools.combinations(range(4), 3)
    )

    # Grade 4: pseudoscalar
    basis.append(gammas[0] @ gammas[1] @ gammas[2] @ gammas[3])

    return basis


# ------------------------------------------------------------------
# Linear algebra helpers
# ------------------------------------------------------------------

def matrix_rank_of_columns(matrices: list[np.ndarray], tol: float = 1e-10) -> int:
    """
    Flatten each matrix into a column vector and compute the rank
    of the resulting matrix.

    Parameters
    ----------
    matrices : list[np.ndarray]
        Matrices to analyse.
    tol : float, optional
        Numerical tolerance passed to the rank computation.

    Returns
    -------
    int
        Column rank of the flattened matrix set.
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
    Check whether a candidate matrix lies in the span of the basis.

    Strategy
    --------
    If adding the candidate to the basis does not increase the rank,
    then the candidate is already in the span.

    Parameters
    ----------
    candidate : np.ndarray
        Matrix to test.
    basis : list[np.ndarray]
        Basis matrices.
    tol : float, optional
        Numerical tolerance.

    Returns
    -------
    bool
        True if candidate lies in the span of the basis.
    """
    rank_basis = matrix_rank_of_columns(basis, tol=tol)
    rank_extended = matrix_rank_of_columns(basis + [candidate], tol=tol)
    return rank_extended == rank_basis


def is_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Compare two matrices numerically within a fixed tolerance.

    Parameters
    ----------
    a : np.ndarray
        First matrix.
    b : np.ndarray
        Second matrix.
    tol : float, optional
        Absolute tolerance.

    Returns
    -------
    bool
        True if the matrices agree within tolerance.
    """
    return np.allclose(a, b, atol=tol, rtol=0)


# ------------------------------------------------------------------
# Nilpotent-style operator construction
# ------------------------------------------------------------------

def build_nilpotent_operator(
    gammas: dict[int, np.ndarray],
    gamma5: np.ndarray,
    E: float,
    p1: float,
    p2: float,
    p3: float,
    m: float,
) -> np.ndarray:
    """
    Construct the working nilpotent-style operator:

        Psi = E * gamma_0 + p1 * gamma_1 + p2 * gamma_2 + p3 * gamma_3 + m * gamma5

    Parameters
    ----------
    gammas : dict[int, np.ndarray]
        Gamma matrices.
    gamma5 : np.ndarray
        The gamma^5 matrix.
    E : float
        Energy parameter.
    p1, p2, p3 : float
        Spatial momentum components.
    m : float
        Mass parameter.

    Returns
    -------
    np.ndarray
        4x4 matrix representation of Psi.
    """
    return (
        E * gammas[0]
        + p1 * gammas[1]
        + p2 * gammas[2]
        + p3 * gammas[3]
        + m * gamma5
    )


def expected_psi_squared(
    E: float,
    p1: float,
    p2: float,
    p3: float,
    m: float,
) -> np.ndarray:
    """
    Construct the expected scalar result for Psi^2.

    For the operator:

        Psi = E gamma_0 + p1 gamma_1 + p2 gamma_2 + p3 gamma_3 + m gamma5

    and using:

        gamma_0^2 = +I
        gamma_i^2 = -I
        gamma5^2 = +I

    together with anticommutation between gamma5 and all gamma^mu,

    one expects:

        Psi^2 = (E^2 - p1^2 - p2^2 - p3^2 + m^2) I
             = (E^2 - p^2 + m^2) I

    Returns
    -------
    np.ndarray
        Scalar multiple of the 4x4 identity matrix.
    """
    identity = np.eye(4, dtype=complex)
    scalar = E**2 - p1**2 - p2**2 - p3**2 + m**2
    return scalar * identity


# ------------------------------------------------------------------
# Individual checks
# ------------------------------------------------------------------

def check_psi_in_algebra(
    gammas: dict[int, np.ndarray],
    gamma5: np.ndarray,
    basis: list[np.ndarray],
) -> CheckResult:
    """
    Verify that Psi lies in the Clifford algebra span.

    This is mainly a consistency check, since Psi is built from known
    Clifford-algebra elements.
    """
    test_points = [
        (5.0, 3.0, 0.0, 0.0, 4.0),
        (10.0, 6.0, 2.0, 1.0, 7.0),
        (13.0, 3.0, 4.0, 12.0, 0.0),
    ]

    for idx, (E, p1, p2, p3, m) in enumerate(test_points):
        psi = build_nilpotent_operator(gammas, gamma5, E, p1, p2, p3, m)

        if not in_basis_span(psi, basis):
            return CheckResult(
                passed=False,
                message=f"Psi is not in the Clifford algebra span at test point {idx}.",
            )

    return CheckResult(
        passed=True,
        message="Psi lies in the Clifford algebra span for all tested cases.",
    )


def check_psi_squared_in_algebra(
    gammas: dict[int, np.ndarray],
    gamma5: np.ndarray,
    basis: list[np.ndarray],
) -> CheckResult:
    """
    Verify that Psi^2 remains in the Clifford algebra span.

    This confirms that squaring the operator does not leave the algebra.
    """
    test_points = [
        (5.0, 3.0, 0.0, 0.0, 4.0),
        (10.0, 6.0, 2.0, 1.0, 7.0),
        (13.0, 3.0, 4.0, 12.0, 0.0),
    ]

    for idx, (E, p1, p2, p3, m) in enumerate(test_points):
        psi = build_nilpotent_operator(gammas, gamma5, E, p1, p2, p3, m)
        psi_sq = psi @ psi

        if not in_basis_span(psi_sq, basis):
            return CheckResult(
                passed=False,
                message=f"Psi^2 leaves the Clifford algebra span at test point {idx}.",
            )

    return CheckResult(
        passed=True,
        message="Psi^2 remains in the Clifford algebra span for all tested cases.",
    )


def check_psi_squared_reduction(
    gammas: dict[int, np.ndarray],
    gamma5: np.ndarray,
) -> CheckResult:
    """
    Verify that Psi^2 reduces to the expected scalar form.

    This is the key algebraic identity behind the nilpotent-style construction.
    """
    test_points = [
        (5.0, 3.0, 0.0, 0.0, 4.0),
        (10.0, 6.0, 2.0, 1.0, 7.0),
        (13.0, 3.0, 4.0, 12.0, 0.0),
        (9.0, 1.0, 2.0, 2.0, 8.0),
    ]

    for idx, (E, p1, p2, p3, m) in enumerate(test_points):
        psi = build_nilpotent_operator(gammas, gamma5, E, p1, p2, p3, m)
        psi_sq = psi @ psi
        expected = expected_psi_squared(E, p1, p2, p3, m)

        if not is_close(psi_sq, expected):
            return CheckResult(
                passed=False,
                message=(
                    f"Psi^2 does not reduce to the expected scalar form "
                    f"at test point {idx}."
                ),
            )

    return CheckResult(
        passed=True,
        message="Psi^2 reduces to the expected scalar expression in all tested cases.",
    )


def check_nilpotent_condition(
    gammas: dict[int, np.ndarray],
    gamma5: np.ndarray,
) -> CheckResult:
    """
    Verify the on-shell nilpotent condition.

    For the operator used here, nilpotency requires:

        E^2 - p^2 + m^2 = 0

    i.e.

        p^2 = E^2 + m^2

    The sample points below satisfy that condition exactly.
    """
    on_shell_points = [
        (3.0, 5.0, 0.0, 0.0, 4.0),      # 9 - 25 + 16 = 0
        (4.0, 0.0, 5.0, 0.0, 3.0),      # 16 - 25 + 9 = 0
        (12.0, 0.0, 13.0, 0.0, 5.0),    # 144 - 169 + 25 = 0
    ]

    zero = np.zeros((4, 4), dtype=complex)

    for idx, (E, p1, p2, p3, m) in enumerate(on_shell_points):
        psi = build_nilpotent_operator(gammas, gamma5, E, p1, p2, p3, m)
        psi_sq = psi @ psi

        if not is_close(psi_sq, zero):
            return CheckResult(
                passed=False,
                message=f"On-shell nilpotent condition failed at test point {idx}.",
            )

    return CheckResult(
        passed=True,
        message="Psi becomes nilpotent for all tested on-shell parameter choices.",
    )


# ------------------------------------------------------------------
# Main runner
# ------------------------------------------------------------------

def run_test_03() -> None:
    """
    Execute Test_03: Nilpotent Operator Verification.

    Runs all nilpotent-operator checks and prints a structured report.
    """
    gammas = build_gamma_matrices()
    gamma5 = build_gamma5(gammas)
    basis = build_clifford_basis(gammas)

    checks = [
        ("Psi in algebra", check_psi_in_algebra(gammas, gamma5, basis)),
        ("Psi^2 in algebra", check_psi_squared_in_algebra(gammas, gamma5, basis)),
        ("Psi^2 reduction", check_psi_squared_reduction(gammas, gamma5)),
        ("Nilpotent condition", check_nilpotent_condition(gammas, gamma5)),
    ]

    print("=== Test_03: Nilpotent Operator Verification ===")
    print("Checking the algebraic behaviour of the working nilpotent operator...\n")

    all_passed = True

    for name, result in checks:
        all_passed &= result.passed
        status = "PASS" if result.passed else "FAIL"

        print(f"{name}: {status}")
        print(f"  {result.message}\n")

    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")

    if all_passed:
        print(
            "\nConclusion: The working operator Psi is well-defined, "
            "its square reduces correctly, and nilpotency is recovered "
            "when the on-shell condition is satisfied."
        )
    else:
        print(
            "\nConclusion: Nilpotent operator verification has not been "
            "fully established. Review the failed checks above."
        )


if __name__ == "__main__":
    run_test_03()