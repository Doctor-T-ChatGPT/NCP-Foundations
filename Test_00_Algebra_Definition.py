from __future__ import annotations

import numpy as np


def build_gamma_matrices() -> dict[int, np.ndarray]:
    """
    Construct one standard Dirac representation of the gamma matrices
    for the Clifford algebra Cl(1,3) with metric signature (+,-,-,-).

    Returns
    -------
    dict[int, np.ndarray]
        A dictionary mapping the spacetime index mu = 0,1,2,3
        to the corresponding 4x4 complex gamma matrix gamma_mu.

    Notes
    -----
    In this representation:
    - gamma_0 is diagonal
    - gamma_1, gamma_2, gamma_3 are built from the Pauli matrices
    - all matrices are 4x4 and complex-valued
    """
    # 2x2 identity matrix
    I2 = np.eye(2, dtype=complex)

    # 2x2 zero matrix
    O2 = np.zeros((2, 2), dtype=complex)

    # Standard Pauli matrices
    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)

    # Dirac gamma matrices in block form
    gamma0 = np.block([[I2, O2], [O2, -I2]])
    gamma1 = np.block([[O2, sigma1], [-sigma1, O2]])
    gamma2 = np.block([[O2, sigma2], [-sigma2, O2]])
    gamma3 = np.block([[O2, sigma3], [-sigma3, O2]])

    return {0: gamma0, 1: gamma1, 2: gamma2, 3: gamma3}


def minkowski_metric() -> np.ndarray:
    """
    Return the Minkowski metric tensor in diagonal matrix form
    with signature (+,-,-,-).

    Returns
    -------
    np.ndarray
        A 4x4 diagonal complex matrix:
            diag(1, -1, -1, -1)
    """
    return np.diag([1, -1, -1, -1]).astype(complex)


def anticommutator(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Compute the anticommutator of two matrices.

    For matrices A and B, the anticommutator is defined as:
        {A, B} = AB + BA

    Parameters
    ----------
    a : np.ndarray
        First matrix.
    b : np.ndarray
        Second matrix.

    Returns
    -------
    np.ndarray
        The matrix anticommutator AB + BA.
    """
    return a @ b + b @ a


def is_close(a: np.ndarray, b: np.ndarray, tol: float = 1e-10) -> bool:
    """
    Test whether two matrices are numerically equal within a fixed tolerance.

    Parameters
    ----------
    a : np.ndarray
        First matrix.
    b : np.ndarray
        Second matrix.
    tol : float, optional
        Absolute numerical tolerance, by default 1e-10.

    Returns
    -------
    bool
        True if all corresponding entries match within tolerance.
    """
    return np.allclose(a, b, atol=tol, rtol=0)


def run_test_00() -> None:
    """
    Execute Test_00: Algebra Definition.

    This test verifies two foundational properties of the chosen gamma-matrix
    representation:

    1. Square relations:
           gamma_mu^2 = eta_{mu mu} I
    2. Full Clifford anticommutation relations:
           {gamma_mu, gamma_nu} = 2 eta_{mu nu} I

    The test prints a PASS/FAIL result for each check and then reports
    an overall result at the end.
    """
    # Build the gamma matrices used in the test
    gammas = build_gamma_matrices()

    # Load the Minkowski metric diag(1,-1,-1,-1)
    eta = minkowski_metric()

    # 4x4 identity matrix used on the right-hand side of the defining relations
    I4 = np.eye(4, dtype=complex)

    print("=== Test_00: Algebra Definition ===")
    print("Checking gamma matrix squares and anticommutation relations...\n")

    # Track whether every individual check passes
    all_passed = True

    # ------------------------------------------------------------------
    # Part 1: Check the square of each gamma matrix
    #
    # For Cl(1,3), we require:
    #   gamma_0^2 = +I
    #   gamma_1^2 = -I
    #   gamma_2^2 = -I
    #   gamma_3^2 = -I
    #
    # More compactly:
    #   gamma_mu^2 = eta_{mu mu} I
    # ------------------------------------------------------------------
    for mu in range(4):
        lhs = gammas[mu] @ gammas[mu]
        rhs = eta[mu, mu] * I4

        passed = is_close(lhs, rhs)
        all_passed &= passed

        print(
            f"Square check gamma_{mu}^2 = eta_{mu}{mu} I : "
            f"{'PASS' if passed else 'FAIL'}"
        )

    print()

    # ------------------------------------------------------------------
    # Part 2: Check the full Clifford anticommutation relation
    #
    # For all mu, nu:
    #   {gamma_mu, gamma_nu} = 2 eta_{mu nu} I
    #
    # This is the defining relation of the Clifford algebra Cl(1,3).
    # ------------------------------------------------------------------
    for mu in range(4):
        for nu in range(4):
            lhs = anticommutator(gammas[mu], gammas[nu])
            rhs = 2 * eta[mu, nu] * I4

            passed = is_close(lhs, rhs)
            all_passed &= passed

            print(
                f"Anticommutator check {{gamma_{mu}, gamma_{nu}}} "
                f"= 2 eta_{mu}{nu} I : {'PASS' if passed else 'FAIL'}"
            )

    print()
    print(f"Overall result: {'PASS' if all_passed else 'FAIL'}")


if __name__ == "__main__":
    # Run the test only when this file is executed directly.
    # This allows the functions above to be imported elsewhere without
    # automatically running the test suite.
    run_test_00()