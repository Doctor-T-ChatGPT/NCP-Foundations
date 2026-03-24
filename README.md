# Nilpotent Consistency Project (NCP) — Foundations

## Overview

This repository contains the computational validation scripts used in the Foundations stage of the Nilpotent Consistency Project (NCP).

The aim is to verify the algebraic structure underlying a nilpotent formulation of physics based on Clifford algebra \( Cl(1,3) \).

---

## What is being tested

The scripts implement and verify:

- Clifford algebra relations
- Gamma matrix structure
- Algebra closure under multiplication
- Behaviour of a nilpotent-style operator

---

## Tests

### Test_00 — Algebra Definition
Verifies gamma matrix relations and Minkowski metric consistency.

### Test_01 — Clifford Equivalence
Confirms the algebra corresponds to \( Cl(1,3) \).

### Test_02 — Algebra Closure
Checks closure under multiplication and higher-order composition.

### Test_03 — Nilpotent Operator Verification
Constructs an operator:

\[
\Psi = E\gamma_0 + p_i\gamma_i + m\gamma^5
\]

and verifies:

\[
\Psi^2 = (E^2 - p^2 + m^2)I
\]

with nilpotency recovered under:

\[
E^2 - p^2 + m^2 = 0
\]

---

## Requirements

- Python 3
- NumPy

Install with:

```bash
pip install numpy
```
