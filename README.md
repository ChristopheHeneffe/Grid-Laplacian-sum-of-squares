# Provably efficient Laplacian preconditioners on 2D and 3D grids

C. Heneffe, J.F. Remacle, J.C. Delvenne (UCLouvain).

This repository contains the part of the proofs that uses a semidefinite program. Its solutions are made exact and checked in exact rational arithmetic. Each bound $L_G \preceq \Lambda M$ reduces to $P \succeq 0$ for a periodic matrix $P$. We prove $P \succeq 0$ by a local sum of squares $P = \sum_a \tau^a Q_{[a]}$ (Lemma 6.1), with one positive semidefinite local matrix $Q_c$ for each class $c$ of nodes. The bounds hold on the infinite grid, and the finite grids follow by hand (Section 7.5).

| folder | result |
|---|---|
| [`2d_one_step`](2d_one_step) | Theorem 7.1 |
| [`2d_two_augmented_steps`](2d_two_augmented_steps) | Theorem 7.4 |
| [`2d_one_augmented_step`](2d_one_augmented_step) | Theorem A.1 |
| [`3d_one_step`](3d_one_step) | Theorem 8.1 |
| [`3d_one_augmented_step`](3d_one_augmented_step) | Theorem 8.3 |
| [`3d_two_augmented_steps`](3d_two_augmented_steps) | two augmented steps in 3D, not in the paper |

Each folder contains the local matrices (`exact_sos_certificates/`), the script that computes them (`semidefinite_program.py`), and the script that checks them (`independent_verification.py`). The proof needs only the certificates and their verification, which does not use `semidefinite_program.py`. The construction of the preconditioner is in [`preconditioner`](preconditioner). The certificates are JSON files, with every rational number written as `"p/q"`.

## Verification

Needs Python 3, numpy and networkx.

```bash
./verify_all.sh                                       # about 45 s
python3 2d_one_step/independent_verification.py       # one folder
```

Each verification builds $P$ in exact rational arithmetic. It checks the pair sums (B.4) at every node of a periodic grid, and that every block $H_c$ of (B.3) is positive definite. It also checks the facts that the proofs by hand rely on. It stops at the first failed check.

## Computation

Needs the packages of `requirements.txt`.

```bash
python3 2d_one_step/semidefinite_program.py
```

The script solves the program (B.5) in floating point, and makes the solution exact as in Appendix B. The new certificates may differ from the saved ones, but they pass the same verification.

## Two augmented steps in 3D

These bounds give $\kappa(L_{G_0}, M_k) \leq 1.2818 \cdot 2.66861^k$ for every even $k$, against $1.282 \cdot 2.6688^k$ in Theorem 8.3. Two augmented steps thus bring almost nothing in 3D (Section 7.4.3). The 19 certificates take 913 MB, so they are not in the repository, and `verify_all.sh` does not check them. Their computation takes about 70 min and their verification about 80 min.
