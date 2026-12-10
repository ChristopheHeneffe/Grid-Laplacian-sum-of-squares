# Certificates for "Almost-linear time Laplacian solvers on grids with subgraph-based preconditioning"

C. Heneffe, J.F. Remacle, J.C. Delvenne (UCLouvain).

The part of the proofs that is checked by computer (Appendix B of the paper), one folder for each result. Each upper bound $L_G \preceq \Lambda M$ reduces to $P \succeq 0$ for a periodic matrix $P$, and $P \succeq 0$ is proved by a local sum of squares $P = \sum_a \tau^a Q_{[a]}$ (Lemma 6.1, (B.1)), with one positive semidefinite local matrix $Q_c$ for each class $c$ of nodes. Each folder contains these local matrices (`exact_sos_certificates/`), the script that checks them in exact rational arithmetic (`independent_verification.py`), and the script that computed them (`semidefinite_program.py`). The proof needs only `exact_sos_certificates/` and `independent_verification.py`; `independent_verification.py` does not use `semidefinite_program.py`.

| folder | result | certified matrices |
|---|---|---|
| [`2d_one_step`](2d_one_step) | Theorem 7.1: $L_G \preceq 2M$ | $L_G - 2L_D$ |
| [`2d_two_augmented_steps`](2d_two_augmented_steps) | Theorem 7.4: $L_{G_j} \preceq \Lambda_2(r_j) M_2^{(j)}$ | $B_0$, $B_1$, $B_2$ |
| [`2d_one_augmented_step`](2d_one_augmented_step) | Theorem A.1: $L_{G(r)} \preceq \Lambda_1(r) M$, $r \in [0, r^*]$ | $P(0)$, $P(r^*)$ (entries in $\mathbb{Q}(\sqrt 5)$) |
| [`3d_one_step`](3d_one_step) | Theorem 8.1: $L_G \preceq 4M$ | $3L_G - 4L_D$ |
| [`3d_one_augmented_step`](3d_one_augmented_step) | Theorem 8.3: $L_{G_j} \preceq \Lambda_j M_j$ | levels 0 to 3, and 6 Bernstein coefficients on the box $\mathcal{B}_4$ |

Table 4 of the paper gives the classes, windows, kernels and block sizes, and Table 5 the margins.

## Checking the certificates

Needs Python 3, numpy and networkx (no solver).

```bash
./verify_all.sh          # about 45 s, or python3 independent_verification.py in one folder
```

Each `independent_verification.py` builds $P$ from an exact simulation of the construction of the preconditioner ([`preconditioner`](preconditioner), or an independent Schur-complement elimination in `2d_one_step` and `3d_one_step`), checks that $P$ is periodic and vanishes beyond the distance $R$, checks the pair sums (B.4) at every node of a torus with more than $2R$ nodes per dimension, and checks that every $Q_c$ annihilates the kernel vectors and that every block $H_c$ of (B.3) is positive definite (exact $LDL^\top$). It also checks the facts that the proofs written by hand rely on (removed edges, Bernstein identities, closed forms of $\Lambda_1(r_j)$ and $\Lambda_2(r_j)$, sharpness, the formulas of Proposition 8.2 and the invariance of $\mathcal{B}_4$). It stops at the first failed check, and prints `all checks passed` otherwise.

The certificates are JSON files (gzipped in 3D). Every rational number is a string `"p/q"`, and an entry $a + b\sqrt 5$ is a pair `["a", "b"]`. The local matrices $Q_c$ are under the key `"Q"` and the base points $J$ of (B.2) under `"base"`; in `2d_two_augmented_steps`, the blocks $H_c = \tilde H_c + \Delta H_c$ are stored instead, as `"ht"` and `"dH"`.

## Computing the certificates again

`semidefinite_program.py` solves the semidefinite program (B.5) in floating point, then makes the solution exact as in Appendix B (rounding, exact correction, exact $LDL^\top$). Install `pip install -r requirements.txt` and run, e.g., `python3 2d_one_step/semidefinite_program.py`. The new certificates overwrite those in `exact_sos_certificates/`. They may differ from the saved ones, since the program is solved in floating point, but they pass the same checks. Time: a few seconds in 2D, 30 s for each certificate of Theorem 7.4, 2 min for `3d_one_step`, 30 s and 1.5 GB for each of the 10 certificates of Theorem 8.3.

## Two augmented steps in 3D

[`3d_two_augmented_steps`](3d_two_augmented_steps) bounds two augmented steps in 3D together, as Theorem 7.4 does in 2D: $L_{G_j} \preceq \Lambda_j M_2^{(j)}$ with $\Lambda_j = 9.128$, $7.257$, $7.1215$, $7.1215$ for $j = 0, 1, 2, 3$, and $\Lambda_j = 7.1215$ for every $j \geq 4$ (15 Bernstein coefficients on the box $\mathcal{B}_4$). Hence $\kappa(L_{G_0}, M_k) \leq 1.2818 \cdot 2.66861^k$ for every even $k$, against $1.282 \cdot 2.6688^k$ in Theorem 8.3: as said in Section 7.4.3, two augmented steps bring almost nothing in 3D, so the paper bounds one augmented step. This result is not in the paper.

Here $P$ has 512 classes and windows $5 \times 5 \times 5$ (blocks $H_c$ of size 124), and the 19 certificates take 913 MB. They are not in the repository, and `verify_all.sh` does not check them. To compute and check them:

```bash
python3 3d_two_augmented_steps/semidefinite_program.py   # about 70 min and 2.2 GB, writes 3d_two_augmented_steps/exact_sos_certificates/
python3 3d_two_augmented_steps/independent_verification.py   # about 80 min and 2.5 GB
```

The program uses the 48 symmetries of the cube (35 local matrices instead of 512, 4680 equations instead of 186368), and is solved by SCS, each certificate starting from the solution of the previous one. An exact $LDL^\top$ of the 512 blocks would take 20 h for each certificate, so the blocks are checked by $H_c = LL^\top + E$, with a dyadic $L$ and $E$ computed exactly and diagonally dominant, which gives $H_c \succeq gI$ with $g > 0$.

## Scope

The certificates prove the bounds on the infinite grid. The finite grids with $(2^p+1)^d$ nodes follow by hand (Section 7.5, Section 8.3 and Appendix D of the paper). The reweighting of Section 9.1 is not covered.
