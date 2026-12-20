# Sign-Only Quantum Dimension Witnesses from Oriented Matroids, Skew-Sign-Rank, and Isotropic Tight Frames

**Preprint:** HexagonMath `2612.04594` (companion paper to [exterior-square-sign-rank-mubs](https://github.com/jounih/exterior-square-sign-rank-mubs)).

## Highlights

- **Bargmann–Adjoint Rank Theorem & Order-3 Uniqueness:** Proves $\mathrm{rank}_{\mathbb{R}}(M) \le 2(d-1)$ for pure or arbitrarily depolarized pure anchors and shows $m=3$ is the unique Bargmann order whose signs survive arbitrary unknown state-dependent depolarization.
- **5-State / 6-Triple Qutrit Witness & Self-Testing:** No pure or mixed qubits realize the skew-conference sign pattern $S_4$; against 3-copy-correlated shared randomness, an elementary 4-identity algebraic SOS proof establishes $W_{\mathrm{GP}} \le 3/4 < \sqrt{3}/2$, self-testing the 5-state qutrit preparation ensemble built from a 4-element qubit SIC-POVM up to unitary isometry.
- **9-Body Dimensional Contextuality via Ringel(9):** All 9/9 eight-state subsets are pure-qubit realizable, no 9 qubits realize all 84 signs, yet 9 pure qutrits in $\mathbb{Z}[i]^3$ realize all 84/84 signs.
- **70 Zero-Mathlib Lean 4 Theorems:** Across three standalone modules (`lean/`).

## Verification

```bash
lean -DwarningAsError=true lean/BargmannDimensionWitness1687.lean
lean -DwarningAsError=true lean/RingelPappusAndCocycle1685.lean
lean -DwarningAsError=true lean/BargmannExactMUB4AndHadamard1693.lean
```
