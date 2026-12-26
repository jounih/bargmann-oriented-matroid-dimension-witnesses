#!/usr/bin/env python3
"""Standalone OpenQASM 3.0 simulator & finite-shot heterogeneous depolarization
auditor for the 5-state qutrit S_4 Bargmann dimension witness (`qasm_5qutrit_s4/`).

Zero external quantum SDKs required (pure NumPy/SciPy FP64):
  1. Directly parses and executes all six OpenQASM 3.0 circuits in `qasm_5qutrit_s4/`
     (expanding the exact 8-CX Fredkin `cswap_exact` gate on 7 qubits = 128-D Hilbert space).
  2. Verifies exact ideal ancilla Y-basis expectation P(0) - P(1) = +-1/(4*sqrt(3))
     on all 6/6 triples to < 1e-14.
  3. Applies exact heterogeneous qutrit-subspace depolarizing channels
     E_{p_a}(rho_a) = (1 - p_a) rho_a + p_a (I_3 / 3) on each prepared 2-qubit qutrit
     register (subspace {|00>, |01>, |10>}) BEFORE the QASM controlled-C3 interferometer,
     verifying exact (1 - p_0)(1 - p_j)(1 - p_k) covariance across p in [0, 0.5].
  4. Computes exact finite-shot simultaneous 6-sign d >= 3 certification budgets
     (exact binomial tail with random tie-breaking + strict one-sided alpha < 0.001
     hypothesis-test budget) across uniform & heterogeneous depolarization p in [0, 0.5],
     corroborated by Monte Carlo trials.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy import stats

N_QUBITS = 7
DIM = 1 << N_QUBITS
QASM_DIR = Path(__file__).resolve().parent / "qasm_5qutrit_s4"

# Exact single-qubit gates
G_H = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
G_T = np.array([[1.0, 0.0], [0.0, np.exp(1j * math.pi / 4.0)]], dtype=np.complex128)
G_TDG = G_T.conj().T
G_SDG = np.array([[1.0, 0.0], [0.0, -1j]], dtype=np.complex128)


def gate_ry(theta: float) -> np.ndarray:
    c, s = math.cos(0.5 * theta), math.sin(0.5 * theta)
    return np.array([[c, -s], [s, c]], dtype=np.complex128)


def gate_p(lam: float) -> np.ndarray:
    return np.array([[1.0, 0.0], [0.0, np.exp(1j * lam)]], dtype=np.complex128)


def apply_1q_state(psi: np.ndarray, U: np.ndarray, q: int) -> np.ndarray:
    """Apply 2x2 unitary U to qubit q (big-endian index 0..N-1)."""
    t = psi.reshape([2] * N_QUBITS)
    t = np.tensordot(U, t, axes=([1], [q]))
    t = np.moveaxis(t, 0, q)
    return t.reshape(DIM)


def apply_cx_state(psi: np.ndarray, ctrl: int, tgt: int) -> np.ndarray:
    """Apply CNOT(ctrl -> tgt) to 7-qubit statevector."""
    t = psi.reshape([2] * N_QUBITS).copy()
    sl_c1_t0 = [slice(None)] * N_QUBITS
    sl_c1_t1 = [slice(None)] * N_QUBITS
    sl_c1_t0[ctrl] = 1
    sl_c1_t0[tgt] = 0
    sl_c1_t1[ctrl] = 1
    sl_c1_t1[tgt] = 1
    tmp = t[tuple(sl_c1_t0)].copy()
    t[tuple(sl_c1_t0)] = t[tuple(sl_c1_t1)]
    t[tuple(sl_c1_t1)] = tmp
    return t.reshape(DIM)


def parse_qasm_ops(qasm_path: Path) -> Tuple[List[Tuple], List[Tuple], int]:
    """Parse OpenQASM 3.0 file into (prep_ops, interf_ops, cx_count)."""
    raw_lines = qasm_path.read_text(encoding="utf-8").splitlines()
    macro_bodies: Dict[str, Tuple[List[str], List[str]]] = {}
    body_lines: List[str] = []
    in_gate: str | None = None
    gate_params: List[str] = []
    gate_lines: List[str] = []

    for ln in raw_lines:
        s = ln.split("//", 1)[0].strip()
        if not s:
            continue
        if in_gate is not None:
            if s == "}":
                macro_bodies[in_gate] = (gate_params, gate_lines)
                in_gate = None
            else:
                gate_lines.append(s)
            continue
        m_gate = re.match(r"^gate\s+(\w+)\s+([^{]+)\{$", s)
        if m_gate:
            in_gate = m_gate.group(1)
            gate_params = [p.strip() for p in m_gate.group(2).split(",")]
            gate_lines = []
            continue
        if s.startswith(("OPENQASM", "include", "qubit", "bit")) or "= measure" in s:
            continue
        body_lines.append(s)

    def _expand(stmt: str) -> List[Tuple]:
        stmt = stmt.rstrip(";").strip()
        m = re.match(r"^(\w+)(?:\(([^)]+)\))?\s+(.+)$", stmt)
        if not m:
            raise ValueError(f"Unparsed QASM statement: {stmt}")
        op, arg_str, q_str = m.group(1), m.group(2), m.group(3)
        q_tokens = [x.strip() for x in q_str.split(",")]
        if op in macro_bodies:
            params, mlines = macro_bodies[op]
            mapping = dict(zip(params, q_tokens))
            out: List[Tuple] = []
            for ml in mlines:
                sub = ml
                for k, v in mapping.items():
                    sub = re.sub(rf"\b{k}\b", v, sub)
                out.extend(_expand(sub))
            return out
        qubits = [int(re.search(r"q\[(\d+)\]", tok).group(1)) for tok in q_tokens]
        arg = float(arg_str) if arg_str is not None else None
        return [(op, arg, qubits)]

    all_ops: List[Tuple] = []
    for ln in body_lines:
        all_ops.extend(_expand(ln))

    # Split at the first gate touching ancilla q[0] (`h q[0]`)
    split_idx = next(i for i, (_, _, qs) in enumerate(all_ops) if 0 in qs)
    prep_ops = all_ops[:split_idx]
    interf_ops = all_ops[split_idx:]
    cx_count = sum(1 for op, _, _ in all_ops if op == "cx")
    return prep_ops, interf_ops, cx_count


def run_ops_state(psi: np.ndarray, ops: List[Tuple]) -> np.ndarray:
    for op, arg, qs in ops:
        if op == "cx":
            psi = apply_cx_state(psi, qs[0], qs[1])
        elif op == "h":
            psi = apply_1q_state(psi, G_H, qs[0])
        elif op == "t":
            psi = apply_1q_state(psi, G_T, qs[0])
        elif op == "tdg":
            psi = apply_1q_state(psi, G_TDG, qs[0])
        elif op == "sdg":
            psi = apply_1q_state(psi, G_SDG, qs[0])
        elif op == "ry":
            psi = apply_1q_state(psi, gate_ry(arg), qs[0])
        elif op == "p":
            psi = apply_1q_state(psi, gate_p(arg), qs[0])
        else:
            raise ValueError(f"Unsupported gate: {op}")
    return psi


def build_unitary_from_ops(ops: List[Tuple]) -> np.ndarray:
    """Build exact 128x128 unitary matrix of the controlled-C3 interferometer."""
    U = np.zeros((DIM, DIM), dtype=np.complex128)
    for col in range(DIM):
        e = np.zeros(DIM, dtype=np.complex128)
        e[col] = 1.0
        U[:, col] = run_ops_state(e, ops)
    return U


def extract_2q_register_state(psi_full: np.ndarray, q_hi: int, q_lo: int) -> np.ndarray:
    """Extract normalized 4-vector of a separable 2-qubit register from a product state."""
    t = psi_full.reshape([2] * N_QUBITS)
    # Trace out other qubits via reduced density matrix (exact for product state)
    axes_keep = [q_hi, q_lo]
    axes_trace = [a for a in range(N_QUBITS) if a not in axes_keep]
    rho2 = np.tensordot(t, t.conj(), axes=(axes_trace, axes_trace)).reshape(4, 4)
    vals, vecs = np.linalg.eigh(rho2)
    assert abs(vals[-1] - 1.0) < 1e-12, f"Non-pure prepared register: {vals}"
    return vecs[:, -1]


def qutrit_depolarize(psi_2q: np.ndarray, p: float) -> np.ndarray:
    """Apply exact qutrit-subspace depolarizing channel on {|00>, |01>, |10>}."""
    assert abs(psi_2q[3]) < 1e-12, f"Leakage outside qutrit subspace: {psi_2q[3]}"
    rho_pure = np.outer(psi_2q, psi_2q.conj())
    proj3 = np.diag([1.0, 1.0, 1.0, 0.0]).astype(np.complex128)
    return (1.0 - p) * rho_pure + (p / 3.0) * proj3


def exact_binom_six_sign_prob(n_per_setting: int, p_correct_click: float) -> float:
    """Exact simultaneous 6-sign probability for equal shot budget per setting (random tie-break)."""
    # Ancilla outcome 0 is correct with probability p_correct_click = (1 + mu) / 2
    half = n_per_setting // 2
    if n_per_setting % 2 == 1:
        p1 = float(stats.binom.sf(half, n_per_setting, p_correct_click))
    else:
        p1 = float(stats.binom.sf(half, n_per_setting, p_correct_click)) + 0.5 * float(
            stats.binom.pmf(half, n_per_setting, p_correct_click)
        )
    return p1 ** 6


def min_shots_for_six_sign_accuracy(mu: float, target: float = 0.999) -> int:
    """Minimum equal shots per setting (qubit ancilla) achieving simultaneous 6-sign accuracy >= target."""
    p_corr = 0.5 * (1.0 + mu)
    lo, hi = 1, 16
    while exact_binom_six_sign_prob(hi, p_corr) < target:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if exact_binom_six_sign_prob(mid, p_corr) >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def min_shots_strict_onesided_cert(mu: float, alpha: float = 0.001, power: float = 0.999) -> Tuple[int, int, float, float]:
    """Minimum equal shots per setting n and threshold k_thr such that:
    - Under worst-case null (any one triple has mu <= 0, p <= 0.5): P(all 6 >= k_thr) <= P(Bin(n,0.5) >= k_thr) < alpha.
    - Under ideal/noisy qutrit (all 6 triples have p = (1+mu)/2): P(all 6 >= k_thr) = P(Bin(n,p) >= k_thr)^6 >= power.
    """
    p_corr = 0.5 * (1.0 + mu)

    def _feasible(n: int) -> Tuple[bool, int, float, float]:
        # Smallest k with P(Bin(n, 0.5) >= k) <= alpha
        k = int(stats.binom.isf(alpha, n, 0.5)) + 1
        while k > 0 and float(stats.binom.sf(k - 1, n, 0.5)) <= alpha:
            k -= 1
        k += 1
        fpr = float(stats.binom.sf(k - 1, n, 0.5))
        pwr = float(stats.binom.sf(k - 1, n, p_corr)) ** 6
        return (fpr <= alpha and pwr >= power), k, fpr, pwr

    lo, hi = 10, 64
    while not _feasible(hi)[0]:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        if _feasible(mid)[0]:
            hi = mid
        else:
            lo = mid + 1
    _, k_best, fpr, pwr = _feasible(lo)
    return lo, k_best, fpr, pwr


def main() -> None:
    expected_signs = {
        (0, 1, 2): +1,
        (0, 1, 3): -1,
        (0, 1, 4): +1,
        (0, 2, 3): +1,
        (0, 2, 4): +1,
        (0, 3, 4): +1,
    }
    gamma0 = 1.0 / (4.0 * math.sqrt(3.0))

    print("=== 1. Exact OpenQASM 3.0 Statevector Verification (6 circuits, 7 qubits) ===")
    prepared_states: Dict[Tuple[int, int, int], Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    U_interf: np.ndarray | None = None
    cx_counts: Dict[Tuple[int, int, int], int] = {}

    for triple, sgn in expected_signs.items():
        qpath = QASM_DIR / f"triple_{triple[0]}_{triple[1]}_{triple[2]}.qasm"
        prep_ops, interf_ops, cx_cnt = parse_qasm_ops(qpath)
        cx_counts[triple] = cx_cnt
        psi0 = np.zeros(DIM, dtype=np.complex128)
        psi0[0] = 1.0
        psi_prep = run_ops_state(psi0, prep_ops)
        psi_final = run_ops_state(psi_prep, interf_ops)
        # Ancilla is qubit 0 (most significant bit: indices 0..63 are |0>, 64..127 are |1>)
        p0 = float(np.sum(np.abs(psi_final[: DIM // 2]) ** 2))
        p1 = float(np.sum(np.abs(psi_final[DIM // 2 :]) ** 2))
        exp_val = p0 - p1
        err = abs(exp_val - sgn * gamma0)
        assert err < 1e-14, f"Triple {triple} mismatch: got {exp_val}, expected {sgn * gamma0}"
        r0 = extract_2q_register_state(psi_prep, 1, 2)
        r1 = extract_2q_register_state(psi_prep, 3, 4)
        r2 = extract_2q_register_state(psi_prep, 5, 6)
        prepared_states[triple] = (r0, r1, r2)
        if U_interf is None:
            U_interf = build_unitary_from_ops(interf_ops)
        print(f"  {qpath.name}: CX={cx_cnt:2d}, P(0)-P(1) = {exp_val:+.12f} (err={err:.2e})")

    assert U_interf is not None
    # Projector difference Z_0 = |0><0|_0 - |1><1|_0 on ancilla q[0]
    Z0_diag = np.concatenate([np.ones(DIM // 2), -np.ones(DIM // 2)])
    # Observable in pre-interferometer basis: O = U^dag Z_0 U
    O_mat = (U_interf.conj().T * Z0_diag[None, :]) @ U_interf
    rho_anc0 = np.array([[1.0, 0.0], [0.0, 0.0]], dtype=np.complex128)

    print("\n=== 2. Exact Heterogeneous Depolarization Density-Matrix Check (p_i in [0, 0.5]) ===")
    het_rates = [0.10, 0.25, 0.40, 0.15, 0.50]
    max_het_err = 0.0
    for triple, sgn in expected_signs.items():
        r0, r1, r2 = prepared_states[triple]
        i, j, k = triple
        d0 = qutrit_depolarize(r0, het_rates[i])
        d1 = qutrit_depolarize(r1, het_rates[j])
        d2 = qutrit_depolarize(r2, het_rates[k])
        rho_in = np.kron(np.kron(rho_anc0, d0), np.kron(d1, d2))
        val = float(np.real(np.trace(O_mat @ rho_in)))
        theory = sgn * gamma0 * (1.0 - het_rates[i]) * (1.0 - het_rates[j]) * (1.0 - het_rates[k])
        err = abs(val - theory)
        max_het_err = max(max_het_err, err)
        assert err < 1e-14
        print(f"  triple {triple} p=({het_rates[i]:.2f},{het_rates[j]:.2f},{het_rates[k]:.2f}): "
              f"sim={val:+.10f}, theory={theory:+.10f} (err={err:.2e})")
    print(f"  MAX HETEROGENEOUS DEPOLARIZATION ERROR = {max_het_err:.2e}")

    print("\n=== 3. Uniform Depolarization Curve (p in [0.0, 0.5]): Finite-Shot Qubit-Ancilla Budget ===")
    print(f"{'p':>5} | {'mu(p)':>9} | {'99% 6-sign (tot)':>16} | {'99.9% 6-sign (tot)':>18} | {'Strict a<.001, pwr>=.999 (tot)':>30} | {'MC 99.9% check':>14}")
    rng = np.random.default_rng(1687)
    for p in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5):
        # Verify exact density-matrix signal on triple (0, 1, 2)
        r0, r1, r2 = prepared_states[(0, 1, 2)]
        rho_in = np.kron(
            np.kron(rho_anc0, qutrit_depolarize(r0, p)),
            np.kron(qutrit_depolarize(r1, p), qutrit_depolarize(r2, p)),
        )
        mu = float(np.real(np.trace(O_mat @ rho_in)))
        assert abs(mu - gamma0 * (1.0 - p) ** 3) < 1e-14
        n99 = min_shots_for_six_sign_accuracy(mu, 0.99)
        n999 = min_shots_for_six_sign_accuracy(mu, 0.999)
        n_cert, k_thr, fpr, pwr = min_shots_strict_onesided_cert(mu, alpha=0.001, power=0.999)
        # Monte Carlo verification of strict certification at n_cert (2000 trials)
        p_corr = 0.5 * (1.0 + mu)
        draws = rng.binomial(n_cert, p_corr, size=(2000, 6))
        mc_pass = float(np.mean(np.all(draws >= k_thr, axis=1)))
        print(
            f"{p:5.1f} | {mu:9.6f} | {n99:6d} ({6*n99:7d}) | {n999:7d} ({6*n999:8d}) | "
            f"{n_cert:7d} ({6*n_cert:8d}, k>={k_thr}) | {mc_pass*100:6.2f}% (thr)"
        )

    verify_bipartite_paley_and_minimax_duality(rng)
    print("\nALL QASM 3.0 & HETEROGENEOUS DEPOLARIZATION CHECKS PASSED | EXIT 0")


def verify_bipartite_paley_and_minimax_duality(rng: np.random.Generator) -> None:
    """Verify Theorem 8 (Bipartite Bargmann Equivalence, Minimax Signal Duality,
    and flat-margin Paley submatrix realization under heterogeneous depolarization)."""
    print("\n=== 4. Bipartite Paley Submatrix Symplectic Realization & Mixed-Anchor Minimax Duality ===")
    for p, N in [(7, 3), (11, 4), (19, 5), (23, 6), (43, 8)]:
        M = p + 1
        qr = set((x * x) % p for x in range(1, p))
        S = np.zeros((M, M), dtype=np.int64)
        for j in range(1, M):
            S[0, j] = 1
            S[j, 0] = -1
        for a in range(p):
            for b in range(p):
                if a != b:
                    S[a + 1, b + 1] = 1 if ((b - a) % p) in qr else -1
        H = np.eye(M, dtype=np.int64) + S
        assert np.array_equal(H.T @ H, M * np.eye(M, dtype=np.int64))
        A = H[:, :N].astype(np.float64)
        m = (N + 1) // 2
        d_true = 1 + m

        A_pad = np.zeros((M, 2 * m), dtype=np.float64)
        A_pad[:, :N] = A / math.sqrt(N)
        E_pad = np.zeros((N, 2 * m), dtype=np.float64)
        for b in range(N):
            E_pad[b, b] = 1.0

        psi0 = np.zeros(d_true, dtype=np.complex128)
        psi0[0] = 1.0
        psiL = np.zeros((M, d_true), dtype=np.complex128)
        phiR = np.zeros((N, d_true), dtype=np.complex128)
        for a in range(M):
            psiL[a, 0] = 1.0 / math.sqrt(2.0)
            psiL[a, 1:] = (A_pad[a, 0::2] + 1j * A_pad[a, 1::2]) / math.sqrt(2.0)
            assert abs(np.linalg.norm(psiL[a]) - 1.0) < 1e-14
        for b in range(N):
            phiR[b, 0] = 1.0 / math.sqrt(2.0)
            phiR[b, 1:] = 1j * (E_pad[b, 0::2] + 1j * E_pad[b, 1::2]) / math.sqrt(2.0)
            assert abs(np.linalg.norm(phiR[b]) - 1.0) < 1e-14

        p0 = float(rng.uniform(0.0, 0.7))
        pL = rng.uniform(0.0, 0.7, size=M)
        pR = rng.uniform(0.0, 0.7, size=N)
        I_d = np.eye(d_true, dtype=np.complex128) / d_true
        rho0 = (1.0 - p0) * np.outer(psi0, psi0.conj()) + p0 * I_d
        rhoL = [(1.0 - pL[a]) * np.outer(psiL[a], psiL[a].conj()) + pL[a] * I_d for a in range(M)]
        rhoR = [(1.0 - pR[b]) * np.outer(phiR[b], phiR[b].conj()) + pR[b] * I_d for b in range(N)]

        target_margin = 1.0 / (4.0 * math.sqrt(N))
        for a in range(M):
            for b in range(N):
                v_clean = float(np.imag(np.vdot(psi0, psiL[a]) * np.vdot(psiL[a], phiR[b]) * np.vdot(phiR[b], psi0)))
                v_noisy = float(np.imag(np.trace(rho0 @ rhoL[a] @ rhoR[b])))
                assert abs(v_clean - A[a, b] * target_margin) < 1e-14
                assert abs(v_noisy - (1.0 - p0) * (1.0 - pL[a]) * (1.0 - pR[b]) * v_clean) < 1e-14
                assert (1.0 if v_noisy > 0 else -1.0) == A[a, b]
        print(f"  Paley p={p:2d} (M={M:2d}, N={N}): d_true={d_true}, flat |Im Delta|=1/(4*sqrt({N}))={target_margin:.6f} (100% noisy sign match)")

    # Verify mixed-anchor Tonelli norm bound ||u(rho)||_2^2 <= ||rho_0||_op across 500 random mixed states
    max_duality_err = 0.0
    for _ in range(500):
        d = int(rng.integers(2, 10))
        mats = []
        for _ in range(3):
            G = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
            rho = G @ G.conj().T
            mats.append(rho / np.trace(rho))
        rho0, rho1, rho2 = mats
        evals, evecs = np.linalg.eigh(rho0)
        idx = np.argsort(evals)[::-1]
        lam = evals[idx]
        V = evecs[:, idx]
        R1 = V.conj().T @ rho1 @ V
        R2 = V.conj().T @ rho2 @ V
        u_list: List[float] = []
        v_list: List[float] = []
        for c in range(d):
            for cp in range(c + 1, d):
                w = math.sqrt(max(0.0, float(lam[c] - lam[cp])))
                u_list.extend([2.0 * w * float(np.real(R1[c, cp])), 2.0 * w * float(np.imag(R1[c, cp]))])
                v_list.extend([-2.0 * w * float(np.imag(R2[c, cp])), 2.0 * w * float(np.real(R2[c, cp]))])
        u_vec = np.array(u_list, dtype=np.float64)
        v_vec = np.array(v_list, dtype=np.float64)
        assert float(np.dot(u_vec, u_vec)) <= float(lam[0]) + 1e-13
        assert float(np.dot(v_vec, v_vec)) <= float(lam[0]) + 1e-13
        err = abs(float(np.imag(np.trace(rho0 @ rho1 @ rho2))) - 0.25 * float(np.dot(u_vec, v_vec)))
        max_duality_err = max(max_duality_err, err)
        assert err < 1e-13
    print(f"  500/500 mixed-anchor Tonelli norm & Bargmann inner-product checks passed (max err={max_duality_err:.2e})")


if __name__ == "__main__":
    main()
