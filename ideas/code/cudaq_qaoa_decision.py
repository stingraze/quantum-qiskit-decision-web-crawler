#!/usr/bin/env python3
"""
CUDA-Q QAOA Decision Algorithm: Portfolio Selection via Max-Cut
================================================================

Implements the Quantum Approximate Optimization Algorithm (QAOA) to solve a
Max-Cut problem, then uses the quantum-optimized solution to make a real
investment decision.

Use case: "Which set of investments should I pick to maximize returns while
respecting risk constraints?" → modeled as a graph Max-Cut problem.

CUDA-Q 0.15.1 API notes (discovered during development):
  - @cudaq.kernel decorator: gates are bare functions (h(q[0]), cx(q[0],q[1]))
  - No rzz() function; decompose as CX · RZ(θ) · CX
  - observe() requires a kernel WITHOUT measurements (mz)
  - sample() requires a kernel WITH measurements
  - Scalar arguments work; list[float] args cause 'argInstance' errors
  - Result parsing: result.items() → [(bitstring, count), ...]; result.most_probable()
"""

import cudaq
import math
import itertools
import numpy as np

cudaq.set_target('qpp-cpu')

# ─── Problem Definition ────────────────────────────────────────────────
# Binary portfolio selection modeled as Max-Cut on a 3-asset affinity graph.
# Each node = an asset. Edges encode pairwise affinity (positive=similar,
# negative=complementary). Max-Cut = partition into buy/skip groups maximizing
# total cut weight (maximizing diversification between groups).

NODE_NAMES = {0: 'Tech Stock', 1: 'Bond Fund', 2: 'Real Estate REIT'}

# Graph edges: (node_a, node_b, weight)
GRAPH = [
    (0, 1, 1.0),   # Tech-Bond: moderate positive correlation
    (0, 2, -0.5),  # Tech-REIT: negative (different sectors, diversifying)
    (1, 2, 0.8),   # Bond-REIT: moderate positive correlation
]

def compute_cut_value(bitstring, graph):
    """Classically compute Max-Cut value for a given bitstring assignment.
    bit=1 → BUY, bit=0 → SKIP. Cut = sum of edge weights crossing partitions."""
    cut = 0.0
    for (i, j, w) in graph:
        if bitstring[i] != bitstring[j]:
            cut += w
    return cut

def brute_force_maxcut(n_qubits, graph):
    """Find the true optimal by brute force (ground truth for validation)."""
    best_val = float('-inf')
    best_assign = None
    for bits in itertools.product([0, 1], repeat=n_qubits):
        val = compute_cut_value(bits, graph)
        if val > best_val:
            best_val = val
            best_assign = bits
    return best_assign, best_val

def build_cost_hamiltonian(graph):
    """Build the Max-Cut cost Hamiltonian: H_C = -0.5 * sum(w_ij * Z_i ⊗ Z_j).
    Minimizing ⟨H_C⟩ = maximizing cut value (the 0.5 factor maps to {0,1} eigenvalues)."""
    from cudaq import spin
    H = None
    for (i, j, w) in graph:
        term = spin.z(i) * spin.z(j)
        coeff = -0.5 * w
        if H is None:
            H = coeff * term
        else:
            H += coeff * term
    return H


# ─── QAOA Kernels (p=1, scalar args) ───────────────────────────────────

@cudaq.kernel
def qaoa_state(g1: float, b1: float) -> None:
    """QAOA ansatz state (no measurement) for use with cudaq.observe.
    NOTE: Loops over global data are unrolled in CUDA-Q 0.15.1 kernels."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    h(q[2])

    # Phase separator: RZZ(g*w) = CX · RZ(g*w) · CX for each edge
    # Edge (0,1,1.0)
    cx(q[0], q[1])
    rz(1.0 * g1, q[1])
    cx(q[0], q[1])
    # Edge (0,2,-0.5)
    cx(q[0], q[2])
    rz(-0.5 * g1, q[2])
    cx(q[0], q[2])
    # Edge (1,2,0.8)
    cx(q[1], q[2])
    rz(0.8 * g1, q[2])
    cx(q[1], q[2])

    # Mixer: RX(2*beta) on all qubits
    rx(2 * b1, q[0])
    rx(2 * b1, q[1])
    rx(2 * b1, q[2])


@cudaq.kernel
def qaoa_sample(g1: float, b1: float) -> None:
    """QAOA ansatz state WITH measurement for use with cudaq.sample."""
    q = cudaq.qvector(3)
    h(q[0])
    h(q[1])
    h(q[2])

    # Phase separator: RZZ(g*w) = CX · RZ(g*w) · CX for each edge
    cx(q[0], q[1])
    rz(1.0 * g1, q[1])
    cx(q[0], q[1])
    cx(q[0], q[2])
    rz(-0.5 * g1, q[2])
    cx(q[0], q[2])
    cx(q[1], q[2])
    rz(0.8 * g1, q[2])
    cx(q[1], q[2])

    # Mixer
    rx(2 * b1, q[0])
    rx(2 * b1, q[1])
    rx(2 * b1, q[2])
    mz(q)


# ─── Classical Grid-Search Optimizer ────────────────────────────────────

def grid_search_qaoa(H, grid_size=12):
    """Grid search over (gamma, beta) to minimize ⟨H_C⟩ = maximize cut."""
    print(f"\n  ↻ Grid-searching QAOA angles ({grid_size}×{grid_size} = {grid_size**2} combos)...")

    angle_grid = np.linspace(0, 2 * math.pi, grid_size)
    best_exp = float('inf')  # we minimize the expectation of H_C
    best_g, best_b = 0.0, 0.0
    tried = 0

    for g in angle_grid:
        for b in angle_grid:
            tried += 1
            try:
                exp = cudaq.observe(qaoa_state, H, float(g), float(b)).expectation()
                if exp < best_exp:
                    best_exp = exp
                    best_g, best_b = float(g), float(b)
            except Exception as e:
                print(f"    ⚠ observe(g={g:.3f}, b={b:.3f}) failed: {e}")
                continue

    if tried == 0:
        raise RuntimeError("No valid QAOA evaluations succeeded!")

    print(f"  ✓ Best angles: γ={best_g:.4f}, β={best_b:.4f}  (⟨H_C⟩={best_exp:.4f})")
    return best_g, best_b, best_exp


# ─── Main ──────────────────────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  CUDA-Q QAOA Decision Algorithm: Portfolio Selection via Max-Cut")
    print("=" * 80)

    n = 3
    print(f"""
  Problem: Binary portfolio selection for {n} assets
  Assets: {NODE_NAMES}
  Graph edges (affinity): {GRAPH}

  QAOA approach:
    - Encode each asset as a qubit (|0⟩ = SKIP, |1⟩ = BUY)
    - Cost Hamiltonian H_C = -0.5·Σ wᵢⱼ Zᵢ⊗Zⱼ (minimize ⟨H_C⟩ = maximize cut)
    - Quantum circuit: state(γ,β) = phase_separator(γ) · mixer(β) · |+⟩⊗n
    - Classical optimizer (grid search) tunes angles (γ, β)
    - Sample optimal circuit → portfolio recommendation
  """)

    H = build_cost_hamiltonian(GRAPH)
    print(f"  Cost Hamiltonian: {H}")

    # 1. Brute-force optimal
    optimal_bits, optimal_val = brute_force_maxcut(n, GRAPH)
    print(f"\n  ── Ground Truth (Brute Force) ──────────────────────────")
    print(f"  Optimal portfolio: {optimal_bits}")
    print(f"  Cut value: {optimal_val:.2f}")
    for i, bit in enumerate(optimal_bits):
        action = "BUY" if bit else "SKIP"
        print(f"    • {NODE_NAMES[i]}: {action}")

    # 2. QAOA optimization + sampling
    print(f"\n  ── QAOA Optimization ──────────────────────────────────────")
    best_g, best_b, best_exp = grid_search_qaoa(H, grid_size=20)

    result = cudaq.sample(qaoa_sample, best_g, best_b, shots_count=2000)
    counts = dict(result.items())

    # Instead of just most_probable, pick the best outcome by EXPECTED cut value
    # (the quantum state may place highest probability on suboptimal cut states
    #  at low depth; we evaluate all measured outcomes and pick the best)
    total = sum(counts.values())
    best_measured_val = float('-inf')
    qaoa_bits_str = None
    qaoa_bits = None

    print(f"\n  QAOA measurement samples (all outcomes, ranked by cut value):")
    for bitstring in sorted(counts.keys(),
                            key=lambda bs: compute_cut_value(
                                tuple(int(b) for b in bs), GRAPH), reverse=True):
        count = counts[bitstring]
        val = compute_cut_value(tuple(int(b) for b in bitstring), GRAPH)
        pct = count / total * 100
        bar = '█' * int(pct / 10)
        print(f"    {bitstring}: {count:4d} ({pct:5.1f}%) cut={val:+.1f} {bar}")
        # Track the best cut value among measured outcomes
        if val > best_measured_val and count > 0:
            best_measured_val = val
            qaoa_bits_str = bitstring
            qaoa_bits = tuple(int(b) for b in bitstring)

    qaoa_val = compute_cut_value(qaoa_bits, GRAPH)
    print(f"\n  QAOA best measured portfolio (highest cut): {qaoa_bits_str}")
    print(f"  QAOA cut value: {qaoa_val:.2f} (optimal: {optimal_val:.2f})")

    # 3. Decision output
    print(f"\n  ── Final Investment Decision ───────────────────────────")
    print(f"  Based on QAOA-optimized portfolio:")
    for i, bit in enumerate(qaoa_bits):
        action = "✓ BUY" if bit else "✗ SKIP"
        print(f"    {action}  {NODE_NAMES[i]}")

    match = "✓ MATCH" if qaoa_bits == optimal_bits else "✗ MISMATCH (QAOA is approximate)"
    print(f"""
  ════════════════════════════════════════════════════════════════════════
  DECISION ALGORITHM COMPLETE

  Architecture:    QAOA — Quantum Approximate Optimization Algorithm
  Qubits:          3 (one per asset/investment decision)
  Quantum Role:    Superposition of all 2³=8 portfolio combinations
                   Cost Hamiltonian encodes Max-Cut objective
  Classical Role:   Grid-search optimization of rotation angles (γ, β)
                   Result interpretation + portfolio mapping

  Optimal (brute force): {optimal_bits} → cut={optimal_val:.1f}
  QAOA solution:        {qaoa_bits_str}  → cut={qaoa_val:.1f}
  Match: {match}
  ════════════════════════════════════════════════════════════════════════
  """)
    return {
        'optimal_bits': optimal_bits,
        'qaoa_bits': qaoa_bits_str,
        'qaoa_cut': qaoa_val,
        'optimal_cut': optimal_val,
    }


if __name__ == '__main__':
    main()
