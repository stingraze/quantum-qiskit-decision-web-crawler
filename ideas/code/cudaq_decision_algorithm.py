#!/usr/bin/env python3
"""
CUDA-Q Decision Algorithm: Quantum-Assisted Stochastic Decision Making
=======================================================================

Architecture: Hybrid Classical-Quantum Decision Engine
  - Quantum: Generates probability distribution over decision options
  - Classical: Interprets measurement results, applies feedback logic

Strategy: Encode decision options as computational basis states of a
          2-qubit system (2^2 = 4 options). Use parameterized rotations
          to shape the probability distribution, and classical feedback
          to adapt the quantum circuit across rounds.

CUDA-Q 0.15.1 API notes:
  - Use @cudaq.kernel decorator (not make_kernel builder for this pattern)
  - Measurement via mz(q) called on the qvector register
  - Results accessed via result.items() → [(bitstring, count), ...]
  - Most probable outcome via result.most_probable()
"""

import cudaq
import math

cudaq.set_target('qpp-cpu')

# ─── Decision Options ──────────────────────────────────────────────────
# 2 qubits → 4 computational basis states → 4 decision options
DECISION_OPTIONS = {
    '00': 'Option A: Invest in stocks (high growth, high risk)',
    '01': 'Option B: Buy government bonds (stable, low risk)',
    '10': 'Option C: Hold cash (liquid, no risk)',
    '11': 'Option D: Buy real estate (inflation hedge, illiquid)'
}

# Risk classification for feedback logic
RISKY_OPTIONS = {'00', '11'}    # stocks, real estate
SAFE_OPTIONS = {'01', '10'}     # bonds, cash


# ─── Quantum Kernels ───────────────────────────────────────────────────

@cudaq.kernel
def uniform_decision() -> None:
    """Algorithm 1: Equal superposition → uniform probability distribution.
    Applies Hadamard to both qubits, creating |00⟩+|01⟩+|10⟩+|11⟩ (equal weights)."""
    q = cudaq.qvector(2)
    h(q[0])
    h(q[1])
    mz(q)


@cudaq.kernel
def biased_decision(theta_a: float, theta_b: float) -> None:
    """Algorithm 2: Parameterized rotations → tunable probability distribution.
    RY(θ) creates P(|1⟩) = sin²(θ/2).
    By adjusting theta_a and theta_b, we bias specific decision options."""
    q = cudaq.qvector(2)
    ry(theta_a, q[0])
    ry(theta_b, q[1])
    mz(q)


# ─── Classical Decision Engine ─────────────────────────────────────────

def interpret_quantum_results(result, options_map, round_label=""):
    """Convert quantum SampleResult into a decision recommendation."""
    counts = dict(result.items())
    total = sum(counts.values())
    majority = max(counts, key=counts.get)

    print(f"\n  ── {round_label} Quantum Results ──────────────────────")
    for outcome, count in sorted(counts.items()):
        pct = count / total * 100
        bar = '█' * int(pct / 5)
        print(f"    {outcome}: {count:4d} ({pct:5.1f}%) {bar} → {options_map[outcome]}")
    print(f"  Majority outcome: '{majority}' ({DECISION_OPTIONS[majority]})")
    print(f"  Total shots: {total}")
    return counts, majority


def feedback_logic(round1_counts):
    """Classical analysis of Round 1 results → new quantum angles for Round 2.
    This is the quantum-classical feedback loop: quantum sampling informs
    classical angle selection, which reshapes the next quantum circuit."""
    round1_majority = max(round1_counts, key=round1_counts.get)

    if round1_majority in RISKY_OPTIONS:
        # Round 1 leaned risky → bias Round 2 toward safe options
        # Want P('01') high (bonds): q0→|0⟩, q1→|1⟩
        # Want P('10') moderately high (cash)
        # Suppress P('00') and P('11')
        print("  ↳ Round 1 was RISKY (stocks/real estate) → Round 2 amplifies SAFE options")
        theta_a = 0.4   # q0 mostly |0⟩ (low θ → low P(1))
        theta_b = 2.2   # q1 mostly |1⟩ (high θ → high P(1))
        target_options = SAFE_OPTIONS
    else:
        # Round 1 was safe → maintain conservative stance, slight diversification
        print("  ↳ Round 1 was SAFE (bonds/cash) → Round 2 maintains conservative bias")
        theta_a = 0.6   # q0 mostly |0⟩
        theta_b = 0.8   # q1 moderate (|0⟩ slightly favored)
        target_options = SAFE_OPTIONS

    return theta_a, theta_b, round1_majority


# ─── Main Decision Pipeline ────────────────────────────────────────────

def main():
    print("=" * 80)
    print("  CUDA-Q Decision Algorithm: Quantum-Assisted Stochastic Decision Making")
    print("=" * 80)
    print(f"\n  Decision options ({len(DECISION_OPTIONS)}):")
    for k, v in sorted(DECISION_OPTIONS.items()):
        risk = "⚠ RISKY" if k in RISKY_OPTIONS else "✓ safe"
        print(f"    |{k}⟩ → {v}  [{risk}]")

    # ═══ Algorithm 1: Uniform Random Decision ═══
    print("\n" + "=" * 60)
    print("  ALGORITHM 1: Uniform Random Decision")
    print("  Circuit: H(q₀) · H(q₁) · Measure")
    print("  → All 4 options have equal ~25% probability")
    print("=" * 60)

    result1 = cudaq.sample(uniform_decision, shots_count=1000)
    counts1, majority1 = interpret_quantum_results(result1, DECISION_OPTIONS, "Round 1 (Uniform)")
    decision1 = DECISION_OPTIONS[majority1]

    # ═══ Algorithm 2: Amplitude-Amplified Decision ═══
    print("\n\n" + "=" * 60)
    print("  ALGORITHM 2: Amplitude-Amplified (Biased) Decision")
    print("  Circuit: RY(θ₀) · RY(θ₁) · Measure")
    print("  → Tunable probability distribution via rotation angles")
    print("=" * 60)

    # Bias toward cash (10): q0 high |1⟩, q1 low |1⟩
    theta_a = 2.2  # P(q₀=1) = sin²(1.1) ≈ 0.73
    theta_b = 0.5  # P(q₁=1) = sin²(0.25) ≈ 0.06
    print(f"\n  Parameters: θ₀ = {theta_a} (q₀ bias), θ₁ = {theta_b} (q₁ bias)")

    result2 = cudaq.sample(biased_decision, theta_a, theta_b, shots_count=1000)
    counts2, majority2 = interpret_quantum_results(result2, DECISION_OPTIONS, "Round 2 (Biased)")
    decision2 = DECISION_OPTIONS[majority2]

    # ═══ Algorithm 3: Hybrid Feedback Decision ═══
    print("\n\n" + "=" * 60)
    print("  ALGORITHM 3: Hybrid Quantum-Classical Feedback Loop")
    print("  Round 1 → Classical feedback → Round 2 (new angles)")
    print("=" * 60)

    # Round 1 with moderate bias
    theta_a_1, theta_b_1 = 1.8, 0.4
    print(f"\n  Round 1 angles: θ₀ = {theta_a_1}, θ₁ = {theta_b_1}")
    result3a = cudaq.sample(biased_decision, theta_a_1, theta_b_1, shots_count=500)
    counts3a, majority3a = interpret_quantum_results(result3a, DECISION_OPTIONS, "Round 1 (Feedback)")

    # Classical processing: analyze Round 1 → determine Round 2 angles
    print("\n  ── Classical Feedback Analysis ─────────────────────")
    theta_a_2, theta_b_2, r1_maj = feedback_logic(counts3a)
    print(f"  Round 1 majority: '{r1_maj}' ({DECISION_OPTIONS[r1_maj]})")

    # Round 2 with adaptively chosen angles
    print(f"\n  Round 2 angles: θ₀ = {theta_a_2:.2f}, θ₁ = {theta_b_2:.2f}")
    result3b = cudaq.sample(biased_decision, theta_a_2, theta_b_2, shots_count=500)
    counts3b, majority3b = interpret_quantum_results(result3b, DECISION_OPTIONS, "Round 2 (Feedback)")
    decision3 = DECISION_OPTIONS[majority3b]

    # ═══ Summary ═══
    print("\n\n" + "=" * 80)
    print("  DECISION ALGORITHM SUMMARY")
    print("=" * 80)
    print(f"""
  Architecture:   Hybrid Classical-Quantum Decision Engine
  Qubits:         2  (2² = 4 decision options)
  Quantum Role:   Probabilistic sampling of option space via superposition
  Classical Role: Result interpretation + feedback angle selection

  Algorithm 1 (Uniform):         H⊗H              → all options ~25%
  Algorithm 2 (Biased):          RY(θ₀)⊗RY(θ₁)    → tunable weights
  Algorithm 3 (Feedback Loop):   Round 1 → feedback → Round 2

  ┌────────────────────┬─────────────────┬─────────────────────────────┐
  │ Algorithm          │ Majority        │ Decision                    │
  ├────────────────────┼─────────────────┼─────────────────────────────┤
  │ 1. Uniform         │ '{majority1}'           │ {DECISION_OPTIONS[majority1][:47]:<47} │
  │ 2. Biased          │ '{majority2}'           │ {DECISION_OPTIONS[majority2][:47]:<47} │
  │ 3. Feedback R2     │ '{majority3b}'           │ {DECISION_OPTIONS[majority3b][:47]:<47} │
  └────────────────────┴─────────────────┴─────────────────────────────┘

  Final recommended decision (Algorithm 3): 
  → {decision3}
  """)

    print("✓ All CUDA-Q decision algorithms executed successfully!")
    return {
        'algorithm1': {'counts': dict(counts1), 'decision': majority1, 'result': DECISION_OPTIONS[majority1]},
        'algorithm2': {'counts': dict(counts2), 'decision': majority2, 'result': DECISION_OPTIONS[majority2]},
        'algorithm3': {'counts': dict(counts3b), 'decision': majority3b, 'result': DECISION_OPTIONS[majority3b]},
    }


if __name__ == '__main__':
    main()
