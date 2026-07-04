# EMBEDDING_LIT — Embedding MWIS Conflict Graphs into Unit-Disk Graphs for Neutral-Atom Arrays

**Created**: 2026-06-29
**Task**: T7 — Literature survey for geometry-native vocabulary design (informs T10)
**Scope**: Narrow focus on unit-disk / Rydberg graph embedding; no general quantum computing survey

---

## Summary

| Aspect | Finding |
|--------|---------|
| **Native UDG-MWIS mapping** | Direct for King/Chebyshev graphs (Ebadi 2022, Pichler 2018) — zero ancilla overhead, proven in-repo |
| **Arbitrary connectivity** | O(N²) overhead via crossing lattice (Nguyen 2023) — gadgets needed when conflict edges span distant grid positions |
| **Our problem structure** | Moves occupy (module, hour) pairs; conflicts = same slot OR same module. This is a **clique-per-module** structure — NOT natively Chebyshev unless "same module" is restricted to adjacent hours |
| **Best embedding strategy for T10** | **Compressed module-major King graph**: place moves on (module_id, hour) grid; define conflict when Chebyshev distance ≤ 1. This matches the OLD pipeline's verified embedding if same-module conflicts are adjacent-hours only. For all-pairs module cliques, use Nguyen copy-gadget per-module |

---

## 1. Hardware Context: QuEra Aquila Parameters

All hardware constraints from the Aquila whitepaper (Wurtz et al. 2023) and Bloqade SDK:

| Parameter | Value | Source |
|-----------|-------|--------|
| Field of view | 75 × 76 µm | `embedding.py:31-32` |
| Min atom spacing | 4.0 µm | `embedding.py:33` |
| Blockade radius R_b | 7–10 µm (parameterized; default 8.0) | `reformulation.py:39`; Aquila whitepaper |
| Max atoms | 256 | `embedding.py:34` |
| C₆ coefficient (⁸⁷Rb, |70S₁/₂⟩) | 5.42×10⁶ rad/µs·µm⁶ | Bloqade hardware reference |
| R_b formula | R_b = (C₆ / √(Ω² + Δ²))^{1/6} | Bloqade docs; typically 8–10 µm at Ω~2π×0.5 MHz |
| Local detuning max | −125 to 0 rad/µs (negative only) | Bloqade hardware reference |
| Local detuning sites | ≤200 | same |

**Embedding constraints** (from `embedding.py:10-13`): A conflict graph is unit-disk embeddable iff we can place atoms in 2D such that
1. Two atoms are within distance R_b iff they share an edge in the target graph
2. All atoms ≥ 4 µm apart
3. All atoms fit within 75×76 µm bounding box

---

## Source 1: Pichler et al. 2018 — Foundational UDG-MIS Mapping

> **Reference**: H. Pichler, S.-T. Wang, L. Zhou, S. Choi, M. D. Lukin, *"Quantum Optimization for Maximum Independent Set Using Rydberg Atom Arrays"*, arXiv:1808.10816 (2018).

### Technique

Establishes the fundamental mapping: the MIS problem on unit-disk graphs is natively encoded in the ground state of an array of Rydberg atoms. The Hamiltonian:

```
H_cost = ℏ·Δ·∑ᵢ n_i + ∑_{i<j} V_{ij} n_i n_j
        where V_{ij} = C₆ / |r_i - r_j|⁶
```

The Rydberg blockade mechanism suppresses simultaneous excitations of atoms within distance R_b, directly implementing the independent set constraint. An edge exists between two atoms iff |r_i - r_j| < R_b.

### Atom overhead

**Zero ancilla atoms**. Each vertex = 1 physical atom. For a UDG, the mapping is one-to-one.

### Applicability to our problem

Our conflict graph (edges = shared slot or same module) is **not natively a UDG under the Pichler mapping** unless the graph structure happens to be unit-disk. A union of per-module cliques (same-module edges spanning many hours) requires either:
- All per-module atoms within R_b (feasible as a compact cluster)
- Spurious cross-module edges suppressed by spacing clusters > R_b apart

If "same module" means all-pairs (not just adjacent hours), the graph is a disjoint union of cliques — embeddable as **isolated clusters** with zero ancillas, but then the MWIS decouples into independent per-module problems (trivially classically solvable). This suggests the useful regime requires cross-module constraints.

### Reference

```bibtex
@article{pichler2018quantum,
  title={Quantum optimization for maximum independent set using Rydberg atom arrays},
  author={Pichler, Hannes and Wang, Sheng-Tao and Zhou, Leo and Choi, Soonwon and Lukin, Mikhail D.},
  journal={arXiv:1808.10816},
  year={2018}
}
```

---

## Source 2: Ebadi et al. 2022 — Experimental UDG-MIS at Scale

> **Reference**: S. Ebadi, A. Keesling, M. Cain, T. T. Wang, H. Levine, D. Bluvstein et al., *"Quantum optimization of maximum independent set using Rydberg atom arrays"*, Science 376, 1209 (2022). DOI: 10.1126/science.abo6587

### Technique

Experimental demonstration of MIS on unit-disk graphs with 39–289 qubits using programmable 2D atom arrays. Graphs are created by positioning atoms such that the blockade radius R_b defines edges (unit-disk criterion). Key contributions:
- Closed-loop optimization of variational algorithms (QAOA, quantum annealing)
- Demonstration of superlinear quantum speedup over simulated annealing on certain hard graphs
- Identification of MIS degeneracy as the key hardness parameter

The hardware-efficient encoding uses **global laser driving** only — no per-atom controls needed for the unweighted MIS.

### Atom overhead

**Zero ancilla atoms** — same as Pichler. Direct physical encoding: one atom per graph vertex.

### Applicability to our problem

Ebadi's graphs were randomly generated unit-disk graphs (not arbitrary graphs). The key finding for our work: **the hardness of MIS on UDG depends on MIS degeneracy density**, not just graph size. For our problem structure, if we can achieve a UDG embedding (even with ancillas), the resulting instance hardness will depend on the degeneracy of the embedded graph — which may differ from the original problem's degeneracy.

**Limitation**: Ebadi used unweighted MIS. Our problem is MWIS (move profits/costs). Weighted encoding requires local detuning control, which was not demonstrated in this work but has been shown subsequently (Oliveira et al. 2024, PRX Quantum 6, 010301).

### Reference

```bibtex
@article{ebadi2022quantum,
  title={Quantum optimization of maximum independent set using Rydberg atom arrays},
  author={Ebadi, Sepehr and Keesling, Alexander and Cain, Madelyn and others},
  journal={Science},
  volume={376},
  number={6598},
  pages={1209--1215},
  year={2022},
  publisher={American Association for the Advancement of Science}
}
```

---

## Source 3: Nguyen et al. 2023 — Arbitrary Connectivity via Gadgets (Primary Reference)

> **Reference**: M.-T. Nguyen, J.-G. Liu, J. Wurtz, M. D. Lukin, S.-T. Wang, H. Pichler, *"Quantum Optimization with Arbitrary Connectivity Using Rydberg Atom Arrays"*, PRX Quantum 4, 010316 (2023). DOI: 10.1103/PRXQuantum.4.010316. arXiv:2209.03965

### Technique

This is the **most directly relevant paper** for our problem. It introduces a systematic toolkit to encode arbitrary graphs into UDG-MWIS on a square lattice with three key gadgets:

| Gadget | Purpose | Atom count |
|--------|---------|------------|
| **Copy gadget** (vertex wire) | Represents a binary variable as a 1D chain; the MWIS picks either all even-indexed atoms (state 0) or all odd-indexed atoms (state 1) | O(L) per variable for length-L wire |
| **Crossing gadget** | Allows two wires to cross without interaction — all 4 bit configurations (00,01,10,11) are equally valid MWIS | 8 atoms per crossing (square lattice) |
| **Crossing-with-edge gadget** | Creates an edge (interaction) where two wires cross — forbids the (1,1) configuration | 7 atoms per crossing (square lattice) |

The **crossing lattice** construction:
1. Each vertex becomes a 1D wire (copy gadget)
2. Wires are arranged in a triangular/upper-triangular crossing lattice so every pair crosses exactly once
3. At each crossing, place crossing (no edge) or crossing-with-edge (edge exists) gadget
4. The resulting graph is a UDG on a square lattice by construction

### Atom overhead

**O(N²)** for arbitrary N-vertex graphs with arbitrary connectivity, which is provably optimal for polynomial reductions from arbitrary graphs to UDG (Cazals et al. 2025 later proved this quadratic lower bound formally).

The per-vertex wire length is O(N), and the lattice has O(N²) crossings, each requiring O(1) atoms. Total: **O(N²) physical atoms for N logical variables**.

For **sparse graphs**, the overhead can be reduced: the crossing lattice can skip non-interacting variable pairs, reducing wire length and crossings.

### Applicability to our problem

Our conflict graph has a special structure (module×hour bipartite layout). This means we do NOT need the full O(N²) crossing lattice. Instead:

**If our graph is a King graph** (same-module conflicts only at adjacent hours, same-hour conflicts only at adjacent modules):
- **Zero gadget overhead**: direct placement on a regular grid
- The King graph IS a UDG on a square lattice with spacing s where R_b/√2 < s < R_b (verified in `reformulation.py:288-362`)
- This matches the approach already proven in the OLD pipeline

**If our graph has per-module all-pairs cliques** (every hour of same module conflicts):
- Need **one hop per module** in the copy-gadget sense
- Per-module clique can be embedded as a compact cluster (all atoms within R_b)
- Cross-module spacing > R_b to suppress spurious edges
- Zero ancillas needed — each node = 1 atom, cluster diameter < R_b

**If our graph has both same-module cliques AND cross-module constraints** (e.g., capacity per hour):
- The full Nguyen crossing-lattice approach may be needed
- Each module becomes a wire; each hour-slot constraint becomes a crossing gadget
- Overhead depends on number of cross-module constraints

### Key insight for T10

Nguyen's crossing-with-edge gadget on a **square lattice** directly realizes King-graph connectivity (the "King's subgraph" or KSG). Pan et al. (2025, arXiv:2510.25249) later showed that KSG encoding has poor UDG approximation fidelity due to the V ∝ 1/r⁶ power-law tail, and proposed **triangular-lattice subgraph (TLSG) encoding** instead, which reduces independence-constraint violations by ~100×. However, TLSG requires 12-vertex crossing gadgets (vs 8 for KSG).

For T10: if our problem maps to a King graph, the square-lattice KSG approach is the simplest and most tested. The hardware fidelity concerns (Pan et al.) can be addressed later.

### Reference

```bibtex
@article{nguyen2023quantum,
  title={Quantum optimization with arbitrary connectivity using Rydberg atom arrays},
  author={Nguyen, Minh-Thi and Liu, Jin-Guo and Wurtz, Jonathan and Lukin, Mikhail D. and Wang, Sheng-Tao and Pichler, Hannes},
  journal={PRX Quantum},
  volume={4},
  number={1},
  pages={010316},
  year={2023},
  publisher={APS}
}
```

---

## Source 4: Pan et al. 2025 — Triangular Lattice Encoding (Improved Fidelity)

> **Reference**: X.-W. Pan, H.-H. Zhou, Y.-M. Lu, J.-G. Liu, *"Encoding computationally hard problems in triangular Rydberg atom arrays"*, arXiv:2510.25249 (2025).

### Technique

Extends Nguyen et al.'s encoding from square-lattice King's subgraphs (KSG) to **triangular-lattice subgraphs (TLSG)**. Key innovation: automated gadget search via integer programming discovers a 12-vertex crossing gadget for the triangular lattice (vs 8 for square lattice).

**Why triangular is better**: The Rydberg interaction V(r) = C₆/r⁶ has a power-law tail. In a square lattice, King edges at distance s have interaction V(s), while non-edges at distance s·√2 have interaction V(s√2) = V(s)/8 — only a factor 8 suppression, which is insufficient for clean blockade approximation. In a triangular lattice, the next-nearest neighbor distance is √3·s (vs 2·s on square), giving better ratio.

### Atom overhead

**Same asymptotic as Nguyen**: O(N²) but with ~50% more atoms per crossing (12 vs 8). However, the reduced constraint violations mean less post-processing, potentially reducing total resource overhead in practice.

### Applicability to our problem

If T10 adopts a King-graph mapping (our primary recommendation), we should be aware that Pan et al. found KSG fidelity issues on real hardware. Two options:
1. **Accept post-processing** (matching the OLD pipeline's approach — see H3 in `diagnostic_synthesis.md`)
2. **Upgrade to TLSG** for better fidelity at the cost of more complex gadget implementation

For the initial T10 vocabulary design, we recommend **KSG first** (simpler, proven in codebase), with TLSG as a known upgrade path.

### Reference

```bibtex
@article{pan2025encoding,
  title={Encoding computationally hard problems in triangular Rydberg atom arrays},
  author={Pan, Xi-Wei and Zhou, Huan-Hai and Lu, Yi-Ming and Liu, Jin-Guo},
  journal={arXiv:2510.25249},
  year={2025}
}
```

---

## Supplementary Sources

### Cazals et al. 2025 — Fundamental Limits of Arbitrary-to-UDG Reduction

> P. Cazals et al., *"Quantum Optimization on Rydberg Atom Arrays with Arbitrary Connectivity: Gadgets Limitations and a Heuristic Approach"*, arXiv:2508.06130 (2025).

**Key result**: Any polynomial reduction from arbitrary graphs to unit-disk instances incurs a quadratic blow-up in vertex count. This confirms Nguyen's O(N²) is asymptotically optimal. Also proposes a divide-and-conquer heuristic with linear overhead using pre-calibrated atomic layouts — a potential fallback if our gadget overhead is prohibitive.

### Wurtz et al. 2023 — Aquila Hardware Whitepaper

> J. Wurtz et al., *"Aquila: QuEra's 256-qubit neutral-atom quantum computer"*, arXiv:2306.11727 (2023).

**Key parameters**: Blockade radius ~8–10 µm, FOV 75×76 µm, ~100 nm positioning accuracy, 4 µs max evolution time. C₆ = 5.42×10⁶ rad/µs·µm⁶ for |70S₁/₂⟩ state of ⁸⁷Rb.

### Oliveira et al. 2024 — MWIS with Local Light Shifts

> A. Oliveira et al., *"Demonstration of weighted graph optimization on a Rydberg atom array using local light-shifts"*, PRX Quantum 6, 010301 (2025). arXiv:2404.02658.

Demonstrates weighted-graph (MWIS) encoding using holographically projected local light shifts. Shows a 5-vertex non-UDG embedded with 9 atoms using a crossing gadget — experimental validation of the Nguyen framework.

---

## Recommendation for Geometry-Native Vocabulary (T10)

### Conflict Structure Analysis

Our problem has moves parameterized by (module, hour). Two types of conflict edges:

1. **Slot collision**: two moves at the same (module, hour) — literally same time+resource
2. **Module conflict**: two moves from the same module — the module cannot be in two states at once

The key question for T10 is: **does "same module" mean all-pairs (any two hours) or adjacent-hours only?**

| If module conflict means... | Then the graph is... | Embedding strategy |
|----------------------------|---------------------|-------------------|
| **Adjacent hours only** (min downtime = 1h) | **King graph** — module=y, hour=x, Chebyshev ≤ 1 edges | Direct grid placement — **zero ancillas** — proven in OLD pipeline |
| **All hours** (module can fire at most once) | **Disjoint clique union** — each module is a clique | Compact per-module cluster — **zero ancillas** — but problem decouples trivially |
| **All hours + cross-module capacity** | Dense non-UDG | Nguyen crossing lattice — **O(N²) ancillas** — expensive |

### Primary Recommendation: King Graph on (module, hour) Grid

**If** "same module" is interpreted as adjacent-hours conflict (which is the standard scheduling interpretation — a module needs minimum downtime between activations), then:

**Place each move at grid position `(module_id, hour)` and define conflict when Chebyshev distance ≤ 1 (king neighborhood).**

```
Grid layout:
  x-axis: hour t, spacing s where R_b/√2 < s < R_b
  y-axis: module i, same spacing s

King edges:
  (i, t) ↔ (i±1, t)        — same-hour adjacent modules (capacity per hour)
  (i, t) ↔ (i, t±1)        — same-module adjacent hours (min downtime = 1h)
  (i, t) ↔ (i±1, t±1)      — diagonal (ramp-like temporal coupling)
```

**Hardware mapping** (from `reformulation.py:288-362`):
- Spacing s ≈ 4.0–5.6 µm (R_b=8 µm case: s_min = R_b/2 + 0.01 = 4.01, s_max = R_b/√2 − 0.01 = 5.65)
- With s = 4.5 µm, a 6×24 grid fits in 27×103.5 µm — well within Aquila's 75×76 µm FOV
- For capacity K = ⌈N_mod/2⌉ = 3 (6 modules → every-other selected), the King graph embedding is proven unit-disk verified by `verify_embedding()` in `reformulation.py:48-78`

### What If Module Conflicts Are All-Pairs?

If the problem genuinely requires all-pairs module cliques (every hour of same module conflicts with every other hour), the King graph is incorrect — it only connects adjacent hours. In this case:

**Option A — Compact per-module clique embedding** (no ancillas, decoupled problem):
- For each module m, place all its hour-nodes in a compact cluster (diameter < R_b, ≈5 µm)
- Separate clusters by > R_b (>8 µm) to suppress cross-module edges
- This is natively unit-disk with zero ancillas
- **Caveat**: MWIS on disjoint cliques is trivially solvable (pick best hour per module independently) — no need for quantum hardware

**Option B — Restrict problem structure** to adjacent-hours module conflicts (the standard min-downtime constraint), then use the King graph. This makes the problem non-trivial (cross-module constraints matter) and quantum-relevant.

### Recommendation Decision Tree for T10

```
Does "same module" mean adjacent hours?
├── YES → Use King graph (module, hour) grid. 
│        → This is the recommended T10 starting point.
│        → Proven unit-disk verifiable in codebase.
│        → O(N) atoms, zero ancillas.
│
└── NO  → Does the problem have cross-module constraints (capacity)?
         ├── YES → Need Nguyen crossing lattice.
         │        → Each module = wire with copy gadget.
         │        → Cross-module slots = crossings.
         │        → O(N²) ancillas.
         │
         └── NO  → Problem = disjoint cliques (trivially classically).
                  → Not a good quantum candidate as-is.
                  → Restrict to make King graph valid.
```

### Concrete Parameters (for T10 implementation)

Proposed grid parameters assuming R_b = 8.0 µm:

```
Grid spacing:            s = 5.0 µm (midpoint of [4.01, 5.65])
Blockade radius:         R_b = 8.0 µm
King condition:          Chebyshev distance ≤ 1 → Euclidean distance s, s·√2, or 2s
  - Horizontal/vertical: d = 5.0 µm < 8.0 µm → edge ✓
  - Diagonal:            d = 7.07 µm < 8.0 µm → edge ✓
  - Two steps away:      d = 10.0 µm > 8.0 µm → no edge ✓
Max grid (6 modules):    6 × (T_available) hours
FOV usage:               6·s × T·s ≤ 75 × 76 µm → T ≤ 15 hours
Extended:                Rotate to (T × 6) if T > 15 → T ≤ 15 hours anyway
For T > 15:              Use compressed spacing s = 4.5 µm → T ≤ 16
                         Or: split across multiple AHS runs
```

### Prior Art In-Repo

The OLD pipeline's `bak/pre_king/mwis/reformulation.py:288` provides a **working, verified implementation** of unit-disk King-graph embedding:

- **`build_king_graph(prices, N_mod=6, T=None, R_b=RB_DEFAULT)`** (line 288): Constructs the King graph on a regular grid with spacing s satisfying R_b/√2 < s < R_b. Automatically computes max T that fits the Aquila FOV.
- **`verify_embedding(G, pos, R_b)`** (line 48): Checks that every graph edge corresponds to Euclidean distance < R_b and every non-edge corresponds to distance ≥ R_b. Returns `{"embeddable": True/False, "n_missing": ..., "n_spurious": ...}`.
- **Constraints** (line 36-39): `FOV_X=75.0, FOV_Y=76.0, MIN_SPACING=4.0, RB_DEFAULT=8.0`

This implementation was used to verify that compressed King shapes (8×5 through 8×8) fit within the Aquila FOV and are valid unit-disk graphs (`reformulation.py:829`).

---

## Open Questions for T10

1. **Does our problem have per-module all-pairs cliques, or adjacent-hours only?** This determines whether the King graph applies directly or requires modification.

2. **What is the maximum T (number of hours) we need?** The FOV limits grid size: 6 modules × T hours with s=5 µm → T ≤ 15. If T > 15, we need compressed spacing, split runs, or a different layout.

3. **Have we accepted KSG fidelity limitations?** Pan et al. 2025 show KSG has independence-constraint violations due to power-law interaction tails. For our initial implementation, post-processing (as in H3 of `diagnostic_synthesis.md`) can compensate.

4. **What classical baseline exists for our embedded graph?** If the embedded MWIS is classically easy (like the Union-Jack connectivity in Dalyac et al. 2023), quantum hardware may not add value. The problem hardness should be evaluated.

---

## References

1. H. Pichler, S.-T. Wang, L. Zhou, S. Choi, M. D. Lukin, *"Quantum Optimization for Maximum Independent Set Using Rydberg Atom Arrays"*, arXiv:1808.10816 (2018). [Link](https://arxiv.org/abs/1808.10816)
2. S. Ebadi et al., *"Quantum optimization of maximum independent set using Rydberg atom arrays"*, Science 376, 1209 (2022). DOI: [10.1126/science.abo6587](https://doi.org/10.1126/science.abo6587)
3. M.-T. Nguyen et al., *"Quantum Optimization with Arbitrary Connectivity Using Rydberg Atom Arrays"*, PRX Quantum 4, 010316 (2023). DOI: [10.1103/PRXQuantum.4.010316](https://doi.org/10.1103/PRXQuantum.4.010316) — **primary reference for gadget construction**
4. X.-W. Pan et al., *"Encoding computationally hard problems in triangular Rydberg atom arrays"*, arXiv:2510.25249 (2025). [Link](https://arxiv.org/abs/2510.25249)
5. P. Cazals et al., *"Quantum Optimization on Rydberg Atom Arrays with Arbitrary Connectivity: Gadgets Limitations and a Heuristic Approach"*, arXiv:2508.06130 (2025). [Link](https://arxiv.org/abs/2508.06130)
6. J. Wurtz et al., *"Aquila: QuEra's 256-qubit neutral-atom quantum computer"*, arXiv:2306.11727 (2023). [Link](https://arxiv.org/abs/2306.11727)
7. A. Oliveira et al., *"Demonstration of weighted graph optimization on a Rydberg atom array using local light-shifts"*, PRX Quantum 6, 010301 (2025). arXiv:2404.02658 [Link](https://arxiv.org/abs/2404.02658)
8. E. Bermot et al., *"Local Rydberg blockade regimes for disk graph embedding and quantum optimization"*, arXiv:2506.13228 (2025). [Link](https://arxiv.org/abs/2506.13228)
9. C. Dalyac et al., *"Exploring the impact of graph locality for the resolution of the maximum-independent-set problem with neutral atom devices"*, Phys. Rev. A 108, 052423 (2023). DOI: [10.1103/PhysRevA.108.052423](https://doi.org/10.1103/PhysRevA.108.052423)
