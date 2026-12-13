# TopBraidCECC

**Algebraic Obstructions, Magnus-Zero Synthesis, and Writhe-Compiled Twirling for Coherent Errors in Non-Abelian Braiding**

**Author:** Weihao Li ([ORCID: 0009-0000-3295-9169](https://orcid.org/0009-0000-3295-9169), Independent Researcher, `jimalik0113@gmail.com`)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25161900.svg)](https://doi.org/10.5281/zenodo.25161900)
[![License: MIT (Code) / CC BY 4.0 (Data)](https://img.shields.io/badge/License-MIT%20%2F%20CC%20BY%204.0-blue.svg)](LICENSE)

This repository contains the complete, self-contained open-source codebase, exact algebraic and zero-float number-field verifiers, Watrous semidefinite programming (SDP) evaluators, microscopic Kitaev-chain Bogoliubov--de Gennes (BdG) + Universal Lindblad Equation (ULE) simulators, saved deterministic data artifacts (`seed=2026`), native `pdflatex` TikZ/PGF vector PDF figure pipeline, and *Quantum* (`quantumarticle` v6.1) LaTeX manuscript for our unified representation-theoretic two-layer coherent-error-resilient non-Abelian braiding framework.

## Key Scientific Components

1. **Yang--Baxter Symmetry Lifting & Tangent-Lie-Group Formalism (`magnus.py`, `representations.py`)**
   - Exact $B_4$ Ising ($2\mathrm{D}$), $B_3$ Fibonacci ($2\mathrm{D}$, explicitly distinguishing $\rho_{\mathrm{phys}}(B_j)^{10} = +I_2$ and $S_j^{10} = +I_5$ from $\rho_{\mathrm{SU}(2)}(B_j)^{10} = -I_2$), and $B_6$ six-anyon Fibonacci ($5\mathrm{D}$) representations verified to $\le 1.09\times 10^{-15}$.
   - First- and second-order discrete Magnus expansion $(\Omega_1, \Omega_2)$, exact semidirect-product cocycle law on $G = \mathrm{SU}(d) \ltimes_{\mathrm{Ad}} \mathfrak{su}(d)^{\oplus m}$ under right-to-left matrix multiplication ($W \mapsto B_g W$), and discrete braid filter function $F(\omega)$ ($\omega^0 \to \omega^2$ high-pass suppression of $1/f^\alpha$ noise).
2. **Exact Full-$B_4$ Ising Obstruction Pyramid ($A_4 \supset V_4 \supset \mathbb{Z}_2$) (`ising.py`)**
   - Pure algebraic and exact finite-automaton proofs over the full 3-generator 4-Majorana group $B_4 = \langle B_1, B_2, B_3 \rangle$: (i) $384$-state mod-2 cocycle lock $S_3 \hookrightarrow \mathbb{Z}_2^3$ ($V_4 = \{I, X, Y, Z\}$), explicit $4\mathrm{D}$ Clifford parity verification ($B_3 = +B_1$ on $V_{\mathrm{even}}$, $B_3 = B_1^{-1}$ on $V_{\mathrm{odd}}$), and $24$-vertex/$96$-edge $S_4$ Cayley rational-flow LP ($24/24$ feasible, proving a pure integer-lattice origin); (ii) pure inductive algebraic proof of the closed-form **mod-4 quadratic-linear invariant $\Phi(\mathbf{v}_1,\mathbf{v}_2) \equiv \sum_a(v_{1,a}+v_{2,a}) + 2e_2(\mathbf{v}_1) \pmod{4}$** via $\mathbf{v}_1(W) \equiv \mathbf{e}_x + |R^\top\mathbf{e}_x| \pmod{\mathbb{Z}_2(1,1,1)}$ ($1{,}536$-state automaton, exact $6\!:\!6\!:\!6\!:\!6$ split, $\Phi(X)=\Phi(Z)=2$) collapsing independent $T$-odd cancellation strictly to $\mathbb{Z}_2 = \{I, Y\}$, plus full-$B_4$ far-commutator shortening $[\sigma_1,\sigma_3]$ ($L_{\min}(I)=4$, equal $L_{\min}(I)=2$); (iii) uniform 3-axis $A_4$ exact onset at $L_{\min} = 12$; and (iv) microscopic Kitaev Model II moving-frame $\mathbb{Z}_2 = \{I, Z\}$ obstruction ($6{,}144$-state $(2,4,4)$ automaton with algebraic mod-4 witness $S(W)$).
   - Minimal length-$8$ (and equal-coupling length-$6$) sequences achieving $2{,}627\times$ Watrous SDP diamond-norm suppression at $\epsilon = 10^{-4}$ (slope $1.000 \to 2.005$).
3. **Three-Part Non-Compact Fibonacci Synthesis, Zero-Float $\mathbb{Q}(\sqrt{5})$ Kronecker Proof & Palindromic Azimuthal Nesting (`exact_kronecker.py`, `kbs_fibonacci.py`, `fibonacci_cecc.py`)**
   - Separates unconditional $T$-odd polylogarithmic synthesis (Cartan sphere-sum density + Kuperberg 2015) from non-compact $T$-even global semigroup density: exact Baker--Wüstholz transcendence on $B_1 B_2^{-1}$ (vs.\ order-6 $B_1 B_2$), explicit non-compact Poincaré-recurrence $a^k$ tangent drift counterexample ($5.32$ at $s=0.05, k=125$), **zero-float exact $\mathbb{K}=\mathbb{Q}(\sqrt{5},\sin(3\pi/5),\sqrt{\tau})$ Kronecker rational-rank certificates** over $12$ short conjugators ($L_C \le 4$, $24$ translations in $6\mathrm{D}$, $\mathrm{rank}_{\mathbb{Q}}(M_{\sqrt{5}})=6/6$, $t_{6\mathrm{D}}=0.028496$; $48$ translations in $12\mathrm{D}$, $\mathrm{rank}_{\mathbb{Q}}(M_{\sqrt{5}})=12/12$, $t_{12\mathrm{D}}=0.014248$), and zero-drift Newton--Schulz Pauli commutator $[a,b]_{\mathrm{IF2}}$ ($4.4\times 10^{-18}$ at $s=0.003$ with exact anchors; honest noisy-anchor saturation $3.33\times 10^{-2}$ and anchor-free open problem).
   - Genuine Kliuchnikov--Bocharov--Svore exact $\mathbb{Z}[\omega_{10}]$ Euclidean-GCD synthesis with $U(1)$ 2-call gauge reduction ($\delta \le 10^{-7}$), Two-Stage Iterative Palindromic Micro-Kick compilation, **palindromic azimuthal nesting** $(K_{1a}, K_{2a}, W_0, K_{2b}, K_{1b})$ cutting $\|\Omega_2\|_2$ by $8.68\times$ ($49.50 \to 5.70$) at zero extra length ($64.3\times$ gain even at $\epsilon = 10^{-2}$), and explicit incoherent break-even floors $p_{\mathrm{incoh}}^*(\epsilon)$.
   - Zero-depth-overhead 10D KD-tree cocycle-MITM ($12.5\text{--}22.0\times$ coherent reduction), $\mathbb{CP}^2$-embedded 6-anyon $[\mathrm{CNOT}]$ 3D Pareto compiler ($51$ non-dominated solutions), and Garside equivalence fiber zero-cost rewriting (up to $1.42\times$ free $\|\Omega_1\|_F$ and $1.94\times$ leakage-sensitivity $\|\Pi_L\Omega_1\Pi_C\|_F$ suppression at $\Delta U \sim 10^{-15}$, $\Delta\ell \sim 10^{-15}$, $\Delta L = 0$).
4. **Mod-20 Writhe-Compiled Twirling, Unitality Boundary, $4n$-Anyon $\mathbb{Z}_5^{\otimes n}$ Scaling & Wallman--Emerson Synergy (`ext_arc.py`, `metrics.py`)**
   - Exact 25D Liouville 4-block superoperator theorem proving why $\mathcal{P}_2 \times \mathbb{Z}_2$ fails on the $2\theta$ conjugate-flip block $CL \to LC$ ($5.90\times 10^{-4}$), whereas $\mathcal{P}_2 \times \mathbb{Z}_5$ ($q \ge 3$) annihilates all three cross-sector blocks to $\le 2.1\times 10^{-17}$ across Clifford, diagonal, and generic $\mathrm{SU}(4)$ hard gates ($\mathrm{coh}_{CL}: 4.09\times 10^{-3} \to 4.49\times 10^{-18}$).
   - Exact 6-digit multi-cycle channel reconciliation $D_\diamond = \frac{1}{2}\mathrm{err}_L = 1 - F_e = \frac{5}{4}r_{\mathrm{comp}} - \frac{1}{4}L_1$ proven universally for both unital ($L_2=4L_1$, $\Delta \le 6.6\times 10^{-11}$) and strongly non-unital asymmetric-decay channels ($\gamma_\downarrow=0.02$, $L_2/L_1=0.112\neq 4$, $\Delta \le 5.0\times 10^{-9}$), alongside Wallman--Emerson noisy easy-layer synergy ($5.0\times$ lower coherence for block-diagonal Fibonacci easy frames; CECC locks $\varepsilon_{\mathrm{easy}} = O(\epsilon^2) \lesssim \eta_{\mathrm{hard}}^2$).
   - Near-zero-overhead **mod-20 $(W,s)$ writhe-compiled twirling** ($\phi_{\mathrm{rel}}(W) = s\,\mathrm{e}^{-7\mathrm{i}\pi W/10}$, exposing the exact $24.72\%$ mod-10 fixed-$s$ trap and quantifying the full $\Delta L \le 2$ sector-restriction synthesis tradeoff across $I, X, Y, Z, H, T$), exact $3n$ vs.\ $4n$ multi-qubit Hilbert scaling ($n=1\ldots 6$), and $4n$-anyon quadruple ribbon twist $T_4 = (\sigma_1\sigma_2\sigma_3)^4$ (relative phase sign flip $\theta_\tau^* = \mathrm{e}^{-4\mathrm{i}\pi/5}$, defeating the $n\ge 5$ global $\mathbb{Z}_5$ escape via $O(1)$-depth block-independent $\mathbb{Z}_5^{\otimes n}$).
5. **Real Finite-Size Kitaev Model I vs.\ Model II BdG, SCT Tri-Junction Valve, 4D ULE & Digital Hardware Stress Tests (`microscopic_bdg.py`, `digital_hardware.py`)**
   - First-principles $9$-site ($18$-Majorana) Kitaev Y-junction BdG comparing artificial active-pair bells (Model I, $62.7\times$ $X$ gain) against zero-envelope intrinsic finite-size hybridization (Model II, moving-frame $B_2^+: (-a,-b)$, $B_2^-: (+b,-a)$, $b/a = 1.685$): exposes $2\times$ degradation of naive Model I $X$ ($0.51\times$), while Proposition 5 intrinsic-aware $Z$ (`1 1 2 2 1 -1 2 2`) achieves $83.9\times$ suppression at $\mu=0.10$ (slope $0.999 \to 1.951$), outperforms equal-duration Hahn echo ($6.3\times$) by $13.4\times$, retains $79.1\text{--}83.2\times$ gain under up to $10\%$ dynamic capacitive crosstalk $\delta\mu(t)=\kappa J(t)$, attains $27.7\times$ median gain across $50$ disorder realizations ($\sigma_\mu=0.25$), and exhibits a clean U-shaped $T_b$ operating window ($17.2\times$ at $T_b=300$).
   - Genuine **Sau--Clarke--Tewari (SCT) single-Majorana tunnel valve** tri-junction scaling ($L_{\mathrm{arm}}=4\ldots 10$, $\xi = 0.82$ sites, collapsing the $1.92\times 10^{-2}$ pure-hopping central-mode leak plateau by five orders of magnitude to $1.16\times 10^{-7}$ at $L_{\mathrm{arm}}=10$, with Blackman ramps cutting above-gap leakage $3.4\times 10^4\times$ over linear ramps), $1/f^\alpha$ filter integrals ($F(\omega) \propto \omega^2$, $4{,}318\times$ gain at $\omega_{\mathrm{uv}}\tau=10^{-2}$), 4D parity-sector Nathan--Rudner ULE (including 2021 erratum) 2D Pareto phase map ($\gamma\tau_b \lesssim 0.19\,\epsilon_{\mathrm{hyb}}$), and full 8-anyon $D(S_3)$ modular $S$-matrix / topological-spin table ($\sum d_a^2 = 36$).

## Quickstart & One-Click Reproduction

```bash
# 1. Create virtual environment and install dependencies
python -m venv .venv
.venv/Scripts/activate   # or: source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run all 53 automated verification unit tests & strict 1-to-1 81-entry bibliography audit
pytest
python scripts/audit_bibliography.py --offline

# 3. Export single-source LaTeX metrics & verified Tables 2 & 10 from JSON artifacts
python scripts/export_latex_macros.py

# 4. Fast reproduction (53 tests + bib audit + macro/table export + 10 vector PDFs + LaTeX PDF)
python reproduce_all.py --fast

# 5. Full end-to-end reproduction from scratch (all tiers + core/extended benchmarks + macros + figures + LaTeX PDF)
python reproduce_all.py
```

## Repository Structure

```text
├── src/topbraidcecc/     # Core Python library (representations, Magnus, Ising, exact_kronecker, KBS, MITM, Ext-ARC, BdG/ULE, SDP)
├── tests/                # 53 automated pytest unit tests covering Tiers 1–4, exact Pell/1D decoupling, B_4 writhe, crosstalk, and generated Tables 2 & 10
├── scripts/              # Benchmark generators, live/offline 81-DOI bib auditor, JSON->LaTeX macro & verified table exporter, 10-figure pipeline
├── data/                 # Saved deterministic JSON numerical artifacts (core_benchmarks.json, extended_benchmarks.json, verified_braid_dictionary.json)
└── paper/                # Quantum journal LaTeX source (main.tex, generated_metrics.tex, generated_table2/10.tex, 81-entry references.bib, main.pdf, figures/)
```
