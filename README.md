# Penney's Game & Generalised Pattern Pursuit

Exact analytical modelling, absorbing Markov chain solvers, vectorised Monte Carlo validation, and casino break-even ticket pricing for Penney's Game and its generalisation to arbitrary alphabets and non-uniform symbol probabilities.

---

## Overview

In **Penney's Game**, two players sequentially choose distinct binary patterns $A$ and $B$ of equal length over $\{\mathrm{H}, \mathrm{T}\}$, and a fair coin is tossed repeatedly until one pattern appears as a contiguous block. Despite the underlying sequence being i.i.d. and symmetric, the game is **non-transitive** and strongly favours the second mover: in the classical 3-flip game, **Player B (the second mover) always possesses a strict advantage**, achieving $P(B \text{ precedes } A) \ge 2/3$ against every possible opening choice by Player A.

This repository extends classical Penney's Game to **Generalised Pattern Pursuit**, allowing arbitrary finite alphabets, non-uniform symbol probabilities, and unequal pattern lengths $m, n$ (provided neither pattern is a substring of the other). All analytical results are cross-validated via a vectorised NumPy Monte Carlo simulator and applied to a 3-game casino pricing problem.

> **Notation:** Throughout this repository and README, the event that pattern $A$ appears before pattern $B$ is written $P(A \text{ precedes } B)$ (or $P(A \prec B)$), never as conditional probability $P(A \mid B)$.

---

## Mathematical Formulation

### 1. Conway's Algorithm (Fair Binary Coin Tosses)

For equal-length binary patterns $A, B \in \{\mathrm{H}, \mathrm{T}\}^n$, define the **Conway correlation (leading) number** $C(A, B) \in \mathbb{Z}_{\ge 0}$ by comparing every suffix of $A$ against the prefix of $B$ of matching length:

$$
C(A, B) = \sum_{i=0}^{n-1} \mathbf{1}\!\left[A[i:] = B[:n-i]\right] \, 2^{n-1-i}.
$$

Under fair i.i.d. coin tosses, Conway's odds formula yields the exact probability that $A$ precedes $B$:

$$
\frac{P(A \text{ precedes } B)}{P(B \text{ precedes } A)} = \frac{C(B, B) - C(B, A)}{C(A, A) - C(A, B)},
$$

so that

$$
P(A \text{ precedes } B) = \frac{C(B, B) - C(B, A)}{\bigl(C(A, A) - C(A, B)\bigr) + \bigl(C(B, B) - C(B, A)\bigr)}.
$$

Furthermore, the expected number of fair tosses until a single pattern $A$ first appears is $E[T_A] = 2\,C(A, A)$ (for example, $E[T_{\mathrm{HHH}}] = 14$, $E[T_{\mathrm{HTH}}] = 10$, and $E[T_{\mathrm{HHT}}] = 8$).

### 2. Absorbing Markov Chain Solver (Generalised Pattern Pursuit)

Let $\Sigma$ be a finite alphabet with probability distribution $p : \Sigma \to [0, 1]$ satisfying $\sum_{c \in \Sigma} p(c) = 1$, and let $A \in \Sigma^m$, $B \in \Sigma^n$ be patterns such that neither is a substring of the other.

We construct a finite-state **prefix automaton** whose state space $S$ is the union of all prefixes of $A$ and $B$. Upon drawing symbol $c \in \Sigma$ from transient state $u$, the chain transitions to the longest suffix of $u c$ contained in $S$. Partitioning $S$ into $k$ transient states $T = S \setminus \{A, B\}$ (indexed with the empty prefix $\varepsilon$ at index $0$) and two absorbing states $\{A, B\}$ yields the block transition matrix

$$
\mathbf{P}_{\mathrm{chain}} = \begin{pmatrix} Q & R \\ 0 & I_2 \end{pmatrix},
$$

where $Q \in \mathbb{R}^{k \times k}$ encodes transient-to-transient transitions and $R \in \mathbb{R}^{k \times 2}$ encodes one-step absorption into $A$ or $B$. The exact absorption probabilities and expected waiting times solve the linear systems

$$
(I_k - Q)\,P = R, \qquad (I_k - Q)\,\mathbf{t} = \mathbf{1}_k,
$$

from which $P(A \text{ precedes } B) = P_{0,0}$, $P(B \text{ precedes } A) = P_{0,1}$, and $E[\tau] = t_0$ (with $\tau = \min(T_A, T_B)$).

---

## Visual Results

### 1. Exact 3-Flip Penney's Game Win Matrix

![Exact 8x8 win probability matrix for 3-flip Penney's game](figures/fig1_penney_heatmap.png)

Every row contains at least one cell with $P(A \text{ precedes } B) \le 1/3$, confirming Player B's strict second-mover advantage (with $P(B \text{ precedes } A) \in \{2/3, 3/4, 7/8\}$ against every opening).

### 2. Monte Carlo Convergence & $O(N^{-1/2})$ Error Scaling

![Two-panel Monte Carlo convergence and error scaling](figures/fig2_mc_convergence.png)

Across $N = 100{,}000$ vectorised games per matchup, running estimates for `HHH` vs `THH` (exact $1/8 = 0.125$) and `HHH` vs `HTH` (exact $2/5 = 0.400$) remain tightly enclosed within their 95% confidence bands, and the empirical error tracks the theoretical $\mathrm{SE} = \sqrt{p(1-p)/N} = O(N^{-1/2})$ scaling.

### 3. Generalised Pattern Pursuit on European Roulette

![Best-response win probabilities for length-3 roulette patterns](figures/fig3_pattern_pursuit_roulette.png)

---

## Key Quantitative Findings

### Casino 3-Game Challenge: Break-Even Ticket Pricing

Consider a casino offering a 3-game fair 3-flip Penney's game challenge in which the player picks a pattern uniformly at random from the 8 length-3 patterns in each game and the house always responds optimally:

- **Single-game house win probability:**
  $$p_{\mathrm{house}} = \frac{1}{8}\!\left(\frac{7}{8} + \frac{3}{4} + \frac{2}{3} + \frac{2}{3}\right) \times 2 = \frac{71}{96} \approx 0.7396 \quad (p_{\mathrm{player}} = \frac{25}{96} \approx 0.2604).$$
- **Player win-count distribution** $W \sim \mathrm{Binomial}(3, 25/96)$: $P(W=0) = 0.4045$, $P(W=1) = 0.4273$, $P(W=2) = 0.1505$, $P(W=3) = 0.0177$.

| Challenge Variant | Payout Structure | Exact Break-Even Price | Exact Fraction | Recommended Integer Price | House Edge at Recommended | MC Mean Payout ($N=100{,}000$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Variant 1 (Binary)** | £100 if $W \ge 1$ | £59.55 (£59.5460) | `13170625/221184` | **£60** | £0.4540 / ticket | £59.53 ± £0.16 |
| **Variant 2 (Tiered)** | £100 / £150 / £200 for $W = 1, 2, 3$ | £68.84 (£68.8355) | `30450625/442368` | **£69** | £0.1645 / ticket | £68.86 ± £0.19 |

### Non-Uniform Pattern Pursuit: Roulette Alphabet $\{\mathrm{R}: 0.45, \mathrm{B}: 0.45, \mathrm{G}: 0.10\}$

Evaluating all 27 length-3 openings via the absorbing Markov chain solver reveals strong asymmetry induced by the rare green outcome (`G`):

- **Minimax-optimal openings for Player A (4-way tie at 64.52% for Player B):**
  `BRB` (counter `BBR`), `BRR` (counter `BBR`), `RBB` (counter `RRB`), and `RBR` (counter `RRB`) all cap Player B's optimal win probability at $0.645161$.
- **Monocolour openings:**
  `RRR` (counter `BRR`) and `BBB` (counter `RBB`) surrender $82.63\%$ to Player B, while the triple-rare `GGG` (counter `RRB`) is the worst possible opening at **$99.02\%$** ($0.990210$).
- **Other extreme double-green traps:**
  `BGG`/`RGG` ($96.21\%$), `GBG`/`GRG` ($95.49\%$), and `GGB`/`GGR` ($95.3\%$) all leave Player A with less than a $5\%$ chance of winning.

---

## Repository Structure

```text
penneys-game-and-pattern-pursuit/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── exact_solvers.py      # Conway's algorithm, Markov solver & optimal counter search
│   ├── simulation.py         # Vectorised NumPy Monte Carlo simulator & convergence tracking
│   └── pricing.py            # 3-game casino break-even pricing & MC verification
├── scripts/
│   └── generate_figures.py   # Reproduces all 3 publication-quality 300-DPI figures
├── tests/
│   └── test_solvers.py       # 14 pytest checks (all 56 pairs, non-uniform MC, pricing)
└── figures/
    ├── fig1_penney_heatmap.png
    ├── fig2_mc_convergence.png
    └── fig3_pattern_pursuit_roulette.png
```

---

## How to Run

```bash
# 1. Install dependencies (Python 3.9+)
pip install -r requirements.txt

# 2. Run the unit test suite (cross-checks all 56 pairs, MC error bounds & pricing)
pytest -v

# 3. Regenerate all figures into figures/ (300 DPI)
python scripts/generate_figures.py
```

The test suite verifies:
1. Exact agreement (`atol=1e-12`) between `markov_pattern_race` and `conway_win_prob` across all 56 ordered distinct pairs of 3-flip binary patterns.
2. Classical values $P(\mathrm{HHH} \prec \mathrm{THH}) = 1/8$, $P(\mathrm{HHH} \prec \mathrm{HTH}) = 2/5$, $P(\mathrm{HHT} \prec \mathrm{HTT}) = 2/3$, and $P(\mathrm{HHH} \prec \mathrm{TTH}) = 3/10$.
3. Agreement within 3 standard errors between the vectorised Monte Carlo simulator and the exact Markov chain solver on the non-uniform roulette alphabet (including unequal-length races).
4. Analytical and simulated casino pricing results (`71/96`, `£59.55` → `£60`, `£68.84` → `£69`).

---

## Author

**Yihao Shi**
