"""Generate publication-quality figures for Penney's Game & Pattern Pursuit.

Saves three 300-DPI PNG figures into ``figures/``:
1. ``fig1_penney_heatmap.png``: 8x8 win probability matrix for 3-flip Penney's game.
2. ``fig2_mc_convergence.png``: Two-panel Monte Carlo convergence and error scaling.
3. ``fig3_pattern_pursuit_roulette.png``: Best-response win probabilities for
   length-3 Pattern Pursuit on the roulette alphabet ``{'R': 0.45, 'B': 0.45, 'G': 0.10}``.
"""

from __future__ import annotations

import itertools
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np

from src.exact_solvers import (
    conway_win_fraction,
    optimal_counter_strategy,
)
from src.pricing import (
    ALL_3FLIP_PATTERNS,
    break_even_ticket_prices,
    verify_pricing_monte_carlo,
)
from src.simulation import simulate_convergence

FIGURES_DIR = REPO_ROOT / "figures"
ROULETTE_ALPHABET: dict[str, float] = {"R": 0.45, "B": 0.45, "G": 0.10}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.linewidth": 0.9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 300,
        }
    )


def generate_fig1_heatmap(output_path: Path) -> None:
    """Create the 8x8 win probability matrix for 3-flip Penney's game."""
    n = len(ALL_3FLIP_PATTERNS)
    matrix = np.full((n, n), np.nan, dtype=np.float64)
    fractions: list[list[str]] = [[""] * n for _ in range(n)]

    for i, seq_a in enumerate(ALL_3FLIP_PATTERNS):
        for j, seq_b in enumerate(ALL_3FLIP_PATTERNS):
            if i == j:
                continue
            frac = conway_win_fraction(seq_a, seq_b)
            matrix[i, j] = float(frac)
            fractions[i][j] = f"{frac.numerator}/{frac.denominator}"

    cmap = plt.get_cmap("RdBu_r").copy()
    cmap.set_bad(color="#E6E8EC")

    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    im = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")

    # Subtle gridlines separating cells
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(ALL_3FLIP_PATTERNS, fontweight="bold")
    ax.set_yticklabels(ALL_3FLIP_PATTERNS, fontweight="bold")
    ax.set_xticks(np.arange(-0.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=1.6)
    ax.tick_params(which="minor", bottom=False, left=False)

    ax.set_xlabel("Player B's Pattern (Second Mover)", labelpad=8)
    ax.set_ylabel("Player A's Pattern (First Mover)", labelpad=8)
    ax.set_title(
        "Penney's Game: Exact Probability $P(A \\mathrm{\\ precedes\\ } B)$\n"
        "Fair Coin, 3-Flip Patterns (Row-Minimum Highlights Player B's Optimal Counter)",
        pad=14,
    )

    for i in range(n):
        row_vals = matrix[i, :]
        min_val = np.nanmin(row_vals)
        for j in range(n):
            if i == j:
                ax.text(
                    j,
                    i,
                    "—",
                    ha="center",
                    va="center",
                    color="#6B7280",
                    fontsize=12,
                    fontweight="bold",
                )
                continue

            val = matrix[i, j]
            text_color = "white" if (val < 0.24 or val > 0.76) else "#111827"
            ax.text(
                j,
                i - 0.10,
                fractions[i][j],
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
                fontweight="bold",
            )
            ax.text(
                j,
                i + 0.21,
                f"({val:.3f})",
                ha="center",
                va="center",
                color=text_color,
                fontsize=7.0,
                alpha=0.92,
            )

            if np.isclose(val, min_val, atol=1e-12):
                rect = mpatches.Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#F59E0B",
                    linewidth=2.8,
                    zorder=4,
                )
                ax.add_patch(rect)

    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.03)
    cbar.set_label(r"$P(A\ \mathrm{precedes}\ B)$", labelpad=8)
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    legend_patch = mpatches.Patch(
        facecolor="none",
        edgecolor="#F59E0B",
        linewidth=2.4,
        label="Player B's optimal counter (minimises row value)",
    )
    ax.legend(
        handles=[legend_patch],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.105),
        frameon=False,
        ncol=1,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_fig2_convergence(output_path: Path) -> None:
    """Create the two-panel Monte Carlo convergence and O(N^-0.5) scaling figure."""
    n_games = 100_000
    conv_thh = simulate_convergence("HHH", "THH", n_games=n_games, seed=42)
    conv_hth = simulate_convergence("HHH", "HTH", n_games=n_games, seed=123)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.6, 5.1))

    # Left panel: running win rate with 95% CI bands (sample on log-spaced indices for crisp rendering)
    idx_curve = np.unique(
        np.geomspace(100, n_games, num=600, dtype=np.int64)
    ) - 1
    configs = [
        (conv_hth, "HHH vs HTH", "2/5 = 0.400", "#1D4ED8", "#93C5FD"),
        (conv_thh, "HHH vs THH (optimal counter)", "1/8 = 0.125", "#B91C1C", "#FCA5A5"),
    ]

    for conv, label, exact_str, color, fill_color in configs:
        x = conv["n_steps"][idx_curve]
        y = conv["running_win_rate"][idx_curve]
        lo = conv["ci_lower"][idx_curve]
        hi = conv["ci_upper"][idx_curve]
        exact = float(conv["exact_prob_a"])

        ax_left.fill_between(x, lo, hi, color=fill_color, alpha=0.45, linewidth=0)
        ax_left.plot(x, y, color=color, linewidth=1.7, label=f"{label} (MC)")
        ax_left.axhline(
            exact,
            color=color,
            linestyle="--",
            linewidth=1.25,
            alpha=0.9,
            label=f"Exact {exact_str}",
        )

    ax_left.set_xscale("log")
    ax_left.set_xlim(100, n_games)
    ax_left.set_ylim(0.0, 0.56)
    ax_left.set_xlabel("Number of Simulated Games, $N$")
    ax_left.set_ylabel(r"Estimated $P(\mathrm{HHH\ precedes\ } B)$")
    ax_left.set_title("Running Monte Carlo Win Rate (95% CI Bands)")
    ax_left.grid(True, which="major", linestyle=":", linewidth=0.7, alpha=0.7)
    ax_left.spines["top"].set_visible(False)
    # Remove the earlier in-panel legend call on ax_left so we only place it below
    ax_left.spines["right"].set_visible(False)

    # Right panel: log-log absolute error vs N with O(N^-0.5) reference lines
    for conv, label, _exact_str, color, _fill_color in configs:
        n_cp = conv["checkpoints"]
        err_cp = np.maximum(conv["checkpoint_abs_error"], 1e-6)
        ax_right.loglog(
            n_cp,
            err_cp,
            marker="o",
            markersize=3.6,
            linewidth=1.1,
            alpha=0.82,
            color=color,
            label=f"|Error|: {label}",
        )

    ref_n = conv_hth["checkpoints"].astype(np.float64)
    # Theoretical 1-sigma SE for HHH vs HTH (p = 0.4) and anchor O(N^-0.5) slope line
    se_hth = np.sqrt(0.4 * 0.6 / ref_n)
    se_thh = np.sqrt(0.125 * 0.875 / ref_n)
    ax_right.loglog(
        ref_n,
        se_hth,
        color="#111827",
        linestyle="--",
        linewidth=1.6,
        label=r"Theoretical $\mathrm{SE}(p=0.4) \propto N^{-1/2}$",
    )
    ax_right.loglog(
        ref_n,
        se_thh,
        color="#6B7280",
        linestyle="-.",
        linewidth=1.3,
        label=r"Theoretical $\mathrm{SE}(p=0.125) \propto N^{-1/2}$",
    )

    ax_right.set_xlim(100, n_games)
    ax_right.set_ylim(2e-4, 6e-2)
    ax_right.set_xlabel("Number of Simulated Games, $N$")
    ax_right.set_ylabel(r"Absolute Error $|\hat{p}_N - p|$")
    ax_right.set_title(r"Convergence Rate: Log-Log Error vs $O(N^{-1/2})$")
    ax_right.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.65)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=False,
        fontsize=8.2,
    )

    ax_left.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.19),
        ncol=2,
        frameon=False,
        fontsize=8.2,
    )

    fig.suptitle(
        "Monte Carlo Validation Against Exact Penney's Game Solutions (100,000 Games)",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
    )
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def generate_fig3_roulette(output_path: Path) -> list[tuple[str, str, float]]:
    """Create horizontal bar chart of best-response win probs for Roulette Pattern Pursuit."""
    symbols = list(ROULETTE_ALPHABET.keys())
    results: list[tuple[str, str, float]] = []

    for chars in itertools.product(symbols, repeat=3):
        seq_a = "".join(chars)
        best_b, prob_b = optimal_counter_strategy(seq_a, 3, ROULETTE_ALPHABET)
        results.append((seq_a, best_b, prob_b))

    # Sort ascending by Player B's optimal win probability (best for A -> worst for A)
    results.sort(key=lambda item: (item[2], item[0]))

    min_prob_b = results[0][2]
    worst_threshold = 0.95  # highlight extreme vulnerable openings (≥95%) and monocolour patterns

    labels = [item[0] for item in results]
    counters = [item[1] for item in results]
    probs_b = np.array([item[2] for item in results], dtype=np.float64)

    colors: list[str] = []
    for seq_a, _best_b, prob_b in results:
        if np.isclose(prob_b, min_prob_b, atol=1e-9):
            colors.append("#0F766E")  # teal: minimax-optimal for Player A
        elif seq_a in {"RRR", "BBB", "GGG"} or prob_b >= worst_threshold:
            colors.append("#DC2626")  # crimson: monocolour & extreme vulnerable openings
        else:
            colors.append("#3B82F6")  # steel blue: intermediate openings

    fig, ax = plt.subplots(figsize=(10.2, 9.6))
    y_pos = np.arange(len(results))
    bars = ax.barh(y_pos, probs_b, color=colors, height=0.72, edgecolor="white", linewidth=0.5)

    ax.set_ylim(len(results) - 0.3, -1.1)  # minimax-optimal at top with headroom for threshold label
    ax.axvline(0.50, color="#111827", linestyle="--", linewidth=1.2, alpha=0.85, zorder=3)
    ax.text(
        0.50,
        -0.68,
        "Fair game threshold (50%)",
        va="bottom",
        ha="center",
        fontsize=8.2,
        color="#111827",
        fontstyle="italic",
        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5, "alpha": 0.9},
    )

    for bar, best_b, prob_b in zip(bars, counters, probs_b):
        ax.text(
            prob_b + 0.008,
            bar.get_y() + bar.get_height() / 2.0,
            f"vs {best_b}  ({100.0 * prob_b:.1f}%)",
            va="center",
            ha="left",
            fontsize=8.0,
            color="#1F2937",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontweight="bold", family="monospace")
    ax.set_xlim(0.0, 1.15)
    ax.set_xticks([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
    ax.set_xticklabels(["0%", "20%", "40%", "50%", "60%", "80%", "100%"])
    ax.set_xlabel(r"Player B's Optimal Win Probability, $\max_B\, P(B\ \mathrm{precedes}\ A)$", labelpad=8)
    ax.set_ylabel("Player A's Opening Pattern (Length 3)")
    ax.set_title(
        "Generalised Pattern Pursuit: European Roulette Alphabet\n"
        r"$\{\mathrm{R}: 0.45,\ \mathrm{B}: 0.45,\ \mathrm{G}: 0.10\}$ — Exact Absorbing Markov Chain Solution",
        pad=14,
    )
    ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    legend_handles = [
        mpatches.Patch(color="#0F766E", label="Minimax-optimal for Player A (64.5%)"),
        mpatches.Patch(color="#3B82F6", label="Intermediate openings (69.7%–92.8%)"),
        mpatches.Patch(color="#DC2626", label="Monocolour (RRR, BBB, GGG) & worst (≥95%)"),
    ]
    ax.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.09),
        frameon=False,
        ncol=3,
    )

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return results


def main() -> None:
    _configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    fig1_path = FIGURES_DIR / "fig1_penney_heatmap.png"
    fig2_path = FIGURES_DIR / "fig2_mc_convergence.png"
    fig3_path = FIGURES_DIR / "fig3_pattern_pursuit_roulette.png"

    generate_fig1_heatmap(fig1_path)
    generate_fig2_convergence(fig2_path)
    roulette_results = generate_fig3_roulette(fig3_path)

    print("Generated figures:")
    for p in (fig1_path, fig2_path, fig3_path):
        print(f"  - {p.relative_to(REPO_ROOT)}")

    print("\nRoulette Pattern Pursuit Summary (minimax vs worst):")
    print("  Best for Player A (lowest max P(B precedes A)):")
    for seq_a, best_b, prob_b in roulette_results[:4]:
        print(f"    A={seq_a} -> B*={best_b}: P(B precedes A) = {prob_b:.6f} ({100*prob_b:.2f}%)")
    print("  Worst for Player A (highest max P(B precedes A)):")
    for seq_a, best_b, prob_b in roulette_results[-5:]:
        print(f"    A={seq_a} -> B*={best_b}: P(B precedes A) = {prob_b:.6f} ({100*prob_b:.2f}%)")

    pricing = break_even_ticket_prices()
    mc_pricing = verify_pricing_monte_carlo(n_tickets=100_000, seed=42)
    print("\nCasino 3-Game Pricing Summary:")
    print(
        f"  Single-game house win prob: {pricing['house_win_prob_fraction']} "
        f"({pricing['house_win_prob']:.6f})"
    )
    for key in ("variant_1", "variant_2"):
        v = pricing[key]
        mv = mc_pricing[key]
        print(
            f"  {key}: exact £{v['exact_price']:.4f} ({v['exact_fraction']}), "
            f"recommended £{v['recommended_price']}, "
            f"MC payout £{mv['mean_payout']:.4f} ± £{mv['std_err']:.4f}, "
            f"profit@BE £{mv['mean_profit_at_breakeven']:.4f}"
        )


if __name__ == "__main__":
    main()
