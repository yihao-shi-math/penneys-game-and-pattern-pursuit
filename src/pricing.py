"""Casino break-even ticket pricing model for a 3-game Penney's Game challenge.

In each game, the player selects a 3-flip binary pattern uniformly at random
from the 8 possible patterns, and the house responds with its exact optimal
counter-strategy (giving a single-game house win probability of 71/96).
"""

from __future__ import annotations

from fractions import Fraction
import math

import numpy as np

from src.exact_solvers import (
    FAIR_COIN,
    conway_win_fraction,
    optimal_counter_strategy,
)
from src.simulation import simulate_pattern_race

ALL_3FLIP_PATTERNS: tuple[str, ...] = (
    "HHH",
    "HHT",
    "HTH",
    "HTT",
    "THH",
    "THT",
    "TTH",
    "TTT",
)


def house_single_game_win_prob() -> dict[str, object]:
    """Compute the exact single-game house win probability under uniform player play.

    Returns
    -------
    dict[str, object]
        Dictionary with exact ``Fraction`` and ``float`` win probabilities for
        both house and player, plus the per-pattern optimal strategy table.
    """
    strategy_table: list[dict[str, object]] = []
    total_house_prob = Fraction(0, 1)

    for pat in ALL_3FLIP_PATTERNS:
        counter, _ = optimal_counter_strategy(pat, 3, FAIR_COIN)
        house_prob = Fraction(1, 1) - conway_win_fraction(pat, counter)
        total_house_prob += house_prob
        strategy_table.append(
            {
                "player_pattern": pat,
                "house_counter": counter,
                "house_win_prob_fraction": house_prob,
                "house_win_prob": float(house_prob),
            }
        )

    avg_house_prob = total_house_prob / len(ALL_3FLIP_PATTERNS)
    avg_player_prob = Fraction(1, 1) - avg_house_prob

    return {
        "house_win_prob_fraction": avg_house_prob,
        "house_win_prob": float(avg_house_prob),
        "player_win_prob_fraction": avg_player_prob,
        "player_win_prob": float(avg_player_prob),
        "strategy_table": strategy_table,
    }


def break_even_ticket_prices(n_games: int = 3) -> dict[str, object]:
    """Compute exact break-even ticket prices for both 3-game payout variants.

    - **Variant 1 (Binary payout):** £100 if the player wins at least 1 game.
    - **Variant 2 (Tiered payout):** £100 / £150 / £200 for winning 1 / 2 / 3 games.

    Parameters
    ----------
    n_games:
        Number of independent games per ticket (defaults to ``3``).

    Returns
    -------
    dict[str, object]
        Analytical house win probability, player-win binomial distribution, and
        break-even / recommended integer ticket prices for both variants.
    """
    if n_games != 3:
        raise ValueError("Payout schedule is defined for a 3-game challenge (n_games=3).")

    house_info = house_single_game_win_prob()
    p_house: Fraction = house_info["house_win_prob_fraction"]  # type: ignore[assignment]
    p_player: Fraction = house_info["player_win_prob_fraction"]  # type: ignore[assignment]

    win_dist: dict[int, Fraction] = {}
    for k in range(n_games + 1):
        win_dist[k] = math.comb(n_games, k) * (p_player**k) * (p_house ** (n_games - k))

    v1_exact = Fraction(100, 1) * (Fraction(1, 1) - win_dist[0])
    v1_rec = math.ceil(v1_exact)

    v2_exact = (
        Fraction(100, 1) * win_dist[1]
        + Fraction(150, 1) * win_dist[2]
        + Fraction(200, 1) * win_dist[3]
    )
    v2_rec = math.ceil(v2_exact)

    return {
        "house_win_prob_fraction": p_house,
        "house_win_prob": float(p_house),
        "win_distribution": {k: float(v) for k, v in win_dist.items()},
        "win_distribution_fractions": win_dist,
        "variant_1": {
            "description": "£100 payout if player wins >= 1 of 3 games",
            "exact_fraction": v1_exact,
            "exact_price": float(v1_exact),
            "recommended_price": v1_rec,
            "house_edge_at_recommended": float(v1_rec - v1_exact),
        },
        "variant_2": {
            "description": "Tiered £100 / £150 / £200 payout for 1 / 2 / 3 player wins",
            "exact_fraction": v2_exact,
            "exact_price": float(v2_exact),
            "recommended_price": v2_rec,
            "house_edge_at_recommended": float(v2_rec - v2_exact),
        },
    }


def verify_pricing_monte_carlo(
    n_tickets: int = 100_000,
    seed: int = 42,
) -> dict[str, object]:
    """Verify break-even ticket pricing via end-to-end Monte Carlo simulation.

    Each ticket simulates 3 independent Penney's games where the player chooses
    uniformly among the 8 length-3 patterns and the house replies optimally.

    Parameters
    ----------
    n_tickets:
        Number of independent 3-game tickets to simulate.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict[str, object]
        Empirical mean payouts, standard errors, and expected house profits at
        both exact break-even prices and rounded integer ticket prices.
    """
    if n_tickets < 1:
        raise ValueError(f"n_tickets must be >= 1, got {n_tickets}.")

    analytical = break_even_ticket_prices(n_games=3)
    house_info = house_single_game_win_prob()
    strategy_table: list[dict[str, object]] = house_info["strategy_table"]  # type: ignore[assignment]

    rng = np.random.default_rng(seed)
    chosen = rng.integers(0, len(ALL_3FLIP_PATTERNS), size=(n_tickets, 3))
    player_game_wins = np.zeros((n_tickets, 3), dtype=np.bool_)

    for pat_idx, row in enumerate(strategy_table):
        mask = chosen == pat_idx
        count = int(np.sum(mask))
        if count == 0:
            continue
        sub_seed = int(rng.integers(0, 2**32 - 1))
        sim = simulate_pattern_race(
            str(row["player_pattern"]),
            str(row["house_counter"]),
            alphabet=FAIR_COIN,
            n_games=count,
            seed=sub_seed,
        )
        player_game_wins[mask] = sim["wins_a"]

    wins = np.sum(player_game_wins, axis=1)

    payout_v1 = np.where(wins >= 1, 100.0, 0.0)
    payout_v2 = np.select(
        [wins == 1, wins == 2, wins == 3],
        [100.0, 150.0, 200.0],
        default=0.0,
    )

    v1_exact = float(analytical["variant_1"]["exact_price"])  # type: ignore[index]
    v1_rec = int(analytical["variant_1"]["recommended_price"])  # type: ignore[index]
    v2_exact = float(analytical["variant_2"]["exact_price"])  # type: ignore[index]
    v2_rec = int(analytical["variant_2"]["recommended_price"])  # type: ignore[index]

    mean_p1 = float(np.mean(payout_v1))
    se_p1 = float(np.std(payout_v1, ddof=1) / np.sqrt(n_tickets))
    mean_p2 = float(np.mean(payout_v2))
    se_p2 = float(np.std(payout_v2, ddof=1) / np.sqrt(n_tickets))

    empirical_house_win_prob = float(1.0 - np.mean(player_game_wins))

    return {
        "n_tickets": n_tickets,
        "empirical_house_win_prob": empirical_house_win_prob,
        "exact_house_win_prob": float(analytical["house_win_prob"]),
        "variant_1": {
            "mean_payout": mean_p1,
            "std_err": se_p1,
            "mean_profit_at_breakeven": v1_exact - mean_p1,
            "mean_profit_at_recommended": v1_rec - mean_p1,
        },
        "variant_2": {
            "mean_payout": mean_p2,
            "std_err": se_p2,
            "mean_profit_at_breakeven": v2_exact - mean_p2,
            "mean_profit_at_recommended": v2_rec - mean_p2,
        },
    }
