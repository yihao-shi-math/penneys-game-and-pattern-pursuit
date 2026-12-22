"""Unit tests verifying exact solvers, Monte Carlo simulator, and pricing model."""

from __future__ import annotations

from fractions import Fraction
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.exact_solvers import (
    FAIR_COIN,
    conway_expected_wait,
    conway_leading_number,
    conway_win_fraction,
    conway_win_prob,
    markov_pattern_race,
    optimal_counter_strategy,
)
from src.pricing import (
    ALL_3FLIP_PATTERNS,
    break_even_ticket_prices,
    house_single_game_win_prob,
    verify_pricing_monte_carlo,
)
from src.simulation import (
    simulate_convergence,
    simulate_pattern_race,
)

ROULETTE_ALPHABET: dict[str, float] = {"R": 0.45, "B": 0.45, "G": 0.10}


def test_markov_matches_conway_all_56_pairs() -> None:
    """Cross-check absorbing Markov solver against Conway across all 56 pairs."""
    pairs = [
        (a, b)
        for a, b in itertools.product(ALL_3FLIP_PATTERNS, repeat=2)
        if a != b
    ]
    assert len(pairs) == 56

    for seq_a, seq_b in pairs:
        conway_p = conway_win_prob(seq_a, seq_b)
        res = markov_pattern_race(seq_a, seq_b, FAIR_COIN)
        assert np.isclose(res["prob_a"], conway_p, atol=1e-12)
        assert np.isclose(res["prob_a"] + res["prob_b"], 1.0, atol=1e-12)
        assert res["expected_wait"] > 0.0


@pytest.mark.parametrize(
    ("seq_a", "seq_b", "expected_frac"),
    [
        ("HHH", "THH", Fraction(1, 8)),
        ("HHH", "HTH", Fraction(2, 5)),
        ("HHT", "HTT", Fraction(2, 3)),
        ("HHH", "TTH", Fraction(3, 10)),
    ],
)
def test_known_conway_values(
    seq_a: str, seq_b: str, expected_frac: Fraction
) -> None:
    """Verify classical Penney's game exact win probabilities."""
    assert conway_win_fraction(seq_a, seq_b) == expected_frac
    assert np.isclose(conway_win_prob(seq_a, seq_b), float(expected_frac), atol=1e-12)
    res = markov_pattern_race(seq_a, seq_b, FAIR_COIN)
    assert np.isclose(res["prob_a"], float(expected_frac), atol=1e-12)


def test_conway_leading_numbers_and_expected_wait() -> None:
    """Verify leading numbers and expected waiting times for canonical patterns."""
    assert conway_leading_number("HHH", "HHH") == 7
    assert conway_leading_number("THH", "HHH") == 3
    assert conway_leading_number("HHH", "THH") == 0
    assert np.isclose(conway_expected_wait("HHH"), 14.0, atol=1e-12)
    assert np.isclose(conway_expected_wait("HTH"), 10.0, atol=1e-12)
    assert np.isclose(conway_expected_wait("HHT"), 8.0, atol=1e-12)


def test_unequal_lengths_and_input_validation() -> None:
    """Check unequal-length races against Monte Carlo and reject invalid inputs."""
    res = markov_pattern_race("HH", "TTT", FAIR_COIN)
    assert np.isclose(res["prob_a"] + res["prob_b"], 1.0, atol=1e-12)
    sim = simulate_pattern_race("HH", "TTT", FAIR_COIN, n_games=40_000, seed=7)
    exact_se = np.sqrt(res["prob_a"] * res["prob_b"] / 40_000)
    assert abs(sim["win_rate_a"] - res["prob_a"]) <= 3.0 * exact_se

    with pytest.raises(ValueError, match="substring"):
        markov_pattern_race("HH", "THH", FAIR_COIN)
    with pytest.raises(ValueError, match="sum to 1"):
        markov_pattern_race("HH", "TT", {"H": 0.4, "T": 0.4})
    with pytest.raises(ValueError, match="equal-length"):
        conway_win_prob("HH", "TTT")
    with pytest.raises(ValueError, match="distinct"):
        conway_win_prob("HHH", "HHH")


@pytest.mark.parametrize(
    ("seq_a", "seq_b", "seed"),
    [
        ("RRR", "BRR", 11),
        ("RBG", "GBR", 22),
        ("RR", "BGB", 33),
        ("GGG", "RBR", 44),
    ],
)
def test_monte_carlo_non_uniform_roulette(
    seq_a: str, seq_b: str, seed: int
) -> None:
    """Verify Monte Carlo agrees with exact Markov solver within 3 standard errors."""
    n_games = 50_000
    exact = markov_pattern_race(seq_a, seq_b, ROULETTE_ALPHABET)
    sim = simulate_pattern_race(
        seq_a, seq_b, alphabet=ROULETTE_ALPHABET, n_games=n_games, seed=seed
    )
    p = exact["prob_a"]
    exact_se = np.sqrt(p * (1.0 - p) / n_games)
    assert abs(sim["win_rate_a"] - p) <= 3.0 * exact_se


def test_optimal_counter_strategy_strict_advantage_fair_3flip() -> None:
    """In fair 3-flip Penney's game, Player B always achieves P(B precedes A) >= 2/3."""
    for seq_a in ALL_3FLIP_PATTERNS:
        best_b, prob_b = optimal_counter_strategy(seq_a, 3, FAIR_COIN)
        assert best_b != seq_a
        assert prob_b >= 2.0 / 3.0 - 1e-12


def test_simulate_convergence_structure() -> None:
    """Smoke-test convergence diagnostics against exact target."""
    conv = simulate_convergence("HHH", "THH", n_games=5_000, seed=42)
    assert np.isclose(conv["exact_prob_a"], 0.125, atol=1e-12)
    assert conv["running_win_rate"].shape == (5_000,)
    assert np.all(conv["ci_lower"] <= conv["ci_upper"])
    assert conv["checkpoints"].shape == conv["theoretical_se"].shape


def test_pricing_analytical_and_monte_carlo() -> None:
    """Verify exact casino pricing numbers (71/96, ~59.55, ~68.84) and MC check."""
    house = house_single_game_win_prob()
    assert house["house_win_prob_fraction"] == Fraction(71, 96)

    prices = break_even_ticket_prices()
    assert round(prices["variant_1"]["exact_price"], 2) == 59.55
    assert prices["variant_1"]["recommended_price"] == 60
    assert round(prices["variant_2"]["exact_price"], 2) == 68.84
    assert prices["variant_2"]["recommended_price"] == 69

    mc = verify_pricing_monte_carlo(n_tickets=100_000, seed=42)
    assert abs(mc["variant_1"]["mean_profit_at_breakeven"]) <= 3.0 * mc["variant_1"]["std_err"]
    assert abs(mc["variant_2"]["mean_profit_at_breakeven"]) <= 3.0 * mc["variant_2"]["std_err"]
