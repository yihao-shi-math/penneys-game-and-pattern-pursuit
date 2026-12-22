"""Penney's Game & Generalised Pattern Pursuit package."""

from __future__ import annotations

from src.exact_solvers import (
    FAIR_COIN,
    build_prefix_automaton,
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

__all__ = [
    "ALL_3FLIP_PATTERNS",
    "FAIR_COIN",
    "break_even_ticket_prices",
    "build_prefix_automaton",
    "conway_expected_wait",
    "conway_leading_number",
    "conway_win_fraction",
    "conway_win_prob",
    "house_single_game_win_prob",
    "markov_pattern_race",
    "optimal_counter_strategy",
    "simulate_convergence",
    "simulate_pattern_race",
    "verify_pricing_monte_carlo",
]
