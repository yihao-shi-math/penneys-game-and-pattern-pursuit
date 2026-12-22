"""Vectorised Monte Carlo simulator for Penney's Game and Pattern Pursuit."""

from __future__ import annotations

import numpy as np

from src.exact_solvers import (
    FAIR_COIN,
    build_prefix_automaton,
    markov_pattern_race,
)


def simulate_pattern_race(
    seq_a: str,
    seq_b: str,
    alphabet: dict[str, float] | None = None,
    n_games: int = 10_000,
    seed: int | None = None,
) -> dict[str, object]:
    """Run a vectorised Monte Carlo simulation of a two-pattern race.

    Simulates ``n_games`` independent draws through the exact prefix automaton
    using an active-set loop so finished games drop out immediately.

    Parameters
    ----------
    seq_a:
        Player A's target pattern.
    seq_b:
        Player B's target pattern.
    alphabet:
        Symbol probability mapping summing to 1. Defaults to a fair binary coin
        ``{'H': 0.5, 'T': 0.5}`` when ``None``.
    n_games:
        Number of independent games to simulate (must be ``>= 1``).
    seed:
        Optional integer seed for reproducible NumPy RNG draws.

    Returns
    -------
    dict[str, object]
        Dictionary containing ``win_rate_a``, ``win_rate_b``, ``std_err``,
        ``ci_95``, ``mean_wait``, ``wins_a``, and ``wait_times``.
    """
    if n_games < 1:
        raise ValueError(f"n_games must be >= 1, got {n_games}.")
    if alphabet is None:
        alphabet = FAIR_COIN

    transient_states, _symbols, probs, next_state = build_prefix_automaton(
        seq_a, seq_b, alphabet
    )
    k = len(transient_states)
    state_a = k
    state_b = k + 1

    rng = np.random.default_rng(seed)
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0  # guard against floating-point overshoot

    states = np.zeros(n_games, dtype=np.int32)
    active = np.arange(n_games, dtype=np.int32)
    wins_a = np.zeros(n_games, dtype=np.bool_)
    wait_times = np.zeros(n_games, dtype=np.int32)

    while active.size > 0:
        draws = np.searchsorted(cdf, rng.random(active.size))
        cur = next_state[states[active], draws]
        wait_times[active] += 1

        hit_a = cur == state_a
        done = hit_a | (cur == state_b)
        if np.any(hit_a):
            wins_a[active[hit_a]] = True

        states[active] = cur
        active = active[~done]

    win_rate_a = float(np.mean(wins_a))
    win_rate_b = 1.0 - win_rate_a
    std_err = float(np.sqrt(max(win_rate_a * win_rate_b, 0.0) / n_games))
    ci_95 = (
        max(0.0, win_rate_a - 1.96 * std_err),
        min(1.0, win_rate_a + 1.96 * std_err),
    )

    return {
        "win_rate_a": win_rate_a,
        "win_rate_b": win_rate_b,
        "std_err": std_err,
        "ci_95": ci_95,
        "mean_wait": float(np.mean(wait_times)),
        "wins_a": wins_a,
        "wait_times": wait_times,
    }


def simulate_convergence(
    seq_a: str,
    seq_b: str,
    alphabet: dict[str, float] | None = None,
    n_games: int = 100_000,
    seed: int = 42,
) -> dict[str, object]:
    """Track running Monte Carlo convergence and error scaling against ``O(N^-0.5)``.

    Parameters
    ----------
    seq_a:
        Player A's target pattern.
    seq_b:
        Player B's target pattern.
    alphabet:
        Symbol probability mapping summing to 1. Defaults to a fair binary coin
        when ``None``.
    n_games:
        Total number of simulated games.
    seed:
        Random seed for reproducibility.

    Returns
    -------
    dict[str, object]
        Dictionary with running trajectory arrays (``n_steps``,
        ``running_win_rate``, ``ci_lower``, ``ci_upper``, ``abs_error``),
        scalar summaries (``exact_prob_a``, ``final_win_rate``), and
        log-spaced error scaling diagnostics (``checkpoints``,
        ``checkpoint_abs_error``, ``theoretical_se``).
    """
    if alphabet is None:
        alphabet = FAIR_COIN

    exact = markov_pattern_race(seq_a, seq_b, alphabet)
    exact_prob_a = float(exact["prob_a"])

    sim = simulate_pattern_race(
        seq_a, seq_b, alphabet=alphabet, n_games=n_games, seed=seed
    )
    wins_a = sim["wins_a"]

    n_steps = np.arange(1, n_games + 1, dtype=np.int64)
    running_win_rate = np.cumsum(wins_a, dtype=np.float64) / n_steps
    running_se = np.sqrt(
        np.maximum(running_win_rate * (1.0 - running_win_rate), 0.0) / n_steps
    )
    ci_lower = np.clip(running_win_rate - 1.96 * running_se, 0.0, 1.0)
    ci_upper = np.clip(running_win_rate + 1.96 * running_se, 0.0, 1.0)
    abs_error = np.abs(running_win_rate - exact_prob_a)

    start_n = min(100, n_games)
    checkpoints = np.unique(
        np.geomspace(start_n, n_games, num=50, dtype=np.int64)
    )
    checkpoint_abs_error = abs_error[checkpoints - 1]
    theoretical_se = np.sqrt(
        exact_prob_a * (1.0 - exact_prob_a) / checkpoints.astype(np.float64)
    )

    return {
        "n_steps": n_steps,
        "running_win_rate": running_win_rate,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "abs_error": abs_error,
        "exact_prob_a": exact_prob_a,
        "final_win_rate": float(running_win_rate[-1]),
        "checkpoints": checkpoints,
        "checkpoint_abs_error": checkpoint_abs_error,
        "theoretical_se": theoretical_se,
    }
