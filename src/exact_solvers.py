"""Exact analytical solvers for Penney's Game and Generalised Pattern Pursuit.

Implements:
1. Conway's correlation (leading) numbers, exact win probabilities, and expected
   waiting times for fair binary coin-toss sequences over {'H', 'T'}.
2. Absorbing Markov chain prefix-automaton solver for arbitrary finite alphabets,
   non-uniform symbol probabilities, and arbitrary pattern lengths.
3. Exact optimal counter-strategy search for the second player.
"""

from __future__ import annotations

from fractions import Fraction
import itertools

import numpy as np

FAIR_COIN: dict[str, float] = {"H": 0.5, "T": 0.5}
_BINARY_SYMBOLS: frozenset[str] = frozenset({"H", "T"})


def _validate_binary_pattern(seq: str, name: str = "seq") -> None:
    if not seq:
        raise ValueError(f"{name} must be a non-empty binary string over {{'H', 'T'}}.")
    invalid = set(seq) - _BINARY_SYMBOLS
    if invalid:
        raise ValueError(
            f"{name} contains invalid symbols {sorted(invalid)}; expected only 'H' and 'T'."
        )


def _validate_alphabet(alphabet: dict[str, float]) -> tuple[list[str], np.ndarray]:
    if not alphabet:
        raise ValueError("alphabet must be a non-empty mapping of symbols to probabilities.")
    symbols = list(alphabet.keys())
    for sym in symbols:
        if len(sym) != 1:
            raise ValueError(f"Alphabet symbols must be single characters, got {sym!r}.")
    probs = np.array([alphabet[s] for s in symbols], dtype=np.float64)
    if np.any(probs < 0.0):
        raise ValueError("All symbol probabilities in alphabet must be non-negative.")
    total = float(np.sum(probs))
    if not np.isclose(total, 1.0, atol=1e-9):
        raise ValueError(f"Alphabet probabilities must sum to 1.0, got {total:.12g}.")
    return symbols, probs


def _validate_race_inputs(
    seq_a: str,
    seq_b: str,
    alphabet: dict[str, float],
) -> tuple[list[str], np.ndarray]:
    symbols, probs = _validate_alphabet(alphabet)
    if not seq_a or not seq_b:
        raise ValueError("seq_a and seq_b must both be non-empty strings.")
    if seq_a in seq_b or seq_b in seq_a:
        raise ValueError(
            f"Neither pattern may be a substring of the other (got {seq_a!r} and {seq_b!r})."
        )
    for name, seq in (("seq_a", seq_a), ("seq_b", seq_b)):
        for ch in seq:
            if ch not in alphabet:
                raise ValueError(f"{name} contains symbol {ch!r} not in alphabet.")
            if alphabet[ch] <= 0.0:
                raise ValueError(
                    f"{name} contains symbol {ch!r} with non-positive probability {alphabet[ch]}."
                )
    return symbols, probs


def conway_leading_number(seq_a: str, seq_b: str) -> int:
    """Compute the Conway correlation (leading) number ``C(A, B)``.

    For equal-length binary patterns ``A`` and ``B`` of length ``n`` over
    ``{'H', 'T'}``, bit ``i`` (weight ``2**(n - 1 - i)``) equals 1 if and only
    if the suffix ``A[i:]`` matches the prefix ``B[:n - i]``.

    Parameters
    ----------
    seq_a:
        First binary pattern over ``{'H', 'T'}``.
    seq_b:
        Second binary pattern over ``{'H', 'T'}``, with ``len(seq_b) == len(seq_a)``.

    Returns
    -------
    int
        Integer Conway correlation number ``C(seq_a, seq_b)``.
    """
    _validate_binary_pattern(seq_a, "seq_a")
    _validate_binary_pattern(seq_b, "seq_b")
    if len(seq_a) != len(seq_b):
        raise ValueError(
            f"Conway's algorithm requires equal-length patterns, "
            f"got lengths {len(seq_a)} and {len(seq_b)}."
        )

    n = len(seq_a)
    total = 0
    for i in range(n):
        if seq_a[i:] == seq_b[: n - i]:
            total += 1 << (n - 1 - i)
    return total


def conway_win_fraction(seq_a: str, seq_b: str) -> Fraction:
    """Return the exact rational probability ``P(seq_a precedes seq_b)``.

    Uses Conway's odds formula under fair i.i.d. coin tosses:

        odds(A precedes B) = (C(B, B) - C(B, A)) : (C(A, A) - C(A, B)).

    Parameters
    ----------
    seq_a:
        Player A's binary pattern over ``{'H', 'T'}``.
    seq_b:
        Player B's distinct binary pattern of equal length over ``{'H', 'T'}``.

    Returns
    -------
    fractions.Fraction
        Exact probability that ``seq_a`` appears before ``seq_b``.
    """
    if seq_a == seq_b:
        raise ValueError("seq_a and seq_b must be distinct patterns.")
    c_aa = conway_leading_number(seq_a, seq_a)
    c_ab = conway_leading_number(seq_a, seq_b)
    c_ba = conway_leading_number(seq_b, seq_a)
    c_bb = conway_leading_number(seq_b, seq_b)

    num = c_bb - c_ba
    den = (c_aa - c_ab) + (c_bb - c_ba)
    return Fraction(num, den)


def conway_win_prob(seq_a: str, seq_b: str) -> float:
    """Compute the exact probability ``P(seq_a precedes seq_b)`` under fair coin tosses.

    Parameters
    ----------
    seq_a:
        Player A's binary pattern over ``{'H', 'T'}``.
    seq_b:
        Player B's distinct binary pattern of equal length over ``{'H', 'T'}``.

    Returns
    -------
    float
        Exact probability that ``seq_a`` appears before ``seq_b``.
    """
    return float(conway_win_fraction(seq_a, seq_b))


def conway_expected_wait(seq: str) -> float:
    """Compute the expected number of fair coin tosses until ``seq`` first appears.

    By Li's martingale / Conway's formula, ``E[T_A] = 2 * C(A, A)`` for a fair
    binary coin sequence.

    Parameters
    ----------
    seq:
        Non-empty binary pattern over ``{'H', 'T'}``.

    Returns
    -------
    float
        Expected waiting time (number of tosses) until ``seq`` is completed.
    """
    _validate_binary_pattern(seq, "seq")
    return float(2 * conway_leading_number(seq, seq))


def build_prefix_automaton(
    seq_a: str,
    seq_b: str,
    alphabet: dict[str, float],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Construct the prefix automaton for a two-pattern race.

    States correspond to all prefixes of ``seq_a`` and ``seq_b``. Transient
    states are indexed ``0 .. k - 1`` with the empty prefix ``""`` always at
    index ``0``; absorbing states ``seq_a`` and ``seq_b`` occupy indices ``k``
    and ``k + 1``, respectively.

    Parameters
    ----------
    seq_a:
        Player A's target pattern.
    seq_b:
        Player B's target pattern (neither may be a substring of the other).
    alphabet:
        Mapping from single-character symbols to non-negative probabilities
        summing to 1.

    Returns
    -------
    tuple[list[str], list[str], np.ndarray, np.ndarray]
        ``(transient_states, symbols, probs, next_state)`` where ``next_state``
        is an integer array of shape ``(k, len(symbols))`` mapping each
        ``(transient_state_idx, symbol_idx)`` to the next state index.
    """
    symbols, probs = _validate_race_inputs(seq_a, seq_b, alphabet)

    prefixes: set[str] = {seq_a[:i] for i in range(len(seq_a) + 1)}
    prefixes.update(seq_b[:j] for j in range(len(seq_b) + 1))

    transient_states = sorted(
        (p for p in prefixes if p != seq_a and p != seq_b),
        key=lambda s: (len(s), s),
    )
    k = len(transient_states)
    state_to_idx: dict[str, int] = {s: idx for idx, s in enumerate(transient_states)}
    state_to_idx[seq_a] = k
    state_to_idx[seq_b] = k + 1

    next_state = np.empty((k, len(symbols)), dtype=np.int32)
    for i, prefix in enumerate(transient_states):
        for s_idx, sym in enumerate(symbols):
            candidate = prefix + sym
            # Because neither target is a substring of the other, an absorbing
            # match is uniquely the longest suffix contained in ``prefixes``.
            matched = ""
            for start in range(len(candidate)):
                suffix = candidate[start:]
                if suffix in prefixes:
                    matched = suffix
                    break
            next_state[i, s_idx] = state_to_idx[matched]

    return transient_states, symbols, probs, next_state


def markov_pattern_race(
    seq_a: str,
    seq_b: str,
    alphabet: dict[str, float],
) -> dict[str, object]:
    """Solve Generalised Pattern Pursuit via an absorbing Markov chain.

    Forms the transient transition matrix ``Q`` and absorbing transition matrix
    ``R`` from the prefix automaton, then solves:

    - ``(I - Q) P = R`` for exact absorption probabilities ``P(A precedes B)``
      and ``P(B precedes A)``;
    - ``(I - Q) t = 1`` for exact expected waiting time until either pattern
      occurs.

    Parameters
    ----------
    seq_a:
        Player A's target pattern.
    seq_b:
        Player B's target pattern (neither may be a substring of the other).
    alphabet:
        Mapping from single-character symbols to probabilities summing to 1.

    Returns
    -------
    dict[str, object]
        Dictionary with keys ``prob_a``, ``prob_b``, ``expected_wait``,
        ``states``, ``Q``, and ``R``.
    """
    transient_states, _symbols, probs, next_state = build_prefix_automaton(
        seq_a, seq_b, alphabet
    )
    k = len(transient_states)
    state_a = k
    state_b = k + 1

    Q = np.zeros((k, k), dtype=np.float64)
    R = np.zeros((k, 2), dtype=np.float64)

    for i in range(k):
        for s_idx, prob in enumerate(probs):
            nxt = int(next_state[i, s_idx])
            if nxt == state_a:
                R[i, 0] += prob
            elif nxt == state_b:
                R[i, 1] += prob
            else:
                Q[i, nxt] += prob

    fundamental_op = np.eye(k, dtype=np.float64) - Q
    P = np.linalg.solve(fundamental_op, R)
    t = np.linalg.solve(fundamental_op, np.ones(k, dtype=np.float64))

    return {
        "prob_a": float(P[0, 0]),
        "prob_b": float(P[0, 1]),
        "expected_wait": float(t[0]),
        "states": transient_states,
        "Q": Q,
        "R": R,
    }


def optimal_counter_strategy(
    seq_a: str,
    length_b: int,
    alphabet: dict[str, float],
) -> tuple[str, float]:
    """Find Player B's optimal response maximising ``P(B precedes A)``.

    Evaluates every candidate pattern of length ``length_b`` over ``alphabet``
    that neither contains nor is contained in ``seq_a``.

    Parameters
    ----------
    seq_a:
        Player A's chosen opening pattern.
    length_b:
        Length of Player B's counter-pattern (must be ``>= 1``).
    alphabet:
        Mapping from single-character symbols to probabilities summing to 1.

    Returns
    -------
    tuple[str, float]
        ``(best_seq_b, best_prob_b)`` giving the optimal counter-pattern and
        its exact win probability against ``seq_a``.
    """
    _validate_alphabet(alphabet)
    if length_b < 1:
        raise ValueError(f"length_b must be >= 1, got {length_b}.")
    if not seq_a:
        raise ValueError("seq_a must be a non-empty string.")

    best_seq: str | None = None
    best_prob = -1.0

    for chars in itertools.product(alphabet.keys(), repeat=length_b):
        seq_b = "".join(chars)
        if seq_a in seq_b or seq_b in seq_a:
            continue
        res = markov_pattern_race(seq_a, seq_b, alphabet)
        prob_b = float(res["prob_b"])
        if prob_b > best_prob + 1e-15:
            best_prob = prob_b
            best_seq = seq_b

    if best_seq is None:
        raise ValueError(
            f"No valid counter-pattern of length {length_b} exists for seq_a={seq_a!r}."
        )
    return best_seq, best_prob
