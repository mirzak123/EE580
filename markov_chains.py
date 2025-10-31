"""
Visualisation tools:
    1. https://setosa.io/markov/index.html
    2. https://a-herzog.github.io/MarkovChains/index.html
"""

import numpy as np
import itertools as it


def steady_state(P: np.ndarray) -> np.ndarray:
    if not P.ndim == 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be a 2D square matrix")

    for i, row in enumerate(P):
        if not np.isclose(sum(row), 1.0):
            raise ValueError(
                f"Values in row with index {i} do not sum up to 1. Calculated sum: {sum(row)}"
            )

    n = P.shape[0]

    # We need to find pi in pi x P = pi
    # Transpose and subtract the identity matrix:
    A = P.T - np.eye(n)

    # We are now solving for pi(P - I) = 0
    b = np.zeros(n)  # Right-hand side

    # Since the rows of (P.T - I) sum to zero, we call that matrix singular.
    # In this singular matrix, rows are dependent on one another, meaning
    # if we can't solve it as is. We can do that by setting one of the rows,
    # in this case the last row, to all 1's on both the left, and right-hand
    # sides and solve the matrix like so. This will give us our steady-state
    # probability matrix.
    A[-1, :] = 1.0
    b[-1] = 1.0

    pi = np.linalg.solve(A, b)
    return pi


def is_superstate(P: np.ndarray, i_rows: list[int]) -> bool:
    sums: list[int] = []
    for i in i_rows:
        row = P[i]
        sums.append(sum([row[j] for j in i_rows]))
    return np.allclose(sums, sums[0])


def find_superstate_candidates(
    P: np.ndarray, i_rows: list[int] = []
) -> list[list[int]]:
    if len(i_rows) == P.shape[0]:
        return []

    superstates = []
    start = 0 if not len(i_rows) else i_rows[-1]

    for i in range(start, P.shape[0]):
        if i not in i_rows:
            superstates.extend(find_superstate_candidates(P, [*i_rows, i]))

    if len(i_rows) and is_superstate(P, i_rows):
        superstates.append(i_rows)

    return superstates


def optimal_superstates(candidates: list[list[int]], total_states: int):
    """
    Given a list of all possible superstates within a probability matrix,
    chooses a subset that will result in the smallest number of total
    states after merging.

    Warning: Checks every possible combination in O(2^n) time.
    """

    best: list[list[int]] = [[s] for s in range(1, total_states + 1)]

    for r in range(1, total_states + 1):
        for combo in it.combinations(candidates, r):
            flat = [s for g in combo for s in g]
            if len(flat) != len(set(flat)):  # repeated states
                continue

            if len(set(flat)) != total_states:
                continue  # doesn't contain all states

            if len(combo) < len(best):
                best = list(combo)

    return best
