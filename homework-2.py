import numpy as np
from markov_chains import (
    find_superstate_candidates,
    optimal_superstates,
    steady_state,
)


def main():
    P = np.array(
        (
            [
                [0.1, 0, 0.1, 0.25, 0, 0.1, 0.25, 0.2],
                [0.1, 0.2, 0, 0, 0.3, 0, 0.1, 0.3],
                [0.1, 0.1, 0.1, 0.3, 0.1, 0, 0.1, 0.2],
                [0.25, 0.1, 0.2, 0, 0.1, 0.1, 0.25, 0],
                [0, 0.6, 0, 0.1, 0.1, 0.1, 0, 0.1],
                [0.2, 0.1, 0, 0.2, 0.2, 0.1, 0.1, 0.1],
                [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0, 0.1],
                [0.1, 0.25, 0.1, 0, 0.3, 0, 0, 0.25],
            ]
        )
    )
    # P = np.array(
    #     [
    #         [0.1, 0, 0.1, 0.2, 0, 0.1, 0.3, 0.2],
    #         [0.1, 0.2, 0, 0, 0.3, 0, 0.1, 0.3],
    #         [0.1, 0.1, 0.1, 0.3, 0.1, 0, 0.1, 0.2],
    #         [0.3, 0.1, 0.2, 0, 0.1, 0.1, 0.2, 0],
    #         [0, 0.6, 0, 0.1, 0.1, 0.1, 0, 0.1],
    #         [0.2, 0.1, 0, 0.2, 0.2, 0.1, 0.1, 0.1],
    #         [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0, 0.1],
    #         [0.1, 0.3, 0.1, 0, 0.3, 0, 0, 0.2],
    #     ]
    # )

    print("Steady state: ", steady_state(P))
    candidates = find_superstate_candidates(P)
    optimal = optimal_superstates(candidates, P.shape[0])
    print(optimal)

if __name__ == "__main__":
    main()
