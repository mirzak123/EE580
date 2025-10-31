import numpy as np
from markov_chains import steady_state

def main():
    P = np.array(
        (
            [
                [0.75, 0.1, 0.1, 0.05],
                [0.3, 0.5, 0.1, 0.1],
                [0.15, 0.15, 0.5, 0.2],
                [0.08, 0.1, 0.15, 0.67],
            ]
        )
    )

    print("Probability matrix P:\n", P)
    print("Steady state: ", steady_state(P))


if __name__ == "__main__":
    main()
