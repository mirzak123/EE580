import unittest
import numpy as np

from markov_chains import find_superstate_candidates, is_superstate

P = np.array(
    [
        [0.1, 0, 0.1, 0.2, 0, 0.1, 0.3, 0.2],
        [0.1, 0.2, 0, 0, 0.3, 0, 0.1, 0.3],
        [0.1, 0.1, 0.1, 0.3, 0.1, 0, 0.1, 0.2],
        [0.3, 0.1, 0.2, 0, 0.1, 0.1, 0.2, 0],
        [0, 0.6, 0, 0.1, 0.1, 0.1, 0, 0.1],
        [0.2, 0.1, 0, 0.2, 0.2, 0.1, 0.1, 0.1],
        [0.3, 0.2, 0.1, 0.1, 0.1, 0.1, 0, 0.1],
        [0.1, 0.25, 0.1, 0, 0.3, 0, 0, 0.25],
    ]
)


class TestMarkovChains(unittest.TestCase):

    def test_is_superstate(self):
        self.assertEqual(is_superstate(P, [0, 3]), True)
        self.assertEqual(is_superstate(P, [6, 7]), False)

    def test_find_superstates(self):
        self.assertEqual(find_superstate_candidates(P, [0, 3]), [])


if __name__ == "__main__":
    unittest.main()
