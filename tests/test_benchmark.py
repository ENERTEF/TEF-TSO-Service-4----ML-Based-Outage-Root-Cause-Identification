from __future__ import annotations

import unittest

import pandas as pd
from service4.benchmark import classify_membership_agreement


def membership(pairs: list[tuple[int, int]]) -> pd.DataFrame:
    return pd.DataFrame(pairs, columns=["event_index", "asset_episode_id"])


class ClassifyMembershipAgreementTest(unittest.TestCase):
    def test_classifies_same_split_merged_and_one_sided_events(self) -> None:
        earlier = membership([(0, 10), (1, 10), (2, 11), (3, 11), (4, 12), (5, 13), (6, 14)])
        later = membership([(0, 20), (1, 20), (2, 21), (3, 22), (4, 23), (5, 23), (7, 24)])

        result = classify_membership_agreement(earlier, later)

        self.assertEqual(result[0], "Same episode")
        self.assertEqual(result[2], "Split in later version")
        self.assertEqual(result[4], "Merged in later version")
        self.assertEqual(result[6], "Assigned by one version only")
        self.assertEqual(result[7], "Assigned by one version only")
        self.assertEqual(len(result), 8)


if __name__ == "__main__":
    unittest.main()
