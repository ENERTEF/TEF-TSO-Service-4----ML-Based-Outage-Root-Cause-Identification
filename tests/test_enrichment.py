from __future__ import annotations

import unittest

import pandas as pd
from service4.enrichment import RETRY_HANDOFF_COLUMNS, TRACE_HANDOFF_COLUMNS, build_clustering_input

START = pd.Timestamp("2025-01-01 00:00:00")


def logbook(rows: list[dict[str, object]]) -> pd.DataFrame:
    defaults: dict[str, object] = {
        "DevKey": "POINT_A_ZAS",
        "SifraSredstva": "100",
        "point_description": "point",
        "Stanje": pd.NA,
        "prioriteta": "A",
        "record_type": "physical_point",
        "parse_valid": True,
        "aoj": "AOJ",
        "lokacija": "LOC",
        "signal_description": "ZAŠČITA",
    }
    frame = pd.DataFrame.from_records([defaults | row for row in rows])
    string_columns = [column for column in frame.columns if column not in {"date_time", "parse_valid"}]
    return frame.astype(dict.fromkeys(string_columns, "string"))


class BuildClusteringInputTest(unittest.TestCase):
    def test_separates_incident_evidence_from_control_and_test_context(self) -> None:
        frame = logbook(
            [
                {"date_time": START, "sporocilo": "KONEC->ZAČETEK Na objektu", "Stanje": "ZAČETEK"},
                {
                    "date_time": START + pd.Timedelta(seconds=5),
                    "DevKey": "POINT_A_ODKL",
                    "signal_description": "ODKLOPNIK",
                    "sporocilo": "VKLOP->IZKLOP Komanda izdana od user na konzoli console",
                },
                {
                    "date_time": START + pd.Timedelta(seconds=7),
                    "DevKey": "POINT_A_ODKL",
                    "signal_description": "ODKLOPNIK",
                    "sporocilo": "VKLOP->IZKLOP Entered",
                },
                {
                    "date_time": START + pd.Timedelta(seconds=9),
                    "signal_description": "TESTNI SIGNAL",
                    "sporocilo": "KONEC->ZAČETEK Na objektu",
                },
            ]
        )

        result = build_clustering_input(frame).set_index("event_index")

        self.assertEqual(result.loc[0, "incident_role"], "incident_evidence")
        self.assertTrue(result.loc[0, "can_start_episode"])
        self.assertEqual(result.loc[0, "state_update_kind"], "transition")
        self.assertEqual(result.loc[0, "observed_state_after"], "ZAČETEK")
        self.assertEqual(result.loc[1, "event_family"], "control_command")
        self.assertEqual(result.loc[1, "event_actor"], "user")
        self.assertEqual(result.loc[2, "event_family"], "control_feedback")
        self.assertEqual(result.loc[3, "event_purpose"], "test")
        self.assertFalse(result.loc[[1, 2, 3], "can_start_episode"].any())
        for column in set(TRACE_HANDOFF_COLUMNS) | set(RETRY_HANDOFF_COLUMNS):
            self.assertIn(column, result.reset_index().columns)

    def test_classifies_abbreviated_protection_names_as_protection(self) -> None:
        names = {
            "POINT_FULL": "ZAŠČITA",
            "POINT_DIST": "DIST. ZAŠČ 3F",
            "POINT_OVERCURRENT": "PRETOKOV. ZAŠČ.",
            "POINT_AUTONOMOUS": "AVTON.PRETOK.ZA",
            "POINT_RELAY_FAULT": "OKV.DISTA.ZAŠČ.",
            "POINT_AUX_BREAKER": "AVT. ZAŠČ.KRMI.",
        }
        frame = logbook(
            [
                {
                    "date_time": START + pd.Timedelta(seconds=offset),
                    "DevKey": point,
                    "signal_description": name,
                    "sporocilo": "KONEC->ZAČETEK Na objektu",
                    "Stanje": "ZAČETEK",
                }
                for offset, (point, name) in enumerate(names.items())
            ]
        )

        families = build_clustering_input(frame).set_index("DevKey")["point_family"]

        for point in ("POINT_FULL", "POINT_DIST", "POINT_OVERCURRENT", "POINT_AUTONOMOUS"):
            self.assertEqual(families[point], "protection", point)
        for point in ("POINT_RELAY_FAULT", "POINT_AUX_BREAKER"):
            self.assertNotEqual(families[point], "protection", point)


if __name__ == "__main__":
    unittest.main()
