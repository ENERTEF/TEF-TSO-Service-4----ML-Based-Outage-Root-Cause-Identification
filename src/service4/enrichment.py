"""Enrich the parsed SCADA logbook into the state-machine clustering input.

This is the package form of the enrichment stage that produces
``service4-clustering-input-v1``. Every row is classified by origin, purpose and incident
role; rows relevant to the state machine are kept with their device-state trace and retry
timing features. Context rows remain available as context and never become incident
evidence by accident.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Final

import pandas as pd

from service4.artifacts import file_sha256, find_project_root

CLUSTERING_INPUT_SCHEMA_VERSION: Final[int] = 1
CLUSTERING_INPUT_NAME: Final[str] = "service4-clustering-input-v1"

FAST_RETRY_MAX: Final[pd.Timedelta] = pd.Timedelta(seconds=10)
DELAYED_RETRY_MIN: Final[pd.Timedelta] = pd.Timedelta(seconds=20)
DELAYED_RETRY_MAX: Final[pd.Timedelta] = pd.Timedelta(seconds=45)

PROTECTION_NAME_PATTERN: Final[str] = r"ZAŠČIT|KRATK|DIST\.Z|SPROŽ|BUCHHOLZ|ZEMELJSKI STIK|ZEMLJOST|APV"
# Point names also abbreviate protection functions, which the full-word pattern misses
# (for example "DIST. ZAŠČ 3F", "PRETOKOV. ZAŠČ.", "USM.OBČUT.ZEM.Z").
ABBREVIATED_PROTECTION_PATTERN: Final[str] = r"ZAŠČ|ZAŠ\.|ZAŠ$|\bZŠ\b|DIST\. |DIF\.Z\.|ZEM\. STIK|ZEM\.Z$|PRETOK\.ZA$"
# Abbreviated names that report protection equipment health, supply, communication or
# configuration rather than a protection operation.
NON_OPERATION_PROTECTION_PATTERN: Final[str] = (
    r"^OKV|OKV\.|OKVA|^I\.A\.|^I\.KO\.|^AVT[. ]|ETH|^E\.SW|^KOM\.|NASTAV|BLOK|NI PRIP|IZPAD|ZVE\.|POGON|NAPAJ|RAČ\.POL|OMOG"
)

STATE_TOKEN_PATTERN: Final[str] = r"[A-ZČŠŽ]+\.?"
STATE_PATH_PATTERN: Final[str] = (
    rf"(?P<state_path>"
    rf"{STATE_TOKEN_PATTERN}"
    rf"(?:\s*->\s*{STATE_TOKEN_PATTERN})+"
    rf")"
)
STATE_MACHINE_CONTEXT_PURPOSES: Final[frozenset[str]] = frozenset(
    {
        "measurement_monitoring",
        "supervision_management",
        "communication_management",
        "calculation_management",
        "annotation_management",
        "limit_management",
        "alarm_management",
        "test",
        "telemetry_health",
        "infrastructure_health",
        "equipment_motion",
    }
)
# Operator, console and service-account identifiers in classification rules are compared by SHA-256
# so they stay out of the public source; the delivered logbook still carries the plain values.
COMMUNICATION_RECALCULATION_ACTOR_SHA256: Final[str] = (
    "d940b56413af584806504ea58f1f7c0b6da2a1ea2dc6733d32117427c7c83936"
)
COMMUNICATION_RECALCULATION_CONSOLE_SHA256: Final[str] = (
    "65b1f75779ba917e6451a31004497747afca2a6a2b5be634544fec861e48321c"
)
MANUAL_OVERRIDE_ACTOR_SHA256: Final[str] = "9c4f64c59a6209142c1ae3441d969824ea66701a9877fa6e0a8381ea785f1a6f"
MANUAL_OVERRIDE_CONSOLE_SHA256: Final[str] = "3e9fba843cde27bd9ec0693ad821f359c5e0de818610f6baa4d6cb5ce32ba38c"
DAP_CHATTER_ACTION_SHA256: Final[str] = "95c749911f5b6ebd7884f759c1ebcf20a35a8f27821ef2f7797c3b88f65f3cdb"
DAP_CHATTER_NOTIFICATION_SHA256: Final[str] = "ec84d5fdcbccd9ef84ca7eafef2438894efc751ca444efd2a5ff8a38dd5f7ecf"

TRACE_HANDOFF_COLUMNS: Final[tuple[str, ...]] = (
    "event_index",
    "observed_state_after",
    "observed_state_source",
    "snapshot_state_from_message",
    "state_observation_resolved",
    "observation_number",
    "previous_observation_time",
    "seconds_since_previous_observation",
    "previous_observed_state",
    "same_timestamp_as_previous",
    "state_changed",
    "canonical_self_transition",
    "transition_source_matches_previous",
    "sequence_relation",
    "state_segment_number",
    "observation_gap_band",
    "prior_context_event_index",
    "prior_context_time",
    "prior_context_family",
    "seconds_since_prior_context",
)
RETRY_HANDOFF_COLUMNS: Final[tuple[str, ...]] = (
    "event_index",
    "alternating_cycle_candidate",
    "alternating_cycle_seconds",
    "alternating_cycle_timing",
    "two_stage_retry_timing_candidate",
)


def _matches_sha256(values: pd.Series, digest: str) -> pd.Series:
    """Return a boolean mask of values whose UTF-8 SHA-256 digest equals ``digest``."""
    matching = {
        value for value in values.dropna().unique() if hashlib.sha256(value.encode("utf-8")).hexdigest() == digest
    }
    return values.isin(matching).fillna(False).astype(bool)


def classify_logbook(logbook: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Classify every logbook row; return the enriched rows and the row-aligned rule flags."""
    message = logbook["sporocilo"].astype("string")
    signal_description = logbook["signal_description"].astype("string").str.strip()
    description = signal_description
    record_type = logbook["record_type"].astype("string")
    aoj = logbook["aoj"].astype("string")

    # The three labels answer separate questions:
    # - origin: what produced the row?
    # - purpose: why does this type of row exist?
    # - role: how should incident construction use it?
    is_alarm_workflow = (
        message.str.startswith('Alarm "', na=False)
        | message.str.contains("potrjen od", regex=False, na=False)
        | message.str.contains("zbrisan od", regex=False, na=False)
        | message.str.contains("Alarmiranje onemogočeno od uporabnika", case=False, regex=False, na=False)
        | message.str.contains("Alarmiranje omogočeno od uporabnika", case=False, regex=False, na=False)
    ).fillna(False)
    is_dap_chatter_action = _matches_sha256(message, DAP_CHATTER_ACTION_SHA256)
    is_dap_chatter_notification = _matches_sha256(message, DAP_CHATTER_NOTIFICATION_SHA256)
    is_dap_chatter_suppression = is_dap_chatter_action | is_dap_chatter_notification
    supervision_fields = message.str.extract(
        r"^Nadzor (?P<state>omogočen|onemogočen) od (?P<actor>\S+) na konzoli (?P<console>\S+)"
        r'(?:\s+"(?P<reason>.*)")?\s*$'
    )
    is_supervision_workflow = supervision_fields["state"].notna()
    supervision_state = (
        supervision_fields["state"].map({"omogočen": "enabled", "onemogočen": "disabled"}).astype("string")
    )
    supervision_actor = supervision_fields["actor"].astype("string")
    supervision_console = supervision_fields["console"].astype("string")
    supervision_reason = supervision_fields["reason"].astype("string").str.strip().mask(lambda value: value.eq(""))
    gateway_connection_fields = message.str.extract(
        r"^Povezava (?P<endpoint>\S+\.RTU_RCV) "
        r"(?P<action>Aktivirana|Omogočena|Onemogočena) od (?P<actor>\S+) na (?P<host>\S+)\s*$"
    )
    rtu_toggle_fields = message.str.extract(r"^(?P<action>Omogoči|Onemogoči) od (?P<actor>\S+) na (?P<host>\S+)\s*$")
    is_rtu_toggle = rtu_toggle_fields["action"].notna() & logbook["DevKey"].astype("string").str.contains(
        r"\.RTU(?:_|$)", regex=True, na=False
    )
    is_communication_management_action = gateway_connection_fields["action"].notna() | is_rtu_toggle
    communication_action = (
        gateway_connection_fields["action"]
        .combine_first(rtu_toggle_fields["action"])
        .map(
            {
                "Aktivirana": "activated",
                "Omogočena": "enabled",
                "Omogoči": "enabled",
                "Onemogočena": "disabled",
                "Onemogoči": "disabled",
            }
        )
        .astype("string")
    )
    communication_actor = gateway_connection_fields["actor"].combine_first(rtu_toggle_fields["actor"]).astype("string")
    communication_host = gateway_connection_fields["host"].combine_first(rtu_toggle_fields["host"]).astype("string")
    communication_endpoint = (
        gateway_connection_fields["endpoint"]
        .astype("string")
        .where(gateway_connection_fields["endpoint"].notna(), logbook["DevKey"].astype("string"))
        .where(is_communication_management_action)
    )
    is_rtu_disable_action = is_rtu_toggle & communication_action.eq("disabled").fillna(False)
    is_rtu_disabled_feedback = (
        record_type.eq("physical_point").fillna(False)
        & message.eq("DISABLED").fillna(False)
        & logbook["DevKey"].astype("string").str.contains(r"\.RTU(?:_|$)", regex=True, na=False)
    )
    rtu_disabled_targets = pd.DataFrame(
        {
            "communication_feedback_index": logbook.index[is_rtu_disabled_feedback],
            "date_time": logbook.loc[is_rtu_disabled_feedback, "date_time"],
            "DevKey": logbook.loc[is_rtu_disabled_feedback, "DevKey"],
        }
    ).dropna(subset=["date_time", "DevKey"])
    rtu_disable_actions = pd.DataFrame(
        {
            "communication_command_index": logbook.index[is_rtu_disable_action],
            "command_time": logbook.loc[is_rtu_disable_action, "date_time"],
            "DevKey": logbook.loc[is_rtu_disable_action, "DevKey"],
            "communication_actor": communication_actor.loc[is_rtu_disable_action],
            "communication_host": communication_host.loc[is_rtu_disable_action],
        }
    ).dropna(subset=["command_time", "DevKey"])
    rtu_disabled_links = pd.merge_asof(
        rtu_disabled_targets.sort_values(["date_time", "DevKey"]),
        rtu_disable_actions.sort_values(["command_time", "DevKey"]),
        left_on="date_time",
        right_on="command_time",
        by="DevKey",
        direction="backward",
        tolerance=pd.Timedelta(seconds=1),
    ).set_index("communication_feedback_index")
    communication_command_index = pd.Series(pd.NA, index=logbook.index, dtype="Int64")
    communication_feedback_seconds = pd.Series(pd.NA, index=logbook.index, dtype="Float64")
    linked_rtu_disabled = rtu_disabled_links["communication_command_index"].notna()
    linked_rtu_disabled_index = rtu_disabled_links.index[linked_rtu_disabled]
    communication_command_index.loc[linked_rtu_disabled_index] = rtu_disabled_links.loc[
        linked_rtu_disabled, "communication_command_index"
    ].astype("Int64")
    communication_feedback_seconds.loc[linked_rtu_disabled_index] = (
        rtu_disabled_links.loc[linked_rtu_disabled, "date_time"]
        - rtu_disabled_links.loc[linked_rtu_disabled, "command_time"]
    ).dt.total_seconds()
    communication_action.loc[linked_rtu_disabled_index] = "disabled"
    communication_actor.loc[linked_rtu_disabled_index] = rtu_disabled_links.loc[
        linked_rtu_disabled, "communication_actor"
    ]
    communication_host.loc[linked_rtu_disabled_index] = rtu_disabled_links.loc[
        linked_rtu_disabled, "communication_host"
    ]
    communication_endpoint.loc[linked_rtu_disabled_index] = logbook.loc[linked_rtu_disabled_index, "DevKey"]
    is_communication_management = is_communication_management_action | is_rtu_disabled_feedback

    recalculation_fields = message.str.extract(
        r"^Preračunavanje (?P<state>omogočeno|onemogočeno) od uporabnik(?:a)? "
        r'(?P<actor>\S+) na konzoli (?P<console>\S+)(?:\s+"(?P<reason>.*)")?\s*$'
    )
    is_recalculation_workflow = recalculation_fields["state"].notna()
    is_communication_recalculation = (
        is_recalculation_workflow
        & _matches_sha256(recalculation_fields["actor"].str.casefold(), COMMUNICATION_RECALCULATION_ACTOR_SHA256)
        & _matches_sha256(recalculation_fields["console"].str.casefold(), COMMUNICATION_RECALCULATION_CONSOLE_SHA256)
        & description.eq("IZPAD KOMUN.").fillna(False)
    )
    is_manual_override_recalculation = (
        is_recalculation_workflow
        & _matches_sha256(recalculation_fields["actor"].str.casefold(), MANUAL_OVERRIDE_ACTOR_SHA256)
        & _matches_sha256(recalculation_fields["console"].str.casefold(), MANUAL_OVERRIDE_CONSOLE_SHA256)
        & description.eq("ZBIR. LOČILNIK").fillna(False)
    )
    is_supported_recalculation = is_communication_recalculation | is_manual_override_recalculation
    recalculation_state = (
        recalculation_fields["state"].map({"omogočeno": "enabled", "onemogočeno": "disabled"}).astype("string")
    )
    recalculation_actor = recalculation_fields["actor"].astype("string")
    recalculation_console = recalculation_fields["console"].astype("string")
    recalculation_reason = recalculation_fields["reason"].astype("string").str.strip().mask(lambda value: value.eq(""))
    recalculation_mode = pd.Series(pd.NA, index=logbook.index, dtype="string")
    recalculation_mode.loc[is_communication_recalculation] = "communication_loss"
    recalculation_mode.loc[is_manual_override_recalculation] = "manual_value_override"
    annotation_fields = message.str.extract(
        r"^Opomba (?P<action>dodana|spremenjena|zbrisana) od uporabnika "
        r'(?P<actor>\S+) na konzoli (?P<console>\S+)\s+"(?P<text>.*)"\s*$'
    )
    is_annotation_workflow = annotation_fields["action"].notna()
    annotation_action = (
        annotation_fields["action"]
        .map({"dodana": "added", "spremenjena": "changed", "zbrisana": "deleted"})
        .astype("string")
    )
    annotation_actor = annotation_fields["actor"].astype("string")
    annotation_console = annotation_fields["console"].astype("string")
    annotation_text = annotation_fields["text"].astype("string").str.strip().mask(lambda value: value.eq(""))
    limit_fields = message.str.extract(
        r"^(?P<direction>Zgornja|Spodnja) "
        r"(?P<duration>delovna|kratkotrajna|dolgotrajna)"
        r"(?P<emergency> zasilna)? limita "
        r"(?:(?P<toggle>omogočena|onemogočena)|"
        r"spremenjena (?:(?:od (?P<previous>-?\d+(?:\.\d+)?) na)|na) "
        r"(?P<new>-?\d+(?:\.\d+)?) (?P<unit>[A-Za-z]+)) "
        r"od (?:uporabnika )?(?P<actor>\S+) na konzoli (?P<console>\S+)\s*$"
    )
    is_limit_management = limit_fields["direction"].notna()
    limit_direction = limit_fields["direction"].map({"Zgornja": "upper", "Spodnja": "lower"}).astype("string")
    limit_duration = (
        limit_fields["duration"]
        .map({"delovna": "operating", "kratkotrajna": "short_term", "dolgotrajna": "long_term"})
        .astype("string")
    )
    limit_emergency = limit_fields["emergency"].notna().astype("boolean").where(is_limit_management)
    limit_action = limit_fields["toggle"].map({"omogočena": "enabled", "onemogočena": "disabled"}).astype("string")
    limit_action.loc[limit_fields["new"].notna()] = "changed"
    limit_previous_value = pd.to_numeric(limit_fields["previous"], errors="coerce").astype("Float64")
    limit_new_value = pd.to_numeric(limit_fields["new"], errors="coerce").astype("Float64")
    limit_unit = limit_fields["unit"].astype("string")
    limit_actor = limit_fields["actor"].astype("string")
    limit_console = limit_fields["console"].astype("string")
    alarm_repeat_fields = message.str.extract(
        r"^Ponovitev alarma (?P<state>omogočeno|onemogočeno) "
        r"od (?P<actor>\S+) na konzoli (?P<console>\S+)\s*$"
    )
    is_alarm_repeat_management = alarm_repeat_fields["state"].notna()
    alarm_repeat_state = (
        alarm_repeat_fields["state"].map({"omogočeno": "enabled", "onemogočeno": "disabled"}).astype("string")
    )
    alarm_repeat_actor = alarm_repeat_fields["actor"].astype("string")
    alarm_repeat_console = alarm_repeat_fields["console"].astype("string")
    is_normal_state_configuration_action = message.str.startswith("Normalno stanje", na=False).fillna(
        False
    ) & message.str.contains("od uporabnika", case=False, regex=False, na=False).fillna(False)
    is_normal_state_change_notification = record_type.eq("physical_point").fillna(False) & message.str.fullmatch(
        r"\S+ (?:Normalno stanje spremenjeno|Normal State Changed)", na=False
    ).fillna(False)
    is_manual_interaction = (
        message.str.contains("Ročni vnos", case=False, regex=False, na=False)
        | message.str.contains("Ročno spreminjanje od uporabnika", case=False, regex=False, na=False)
        | is_normal_state_configuration_action
    ).fillna(False)
    is_control_action = (
        message.str.contains("Komanda izdana od", case=False, regex=False, na=False)
        | message.str.contains("poizkušeno od", case=False, regex=False, na=False)
    ).fillna(False)
    is_entered_control_feedback = record_type.eq("physical_point").fillna(False) & message.str.fullmatch(
        r"\S+->\S+ Entered", na=False
    ).fillna(False)
    is_regulator_control_feedback = (
        record_type.eq("physical_point").fillna(False)
        & description.str.startswith("REGUL", na=False).fillna(False)
        & message.str.fullmatch(r"(?:NIŽJE->VIŠJE|VIŠJE->NIŽJE) Entered", na=False).fillna(False)
    )
    is_command_consequence = (
        message.str.contains("posledica komande", case=False, regex=False, na=False).fillna(False)
        | is_entered_control_feedback
        | is_regulator_control_feedback
        | is_normal_state_change_notification
    )
    regulator_control_state = pd.Series(pd.NA, index=logbook.index, dtype="string")
    regulator_control_state.loc[is_regulator_control_feedback] = message.loc[
        is_regulator_control_feedback
    ].str.extract(r"->(VIŠJE|NIŽJE) Entered$", expand=False)
    control_feedback_state = message.str.extract(r"->(\S+) Entered$", expand=False).astype("string")
    control_feedback_state = control_feedback_state.where(is_entered_control_feedback).mask(
        control_feedback_state.eq(".")
    )
    control_feedback_path = message.str.extract(r"^(\S+->\S+) Entered$", expand=False).astype("string")
    issued_command_path = message.str.extract(r"^(\S+->\S+) Komanda izdana od", expand=False).astype("string")
    is_issued_command = issued_command_path.notna()
    entered_targets = pd.DataFrame(
        {
            "control_feedback_event_index": logbook.index[is_entered_control_feedback],
            "date_time": logbook.loc[is_entered_control_feedback, "date_time"],
            "DevKey": logbook.loc[is_entered_control_feedback, "DevKey"],
            "control_feedback_path": control_feedback_path.loc[is_entered_control_feedback],
        }
    ).dropna(subset=["date_time", "DevKey"])
    issued_commands = pd.DataFrame(
        {
            "control_feedback_command_index": logbook.index[is_issued_command],
            "command_time": logbook.loc[is_issued_command, "date_time"],
            "DevKey": logbook.loc[is_issued_command, "DevKey"],
            "issued_command_path": issued_command_path.loc[is_issued_command],
        }
    ).dropna(subset=["command_time", "DevKey"])
    control_feedback_links = pd.merge_asof(
        entered_targets.sort_values(["date_time", "DevKey"]),
        issued_commands.sort_values(["command_time", "DevKey"]),
        left_on="date_time",
        right_on="command_time",
        by="DevKey",
        direction="backward",
        tolerance=pd.Timedelta(seconds=10),
    ).set_index("control_feedback_event_index")
    control_feedback_seconds = pd.Series(pd.NA, index=logbook.index, dtype="Float64")
    control_feedback_command_index = pd.Series(pd.NA, index=logbook.index, dtype="Int64")
    linked_control_feedback = control_feedback_links["control_feedback_command_index"].notna()
    linked_control_feedback_index = control_feedback_links.index[linked_control_feedback]
    control_feedback_seconds.loc[linked_control_feedback_index] = (
        control_feedback_links.loc[linked_control_feedback, "date_time"]
        - control_feedback_links.loc[linked_control_feedback, "command_time"]
    ).dt.total_seconds()
    control_feedback_command_index.loc[linked_control_feedback_index] = control_feedback_links.loc[
        linked_control_feedback, "control_feedback_command_index"
    ].astype("Int64")
    is_object_report = message.str.contains("Na objektu", regex=False, na=False).fillna(False)
    is_refresh_report = message.str.contains("Osveževanje omogočeno", case=False, regex=False, na=False).fillna(False)
    is_timestamp_adjusted_report = message.str.contains(
        "Časovna znamka prilagojena namesto", case=False, regex=False, na=False
    ).fillna(False)
    is_field_report = message.str.contains(" Field -", regex=False, na=False).fillna(False)
    is_scan_enabled_report = record_type.eq("physical_point").fillna(False) & message.str.fullmatch(
        r".+ Scan Enabled -\s*", na=False
    ).fillna(False)
    is_system_housekeeping = (
        message.str.contains("Osveževanje", case=False, regex=False, na=False)
        | message.str.contains("Calculation", case=False, regex=False, na=False)
    ).fillna(False)
    is_test_mode_workflow = message.str.contains("Testni način", case=False, regex=False, na=False).fillna(False)
    is_test_context = (
        description.str.startswith(("TESTNI SIGNAL", "TESTNA KOMANDA"), na=False).fillna(False)
        | description.eq("P TESTEN").fillna(False)
        | is_test_mode_workflow
    )
    is_telemetry_health = description.str.startswith(("IZPAD ZVEZE", "LR SLABA BAT"), na=False).fillna(False)
    is_physical_point = record_type.eq("physical_point").fillna(False)
    is_infrastructure_health = message.isin(["UP", "DOWN"]).fillna(False) & aoj.str.startswith(
        "COMMS", na=False
    ).fillna(False)
    infrastructure_state = pd.Series(pd.NA, index=logbook.index, dtype="string")
    infrastructure_state.loc[is_infrastructure_health & message.eq("UP").fillna(False)] = "available"
    infrastructure_state.loc[is_infrastructure_health & message.eq("DOWN").fillna(False)] = "unavailable"
    is_equipment_motion = message.isin(["Prekoračen max čas prehoda", "Prehod normalen"]).fillna(False)
    equipment_motion_state = pd.Series(pd.NA, index=logbook.index, dtype="string")
    equipment_motion_state.loc[message.eq("Prekoračen max čas prehoda").fillna(False)] = "timed_out"
    equipment_motion_state.loc[message.eq("Prehod normalen").fillna(False)] = "normal"

    # Scan Enabled is a system evaluation of a point when scanning resumes. Link it to the
    # nearest qualifying event on the same equipment family, but retain the link as a candidate.
    scan_equipment_key = logbook["DevKey"].astype("string").str.replace(r"_[A-Z0-9]+$", "", regex=True)
    is_switching_signal = description.str.contains(
        r"ODKLOPNIK|LOČILNIK|STIKALO", case=False, regex=True, na=False
    ).fillna(False)
    is_manual_switching_evidence = is_switching_signal & (
        is_control_action | message.str.contains("posledica komande", case=False, regex=False, na=False).fillna(False)
    )
    is_communication_recovery_evidence = description.str.contains(
        r"IZPAD ZVEZE|IZP\.KOM|NAPAKA NA KP|KOMUNIK", case=False, regex=True, na=False
    ).fillna(False) & message.str.contains(r"ZAČETEK->KONEC|^KONEC(?:\s|$)", regex=True, na=False).fillna(False)
    is_protection_evidence = description.str.contains(
        PROTECTION_NAME_PATTERN, case=False, regex=True, na=False
    ).fillna(False) | (
        description.str.contains(ABBREVIATED_PROTECTION_PATTERN, case=False, regex=True, na=False).fillna(False)
        & ~description.str.contains(NON_OPERATION_PROTECTION_PATTERN, case=False, regex=True, na=False).fillna(False)
    )
    is_switching_evidence = is_switching_signal & message.str.contains("->", regex=False, na=False).fillna(False)

    scan_trigger_evidence_type = pd.Series(pd.NA, index=logbook.index, dtype="string")
    scan_trigger_evidence_type.loc[is_switching_evidence] = "automatic_trip_or_switching"
    scan_trigger_evidence_type.loc[is_protection_evidence] = "protection_event"
    scan_trigger_evidence_type.loc[is_refresh_report] = "system_scan_reenable"
    scan_trigger_evidence_type.loc[is_communication_recovery_evidence] = "communication_recovery"
    scan_trigger_evidence_type.loc[is_manual_switching_evidence] = "manual_switching"
    scan_trigger_evidence_type.loc[is_scan_enabled_report] = pd.NA

    scan_trigger_candidate = pd.Series(pd.NA, index=logbook.index, dtype="string")
    scan_trigger_seconds = pd.Series(pd.NA, index=logbook.index, dtype="Float64")
    scan_trigger_confidence = pd.Series(pd.NA, index=logbook.index, dtype="string")
    scan_trigger_event_index = pd.Series(pd.NA, index=logbook.index, dtype="Int64")
    scan_trigger_candidate.loc[is_scan_enabled_report] = "unknown"
    scan_trigger_confidence.loc[is_scan_enabled_report] = "unknown"

    scan_targets = pd.DataFrame(
        {
            "scan_event_index": logbook.index[is_scan_enabled_report],
            "date_time": logbook.loc[is_scan_enabled_report, "date_time"],
            "scan_equipment_key": scan_equipment_key.loc[is_scan_enabled_report],
        }
    ).dropna(subset=["date_time", "scan_equipment_key"])
    scan_evidence = pd.DataFrame(
        {
            "scan_trigger_event_index": logbook.index[scan_trigger_evidence_type.notna()],
            "date_time": logbook.loc[scan_trigger_evidence_type.notna(), "date_time"],
            "scan_equipment_key": scan_equipment_key.loc[scan_trigger_evidence_type.notna()],
            "scan_trigger_time": logbook.loc[scan_trigger_evidence_type.notna(), "date_time"],
            "scan_trigger_candidate": scan_trigger_evidence_type.loc[scan_trigger_evidence_type.notna()],
        }
    ).dropna(subset=["date_time", "scan_equipment_key"])
    scan_links = pd.merge_asof(
        scan_targets.sort_values(["date_time", "scan_equipment_key"]),
        scan_evidence.sort_values(["date_time", "scan_equipment_key"]),
        on="date_time",
        by="scan_equipment_key",
        direction="backward",
        tolerance=pd.Timedelta(minutes=10),
    ).set_index("scan_event_index")
    has_scan_trigger = scan_links["scan_trigger_event_index"].notna()
    matched_scan_links = scan_links.loc[has_scan_trigger]
    matched_scan_index = matched_scan_links.index
    matched_scan_seconds = (
        matched_scan_links["date_time"] - matched_scan_links["scan_trigger_time"]
    ).dt.total_seconds()
    scan_trigger_candidate.loc[matched_scan_index] = matched_scan_links["scan_trigger_candidate"]
    scan_trigger_seconds.loc[matched_scan_index] = matched_scan_seconds
    scan_trigger_event_index.loc[matched_scan_index] = matched_scan_links["scan_trigger_event_index"].astype("Int64")
    scan_trigger_confidence.loc[matched_scan_index] = "low"
    scan_trigger_confidence.loc[matched_scan_index[matched_scan_seconds.le(60)]] = "medium"
    scan_trigger_confidence.loc[matched_scan_index[matched_scan_seconds.le(10)]] = "high"

    event_origin = pd.Series("unknown", index=logbook.index, dtype="string")
    event_origin.loc[record_type.isin(["application", "derived_record"]).fillna(False)] = "system"
    event_origin.loc[is_physical_point & (is_object_report | is_field_report)] = "automatic_device"
    event_origin.loc[is_infrastructure_health] = "infrastructure_monitor"
    event_origin.loc[is_equipment_motion] = "automatic_device"
    event_origin.loc[is_command_consequence] = "command_consequence"
    event_origin.loc[is_control_action] = "control_action"
    event_origin.loc[is_alarm_workflow | is_manual_interaction] = "operator_workflow"
    event_origin.loc[is_supervision_workflow] = "operator_workflow"
    event_origin.loc[is_communication_management_action] = "operator_workflow"
    event_origin.loc[is_rtu_disabled_feedback] = "command_consequence"
    event_origin.loc[is_supported_recalculation] = "operator_workflow"
    event_origin.loc[is_annotation_workflow] = "operator_workflow"
    event_origin.loc[is_limit_management] = "operator_workflow"
    event_origin.loc[is_alarm_repeat_management] = "operator_workflow"
    event_origin.loc[is_dap_chatter_notification] = "command_consequence"
    event_origin.loc[is_dap_chatter_action] = "system"
    event_origin.loc[is_scan_enabled_report] = "system"

    event_purpose = pd.Series("unknown", index=logbook.index, dtype="string")
    event_purpose.loc[event_origin.eq("automatic_device").fillna(False)] = "operational"
    event_purpose.loc[event_origin.isin(["control_action", "command_consequence"]).fillna(False)] = "control"
    event_purpose.loc[event_origin.eq("operator_workflow").fillna(False)] = "workflow"
    event_purpose.loc[is_normal_state_configuration_action | is_normal_state_change_notification] = "workflow"
    event_purpose.loc[is_infrastructure_health] = "infrastructure_health"
    event_purpose.loc[is_equipment_motion] = "equipment_motion"
    event_purpose.loc[is_system_housekeeping] = "system_housekeeping"
    event_purpose.loc[is_telemetry_health] = "telemetry_health"
    event_purpose.loc[is_test_context] = "test"
    event_purpose.loc[is_dap_chatter_suppression] = "alarm_management"
    event_purpose.loc[is_supervision_workflow] = "supervision_management"
    event_purpose.loc[is_communication_management] = "communication_management"
    event_purpose.loc[is_supported_recalculation] = "calculation_management"
    event_purpose.loc[is_annotation_workflow] = "annotation_management"
    event_purpose.loc[is_limit_management] = "limit_management"
    event_purpose.loc[is_alarm_repeat_management] = "alarm_management"
    event_purpose.loc[is_scan_enabled_report & ~is_test_context] = "measurement_monitoring"

    report_mode = pd.Series("other", index=logbook.index, dtype="string")
    report_mode.loc[is_object_report] = "direct"
    report_mode.loc[is_refresh_report] = "refresh"
    report_mode.loc[is_timestamp_adjusted_report] = "timestamp_adjusted"
    report_mode.loc[is_scan_enabled_report] = "scan_enabled"
    report_mode.loc[
        is_alarm_workflow
        | is_manual_interaction
        | is_control_action
        | is_entered_control_feedback
        | is_test_mode_workflow
        | is_dap_chatter_suppression
        | is_normal_state_change_notification
        | is_supervision_workflow
        | is_communication_management
        | is_supported_recalculation
        | is_annotation_workflow
        | is_limit_management
        | is_alarm_repeat_management
    ] = "workflow"

    incident_role = pd.Series("review", index=logbook.index, dtype="string")
    incident_role.loc[event_origin.ne("unknown").fillna(False) | event_purpose.eq("test").fillna(False)] = "context"
    incident_role.loc[event_purpose.isin(["system_housekeeping", "telemetry_health"]).fillna(False)] = "noise"

    # Only parsed, direct, operational device reports are positive incident evidence.
    # Context rows remain available for later vetoes and causal interpretation.
    is_incident_evidence = (
        logbook["parse_valid"].fillna(False)
        & is_physical_point
        & event_origin.eq("automatic_device").fillna(False)
        & event_purpose.eq("operational").fillna(False)
        & report_mode.isin(["direct", "timestamp_adjusted"]).fillna(False)
    )
    incident_role.loc[is_incident_evidence] = "incident_evidence"

    # Confidence describes support for the semantic classification, not incident probability or causality.
    classification_rule = pd.Series("unresolved", index=logbook.index, dtype="string")
    classification_confidence = pd.Series("low", index=logbook.index, dtype="string")

    def assign_classification(mask: pd.Series, rule: str, confidence: str) -> None:
        classification_rule.loc[mask.fillna(False)] = rule
        classification_confidence.loc[mask.fillna(False)] = confidence

    # Broad fallbacks are assigned first; exact and independently linked families override them.
    assign_classification(event_origin.eq("system"), "system_record_type", "low")
    assign_classification(event_origin.eq("automatic_device"), "automatic_device_report", "medium")
    assign_classification(event_origin.eq("infrastructure_monitor"), "infrastructure_status", "high")
    assign_classification(event_origin.eq("control_action"), "control_action_text", "high")
    assign_classification(event_origin.eq("command_consequence"), "command_consequence_text", "medium")
    assign_classification(event_origin.eq("operator_workflow"), "operator_workflow_text", "medium")
    assign_classification(is_system_housekeeping, "system_housekeeping_text", "high")
    assign_classification(is_telemetry_health, "telemetry_health_signal", "high")
    assign_classification(is_test_context, "explicit_test_context", "high")
    assign_classification(is_alarm_workflow, "alarm_workflow_text", "high")
    assign_classification(is_manual_interaction, "manual_interaction_text", "high")
    assign_classification(is_equipment_motion, "equipment_motion_diagnostic", "high")
    assign_classification(is_normal_state_change_notification, "normal_state_change_notification", "high")
    assign_classification(is_dap_chatter_suppression, "dap_chatter_suppression", "high")
    assign_classification(is_scan_enabled_report, "scan_enabled_evaluation", "medium")
    assign_classification(is_entered_control_feedback, "entered_feedback_with_command_link", "high")
    assign_classification(is_supervision_workflow, "point_supervision_workflow", "medium")
    assign_classification(is_communication_management_action, "rtu_communication_management", "medium")
    assign_classification(is_rtu_disabled_feedback, "rtu_disabled_feedback_linked", "high")
    assign_classification(is_communication_recalculation, "communication_loss_recalculation", "medium")
    assign_classification(is_manual_override_recalculation, "manual_value_recalculation_override", "high")
    assign_classification(is_annotation_workflow, "operator_annotation_workflow", "high")
    assign_classification(is_limit_management, "measurement_limit_management", "high")
    assign_classification(is_alarm_repeat_management, "alarm_repeat_management", "high")

    logbook_enriched = logbook.assign(
        signal_description=signal_description,
        report_mode=report_mode,
        event_origin=event_origin,
        event_purpose=event_purpose,
        incident_role=incident_role,
        classification_rule=classification_rule,
        classification_confidence=classification_confidence,
        infrastructure_state=infrastructure_state,
        equipment_motion_state=equipment_motion_state,
        regulator_control_state=regulator_control_state,
        control_feedback_state=control_feedback_state,
        control_feedback_seconds=control_feedback_seconds,
        control_feedback_command_index=control_feedback_command_index,
        scan_trigger_candidate=scan_trigger_candidate,
        scan_trigger_seconds=scan_trigger_seconds,
        scan_trigger_confidence=scan_trigger_confidence,
        scan_trigger_event_index=scan_trigger_event_index,
        supervision_state=supervision_state,
        supervision_actor=supervision_actor,
        supervision_console=supervision_console,
        supervision_reason=supervision_reason,
        communication_action=communication_action,
        communication_actor=communication_actor,
        communication_host=communication_host,
        communication_endpoint=communication_endpoint,
        communication_command_index=communication_command_index,
        communication_feedback_seconds=communication_feedback_seconds,
        recalculation_state=recalculation_state,
        recalculation_mode=recalculation_mode,
        recalculation_actor=recalculation_actor,
        recalculation_console=recalculation_console,
        recalculation_reason=recalculation_reason,
        annotation_action=annotation_action,
        annotation_actor=annotation_actor,
        annotation_console=annotation_console,
        annotation_text=annotation_text,
        limit_direction=limit_direction,
        limit_duration=limit_duration,
        limit_emergency=limit_emergency,
        limit_action=limit_action,
        limit_previous_value=limit_previous_value,
        limit_new_value=limit_new_value,
        limit_unit=limit_unit,
        limit_actor=limit_actor,
        limit_console=limit_console,
        alarm_repeat_state=alarm_repeat_state,
        alarm_repeat_actor=alarm_repeat_actor,
        alarm_repeat_console=alarm_repeat_console,
    )

    assert len(logbook_enriched) == len(logbook)
    assert logbook_enriched[["event_origin", "event_purpose", "incident_role"]].notna().all().all()
    assert logbook_enriched["report_mode"].notna().all()
    assert logbook_enriched[["classification_rule", "classification_confidence"]].notna().all().all()
    assert classification_confidence.isin(["high", "medium", "low"]).all()
    assert scan_trigger_seconds.dropna().between(0, 600).all()
    assert linked_control_feedback.all()
    assert control_feedback_links["control_feedback_path"].eq(control_feedback_links["issued_command_path"]).all()
    assert linked_rtu_disabled.all()

    flags = pd.DataFrame(
        {
            "is_control_action": is_control_action,
            "is_command_consequence": is_command_consequence,
            "is_manual_interaction": is_manual_interaction,
            "is_equipment_motion": is_equipment_motion,
            "is_infrastructure_health": is_infrastructure_health,
            "is_telemetry_health": is_telemetry_health,
            "is_test_context": is_test_context,
            "is_scan_enabled_report": is_scan_enabled_report,
            "is_annotation_workflow": is_annotation_workflow,
            "is_field_report": is_field_report,
            "is_switching_signal": is_switching_signal,
            "is_protection_evidence": is_protection_evidence,
        }
    )
    return logbook_enriched, flags


def build_state_machine_events(logbook_enriched: pd.DataFrame, flags: pd.DataFrame) -> pd.DataFrame:
    """Select state-machine-relevant rows and derive their transition and role features."""
    is_control_action = flags["is_control_action"]
    is_command_consequence = flags["is_command_consequence"]
    is_manual_interaction = flags["is_manual_interaction"]
    is_equipment_motion = flags["is_equipment_motion"]
    is_infrastructure_health = flags["is_infrastructure_health"]
    is_telemetry_health = flags["is_telemetry_health"]
    is_test_context = flags["is_test_context"]
    is_scan_enabled_report = flags["is_scan_enabled_report"]
    is_annotation_workflow = flags["is_annotation_workflow"]
    is_field_report = flags["is_field_report"]
    is_switching_signal = flags["is_switching_signal"]
    is_protection_evidence = flags["is_protection_evidence"]
    incident_role = logbook_enriched["incident_role"]
    event_origin = logbook_enriched["event_origin"]
    event_purpose = logbook_enriched["event_purpose"]
    supervision_actor = logbook_enriched["supervision_actor"]
    communication_actor = logbook_enriched["communication_actor"]
    recalculation_actor = logbook_enriched["recalculation_actor"]
    annotation_actor = logbook_enriched["annotation_actor"]
    limit_actor = logbook_enriched["limit_actor"]
    alarm_repeat_actor = logbook_enriched["alarm_repeat_actor"]
    supervision_console = logbook_enriched["supervision_console"]
    communication_host = logbook_enriched["communication_host"]
    recalculation_console = logbook_enriched["recalculation_console"]
    annotation_console = logbook_enriched["annotation_console"]
    limit_console = logbook_enriched["limit_console"]
    alarm_repeat_console = logbook_enriched["alarm_repeat_console"]
    description = logbook_enriched["signal_description"]

    state_machine_relevant = (
        incident_role.eq("incident_evidence")
        | event_origin.isin(["control_action", "command_consequence"])
        | is_manual_interaction
        | event_purpose.isin(STATE_MACHINE_CONTEXT_PURPOSES)
    ).fillna(False)

    STATE_MACHINE_BASE_COLUMNS = [
        "date_time",
        "DevKey",
        "SifraSredstva",
        "aoj",
        "lokacija",
        "point_description",
        "signal_description",
        "prioriteta",
        "Stanje",
        "event_origin",
        "event_purpose",
        "incident_role",
        "report_mode",
        "classification_rule",
        "classification_confidence",
        "sporocilo",
    ]
    state_machine_events = logbook_enriched.loc[state_machine_relevant, STATE_MACHINE_BASE_COLUMNS].copy()
    state_machine_events.insert(0, "event_index", state_machine_events.index.astype("int64"))
    feature_index = state_machine_events.index
    feature_message = state_machine_events["sporocilo"].astype("string")

    state_machine_events["state_path"] = feature_message.str.extract(rf"^{STATE_PATH_PATTERN}", expand=False)
    feature_state_tokens = state_machine_events["state_path"].str.split(r"\s*->\s*", regex=True)
    state_machine_events["transition_length"] = feature_state_tokens.str.len().sub(1).astype("Int64")
    state_machine_events["from_state_raw"] = feature_state_tokens.str[0]
    state_machine_events["to_state_raw"] = feature_state_tokens.str[1]
    state_machine_events["from_state"] = state_machine_events["from_state_raw"].str.rstrip(".")
    state_machine_events["to_state"] = state_machine_events["to_state_raw"].str.rstrip(".")
    state_machine_events["reported_state"] = state_machine_events["Stanje"].astype("string")
    state_machine_events["transition_matches_reported_state"] = pd.Series(pd.NA, index=feature_index, dtype="boolean")
    comparable_state = state_machine_events[["to_state", "reported_state"]].notna().all(axis=1)
    state_machine_events.loc[comparable_state, "transition_matches_reported_state"] = (
        state_machine_events.loc[comparable_state, "to_state"]
        .eq(state_machine_events.loc[comparable_state, "reported_state"])
        .astype("boolean")
    )

    command_target_state = feature_message.str.extract(
        r"^(?:[A-ZČŠŽ]+\.?)?\s*->\s*(?P<command_target_state>[A-ZČŠŽ]+)",
        expand=False,
    ).str.rstrip(".")
    state_machine_events["command_target_state"] = command_target_state.where(
        is_control_action.reindex(feature_index).fillna(False)
    )

    event_actor = pd.Series(pd.NA, index=feature_index, dtype="string")
    for actor_source in [
        supervision_actor,
        communication_actor,
        recalculation_actor,
        annotation_actor,
        limit_actor,
        alarm_repeat_actor,
    ]:
        event_actor = event_actor.combine_first(actor_source.reindex(feature_index))
    event_actor = event_actor.combine_first(
        feature_message.str.extract(
            r"(?:od uporabnika|Komanda izdana od|poizkušeno od|potrjen od|zbrisan od)\s+(?P<event_actor>\S+)",
            expand=False,
        )
    )
    state_machine_events["event_actor"] = event_actor

    event_console = pd.Series(pd.NA, index=feature_index, dtype="string")
    for console_source in [
        supervision_console,
        communication_host,
        recalculation_console,
        annotation_console,
        limit_console,
        alarm_repeat_console,
    ]:
        event_console = event_console.combine_first(console_source.reindex(feature_index))
    event_console = event_console.combine_first(
        feature_message.str.extract(r"na konzoli\s+(?P<event_console>\S+)", expand=False)
    )
    state_machine_events["event_console"] = event_console

    def feature_mask(mask: pd.Series) -> pd.Series:
        return mask.reindex(feature_index).fillna(False).astype(bool)

    feature_incident = state_machine_events["incident_role"].eq("incident_evidence")
    feature_transition = state_machine_events["state_path"].notna()
    feature_configuration = state_machine_events["event_purpose"].isin(
        {
            "supervision_management",
            "communication_management",
            "calculation_management",
            "annotation_management",
            "limit_management",
            "alarm_management",
        }
    )

    event_family = pd.Series("context", index=feature_index, dtype="string")
    event_family.loc[feature_incident & feature_transition] = "automatic_state_transition"
    event_family.loc[feature_incident & ~feature_transition] = "automatic_state_report"
    event_family.loc[feature_mask(is_control_action)] = "control_command"
    event_family.loc[feature_mask(is_command_consequence)] = "control_feedback"
    event_family.loc[feature_mask(is_manual_interaction)] = "manual_value_action"
    event_family.loc[feature_mask(is_equipment_motion)] = "equipment_motion_diagnostic"
    event_family.loc[feature_mask(is_infrastructure_health)] = "infrastructure_status"
    event_family.loc[feature_mask(is_telemetry_health)] = "telemetry_health"
    event_family.loc[feature_mask(is_test_context)] = "test_activity"
    event_family.loc[feature_mask(is_scan_enabled_report)] = "scan_evaluation"
    event_family.loc[feature_configuration] = "configuration_change"
    event_family.loc[feature_mask(is_annotation_workflow)] = "annotation_change"
    state_machine_events["event_family"] = event_family

    point_family = pd.Series("other", index=feature_index, dtype="string")
    point_family.loc[feature_mask(is_field_report)] = "measurement"
    point_family.loc[feature_mask(is_switching_signal)] = "switchgear"
    point_family.loc[description.reindex(feature_index).str.startswith("REGUL", na=False)] = "regulator"
    point_family.loc[feature_mask(is_protection_evidence)] = "protection"
    point_family.loc[feature_mask(is_telemetry_health)] = "telemetry"
    point_family.loc[feature_mask(is_infrastructure_health)] = "infrastructure"
    state_machine_events["point_family"] = point_family

    state_machine_role = pd.Series("context", index=feature_index, dtype="string")
    state_machine_role.loc[feature_incident & feature_transition] = "state_transition"
    state_machine_role.loc[feature_incident & ~feature_transition] = "state_snapshot"
    state_machine_role.loc[feature_mask(is_control_action | is_manual_interaction)] = "action"
    state_machine_role.loc[feature_mask(is_command_consequence)] = "feedback"
    state_machine_role.loc[feature_mask(is_equipment_motion)] = "diagnostic"
    state_machine_role.loc[feature_configuration] = "configuration"
    state_machine_events["state_machine_role"] = state_machine_role

    evidence_strength = pd.Series("context", index=feature_index, dtype="string")
    evidence_strength.loc[feature_incident] = "supporting"
    evidence_strength.loc[feature_incident & feature_transition & state_machine_events["report_mode"].eq("direct")] = (
        "primary"
    )
    evidence_strength.loc[feature_mask(is_command_consequence | is_equipment_motion)] = "corroborating"
    evidence_strength.loc[state_machine_events["incident_role"].eq("noise")] = "excluded_as_evidence"
    state_machine_events["episode_evidence_strength"] = evidence_strength
    state_machine_events["event_provenance"] = (
        state_machine_events["event_origin"]
        .map(
            {
                "automatic_device": "automatic",
                "infrastructure_monitor": "automatic_monitor",
                "control_action": "operator_or_control",
                "operator_workflow": "operator_workflow",
                "command_consequence": "generated_feedback",
                "system": "system",
                "unknown": "unknown",
            }
        )
        .astype("string")
    )
    state_machine_events["can_start_episode"] = feature_incident.astype("boolean")
    state_machine_events["state_update_kind"] = pd.Series("none", index=feature_index, dtype="string")
    state_machine_events.loc[feature_incident & feature_transition, "state_update_kind"] = "transition"
    state_machine_events.loc[feature_incident & ~feature_transition, "state_update_kind"] = "snapshot"

    assert state_machine_events["event_index"].is_unique
    assert state_machine_events[["event_family", "point_family", "state_machine_role"]].notna().all().all()
    assert state_machine_events["event_provenance"].notna().all()
    assert not state_machine_events.loc[~feature_incident, "can_start_episode"].any()
    return state_machine_events


def build_device_traces(state_machine_events: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the per-device resolved state trace and its alternating-transition timing trace."""
    # Keep missing device identifiers isolated instead of treating them as one device.
    mixed_device_events = state_machine_events.sort_values(
        ["DevKey", "date_time", "event_index"],
        na_position="last",
    ).copy()
    mixed_device_events["sequence_device_key"] = mixed_device_events["DevKey"].astype("string")
    missing_device = mixed_device_events["sequence_device_key"].isna()
    mixed_device_events.loc[missing_device, "sequence_device_key"] = "__missing_device_row_" + mixed_device_events.loc[
        missing_device, "event_index"
    ].astype("string")

    # Attach the nearest earlier contextual row on the exact same device. This is provenance,
    # not a claim that the contextual row caused the following observation.
    context_row = mixed_device_events["state_update_kind"].eq("none")
    context_group_key = mixed_device_events["sequence_device_key"]
    prior_context_index = (
        mixed_device_events["event_index"].where(context_row).groupby(context_group_key, sort=False).ffill()
    )
    prior_context_time = (
        mixed_device_events["date_time"].where(context_row).groupby(context_group_key, sort=False).ffill()
    )
    prior_context_family = (
        mixed_device_events["event_family"].where(context_row).groupby(context_group_key, sort=False).ffill()
    )
    mixed_device_events["prior_context_event_index"] = prior_context_index.astype("Int64")
    mixed_device_events["prior_context_time"] = prior_context_time
    mixed_device_events["prior_context_family"] = prior_context_family.astype("string")
    mixed_device_events["seconds_since_prior_context"] = (
        mixed_device_events["date_time"].sub(prior_context_time).dt.total_seconds()
    )

    state_observations = mixed_device_events.loc[mixed_device_events["state_update_kind"].ne("none")].copy()
    for state_column in ["from_state", "to_state", "reported_state"]:
        state_observations[state_column] = state_observations[state_column].astype("string")
    state_observations["snapshot_state_from_message"] = (
        state_observations["sporocilo"]
        .astype("string")
        .str.extract(
            rf"^(?P<snapshot_state>{STATE_TOKEN_PATTERN})(?=\s+Na objektu(?:\s|$))",
            expand=False,
        )
        .str.rstrip(".")
    )
    state_observations["observed_state_after"] = pd.Series(pd.NA, index=state_observations.index, dtype="string")
    transition_observation = state_observations["state_update_kind"].eq("transition")
    snapshot_observation = state_observations["state_update_kind"].eq("snapshot")
    state_observations.loc[transition_observation, "observed_state_after"] = state_observations.loc[
        transition_observation, "to_state"
    ]
    state_observations.loc[snapshot_observation, "observed_state_after"] = state_observations.loc[
        snapshot_observation, "reported_state"
    ].combine_first(state_observations.loc[snapshot_observation, "snapshot_state_from_message"])
    state_observations["observed_state_source"] = pd.Series(
        "transition_destination", index=state_observations.index, dtype="string"
    )
    state_observations.loc[snapshot_observation, "observed_state_source"] = "reported_state"
    snapshot_message_fallback = (
        snapshot_observation
        & state_observations["reported_state"].isna()
        & state_observations["snapshot_state_from_message"].notna()
    )
    state_observations.loc[snapshot_message_fallback, "observed_state_source"] = "message_snapshot"
    state_observations["state_observation_resolved"] = (
        state_observations["observed_state_after"].notna() & state_observations["date_time"].notna()
    )
    state_observations.loc[~state_observations["state_observation_resolved"], "observed_state_source"] = "unresolved"

    device_state_trace = state_observations.loc[state_observations["state_observation_resolved"]].copy()
    trace_group = device_state_trace.groupby("sequence_device_key", sort=False, dropna=False)
    device_state_trace["observation_number"] = trace_group.cumcount().astype("Int64")
    device_state_trace["previous_observation_time"] = trace_group["date_time"].shift()
    device_state_trace["seconds_since_previous_observation"] = (
        device_state_trace["date_time"].sub(device_state_trace["previous_observation_time"]).dt.total_seconds()
    )
    device_state_trace["previous_observed_state"] = trace_group["observed_state_after"].shift()
    device_state_trace["same_timestamp_as_previous"] = device_state_trace["seconds_since_previous_observation"].eq(0)
    device_state_trace["state_changed"] = device_state_trace["previous_observed_state"].notna() & device_state_trace[
        "observed_state_after"
    ].ne(device_state_trace["previous_observed_state"])

    trace_transition = device_state_trace["state_update_kind"].eq("transition")
    trace_snapshot = device_state_trace["state_update_kind"].eq("snapshot")
    has_previous_state = device_state_trace["previous_observed_state"].notna()
    canonical_self_transition = trace_transition & device_state_trace["from_state"].eq(
        device_state_trace["to_state"]
    ).fillna(False)
    device_state_trace["canonical_self_transition"] = canonical_self_transition
    device_state_trace["transition_source_matches_previous"] = pd.Series(
        pd.NA, index=device_state_trace.index, dtype="boolean"
    )
    comparable_source = trace_transition & has_previous_state & device_state_trace["from_state"].notna()
    device_state_trace.loc[comparable_source, "transition_source_matches_previous"] = (
        device_state_trace.loc[comparable_source, "from_state"]
        .eq(device_state_trace.loc[comparable_source, "previous_observed_state"])
        .astype("boolean")
    )

    sequence_relation = pd.Series("unclassified", index=device_state_trace.index, dtype="string")
    sequence_relation.loc[trace_transition & ~has_previous_state] = "leading_transition"
    sequence_relation.loc[trace_snapshot & ~has_previous_state] = "leading_snapshot"
    sequence_relation.loc[
        trace_snapshot
        & has_previous_state
        & device_state_trace["observed_state_after"].eq(device_state_trace["previous_observed_state"])
    ] = "snapshot_confirms_state"
    sequence_relation.loc[
        trace_snapshot
        & has_previous_state
        & device_state_trace["observed_state_after"].ne(device_state_trace["previous_observed_state"])
    ] = "snapshot_changes_state"
    sequence_relation.loc[
        canonical_self_transition
        & has_previous_state
        & device_state_trace["to_state"].eq(device_state_trace["previous_observed_state"])
    ] = "self_report_confirms_state"
    sequence_relation.loc[
        canonical_self_transition
        & has_previous_state
        & device_state_trace["to_state"].ne(device_state_trace["previous_observed_state"])
    ] = "self_report_changes_state"
    ordinary_transition = trace_transition & ~canonical_self_transition & has_previous_state
    sequence_relation.loc[
        ordinary_transition & device_state_trace["from_state"].eq(device_state_trace["previous_observed_state"])
    ] = "source_matches_previous"
    sequence_relation.loc[
        ordinary_transition
        & device_state_trace["from_state"].ne(device_state_trace["previous_observed_state"])
        & device_state_trace["to_state"].eq(device_state_trace["previous_observed_state"])
    ] = "destination_already_observed"
    sequence_relation.loc[
        ordinary_transition
        & device_state_trace["from_state"].ne(device_state_trace["previous_observed_state"])
        & device_state_trace["to_state"].ne(device_state_trace["previous_observed_state"])
    ] = "transition_source_conflict"
    device_state_trace["sequence_relation"] = sequence_relation

    device_state_trace["state_segment_start"] = ~has_previous_state | device_state_trace["state_changed"]
    device_state_trace["state_segment_number"] = (
        device_state_trace["state_segment_start"]
        .astype("int64")
        .groupby(device_state_trace["sequence_device_key"], sort=False)
        .cumsum()
        .sub(1)
        .astype("Int64")
    )
    device_state_trace["is_transition_observation"] = trace_transition.astype("int64")
    device_state_trace["is_snapshot_observation"] = trace_snapshot.astype("int64")

    device_state_segments = device_state_trace.groupby(
        ["sequence_device_key", "state_segment_number"],
        sort=False,
        dropna=False,
        as_index=False,
    ).agg(
        DevKey=("DevKey", "first"),
        SifraSredstva=("SifraSredstva", "first"),
        observed_state=("observed_state_after", "first"),
        segment_start=("date_time", "min"),
        segment_end=("date_time", "max"),
        observation_count=("event_index", "size"),
        transition_count=("is_transition_observation", "sum"),
        snapshot_count=("is_snapshot_observation", "sum"),
        entry_relation=("sequence_relation", "first"),
    )
    device_state_segments["segment_duration"] = device_state_segments["segment_end"].sub(
        device_state_segments["segment_start"]
    )
    device_state_segments["is_last_observed_segment"] = device_state_segments["state_segment_number"].eq(
        device_state_segments.groupby("sequence_device_key", sort=False)["state_segment_number"].transform("max")
    )

    # An alternating A->B, B->A, A->B sequence is the narrow observable pattern used
    # for timing review. It is not automatically a protection retry.
    device_transition_trace = device_state_trace.loc[
        trace_transition & device_state_trace["from_state"].ne(device_state_trace["to_state"])
    ].copy()
    transition_group = device_transition_trace.groupby("sequence_device_key", sort=False, dropna=False)
    for column in ["date_time", "from_state", "to_state"]:
        device_transition_trace[f"previous_{column}"] = transition_group[column].shift(1)
        device_transition_trace[f"previous_2_{column}"] = transition_group[column].shift(2)

    device_transition_trace["alternating_cycle_candidate"] = (
        device_transition_trace["from_state"].eq(device_transition_trace["previous_2_from_state"])
        & device_transition_trace["to_state"].eq(device_transition_trace["previous_2_to_state"])
        & device_transition_trace["from_state"].eq(device_transition_trace["previous_to_state"])
        & device_transition_trace["to_state"].eq(device_transition_trace["previous_from_state"])
    )
    device_transition_trace["alternating_cycle_seconds"] = (
        device_transition_trace["date_time"].sub(device_transition_trace["previous_2_date_time"]).dt.total_seconds()
    )
    alternating_cycle_timing = pd.Series("not_alternating", index=device_transition_trace.index, dtype="string")
    alternating_cycle = device_transition_trace["alternating_cycle_candidate"]
    alternating_duration = pd.to_timedelta(device_transition_trace["alternating_cycle_seconds"], unit="s")
    alternating_cycle_timing.loc[alternating_cycle] = "other_interval"
    alternating_cycle_timing.loc[alternating_cycle & alternating_duration.le(FAST_RETRY_MAX)] = "under_10_seconds"
    alternating_cycle_timing.loc[
        alternating_cycle & alternating_duration.ge(DELAYED_RETRY_MIN) & alternating_duration.le(DELAYED_RETRY_MAX)
    ] = "approximately_30_seconds"
    device_transition_trace["alternating_cycle_timing"] = alternating_cycle_timing
    previous_same_direction_timing = device_transition_trace.groupby(
        ["sequence_device_key", "from_state", "to_state"],
        sort=False,
        dropna=False,
    )["alternating_cycle_timing"].shift()
    device_transition_trace["two_stage_retry_timing_candidate"] = alternating_cycle_timing.eq(
        "approximately_30_seconds"
    ) & previous_same_direction_timing.eq("under_10_seconds")
    observation_gap_band = pd.Series("no_previous_observation", index=device_state_trace.index, dtype="string")
    observation_gap_seconds = device_state_trace["seconds_since_previous_observation"]
    observation_gap_band.loc[observation_gap_seconds.eq(0)] = "same_timestamp"
    observation_gap_band.loc[observation_gap_seconds.gt(0) & observation_gap_seconds.le(10)] = "within_10_seconds"
    observation_gap_band.loc[observation_gap_seconds.gt(10) & observation_gap_seconds.le(60)] = "within_1_minute"
    observation_gap_band.loc[observation_gap_seconds.gt(60) & observation_gap_seconds.le(600)] = "within_10_minutes"
    observation_gap_band.loc[observation_gap_seconds.gt(600) & observation_gap_seconds.le(3600)] = "within_1_hour"
    observation_gap_band.loc[observation_gap_seconds.gt(3600) & observation_gap_seconds.le(86400)] = "within_1_day"
    observation_gap_band.loc[observation_gap_seconds.gt(86400)] = "over_1_day"
    device_state_trace["observation_gap_band"] = observation_gap_band

    assert len(state_observations) == int(state_machine_events["can_start_episode"].sum())
    assert device_state_trace["event_index"].is_unique
    assert device_state_trace["sequence_relation"].ne("unclassified").all()
    assert device_state_trace["state_segment_number"].notna().all()
    return device_state_trace, device_transition_trace


def build_clustering_input(logbook: pd.DataFrame) -> pd.DataFrame:
    """Run the full enrichment and return the clustering-input table."""
    logbook_enriched, flags = classify_logbook(logbook)
    state_machine_events = build_state_machine_events(logbook_enriched, flags)
    device_state_trace, device_transition_trace = build_device_traces(state_machine_events)
    clustering_input = (
        state_machine_events.reset_index(drop=True)
        .merge(
            device_state_trace[list(TRACE_HANDOFF_COLUMNS)],
            on="event_index",
            how="left",
            validate="one_to_one",
        )
        .merge(
            device_transition_trace[list(RETRY_HANDOFF_COLUMNS)],
            on="event_index",
            how="left",
            validate="one_to_one",
        )
    )
    assert len(clustering_input) == len(state_machine_events)
    assert clustering_input["event_index"].is_unique
    assert clustering_input.loc[clustering_input["state_update_kind"].ne("none"), "observed_state_after"].notna().all()
    return clustering_input


def _relative_to_root(path: Path, project_root: Path) -> str:
    try:
        return path.resolve().relative_to(project_root.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def write_clustering_input(
    clustering_input: pd.DataFrame,
    source_path: Path,
    output_path: Path,
    *,
    project_root: Path,
) -> dict[str, object]:
    """Write the clustering input and its manifest; never overwrite an existing version."""
    manifest_path = output_path.with_name(f"{output_path.stem}.manifest.json")
    for path in (output_path, manifest_path):
        if path.exists():
            raise FileExistsError(f"{path} already exists; write a new version to a different path")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_path.stem}-", dir=output_path.parent) as temporary:
        staged = Path(temporary) / output_path.name
        clustering_input.to_parquet(staged, index=False, compression="zstd")
        staged.rename(output_path)

    producer_path = Path(__file__)
    manifest: dict[str, object] = {
        "schema_version": CLUSTERING_INPUT_SCHEMA_VERSION,
        "producer": _relative_to_root(producer_path, project_root),
        "producer_sha256": file_sha256(producer_path),
        "source": _relative_to_root(source_path, project_root),
        "source_sha256": file_sha256(source_path),
        "artifact": _relative_to_root(output_path, project_root),
        "artifact_sha256": file_sha256(output_path),
        "row_count": len(clustering_input),
        "episode_start_candidate_count": int(clustering_input["can_start_episode"].sum()),
        "state_observation_count": int(clustering_input["state_update_kind"].ne("none").sum()),
        "parameters": {
            "fast_retry_max_seconds": int(FAST_RETRY_MAX.total_seconds()),
            "delayed_retry_min_seconds": int(DELAYED_RETRY_MIN.total_seconds()),
            "delayed_retry_max_seconds": int(DELAYED_RETRY_MAX.total_seconds()),
        },
        "columns": list(clustering_input.columns),
        "dtypes": {column: str(dtype) for column, dtype in clustering_input.dtypes.items()},
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    """Command-line entry point: parsed logbook -> clustering input and manifest."""
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description="Build the Service 4 clustering input from the parsed logbook.")
    parser.add_argument("--logbook", type=Path, default=project_root / "data/processed/logbook.parquet")
    parser.add_argument(
        "--output",
        type=Path,
        default=project_root / f"data/processed/{CLUSTERING_INPUT_NAME}.parquet",
    )
    args = parser.parse_args()

    clustering_input = build_clustering_input(pd.read_parquet(args.logbook))
    manifest = write_clustering_input(clustering_input, args.logbook, args.output, project_root=project_root)
    print(
        f"Built clustering input: {manifest['row_count']:,} rows, {manifest['episode_start_candidate_count']:,} episode starts"
    )


if __name__ == "__main__":
    main()
