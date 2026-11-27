"""Benchmark state machines v1, v1.1 and v2 against the IZPADI outage records.

IZPADI provides fuzzy, potentially inaccurate incident intervals rather than event
membership, so every metric is a retrospective proxy. The held-out partition was not
used to choose any construction rule. Pairwise episode agreement describes how much a
revision changes the output, not accuracy.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from importlib.metadata import version
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from service4.artifacts import file_sha256, find_project_root, load_v1_artifacts
from service4.artifacts_v1_1 import load_v1_1_artifacts
from service4.artifacts_v2 import load_v2_artifacts
from service4.evaluation import (
    add_minute_precision_reference_bounds,
    evaluate_episode_clusters,
    summarize_temporal_matches,
)

EVALUATION_SPLIT: Final[pd.Timestamp] = pd.Timestamp("2025-06-01")
OUTAGE_ID_COLUMN: Final[str] = "DCVDogodekOutageID"
ANCHOR_ASSET_COLUMN: Final[str] = "DCVNapravaSIDIzklopna_SifraSredstva"
BENCHMARK_NAME: Final[str] = "service4-benchmark-v1-v1-1-v2"

METHOD_LABELS: Final[dict[str, str]] = {
    "asset_state_machine_v1": "v1",
    "asset_state_machine_v1_1": "v1.1",
    "asset_state_machine_v2": "v2",
}
AGREEMENT_PAIRS: Final[tuple[tuple[str, str], ...]] = (("v1", "v1.1"), ("v1", "v2"), ("v1.1", "v2"))
AGREEMENT_CATEGORIES: Final[tuple[str, ...]] = (
    "Same episode",
    "Same start, different boundary",
    "Split in later version",
    "Merged in later version",
    "Many-to-many",
    "Assigned by one version only",
)


def build_outage_references(rows: pd.DataFrame) -> pd.DataFrame:
    """Build one switching-asset interval per delivered outage identifier."""
    required = {OUTAGE_ID_COLUMN, "DatumUraCETOd", "DatumUraCETDo", ANCHOR_ASSET_COLUMN}
    missing = sorted(required.difference(rows.columns))
    if missing:
        raise ValueError(f"IZPADI table is missing columns: {missing}")

    prepared = rows.assign(anchor_asset=rows[ANCHOR_ASSET_COLUMN].astype("Int64").astype("string"))
    references = (
        prepared.groupby(OUTAGE_ID_COLUMN, as_index=False, sort=True)
        .agg(
            reference_start=("DatumUraCETOd", "min"),
            reference_end=("DatumUraCETDo", "max"),
            reported_end_count=("DatumUraCETDo", "nunique"),
            anchor_asset=("anchor_asset", "first"),
            anchor_asset_count=("anchor_asset", "nunique"),
            source_row_count=(OUTAGE_ID_COLUMN, "size"),
        )
        .rename(columns={OUTAGE_ID_COLUMN: "reference_id"})
        .sort_values(["reference_start", "reference_id"])
        .reset_index(drop=True)
    )
    if not references["reference_id"].is_unique:
        raise ValueError("grouped IZPADI reference identifiers are not unique")
    if not references["anchor_asset_count"].eq(1).all():
        raise ValueError("an IZPADI reference carries multiple switching-asset identifiers")
    references["partition"] = np.where(
        references["reference_start"].lt(EVALUATION_SPLIT),
        "development",
        "heldout",
    )
    return add_minute_precision_reference_bounds(references)


def prepare_clusters(episodes: pd.DataFrame) -> pd.DataFrame:
    """Normalize a version's episode identifier for shared evaluation."""
    clusters = episodes.rename(columns={"asset_episode_id": "cluster_id"}).copy()
    clusters["partition"] = np.where(
        clusters["cluster_start"].lt(EVALUATION_SPLIT),
        "development",
        "heldout",
    )
    return clusters


def evaluate_scenarios(
    clusters_by_method: dict[str, pd.DataFrame],
    references: pd.DataFrame,
) -> pd.DataFrame:
    """Run the frozen activity protocol and the declared lifecycle sensitivity."""
    scenarios = {
        "frozen_activity_recorded_reference": ("cluster_end", "reference_end_recorded"),
        "lifecycle_minute_precision_reference": ("closed_at", "reference_end_effective"),
    }
    rows: list[dict[str, object]] = []
    for method, clusters in clusters_by_method.items():
        for scenario, (predicted_end, reference_end) in scenarios.items():
            scenario_references = references.copy()
            scenario_references["reference_end"] = scenario_references[reference_end]
            for partition in ("development", "heldout"):
                partition_clusters = clusters.loc[clusters["partition"].eq(partition)].copy()
                partition_references = scenario_references.loc[scenario_references["partition"].eq(partition)].copy()
                metrics, _, matches = evaluate_episode_clusters(
                    partition_clusters,
                    partition_references,
                    predicted_end_column=predicted_end,
                )
                temporal = summarize_temporal_matches(matches)
                rows.append(
                    {
                        "method": method,
                        "scenario": scenario,
                        "partition": partition,
                        **metrics,
                        **temporal,
                    }
                )
    return pd.DataFrame.from_records(rows).sort_values(["scenario", "partition", "method"])


def classify_membership_agreement(earlier: pd.DataFrame, later: pd.DataFrame) -> pd.Series:
    """Classify every event assigned by either version by how its episodes correspond.

    Shared events link the two versions' episodes into a bipartite graph; each event takes
    the category of its connected component.
    """
    a = earlier.set_index("event_index")["asset_episode_id"]
    b = later.set_index("event_index")["asset_episode_id"]
    shared = a.index.intersection(b.index)
    a_codes, a_episodes = pd.factorize(a)
    b_codes, b_episodes = pd.factorize(b)
    a_code = pd.Series(a_codes, index=a.index)
    b_code = pd.Series(b_codes, index=b.index)

    n_a, n_b = len(a_episodes), len(b_episodes)
    rows, cols = a_code[shared].to_numpy(), b_code[shared].to_numpy() + n_a
    graph = coo_matrix((np.ones(len(shared)), (rows, cols)), shape=(n_a + n_b, n_a + n_b))
    _, component = connected_components(graph, directed=False)

    sizes = (
        pd.DataFrame(
            {
                "n_a": pd.Series(component[:n_a]).value_counts(),
                "n_b": pd.Series(component[n_a:]).value_counts(),
            }
        )
        .fillna(0)
        .astype(int)
    )

    # A 1:1 component is identical only when both episodes hold exactly the shared events.
    a_size = a_code.value_counts()
    b_size = b_code.value_counts()
    pair_shared = pd.DataFrame({"a": a_code[shared].to_numpy(), "b": b_code[shared].to_numpy()}).value_counts()
    identical_a = {pa for (pa, pb), n in pair_shared.items() if n == a_size[pa] == b_size[pb]}

    def component_category(n_a: int, n_b: int) -> str:
        if n_a == 1 and n_b == 1:
            return "Same start, different boundary"
        if n_a == 1:
            return "Split in later version"
        if n_b == 1:
            return "Merged in later version"
        return "Many-to-many"

    category = sizes.apply(lambda row: component_category(row.n_a, row.n_b), axis=1)
    event_category = pd.Series(category.reindex(component[a_code[shared].to_numpy()]).to_numpy(), index=shared)
    event_category[a_code[shared].isin(identical_a).to_numpy()] = "Same episode"

    one_sided = a.index.symmetric_difference(b.index)
    result = pd.concat([event_category, pd.Series("Assigned by one version only", index=one_sided)])
    assert result.index.is_unique and len(result) == len(a.index.union(b.index))
    return result


def membership_agreement(memberships: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Return the percentage of events in each agreement category for every version pair."""
    shares = {}
    for earlier, later in AGREEMENT_PAIRS:
        events = classify_membership_agreement(memberships[earlier], memberships[later])
        counts = events.value_counts(normalize=True).reindex(list(AGREEMENT_CATEGORIES), fill_value=0)
        shares[f"{earlier} vs {later}"] = counts * 100
    table = pd.DataFrame(shares).T
    assert np.allclose(table.sum(axis=1), 100)
    return table


def _write_once(files: dict[str, bytes], output_dir: Path) -> None:
    """Install the files once, or accept only a byte-identical rerun."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        staging = Path(temporary) / output_dir.name
        staging.mkdir()
        for name, content in files.items():
            (staging / name).write_bytes(content)
        if not output_dir.exists():
            staging.rename(output_dir)
            return
        if not all(
            (output_dir / name).exists() and (output_dir / name).read_bytes() == c for name, c in files.items()
        ):
            raise FileExistsError(f"{output_dir} contains a different benchmark; use a new output directory")


def run_benchmark(
    v1_dir: Path,
    v1_1_dir: Path,
    v2_dir: Path,
    izpadi_path: Path,
    output_dir: Path,
) -> pd.DataFrame:
    """Evaluate the three versions, compare their memberships and persist both tables."""
    tables = {
        "asset_state_machine_v1": load_v1_artifacts(v1_dir),
        "asset_state_machine_v1_1": load_v1_1_artifacts(v1_1_dir),
        "asset_state_machine_v2": load_v2_artifacts(v2_dir),
    }
    references = build_outage_references(pd.read_parquet(izpadi_path))
    metrics = evaluate_scenarios(
        {method: prepare_clusters(table["episodes"]) for method, table in tables.items()},
        references,
    )
    agreement = membership_agreement(
        {METHOD_LABELS[method]: table["membership"] for method, table in tables.items()}
    ).round(4)

    metrics_csv = metrics.to_csv(index=False).encode("utf-8")
    agreement_csv = agreement.to_csv().encode("utf-8")
    module_paths = [Path(__file__), Path(__file__).with_name("evaluation.py")]
    manifest = {
        "schema_version": 1,
        "analysis": "state_machine_v1_v1_1_v2_proxy_benchmark",
        "heldout_used_for_rule_selection": False,
        "disclaimer": (
            "IZPADI may be inaccurate, duplicated or temporally coarse and does not provide "
            "event membership; all reported associations are retrospective proxies."
        ),
        "parameters": {
            "evaluation_split": str(EVALUATION_SPLIT),
            "boundary_tolerance_seconds": 900,
            "search_buffer_seconds": 3600,
            "nonzero_reference_end_extension_seconds": 60,
            "zero_duration_reference_kind": "point",
        },
        "inputs": {
            "v1_manifest_sha256": file_sha256(v1_dir / "manifest.json"),
            "v1_1_manifest_sha256": file_sha256(v1_1_dir / "manifest.json"),
            "v2_manifest_sha256": file_sha256(v2_dir / "manifest.json"),
            "izpadi_sha256": file_sha256(izpadi_path),
        },
        "producers": {f"service4/{path.name}": file_sha256(path) for path in module_paths},
        "dependencies": {package: version(package) for package in ("numpy", "pandas", "scikit-learn", "scipy")},
        "reference_counts": references["partition"].value_counts().sort_index().to_dict(),
        "reference_time_kinds": references["reference_time_kind"].value_counts().sort_index().to_dict(),
        "construction_counts": {
            method: {
                "episodes": len(table["episodes"]),
                "assigned_events": len(table["membership"]),
                "complete_episodes": int(table["episodes"]["episode_complete"].sum()),
                "incomplete_episodes": int(table["episodes"]["episode_complete"].eq(False).sum()),
            }
            for method, table in tables.items()
        },
        "artifacts": {
            name: hashlib.sha256(content).hexdigest()
            for name, content in (("metrics.csv", metrics_csv), ("agreement.csv", agreement_csv))
        },
    }
    manifest_json = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    _write_once(
        {"metrics.csv": metrics_csv, "agreement.csv": agreement_csv, "manifest.json": manifest_json},
        output_dir,
    )
    return metrics


def main() -> None:
    """Command-line entry point for the v1 / v1.1 / v2 benchmark."""
    project_root = find_project_root()
    processed = project_root / "data/processed"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1", type=Path, default=processed / "service4-state-machine-v1")
    parser.add_argument("--v1-1", type=Path, default=processed / "service4-state-machine-v1-1")
    parser.add_argument("--v2", type=Path, default=processed / "service4-state-machine-v2")
    parser.add_argument("--izpadi", type=Path, default=processed / "izpadi.parquet")
    parser.add_argument("--output", type=Path, default=processed / BENCHMARK_NAME)
    args = parser.parse_args()

    metrics = run_benchmark(args.v1, args.v1_1, args.v2, args.izpadi, args.output)
    heldout = metrics.loc[metrics["partition"].eq("heldout")].set_index(["scenario", "method"])
    print(heldout[["reference_recall_proxy", "proxy_f1_candidate_scope", "mean_temporal_iou"]].round(4).to_string())
    print(f"\nWrote {args.output}")


if __name__ == "__main__":
    main()
