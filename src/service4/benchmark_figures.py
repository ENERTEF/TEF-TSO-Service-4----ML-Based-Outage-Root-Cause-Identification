"""Render the v1 / v1.1 / v2 benchmark figures from a benchmark output directory."""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Final

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from service4.artifacts import find_project_root
from service4.benchmark import BENCHMARK_NAME

VERSIONS: Final[dict[str, str]] = {
    "asset_state_machine_v1": "v1",
    "asset_state_machine_v1_1": "v1.1",
    "asset_state_machine_v2": "v2.0",
}
COLORS: Final[dict[str, str]] = {"v1": "#2a78d6", "v1.1": "#eb6834", "v2.0": "#1baf7a"}
LIBERATION_DIR: Final[Path] = Path("/usr/share/fonts/truetype/liberation")
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
HELDOUT_PANEL: Final[dict[str, str]] = {
    "Outage recall  ↑": "reference_recall_proxy",
    "Proxy F1  ↑": "proxy_f1_candidate_scope",
    "Mean temporal IoU  ↑": "mean_temporal_iou",
    "Candidate alignment  ↑": "candidate_cluster_alignment_proxy",
    "Merge ambiguity  ↓": "merge_candidate_rate_clusters",
}
AGREEMENT_GROUPS: Final[dict[str, list[str]]] = {
    "Same episode": ["Same episode"],
    "Split in later version": ["Split in later version"],
    "Merged in later version": ["Merged in later version"],
    "Other": ["Same start, different boundary", "Many-to-many", "Assigned by one version only"],
}
AGREEMENT_COLORS: Final[tuple[str, ...]] = ("#1baf7a", "#6250d6", "#e87ba4", "#eda100")
AGREEMENT_LABEL_INK: Final[tuple[str, ...]] = ("#0b0b0b", "#ffffff", "#0b0b0b", "#0b0b0b")


def _style(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _grouped_barh(
    ax: plt.Axes,
    labels: list[str],
    values_by_version: dict[str, list[float]],
    fmt: Callable[[float], str],
) -> None:
    height = 0.27
    for i, (version, values) in enumerate(values_by_version.items()):
        ys = [y + (i - 1) * (height + 0.02) for y in range(len(labels))]
        ax.barh(ys, values, height=height, color=COLORS[version], label=version)
        for y, v in zip(ys, values, strict=True):
            ax.text(v + ax.get_xlim()[1] * 0.01, y, fmt(v), va="center", fontsize=13, color=INK)
    ax.set_yticks(range(len(labels)), labels)
    ax.invert_yaxis()
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=False, fontsize=14)


def render_heldout(metrics: pd.DataFrame, path: Path) -> None:
    """Held-out proxy agreement under the lifecycle scenario."""
    heldout = metrics[
        metrics["scenario"].eq("lifecycle_minute_precision_reference") & metrics["partition"].eq("heldout")
    ]
    heldout = heldout.set_index(heldout["method"].map(VERSIONS))
    assert heldout["reference_count"].nunique() == 1 and set(heldout.index) == set(VERSIONS.values())
    reference_count = int(heldout["reference_count"].iloc[0])

    fig, ax = plt.subplots(figsize=(9, 7.2))
    ax.set_xlim(0, 100)
    _grouped_barh(
        ax,
        list(HELDOUT_PANEL),
        {v: [heldout.loc[v, c] * 100 for c in HELDOUT_PANEL.values()] for v in VERSIONS.values()},
        lambda v: f"{v:.1f}%",
    )
    ax.set_xlabel(
        f"Agreement with outage records (%)\nHeld-out period, n = {reference_count:,} outage records",
        linespacing=1.5,
    )
    _style(ax)
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def render_completeness(construction_counts: dict[str, dict[str, int]], path: Path) -> None:
    """Complete and incomplete episodes per version over the full data period."""
    values = {
        VERSIONS[m]: [construction_counts[m]["complete_episodes"], construction_counts[m]["incomplete_episodes"]]
        for m in VERSIONS
    }
    for m in VERSIONS:
        counts = construction_counts[m]
        assert counts["complete_episodes"] + counts["incomplete_episodes"] == counts["episodes"]

    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.set_xlim(0, max(max(v) for v in values.values()) * 1.18)
    _grouped_barh(ax, ["Complete episodes", "Incomplete episodes"], values, lambda v: f"{v:,}")
    ax.set_xlabel("Number of episodes (full data period)")
    ax.xaxis.set_major_formatter(lambda x, _: f"{x:,.0f}")
    _style(ax)
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def render_agreement(agreement: pd.DataFrame, path: Path) -> None:
    """Pairwise episode-membership agreement between versions."""
    plotted = pd.DataFrame({name: agreement[parts].sum(axis=1) for name, parts in AGREEMENT_GROUPS.items()})

    fig, ax = plt.subplots(figsize=(10, 4.2))
    left = np.zeros(len(plotted))
    for category, color, ink in zip(AGREEMENT_GROUPS, AGREEMENT_COLORS, AGREEMENT_LABEL_INK, strict=True):
        values = plotted[category].to_numpy()
        ax.barh(
            range(len(plotted)),
            values,
            left=left,
            height=0.55,
            color=color,
            edgecolor="white",
            linewidth=1.5,
            label=category,
        )
        for y, (x0, v) in enumerate(zip(left, values, strict=True)):
            if v >= 3:
                ax.text(x0 + v / 2, y, f"{v:.0f}%", ha="center", va="center", fontsize=13, color=ink)
        left += values
    ax.set_yticks(range(len(plotted)), plotted.index)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of events assigned to an episode by either version (%)")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.45, -0.24),
        ncol=2,
        frameon=False,
        fontsize=14,
        handlelength=1.2,
        columnspacing=2.0,
    )
    fig.tight_layout(pad=1.2)
    fig.savefig(path, dpi=300, facecolor="white", bbox_inches="tight", pad_inches=0.3)
    plt.close(fig)


def main() -> None:
    """Command-line entry point: benchmark directory -> three PNG figures."""
    project_root = find_project_root()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", type=Path, default=project_root / f"data/processed/{BENCHMARK_NAME}")
    parser.add_argument("--output", type=Path, help="figure directory (default: the benchmark directory)")
    args = parser.parse_args()
    output = args.output or args.benchmark
    output.mkdir(parents=True, exist_ok=True)

    # Liberation Sans (metric-compatible with Arial) when installed; otherwise matplotlib's DejaVu Sans.
    liberation = sorted(LIBERATION_DIR.glob("LiberationSans-*.ttf"))
    for font in liberation:
        font_manager.fontManager.addfont(font)
    plt.rcParams.update(
        {
            "font.family": "Liberation Sans" if liberation else "DejaVu Sans",
            "font.size": 14,
            "axes.edgecolor": MUTED,
            "axes.labelcolor": INK,
            "xtick.color": MUTED,
            "ytick.color": INK,
        }
    )
    manifest = json.loads((args.benchmark / "manifest.json").read_text(encoding="utf-8"))
    render_heldout(pd.read_csv(args.benchmark / "metrics.csv"), output / "benchmark_v1_v1_1_v2_heldout.png")
    render_completeness(manifest["construction_counts"], output / "benchmark_v1_v1_1_v2_completeness.png")
    render_agreement(pd.read_csv(args.benchmark / "agreement.csv", index_col=0), output / "agreement_v1_v1_1_v2.png")
    print(f"Wrote figures to {output}")


if __name__ == "__main__":
    main()
