# Reproducing the state-machine benchmark

This guide regenerates the v1 / v1.1 / v2 state-machine benchmark (metrics table, episode-agreement table and the three figures) from the partner data delivery. The data itself is not in this repository; you need the original delivery files listed below.

## 1. Environment

Python 3.12 and [uv](https://docs.astral.sh/uv/). `requirements.lock` pins the exact package versions used for the reported results. Byte-identical outputs depend on these versions (for example, the Parquet writer records its version in every file).

```bash
uv venv --python 3.12
uv pip sync requirements.lock
uv pip install --no-deps -e .
source .venv/bin/activate
```

## 2. Input data

Place the delivery files in `data/raw/`:

- `logbook-*-raw.parquet` (SCADA logbook) and `logbook-*-parsed.parquet`;
- `izpadi_*.7z` (unplanned outages) and `izklopi_*.7z` (announced work);
- `dcv*.parquet` (device register).

Shared copies of the delivery omit personal end-consumer columns, so their file checksums differ from the original delivery. The results do not depend on those columns. The benchmark reads these fields:

| Source | Fields that must be kept |
|---|---|
| SCADA logbook | all columns |
| `izpadi` | `DCVDogodekOutageID`, `DatumUraCETOd`, `DatumUraCETDo`, `DCVNapravaSIDIzklopna_SifraSredstva` |

`izklopi` and the device register are parsed but do not enter the benchmark. `scripts/transform.py` reads the delivered `logbook-*-parsed.parquet` only to print a diagnostic comparison.

## 3. Run

Run every command from the repository root. Each stage writes a manifest with input and code checksums, and refuses to overwrite an existing output that differs.

```bash
python scripts/prepare.py          # unpack the .7z archives into data/raw/extracted/
python scripts/transform.py        # parse the logbook; write data/processed/*.parquet
service4-build-input               # enrichment -> service4-clustering-input-v1
service4-build-v1                  # state machine v1
service4-build-v1-1                # state machine v1.1
service4-build-v2                  # state machine v2
service4-benchmark                 # metrics.csv, agreement.csv, manifest.json
service4-benchmark-figures         # three PNG figures next to the tables
```

Results are written to `data/processed/service4-benchmark-v1-v1-1-v2/`.

## 4. Check

With the pinned environment and a delivery that keeps the fields above, the two tables are byte-identical to the reported ones. The manifests next to them record different input checksums for a shared copy; that is expected.

```bash
sha256sum data/processed/service4-benchmark-v1-v1-1-v2/{metrics,agreement}.csv
```

| File | SHA-256 |
|---|---|
| `metrics.csv` | `23771e0795de124d65443f5cb48799f88d3c2482399b3b3c88178cf0b8c61ac1` |
| `agreement.csv` | `1035c7d3ffb26bde2ef9b8c294c048bff4d3a94ba5bb66b7070f941df43074cf` |

The figures are drawn from these tables. Their pixels can differ slightly between systems (fonts, anti-aliasing) without any change in the plotted values.

## Versions

The checksums above are for the current code. The results in the submitted project deliverable were produced with release `v0.1.0`. To reproduce those, check out that tag and run the same commands:

```bash
git checkout v0.1.0
```

| File | SHA-256 (`v0.1.0`) |
|---|---|
| `metrics.csv` | `471f72710f7e7d1d6da771d639a970c3852e009d00b0d809dfe84579ce95d4d9` |
| `agreement.csv` | `e5cf2a560a617ae52055eb085d5559f425a797a78ac72f662a0bbc73be68a0cd` |

After `v0.1.0`, the enrichment stage was corrected to recognise protection points with abbreviated names (for example distance, overcurrent and differential protection) that it had classified as other points. The state machines themselves are unchanged. With the correction, every version builds more episodes, and agreement with the outage records changes by at most 1.2 percentage points on any reported metric. The ranking of the three versions does not change.

## What the numbers mean

The outage records (`izpadi`) are a positive but incomplete and temporally coarse reference. They give no device identity or event membership, so every metric is a retrospective proxy, not validated precision or recall. The held-out period (from 2025-06-01) was not used to choose any construction rule. The agreement table describes how much a revision changes episode membership, not accuracy.
