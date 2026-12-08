# Federated Learning under IID and Non-IID Data

Compare pooled training, centralized federated learning (CenFL), and
coordinator-assisted federated learning on four datasets. A live dashboard
shows training, traffic, aggregator elections, and recovery events.

[GitHub repository](https://github.com/JaherHT/Federated_IID_vs_nonIID) ·
[Dashboard guide](dashboard/README.md) · [English paper and evidence](paper/README.md) ·
[Exam demonstration (Spanish)](EXAMEN_FINAL.md) · [Scientific review response (Spanish)](REVISION.md)

## Quick start on Windows

Run these commands in PowerShell. If you already have the repository, start in
its root and skip the clone step. Python 3.10 or newer is required. The models
can train on a CPU.

```powershell
git clone https://github.com/JaherHT/Federated_IID_vs_nonIID.git
Set-Location Federated_IID_vs_nonIID
python -m venv .venv
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m pip install -r requirements.txt
& $PY -m data.prepare_benchmarks --datasets uci_har
if (-not (Test-Path 'secret.key')) { & $PY tools/gen_key.py }
```

The preparation command caches downloads locally. Omit `--datasets uci_har`
to prepare all four benchmarks. Keep the existing `secret.key` when joining
a team run. On Linux or macOS, use `.venv/bin/python`.

Start the dashboard in the first terminal.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m dashboard.server
```

Open **http://127.0.0.1:8080** and select **En vivo · esperar servidor**. In a
second terminal, enter the repository root and run one demo at a time.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path

# Pooled training.
& $PY -m tools.exam_traditional --dataset uci_har --epochs 4 --epoch-delay 2

# CenFL with a fixed server aggregator.
& $PY -m tools.aggregation_demo --architecture centralized --dataset uci_har --rounds 4

# Delegated aggregation with the score visible in Agregación.
& $PY -m tools.aggregation_demo --dataset uci_har --partition dirichlet --alpha 0.5 --policy adaptive --method fedavg --rounds 6

# Controlled disconnect and election of a replacement.
& $PY -m tools.aggregation_demo --dataset uci_har --policy round_robin --rounds 4 --disconnect-aggregator
```

The federated demos use a small sample budget, local client processes, and TCP
port 5097 by default. The shortcuts are `INICIAR_DASHBOARD.cmd`,
`INICIAR_CENTRALIZADO.cmd`, and `INICIAR_DEMO.cmd`. Prefix them with `.\` in
PowerShell. To use the new virtual environment with a shortcut, set
`$env:FEDERATED_PYTHON = $PY` in that terminal.

## Training modes

| Mode | Training data | Aggregation |
| --- | --- | --- |
| Pooled | One process trains on the full private pool. | Local supervised training. |
| CenFL | Clients train on disjoint local shards. | The fixed coordinator combines the updates. |
| Coordinator-assisted | Clients train on disjoint local shards. | An elected client computes the aggregate. The coordinator validates, relays, commits, and evaluates. |

In the main workflow, the coordinator broadcasts shared weights and clients
send parameter deltas and sample counts. FedAvg uses sample counts as
weights. Coordinate median and weighted geometric median are the other
aggregation rules in the study. The optional `logits` workflow exchanges
predictions on a shared public pool and supports different client models.

Round-robin cycles through eligible clients. Lottery draws uniformly using a
seeded generator. The adaptive selector scores CPU availability (30%),
memory availability (20%), application RTT (25%), recent valid updates (15%),
and prior elections (10%). CPU and RAM use free percentages. Reliability
uses up to 20 recent training-update outcomes. The score ranks eligible
clients. The dashboard's **AV/MiB** metric counts accepted updates per MiB
of application traffic after the initial evaluation.

The elected client receives individual updates in delegated mode. If it
fails, the coordinator can elect a replacement using the same accepted
updates. The coordinator remains the single point of failure. Federated
training uses a shared Fernet key for encrypted application frames.

## Datasets and experiments

| Dataset | CLI ID | Inputs and model |
| --- | --- | --- |
| Fashion-MNIST | `fashion_mnist` | 28×28 images, 10 classes, CNN |
| KMNIST | `kmnist` | 28×28 images, 10 classes, CNN |
| MNIST | `mnist` | 28×28 images, 10 classes, CNN |
| UCI HAR | `uci_har` | 561 sensor features, 6 classes, MLP |

Each experiment uses one dataset. The federated study tests IID and
Dirichlet partitions with α values of 10, 1, 0.5, and 0.1. Dataset
preparation and console configuration support 4, 8, and 16 clients through
`--clients`. See the [review guide](REVISION.md) for the LAN setup.

Published evidence includes the 732-run pilot, 25 full-pool UCI HAR runs
over 50 passes, 27 controlled TCP fault trials, and discrete-event selector
simulations. The sustained measurements ran on one host over loopback.
Physical-device validation is planned. [Evidence and study limits](paper/README.md)

## Repository map

| Path | Contents |
| --- | --- |
| [`server/`](server/) and [`client/`](client/) | Coordinator and client console entry points |
| [`common/`](common/) | Models, selection, aggregation, wire format, and telemetry |
| [`data/`](data/) and [`tools/`](tools/) | Dataset preparation, launchers, experiments, and reporting |
| [`dashboard/`](dashboard/) | Read-only monitor and browser interface |
| [`paper/`](paper/) | English manuscript, editable figures, and published evidence |

Standard workflows save metrics, live status, summaries, and model
artifacts under `runs/`. Federated runs also record per-client measurements
in `client_metrics.csv`. Dataset arrays, raw runs, and the shared key stay
local.

For separate processes or devices, see the
[console workflow](dashboard/README.md#monitor-console-processes),
the [wire protocol](PROTOCOL.md), and the
[delegation extension](docs/aggregation_protocol.md). The
[team guide](TEAM.md) documents the original Fashion-MNIST bundle workflow.
