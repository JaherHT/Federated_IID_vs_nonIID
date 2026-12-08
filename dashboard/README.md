# Live training dashboard

The dashboard observes file-based telemetry from pooled training and from
federated coordinator and client processes. It provides a read-only browser
view of local activity and saved runs.

## Start the dashboard

Follow the [repository quick start](../README.md#quick-start-on-windows) to
prepare a dataset and a Python environment. Run the following commands from
the repository root.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m dashboard.server
```

Open **http://127.0.0.1:8080**. Select **En vivo · esperar servidor** to follow
the latest experiment or leave the dashboard waiting for a new process.
Select a named run to inspect its saved metrics. The frontend uses local
HTML, CSS, and JavaScript. The server uses Python's standard library.

Open a second terminal to try adaptive election on UCI HAR.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m tools.aggregation_demo --dataset uci_har --policy adaptive --rounds 6
```

## Read the dashboard

| Screen label | What it shows |
| --- | --- |
| **Vista general** | Animated model broadcasts, accepted updates, resource probes, delegated jobs, evaluation, and phase transitions. |
| **Clientes** | Connected clients and local metrics. **Procesos iniciados por consola** in the overview also shows local clients waiting for a remote coordinator or retrying a connection. |
| **Entrenamiento** | Test accuracy, macro F1 when recorded, loss, application bytes, round time, CSV export, and **Aportes válidos por MiB**. Pooled runs show test metrics and epoch duration. |
| **Agregación** | Elected client, each attempt's result, resource measurements, and score contributions for adaptive selection. |
| **IID vs non-IID** and **Distribución de datos** | Saved-run comparison, dataset metadata, shard availability, and class distributions when available. |

The browser polls about every 1.5 seconds. New chart points appear when
evaluation is recorded. The topology animates from the coordinator's phase
history and client events. Short phases remain visible for up to three
seconds so they can appear between polls. Arrows represent logical message
directions. Byte counters report measured application frame totals.

Use **Ronda del grafo** to inspect an earlier round or **Ahora · en vivo** to
follow the current phase. Animations pause for saved runs, stale telemetry,
or a disconnected monitor. **Movimiento activado** controls motion and
honors the system's reduced-motion preference. **Modo presentación** expands
the dashboard. Press Escape to exit presentation mode.

**AV/MiB** (VU/MiB in the paper) divides accepted updates by sent-plus-received
application MiB since round 0. The curve uses counter differences for each
round, and the run total uses cumulative updates and bytes. The metric needs
traffic and update counters. Client-side accuracy describes a client's
shard. Global accuracy uses the coordinator's held-out test set.

## Monitor console processes

Start the coordinator and clients independently to watch console activity.
Use the same checkout as the monitor for local client detection. With
UCI HAR prepared, generate a set of configurations from PowerShell.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
& $PY -m tools.configure_benchmark --dataset uci_har --architecture delegated --policy adaptive --server-host 127.0.0.1
```

Run the coordinator in one terminal.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$ConfigDir = 'configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg_delegated_adaptive_fedavg'
& $PY -m server.server --config "$ConfigDir/server.json" --wait-all
```

Start four clients in separate terminals. Use a different file for each,
from `client_c1.json` to `client_c4.json`.

```powershell
$PY = (Resolve-Path '.\.venv\Scripts\python.exe').Path
$ConfigDir = 'configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg_delegated_adaptive_fedavg'
& $PY -m client.client --config "$ConfigDir/client_c1.json"
```

The `--wait-all` flag requires every configured client before training.
A client reports its state after loading its model and dataset. Errors
during initialization appear in its console. Team clients may instead use
their existing `client/config.json` and assigned shard. For multiple
machines, set the coordinator's LAN address when generating the configs
and use the same key, public pool, and dataset metadata. [LAN setup](../REVISION.md#protocolo-para-el-banco-físico)

Use the dashboard on the coordinator's machine for the global run and its
registered remote clients. On a client machine it observes local processes.
Allow LAN access on the coordinator with this command.

```powershell
python -m dashboard.server --host 0.0.0.0 --port 8080
```

Open `http://COORDINATOR_IP:8080` from the trusted network. The monitor is
unauthenticated and binds to localhost by default. Dashboard HTTP and
training TCP use separate ports.

## Storage and verification

The coordinator writes `live_status.json` next to its metrics and artifacts.
Local clients write status files under `.monitor/clients/`. Heartbeats are
updated every two seconds. A live record without a fresh heartbeat for ten
seconds becomes stale and its last recorded values remain available.

```powershell
python -m unittest dashboard.test_dashboard -v
```

For browser regression checks, install `requirements-dev.txt` and provide
saved runs for pooled, CenFL, and delegated modes. Run
`python -m tools.check_dashboard` with Edge or Chromium. On Linux, install
Chromium through `python -m playwright install chromium` if needed.
