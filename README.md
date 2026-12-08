# Federated Learning · IID vs. non-IID

**Entrega del examen final:** [reproducción y defensa](EXAMEN_FINAL.md) ·
[artículo en inglés (PDF)](paper/articulo.pdf) · [proyecto LaTeX y diagramas editables](paper/) ·
[datos y estadísticas del piloto](paper/results/) ·
[respuesta al dictamen y reproducción de la revisión](REVISION.md).

**Revisión del artículo.** Se amplió UCI HAR a 50 rondas con cinco semillas y
el pool privado y test oficial completos. Los CSV incluyen comparaciones
pareadas, auditorías de pesos y latencia, fallos por TCP y un estudio modelado
del score con 4, 8 y 16 clientes. [Evidencia de la revisión](paper/revision/)

**Telemetría en vivo.** La Vista general anima el modelo, los aportes y el encargo de agregación. Entrenamiento muestra accuracy, F1 macro, pérdida, tráfico y tiempos por evaluación. Agregación muestra los intentos, el cliente elegido y las barras de score adaptativo. La métrica propia **AV/MiB** mide los aportes válidos por MiB de tráfico. [Guía del dashboard](dashboard/README.md)

**CenFL centralizado:** inicia `INICIAR_DASHBOARD.cmd` y en otra terminal
`INICIAR_CENTRALIZADO.cmd --dataset fashion_mnist`. El servidor agrega en todas
las rondas. También admite KMNIST, MNIST y UCI HAR. [Guía centralizada](CENTRALIZADO.md).

**Demo de selección y agregación en clientes:** `INICIAR_DASHBOARD.cmd` y,
en otra terminal, `INICIAR_DEMO.cmd --policy round_robin`. Abre la vista
**Agregación** en http://127.0.0.1:8080. Flujo con relay, políticas, métodos
y alcance: [AGREGACION.md](AGREGACION.md).

**Examen final: cuatro datasets.** Fashion-MNIST, KMNIST, UCI HAR y MNIST ya
tienen preparación, IID/Dirichlet y configuraciones de consola independientes.
Comandos, evidencia preliminar y pendientes de la rúbrica: [EXAMEN_AVANCE.md](EXAMEN_AVANCE.md).

**Dashboard para tus procesos de consola:** `python -m dashboard.server` y
http://127.0.0.1:8080. Detecta clientes locales aunque estén reintentando conectarse
y espera al servidor; consulta [dashboard/README.md](dashboard/README.md).
El coordinador acepta `--wait-all` para exigir todos los clientes antes de iniciar.

**Clon nuevo, cuatro datasets (Windows):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.prepare_benchmarks
.\.venv\Scripts\python.exe tools/gen_key.py
$env:FEDERATED_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
.\INICIAR_DASHBOARD.cmd
# En otra terminal con el mismo FEDERATED_PYTHON:
.\INICIAR_CENTRALIZADO.cmd --dataset fashion_mnist
```

Los datos se preparan o descargan localmente; las claves, archivos de muestras y
resultados completos no se versionan. Si ya tienes la clave del equipo,
consérvala. Para probar agregación en clientes usa `INICIAR_DEMO.cmd`.

Machine Learning course project: a federated system running across several
machines, over the local network or over the internet:

```
                       SERVER  (global model, aggregation, evaluation)
                          |
            --------------+------------------------
            |             |             |         |
         client c1     client c2     client c3  client c4
         shared        shared        shared     shared
         model         model         model      model
         private       private       private    private
         shard         shard         shard      shard
            |             |             |         |
            --- two exchange modes: weight deltas (main) or probabilities ---
```

- **Main scheme (FedAvg).** Each round the server sends the current global
  weights; every client trains on its private shard and sends the delta
  (`trained - received`); the server averages the deltas into the new global
  model and evaluates it. All clients run the same model - the small CNN
  (20,490 parameters, ~80 KB per update). Raw data never leaves a machine.
- **Secondary scheme (probabilities exchange / federated distillation).** Set
  `"strategy": "logits"` in `server/config.json`. Clients then send predictions
  on a shared public set (2000 label-free images); the server averages them
  into one consensus and sends it back, and clients distill from it. Weights
  never move, so each client may run a different architecture (presets: cnn,
  mlp, cnn_deep, cnn_wide; add your own). This is the FedMD / FedDF family -
  useful as a second comparison: predictions vs weight deltas, and
  heterogeneous vs shared models.
- Everything on the wire is **encrypted** (Fernet, one shared key file).

**Layout:**
```
common/       shared code, identical everywhere (model presets, data, protocol, privacy helpers)
server/       the federated server (round loop, aggregation, server-side model, evaluation)
client/       the reference client (adapt or rewrite it; see TEAM.md)
data/         prepare.py + raw/ + processed/ (shards, public set, eval set, distributions.json)
tools/        gen_key, bench, protocol_selftest, make_peer_bundle, smoke_local, net_info
runs/         outputs of every run (logs, csv, summary, models)
```

**Requirements:** Python >= 3.10 (3.12 recommended). Dependencies: `numpy`,
`torch`, `cryptography`. CPU is enough (the models are small).

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
# CPU-only torch is smaller and all this project needs:
.venv\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cpu
```

On Linux/macOS use `.venv/bin/pip` etc.

**Legacy team-bundle quickstart (requires private c4 shards and local IDX files):**
1. `python data/prepare.py` — validates the supplied c4 partitions against the
   locally supplied Fashion-MNIST IDX files, builds the missing client shards, and
   creates the public/evaluation and smoke-test files. Each client keeps
   exactly 15,000 training examples. The 2,000 public images are selected
   without labels from the official test pool; the remaining 8,000 examples
   form the server evaluation set.
2. `python tools/gen_key.py` — creates `secret.key` (same file on every
   machine, never committed).
3. `python tools/smoke_local.py` — full server + 2 clients on this machine
   (FedAvg); expect `RESULT: PASS`. Add `--strategy logits` to smoke-test the
   probabilities path too.
4. Real run, server machine: `python -m server.server --config server/config.json`
5. Each client machine (edit `server_host` first):
   `python -m client.client --config client/config.json`

**Peer bundles:** `python tools/make_peer_bundle.py` writes `bundles/peer_cN.zip`
(code + that peer's shards + public set + `secret.key` + pre-filled config +
`START_HERE.txt`). Send privately; the zips contain the key.

**Tools:** every script in `tools/` takes `--help`.
- **gen_key.py:** writes `secret.key`. Run once by the server owner; every
  machine uses that same file.
- **bench.py:** times one round of client work on this machine (local epoch,
  distillation, probabilities, evaluation); `--model all` covers every preset.
  Run it before exam day and share the number with the group.
- **protocol_selftest.py:** conformance check against `PROTOCOL.md`.
  `--mode all` runs a reference client against a local test server (expect
  `RESULT: PASS`); `--mode server` lets a custom client connect to
  `127.0.0.1:5001`; `--mode probe` runs against a live server and proves that
  junk, unknown ids and not-ready clients are refused.
- **make_peer_bundle.py:** builds one zip per peer. Server owner only.
- **smoke_local.py:** full local dry run (one server + two clients).
  `--strategy logits`, `--drop c2`, `--slow c2`, `--dp`, `--rounds N`.
- **net_info.py:** prints the addresses to share (LAN `192.168.x.x` and
  Tailscale `100.x`).

**Running the two experiments:** same dataset, same settings, same clients;
only the partition changes.

- **IID:** clients read `data/processed/iid/<id>.npz` (default in the shipped configs).
- **non-IID:** switch `shard_file` in each client config to `data/processed/noniid/<id>.npz`.
- **Partition sizes:** each client gets 15,000 samples in both partitions; IID
  is a shuffle, non-IID has three classes per client. Evidence:
  `data/processed/distributions.json`.
- **Main runs (FedAvg, default):** 15 rounds with the default training config.
  Keep every other knob identical between the two runs.
- **Secondary runs (optional):** the same pair again with `"strategy": "logits"`;
  clients may then use different architectures. Compare methods as well as
  partitions (IID vs non-IID under each strategy).

Comparison material comes out of `runs/<timestamp>/`: `metrics.csv`
(global-model accuracy per round), `client_metrics.csv` (per-client losses,
update norm, participation), `summary.json`, `model_final.pt`, and
`consensus_final.npy` (probabilities mode only).

**What is exchanged between the machines:** two modes, one protocol.

- **FedAvg mode (main):** server -> the shared weights + round config; client ->
  weight delta, `n_train`, local scalars. Aggregation:
  `global += sum(n_k / sum(n)) * delta_k`; the server evaluates the updated
  model on the held-out test set.
- **Probabilities mode:** server -> consensus probabilities + round config;
  client -> probabilities on the public set, `n_train`, local scalars.
  Aggregation: `consensus = sum(n_k / sum(n)) * probs_k`; the server trains
  its own model toward that consensus.
- **Reconnections:** a reconnected client simply continues; the next ROUND
  carries the current state (weights or consensus) and nothing else needs
  reconciling.
- **Never exchanged:** raw data, labels, another client's update.

Full details in `PROTOCOL.md`.

**What the connection allows:** the server accepts exactly one conversation:
a HELLO handshake, then one UPDATE per round. Everything else — another
client id, a not-ready client, unknown messages, malformed fields — is
refused and the connection is closed (each refusal is logged with its
reason). Payloads are plain data (JSON + float32 arrays): nothing received
over the network is ever executed, imported or written to disk.
`python tools/protocol_selftest.py --mode probe` proves these refusals
against a running server.

**Outputs of every run (`runs/<timestamp>/`):**
- `server.log` — full log of the run (including every disconnect/rejoin)
- `metrics.csv` — round, wall time, participants, global-model test loss/accuracy
- `client_metrics.csv` — per client per round: status (ok/miss/dead/bad-update), losses, update norm, clipping
- `summary.json` — final numbers, strategy, per-client miss counts
- `model_final.pt` — final global model
- `consensus_final.npy` — final consensus probabilities (probabilities mode only)
- `run_config.json` — full configuration of the run

**Networks:**
- **Server machine:** allow Python through the Windows firewall on the server port
  (5000 by default). `python tools/net_info.py` prints the address to share.
- **Same network (lab, one Wi-Fi):** share the printed LAN address (192.168.x.x or
  similar). A DHCP address is fine as long as it doesn't change mid-run.
- **Different networks (everyone at home):** install Tailscale (or a similar mesh
  VPN) on all four machines, join one shared network, and share the printed
  100.x address instead. Nothing else changes; the address only goes into
  `server_host`.
- **Campus/guest Wi-Fi:** sometimes blocks device-to-device traffic; test early,
  keep a phone hotspot as fallback.
- **Reconnections:** the server accepts them at any time; client identity is the
  `client_id`, never the IP, so reconnections survive a changed address.

**Team notes:**
- Roles, duties, session steps: `TEAM.md`.
- Custom client implementations are validated against `PROTOCOL.md` with
  `python tools/protocol_selftest.py --mode server` (it exercises both the
  FedAvg delta round and the probabilities rounds).

**Your local role:** this checkout is configured for client `c4`. Start from
`START_HERE.txt`; run the setup and self-check commands there before joining a
session. Your live client should keep `client_id` set to `c4` and use the c4
shard. Tailscale is installed on this computer; sign in to the team's shared
network when the invitation is available, then put the server's current
Tailscale address in `client/config.json` (or pass `--server-host` on launch).
