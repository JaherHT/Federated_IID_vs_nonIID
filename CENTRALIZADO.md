# Aprendizaje federado centralizado: CenFL

En este modo los cuatro clientes entrenan con sus datos locales y **el servidor
calcula todas las agregaciones**. No hay elección de agregador ni política
aleatoria. Están preparados Fashion-MNIST, KMNIST, MNIST y UCI HAR; cada
ejecución utiliza uno de ellos en sus cuatro clientes.

## Demo local visible

Desde la raíz de este repositorio, en una terminal:

```powershell
.\INICIAR_DASHBOARD.cmd
```

Abre http://127.0.0.1:8080. En otra terminal, desde la misma carpeta:

```powershell
.\INICIAR_CENTRALIZADO.cmd --dataset fashion_mnist
```

Puedes cambiar el dataset por `kmnist`, `mnist` o `uci_har`:

```powershell
.\INICIAR_CENTRALIZADO.cmd --dataset uci_har --partition dirichlet --alpha 0.5
```

Selecciona **En vivo · esperar servidor** y abre **Agregación**. El dashboard
muestra «El servidor agrega en cada ronda», las rondas completadas, el método,
los tiempos de cálculo, accuracy/loss y tráfico. No muestra candidatos ficticios.

La demo levanta cuatro procesos de cliente reales en la misma máquina. Usa
subconjuntos pequeños y pausas para observar las rondas; no es el experimento
completo. Con `--round-delay 0` se eliminan las pausas de presentación. No ejecutes
dos demos simultáneas en el mismo puerto; puedes indicar `--port 5100`.

## Servidor y clientes desde consola

Con `$PY` apuntando a tu entorno de Python, genera configuraciones para la IP
real del coordinador (127.0.0.1 sirve para una sola máquina):

```powershell
& $PY -m tools.configure_benchmark --dataset uci_har --partition iid --architecture centralized --server-host 127.0.0.1 --rounds 5

# Coordinador
& $PY -m server.server --config configs/benchmarks/uci_har/iid_seed42_fedavg/server.json --wait-all

# Cada cliente: sustituir c1 por c2, c3 o c4
& $PY -m client.client --config configs/benchmarks/uci_har/iid_seed42_fedavg/client_c1.json
```

Las configuraciones del equipo `client/config.json` y `server/config.json` no se
sobrescriben. Para usar el dashboard desde otra máquina, ejecútalo en el
coordinador con `--host 0.0.0.0` y visita su IP en el puerto 8080. El monitor
no necesita copiar las imágenes ni los datos privados de cada cliente.

## Preparación en un clon nuevo

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m data.prepare_benchmarks
.\.venv\Scripts\python.exe tools/gen_key.py
```

La preparación descarga Fashion-MNIST, KMNIST y UCI HAR desde los orígenes
declarados; MNIST reutiliza el archivo local de Keras o descarga el oficial y
verifica su SHA-256 si no existe. Puedes indicar otro archivo local con
`--mnist-file C:\ruta\mnist.npz`. Ejecuta `gen_key.py` solo para crear una
clave nueva si aún no tienes la del equipo; no reemplaces una clave compartida.
Los lanzadores reconocen el entorno `.venvs/fed-fmnist`, Python del PATH o la
variable `FEDERATED_PYTHON`. Para usar el entorno `.venv` de este ejemplo:

```powershell
$env:FEDERATED_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
.\INICIAR_DASHBOARD.cmd
```

## Modos que no deben confundirse

- **CenFL:** clientes separados y agregación fija en el servidor.
- **Agregación delegada:** el cálculo se encarga a un cliente elegido; transporte
  con relay central. Consulta [AGREGACION.md](AGREGACION.md).
- **Tradicional:** entrenamiento de una referencia supervisada sobre un pool de
  datos, mediante `python -m tools.benchmark_baselines`. No es CenFL.

Random Forest, si es el modelo al que se refería la compañera, sería otra
referencia tradicional o necesitaría un esquema federado específico; no se
promedian árboles como si fueran deltas de un CNN. No se atribuye una
implementación a terceros sin identificar su archivo y repositorio.

## Verificación

```powershell
python -m unittest common.test_aggregation data.test_benchmarks dashboard.test_dashboard -v
python -m tools.smoke_benchmarks --architecture centralized --strategy both --rounds 2
```

El smoke comprueba que todas las rondas usen `aggregator=server`, reciban las
cuatro actualizaciones y no registren elecciones de clientes.
