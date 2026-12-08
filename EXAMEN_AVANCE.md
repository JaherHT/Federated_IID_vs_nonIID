# Avance del examen: cuatro datasets independientes

Este documento conserva la evidencia del avance inicial. El estudio comparativo,
la demostración reproducible y el artículo están en [EXAMEN_FINAL.md](EXAMEN_FINAL.md).

Se adopta la indicación del equipo de usar **cuatro datasets distintos**. La tabla
de la consigna compartida dice tres; se usa cuatro por la instrucción explícita
del usuario. Los cuatro clientes c1–c4 son participantes de cada experimento,
no los cuatro datasets. Cada ejecución utiliza un solo dataset compartido por
el coordinador y sus clientes.

## Datos preparados

| Dataset | Entrada | Clases | Entrenamiento privado | Público sin etiquetas | Test oficial |
|---|---|---:|---:|---:|---:|
| Fashion-MNIST | Imagen gris 28×28 | 10 | 58 000 | 2 000 | 10 000 |
| KMNIST | Imagen gris 28×28 | 10 | 58 000 | 2 000 | 10 000 |
| UCI HAR | 561 variables de sensores | 6 | 7 112 | 240 | 2 947 |
| MNIST | Imagen gris 28×28 | 10 | 58 000 | 2 000 | 10 000 |

Fashion-MNIST y KMNIST se obtienen de los orígenes ya declarados en el repositorio;
UCI HAR de su [repositorio oficial](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones).
MNIST se importa del archivo local de Keras `.keras/datasets/mnist.npz`.

El conjunto público se extrae del entrenamiento original, por clase y con
semilla fija 2026. Sus índices se excluyen del entrenamiento privado. El test
oficial no se usa para entrenar ni destilar. La normalización se calcula solo
con entrenamiento privado: media/desviación global para imágenes y por variable
para UCI HAR. Cada dataset tiene `meta.json`, `manifest.json` con hashes,
`train.npz`, `public.npz`, `test.npz` y conteos por cliente/clase.

Se prepararon IID y Dirichlet con **α = 10, 1, 0.5, 0.1**, semilla 42 y cuatro
clientes. Las particiones registradas son disjuntas y exhaustivas sobre el mismo
pool privado. El manifiesto declara los archivos válidos de esta preparación;
carpetas antiguas con otras semillas no se consideran evidencia de este pipeline.
Las particiones fijas del equipo en `data/processed/iid/` y `noniid/` se conservan.

## Ejecución desde PowerShell

Desde la raíz del repositorio, con `$PY` apuntando al entorno que contiene las
dependencias de `requirements.txt`:

```powershell
# Preparar los cuatro datasets, conservando los shards legacy del equipo
& $PY -m data.prepare_benchmarks

# Monitor: dejarlo abierto en otra terminal
& $PY -m dashboard.server

# Configuraciones: ejemplo con UCI HAR y Dirichlet
& $PY -m tools.configure_benchmark --dataset uci_har --partition dirichlet --alpha 0.5 --server-host 192.168.1.10

# En el coordinador
& $PY -m server.server --config configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg/server.json --wait-all

# En cada cliente, cambiar c1 por su identidad c2, c3 o c4
& $PY -m client.client --config configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg/client_c1.json
```

Las configuraciones IID y Dirichlet α=0.5 ya se generaron para los cuatro
datasets, en `configs/benchmarks/<dataset>/`. El valor predeterminado del host de
cliente es localhost; para máquinas distintas, genera las configs con la IP real
del coordinador. Comparte datos y clave por el mecanismo privado del equipo.
El generador no modifica `client/config.json` ni `server/config.json`.

Los modelos son CNN para imágenes y `mlp_tabular` para UCI HAR. Los tamaños de
entrada y clases se leen de los metadatos. El handshake rechaza mezclar datasets
o cantidades de clases declarados distintos en una misma ejecución. Los campos
nuevos son opcionales para conservar el flujo legacy; todos los equipos deben
usar el código actualizado para obtener estas verificaciones.

## Evidencia reproducible

```powershell
# Particiones, normalización, rechazo de mezcla y monitor
& $PY -m unittest data.test_benchmarks dashboard.test_dashboard -v

# Cuatro clientes reales, cuatro datasets, FedAvg y destilación
& $PY -m tools.smoke_benchmarks --strategy both

# Primera validación federada no IID
& $PY -m tools.smoke_benchmarks --partition dirichlet --strategy fedavg

# Primera referencia tradicional supervisada
& $PY -m tools.benchmark_baselines
```

Los smoke ejecutan cuatro procesos de cliente y un servidor real por escenario,
con dos rondas, hasta 128 muestras por cliente y 512 ejemplos de test. Son pruebas
de funcionamiento; **sus accuracies no son conclusiones sobre convergencia**.
Registran tiempos, accuracy/loss y bytes de tramas enviados/recibidos, incluidos
cifrado y framing, excluyendo cabeceras TCP/IP. Los CSV del servidor registran
el tráfico acumulado hasta cada evaluación, antes del mensaje final FINISHED.

La referencia tradicional utiliza SGD con pérdida logística, 3 000 ejemplos de
entrenamiento y 1 000 de test, muestreados por clase. Registra accuracy, F1,
precision/recall macro, log-loss, tiempo y semilla. Su presupuesto de datos no es
igual al de los smoke federados: no se deben interpretar sus diferencias como
una comparación controlada entre tradicional y federado.

Los resultados quedan en `runs/benchmark_smoke_*/results.json` y
`runs/traditional_baselines_*/results.json` y `results.csv`. Los CSV y logs de cada
entrenamiento federado aparecen en el dashboard al seleccionar su ejecución.

## Estado frente a la rúbrica

Evidencia escalar conservada en el repositorio:
[docs/evidence/four_dataset_preliminary_results.json](docs/evidence/four_dataset_preliminary_results.json).
Incluye auditoría de 92 hashes, 20 escenarios de partición, 12 ejecuciones
federadas satisfactorias y estos resultados tradicionales preliminares:

| Dataset | Accuracy | F1 macro | Entrenamiento / test utilizados |
|---|---:|---:|---:|
| Fashion-MNIST | 82.3 % | 0.8215 | 3 000 / 1 000 |
| KMNIST | 65.6 % | 0.6576 | 3 000 / 1 000 |
| UCI HAR | 93.8 % | 0.9386 | 3 000 / 1 000 |
| MNIST | 88.9 % | 0.8870 | 3 000 / 1 000 |

Una semilla y subconjuntos pequeños no representan resultados definitivos.

| Componente | Estado verificable |
|---|---|
| Cuatro datasets | Preparación y particiones implementadas |
| Modelos e hiperparámetros | CNN/MLP y configuraciones independientes implementados |
| Tradicional | Baseline supervisado implementado; resultados preliminares limitados |
| CenFL | Adaptado a imágenes/tabular y número de clases; validación multicliente |
| Dirichlet | Cuatro alphas preparados y validación de integridad |
| Métricas predictivas/comunicación | Accuracy/loss, bytes y tiempos federados; métricas macro en tradicional |
| Semidescentralizado | Primera etapa con cálculo delegado y cambio real de cliente; transporte con relay central. P2P y eliminación del punto único de fallo pendientes |
| Tres métodos de agregación | Media ponderada, mediana y media recortada implementadas; con cuatro clientes y recorte 25 %, los dos últimos coinciden numéricamente |
| Round-Robin, Lotería y política propia | Implementadas y trazables; adaptativa basada en CPU, RAM, RTT, participación y equidad suave |
| Diseño experimental completo | Pendiente igualar presupuestos, repetir semillas y analizar estabilidad/comunicación |

Detalle, comandos y límites de la nueva etapa: [AGREGACION.md](AGREGACION.md).

No se afirma un porcentaje de avance por contar archivos o pruebas: el criterio
del 40 % depende de la evaluación docente. La agregación delegada demuestra
elección y cálculo en clientes, pero no acredita todavía transporte P2P ni
resistencia a la caída del coordinador.
