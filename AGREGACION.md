# Selección y agregación real en clientes: primera etapa

El selector parte del código propuesto por el equipo. Selecciona el cliente;
el cálculo se ejecuta en ese proceso y el coordinador aplica/evalúa el resultado.

## Verlo en el dashboard

Desde la raíz de este checkout, en dos terminales:

```powershell
# Terminal 1
.\INICIAR_DASHBOARD.cmd
```

```powershell
# Terminal 2
.\INICIAR_DEMO.cmd --policy round_robin
```

Abre **http://127.0.0.1:8080**, selecciona **En vivo · esperar servidor** y entra
en **Agregación**. Verás ocho rondas y dos ciclos `c1, c2, c3, c4`, candidatos,
CPU/RAM, RTT, método, resultado y tiempo de cálculo. Los resultados se conservan.

Los CMD buscan `%USERPROFILE%\.venvs\fed-fmnist\Scripts\python.exe` o usan Python
del PATH. `FEDERATED_PYTHON` permite indicar otro intérprete. Con `$PY` definido,
los equivalentes son `& $PY -m dashboard.server` y, en otra terminal,
`& $PY -m tools.aggregation_demo --policy round_robin`.
Las dependencias están en requirements.txt, incluido psutil para medir recursos.

La demo utiliza datos reales preparados, un servidor y cuatro procesos de
cliente en una computadora: hasta 256 muestras por cliente, 512 de test, ocho
rondas y una pausa de dos segundos para observar la rotación. No representa
cuatro equipos físicos ni el estudio experimental completo. Para medir tiempos
sin pausas utiliza `--round-delay 0`.

## Otras combinaciones

Ejecuta una después de otra; utilizan el puerto 5097 por defecto:

```powershell
.\INICIAR_DEMO.cmd --policy lottery
.\INICIAR_DEMO.cmd --policy adaptive
.\INICIAR_DEMO.cmd --dataset uci_har --policy adaptive --method median
.\INICIAR_DEMO.cmd --dataset mnist --policy round_robin --method geometric_median
.\INICIAR_DEMO.cmd --dataset kmnist --partition dirichlet --alpha 0.5 --policy adaptive
```

También acepta `--rounds`, `--samples-per-client`, `--round-delay`, `--port`
y `--strategy logits`. Cada ejecución utiliza un solo dataset en sus cuatro clientes.

## Comandos normales en equipos distintos

Genera configuraciones sin modificar las configuraciones legacy del equipo:

```powershell
& $PY -m tools.configure_benchmark --dataset fashion_mnist --partition iid --architecture delegated --policy round_robin --rounds 8 --server-host IP_DEL_COORDINADOR

# Coordinador
& $PY -m server.server --config configs/benchmarks/fashion_mnist/iid_seed42_fedavg_delegated_round_robin_fedavg/server.json --wait-all

# Cada cliente: cambiar c1 por c2, c3 o c4
& $PY -m client.client --config configs/benchmarks/fashion_mnist/iid_seed42_fedavg_delegated_round_robin_fedavg/client_c1.json
```

Todos deben usar esta versión del código, datos/metadatos del mismo dataset y
la misma clave privada del equipo. No se necesitan puertos adicionales entre
clientes. El dashboard del coordinador muestra la federación completa.

## Políticas propuestas

- **Round-Robin:** siguiente identificador activo en un orden estable.
- **Lotería:** sorteo uniforme entre candidatos activos con RNG propio y semilla.
- **Adaptativa:** `0.30*(1-cpu/100) + 0.20*(1-ram/100) + 0.25/(1+rtt_ms/100)
  + 0.15*reliability + 0.10/(1+selection_count)`.

Solo son elegibles conexiones activas con actualización válida de esa ronda y
capacidad de agregación. CPU/RAM son del host. El RTT es una sonda de aplicación
medida en el coordinador, no latencia pura de red. Fiabilidad es la fracción de
actualizaciones locales válidas en hasta 20 registros recientes; al comienzo
hay poca historia. La equidad es suave: no garantiza turnos iguales con recursos
distintos. Los pesos son una heurística del equipo, no un ajuste experimental.

La adaptativa excluye mediciones faltantes, no finitas o fuera de rango; si no
hay candidato válido falla explícitamente, sin inventar valores ni cambiar a
otra política. La repetibilidad de Lotería exige los mismos candidatos y orden;
la adaptativa registra sus mediciones porque los recursos reales varían.

## Métodos

| Identificador | Cálculo |
|---|---|
| fedavg | Media ponderada por n_train |
| median | Mediana por coordenada, sin ponderar |
| geometric_median | Mediana geométrica ponderada por muestras con hasta 20 pasos de Weiszfeld sobre el vector completo |
| trimmed_mean | Opción compatible con demos previas. Ordena por coordenada, quita floor(n*0.25) valores de cada extremo y promedia sin ponderar |

El estudio compara `fedavg`, `median` y `geometric_median`. Con cuatro
actualizaciones y recorte de 25 %, `trimmed_mean` equivale a la mediana; con
menos de cuatro no se recorta. Las reglas admiten probabilidades, renormalizadas
por fila después de agregar. El [artículo](paper/articulo.pdf) justifica las tres
reglas con referencias y presenta su cruce con las políticas.
La privacidad diferencial existente solo permite media ponderada: su sensibilidad
y accountant no se atribuyen a los métodos robustos.

## Flujo y alcance

El servidor recibe y valida actualizaciones, mide candidatos y envía un job
`AGGREGATE` al elegido. El cliente devuelve `AGGREGATE_RESULT`. El coordinador
valida token, ronda, contribuyentes, muestras, formas y valores finitos; aplica
el resultado y evalúa. Si el elegido falla, conserva las actualizaciones y
reelege otro cliente. Sin candidatos restantes termina con error: no calcula
un agregado central oculto. El historial distingue elección, éxito y fallo.

**El cálculo cambia entre clientes; el transporte sigue siendo central.**
Es una etapa con relay, no P2P completo. El coordinador sigue siendo punto único
de fallo y ve los updates individuales, que también recibe el agregador elegido.
No es agregación segura ni prueba de cálculo correcto contra clientes maliciosos;
se presupone un equipo confiable. No se transmiten imágenes ni etiquetas.

Los CSV incluyen arquitectura, agregador, política, método, tiempo y tráfico.
summary.json y live_status.json conservan los intentos y recursos. Los bytes
incluyen relay y sondas; no son una estimación de tráfico P2P.

## Pruebas

```powershell
& $PY -m unittest common.test_aggregation data.test_benchmarks dashboard.test_dashboard -v
& $PY -m tools.smoke_benchmarks --datasets fashion_mnist --architecture delegated --policy round_robin --rounds 4
& $PY -m tools.smoke_benchmarks --datasets fashion_mnist --architecture delegated --policy adaptive --method median --rounds 3
& $PY -m tools.smoke_benchmarks --datasets uci_har --architecture delegated --policy lottery --method trimmed_mean --strategy logits --rounds 3
```

También se validó un fallo de proceso inyectado: c1 se cerró al recibir el job
de la primera ronda; c2 fue reelegido y completó esa ronda; c3 completó la segunda.
El modo CenFL anterior pasó su prueba de regresión.
