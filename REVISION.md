# Revisión científica del artículo

Versión reproducible `exam-review-v1`. El [artículo en inglés](paper/articulo.pdf)
usa Engineering Proceedings. El [proyecto LaTeX](paper/) incluye topología,
secuencia de mensajes, recuperación y un banco físico propuesto.

| Punto del dictamen | Evidencia y alcance |
| --- | --- |
| E01–E03. Datos y horizonte | Piloto original de 732 corridas, más 25 corridas de 50 pases con los 7112 ejemplos privados y 2947 de test de UCI HAR. Cinco semillas, FedAvg, α = 0,5, cuatro clientes en loopback. Quedan las corridas largas de imágenes y 100 rondas reales. |
| E04–E06. CPU, memoria y red | Tres perfiles de servicio con CPU, RAM, RTT y ancho de banda variables en un modelo de eventos discretos. El plan LAN habilita la validación física. |
| E07. Costo del coordinador | Tiempo de CPU del hilo de ronda, tráfico, tiempo y bytes a 90 %, muestras por MiB y rondas por segundo. Quedan CPU total, RSS, sondas aisladas y energía en equipos separados. |
| E08. Fallos | Desconexión después de recibir el encargo, dos deadlines consecutivos y resultado malformado. Tres políticas y tres semillas por escenario sobre TCP. Quedan corte durante el envío, reconexión controlada y caída del coordinador. |
| E09–E10. Ablación y pesos | Cinco exclusiones renormalizadas, CPU y RTT solos, pesos uniformes y mayor peso de CPU o RTT, sobre las mismas cargas modeladas. |
| E11–E14. Escala y referencias | 4, 8 y 16 candidatos, 100 encargos, cinco semillas y probabilidades de fallo de 0 %, 5 %, 10 % y 20 % en el modelo. Comparación con menor CPU, menor RTT y una referencia de costo inspirada en Ruggeri et al. que accede a capacidad absoluta. Las pruebas cortas con 8 y 16 clientes también completaron dos rondas por TCP en loopback, con todos los aportes por ronda. [Referencia](https://doi.org/10.1109/TNSM.2025.3551257) |
| E15–E16. P2P y energía | Experimentos propuestos con entrega directa y medición externa de energía. |
| Estadística y auditoría | Intervalos bootstrap pareados por semilla y Cohen dᶻ, mediana, IQR y P95, fases de los dos picos del piloto y comparación L2 y máxima diferencia de los pesos guardados. |
| Edición | Título y metadatos actualizados. El equipo debe confirmar nombres completos, afiliaciones, correspondencia, roles CRediT, financiación y conflictos de interés. |

## Reproducir la revisión

En PowerShell desde la raíz, con Python y los paquetes de `requirements.txt`.
El [plan de convergencia](paper/revision/convergence_plan.json) registra versiones
de PyTorch y NumPy y el presupuesto usado. Ejecuta las corridas de tiempo por
separado en el host para reducir interferencias.

```powershell
git checkout exam-review-v1
python -m data.prepare_benchmarks --seeds 42 43 44 --alphas 10 1 0.5 0.1
python -m tools.exam_study --profile full --rounds 2 --train-limit 256 --test-limit 512 --output runs/examen_factorial
python -m tools.exam_study --profile convergence --datasets uci_har --seeds 42 43 44 45 46 --rounds 50 --output runs/review_convergence_har
python -m tools.review_faults --output runs/review_fault_trials --evidence paper/revision
python -m tools.review_emulation paper/revision
foreach ($ClientCount in 8, 16) {
    python -m tools.exam_study --profile convergence --datasets uci_har --clients $ClientCount --seeds 42 --rounds 2 --train-limit 256 --test-limit 512 --output "runs/review_scale_$ClientCount"
}
python -m tools.review_analysis --pilot runs/examen_factorial --convergence runs/review_convergence_har --output paper/revision --scale-smoke runs/review_scale_8 runs/review_scale_16
```

El runner de entrenamiento reanuda réplicas terminadas al repetir el mismo
comando. Las latencias y elecciones del score dependen de planificación, carga
y red medidos. La auditoría de pesos calcula diferencias a partir de los
checkpoints de cada repetición. Los tiempos, las detecciones de atípicos y las
elecciones pueden variar entre hosts. La revisión publicada conserva los CSV
originales. La simulación usa observaciones y fallos comunes a cada política
dentro de una semilla. [Planes y resultados](paper/revision/)

El score de elección usa CPU libre, RAM libre, RTT, fiabilidad de
actualizaciones y asignaciones previas. En vivo aparece en **Agregación**.
**AV/MiB** (VU/MiB en el artículo) cuenta actualizaciones aceptadas por MiB
de tráfico medido y aparece en **Entrenamiento**. [Guía de demostración](EXAMEN_FINAL.md)

## Protocolo para el banco físico

Usa un coordinador, una red LAN accesible y clientes separados. Registra
arquitectura, núcleos y RAM de cada dispositivo, y mide capacidad de enlace y
RTT antes de la primera corrida. Configura una condición por vez. Ejemplo
para 8 clientes con una IP ilustrativa del coordinador:

```powershell
$CoordinatorAddress = '192.168.1.10' # Sustituye por la IP de la LAN
python -m data.prepare_benchmarks --datasets uci_har --seeds 42 --alphas 0.5 --clients 8
python -m tools.audit_benchmarks --datasets uci_har --clients 8
python -m tools.configure_benchmark --dataset uci_har --clients 8 --architecture delegated --policy adaptive --method fedavg --rounds 50 --server-host $CoordinatorAddress
python -m server.server --config configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg_delegated_adaptive_fedavg_n8/server.json --wait-all
```

En cada cliente ejecuta el comando con su ID y los archivos indicados por su
configuración. Distribuye por privado la misma clave de equipo y las
configuraciones generadas, el archivo de metadatos, el shard del cliente y
el pool público, conservando rutas relativas a la raíz. El coordinador
necesita además el test y acceso desde la LAN al puerto configurado.

```powershell
python -m client.client --config configs/benchmarks/uci_har/dirichlet_seed42_alpha0.5_fedavg_delegated_adaptive_fedavg_n8/client_c1.json
```

Repítelo con 4 y 16, las tres políticas y CenFL, con al menos cinco semillas.
Mantén el mismo pool y modelo por contraste. Alterna el orden de las
condiciones y rota los IDs entre capacidades, aplica cargas y restricciones
independientes, y registra qué controles se usaron. Mide CPU y RSS por
proceso, carga de sondas, tiempos de agregación y consumo en el enchufe por
dispositivo. Para evaluar recuperación, registra el instante de desconexión,
deadline, reelección y primera ronda que vuelve a aceptar al cliente. El
análisis físico debe conservar fallos y latencias atípicas. La arquitectura
actual depende del coordinador para retransmitir, confirmar y evaluar cada
ronda.
