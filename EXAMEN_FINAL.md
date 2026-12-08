# Reproducción y defensa del examen

[Repositorio del proyecto en GitHub](https://github.com/JaherHT/Federated_IID_vs_nonIID)

Cada ejecución usa un dataset. El piloto y la comparación de convergencia usan cuatro clientes. El coordinador fijo de CenFL calcula la agregación. En el modo semidescentralizado un cliente elegido la calcula y el coordinador retransmite y evalúa. Si el agregador cae, otro cliente puede completar la misma ronda con los aportes válidos recibidos. La caída del coordinador requiere reiniciar el experimento.

## Preparación y demostración

Desde la raíz del repositorio en PowerShell, con el entorno de Python y las dependencias de `requirements.txt` activos:

```powershell
python -m data.prepare_benchmarks --seeds 42 43 44 --alphas 10 1 0.5 0.1
python -m tools.audit_benchmarks
```

Si aún no existe `secret.key`, ejecuta `python tools/gen_key.py` una vez para las demos federadas locales.

En una ventana ejecuta `.\INICIAR_DASHBOARD.cmd` y abre `http://127.0.0.1:8080`. Selecciona «En vivo · esperar servidor». En otra ventana, ejecuta una demo a la vez.

```powershell
# Tradicional con el pool completo. Accuracy, F1 macro y pérdida por época.
python -m tools.exam_traditional --dataset uci_har --epochs 4 --epoch-delay 2

# CenFL: cuatro clientes, Dirichlet, agregador fijo.
.\INICIAR_CENTRALIZADO.cmd --dataset fashion_mnist --partition dirichlet --alpha 0.5 --method median --rounds 4

# Semidescentralizado: puntajes reales en la sección Agregación.
.\INICIAR_DEMO.cmd --dataset fashion_mnist --partition dirichlet --alpha 0.5 --method geometric_median --policy adaptive --rounds 6

# Defensa: c1 sale al recibir el encargo. c2 completa la primera ronda.
.\INICIAR_DEMO.cmd --dataset uci_har --method geometric_median --rounds 4 --round-delay 3 --disconnect-aggregator
```

Los launchers federados son demos acotadas. Para configuraciones de procesos en máquinas distintas e identificación de cada cliente, consulta [AGREGACION.md](AGREGACION.md) y genera configs con `tools.configure_benchmark`. Para probar Lotería o Round-Robin usa `--policy lottery` o `--policy round_robin`.

## Estudio comparativo

```powershell
# Recrea el presupuesto del artículo: 4 datasets, 3 semillas, 732 corridas.
python -m tools.exam_study --output runs/examen_factorial --rounds 2 --train-limit 256 --test-limit 512

# Estudio con el conjunto privado y test oficiales completos.
python -m tools.exam_study --output runs/examen_pool_completo --rounds 20

# Regenera tablas, figuras y CSV con las corridas terminadas.
python -m tools.exam_report runs/examen_factorial paper/results
```

El runner guarda cada réplica al terminar y reanuda las pendientes al repetir exactamente el comando con la misma carpeta. La referencia tradicional comparte pool, modelo, inicialización, optimizador y pases de datos con la federación. Se prepara un pool de índices fijo por dataset antes de particionar. El runner genera sus shards a partir de ese pool para las tres semillas. La preparación de datos de arriba también deja shards disponibles para las demos independientes. La opción `--profile pilot` cruza los tres métodos en α = 0,5 y usa FedAvg para los otros niveles. El perfil completo cruza FedAvg, mediana por coordenada y mediana geométrica ponderada con las tres políticas, en IID y en los cuatro valores de α. Cada condición utiliza 42, 43 y 44. El tradicional se entrena una vez por dataset y semilla.

Cada corrida federada usa cuatro clientes y un coordinador reales por TCP de loopback. El código ejecuta las tareas en el mismo proceso para evitar volver a cargar PyTorch en cada réplica. Los tiempos de ronda excluyen arranque y guardado, y los bytes cuentan las tramas de aplicación hasta la evaluación final. En tradicional, los cero bytes corresponden al entrenamiento después de reunir los datos. Las cifras del piloto caracterizan un arranque en un host compartido. Para estimar impacto de la política en una red física, repite con máquinas y cargas diferenciadas.

## Evidencia de la entrega

| Requisito | Evidencia verificable |
|---|---|
| Datos y entrenamiento | Cuatro datasets, CNN/MLP, tradicional, CenFL y agregación delegada real. |
| Diseño factorial | 244 condiciones y 732 corridas. IID y cuatro α, tres métodos, tres políticas en modo delegado, tres semillas por condición. |
| Score y métrica propia | Score de elección trazable y **AV/MiB** calculado por ronda. Las 720 corridas federadas tienen la métrica recalculada desde las trazas registradas. |
| Resultados | Accuracy, F1 macro, pérdida, tiempos, bytes, equidad y AV/MiB. CSV por réplica y medias con desviación estándar por condición. |
| Defensa | Monitor animado en vivo y prueba que desconecta al primer agregador sin interrumpir la ronda. |
| Artículo | PDF en inglés con plantilla Engineering Proceedings, diagramas de arquitecturas y protocolo, gráficas medidas y proyecto LaTeX. |

Para defender la métrica, abre **Entrenamiento → Aportes válidos por MiB**. Describe el numerador, que cuenta aportes aceptados, y el denominador, que suma tráfico de aplicación medido después de la evaluación inicial. El valor acumulado divide los totales. En el piloto, el AV/MiB de la delegación fue 0,67 veces el de CenFL en promedio por bloque emparejado. [Tabla por condición](paper/results/conditions.csv)

La revisión añade 25 corridas con UCI HAR completo, cinco semillas y 50 pases,
fallos controlados por TCP y un análisis de sensibilidad del score sobre un
modelo de recursos. Consulta las [corridas, comandos y plan LAN](REVISION.md)
para reproducir la evidencia. Quedan pendientes la validación en equipos
físicos y las corridas largas en los datasets de imágenes. El artículo utiliza
los nombres disponibles en el informe previo del equipo.

La [fuente LaTeX](paper/articulo.tex), el [PDF](paper/articulo.pdf) y los [resultados](paper/results/) incluyen métodos, score, datos y límites. La carpeta `paper/Definitions/` contiene los archivos de la [plantilla oficial MDPI](https://www.mdpi.com/authors/latex). En `paper/` ejecuta dos veces `pdflatex -interaction=nonstopmode -halt-on-error articulo.tex` para actualizar referencias.
