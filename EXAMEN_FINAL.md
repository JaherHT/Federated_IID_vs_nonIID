# Reproducción y defensa del examen

Cada ejecución usa un dataset. Los cuatro clientes se mantienen en todos los experimentos federados. El coordinador fijo de CenFL calcula la agregación. En el modo semidescentralizado un cliente elegido la calcula y el coordinador retransmite y evalúa. Si el agregador cae, otro cliente puede completar la misma ronda con los aportes válidos recibidos. La caída del coordinador requiere reiniciar el experimento.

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

La [fuente LaTeX](paper/articulo.tex), el [PDF](paper/articulo.pdf) y los [resultados](paper/results/) incluyen métodos, score, datos y límites. La carpeta `paper/Definitions/` contiene los archivos de la [plantilla oficial MDPI](https://www.mdpi.com/authors/latex). En `paper/` ejecuta dos veces `pdflatex -interaction=nonstopmode -halt-on-error articulo.tex` para actualizar referencias.
