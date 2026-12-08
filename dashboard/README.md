# Monitor de procesos iniciados por consola

## Qué se puede ver durante una ejecución

- **Vista general:** flujo animado de distribución, aportes, sondas de recursos, encargo al agregador y evaluación. La fase activa y las últimas transiciones aparecen junto al mapa. En tradicional se muestra el entrenamiento y la evaluación en el servidor.
- **Entrenamiento:** accuracy, F1 macro, pérdida, tráfico enviado y recibido y tiempos por ronda o época. Los nuevos puntos resaltan al cerrarse cada evaluación y se pueden descargar los valores en CSV.
- **Agregación:** estados de cada intento, cambio de agregador, barras de score de cada candidato bajo la política adaptativa y desglose del elegido. [Políticas y métodos](../AGREGACION.md)

Los datos se consultan cada 1,5 s. Los puntos se incorporan al guardarse la evaluación, y las animaciones del mapa representan actividad observada. El botón **Movimiento** y la preferencia del sistema permiten desactivar las animaciones. Las ejecuciones guardadas se presentan como historial.

La métrica del equipo **AV/MiB** divide la cantidad de aportes aceptados entre los MiB de aplicación enviados y recibidos. Por ronda utiliza la diferencia entre contadores consecutivos. El total de la ejecución divide los aportes acumulados entre el tráfico desde la evaluación inicial, con 1 MiB = 1 048 576 bytes. La curva aparece también en históricos con contadores suficientes. El F1 por ronda se muestra si fue registrado. En tradicional se muestran las gráficas de test y duración.

Arranca `INICIAR_DASHBOARD.cmd` y abre `http://127.0.0.1:8080`. Para observar elecciones con score, ejecuta `INICIAR_DEMO.cmd --policy adaptive --rounds 6` en otra ventana. [Comandos de defensa](../EXAMEN_FINAL.md)

El dashboard observa cliente y servidor normales. No necesitas usar el lanzador
de experimentos locales para ver actividad.

**CenFL:** `INICIAR_CENTRALIZADO.cmd --dataset uci_har` inicia la demo con el
servidor como agregador fijo. Consulta [CENTRALIZADO.md](../CENTRALIZADO.md).

## PowerShell

Desde la raíz de este checkout, define el intérprete en cada terminal:

```powershell
$PY = Join-Path $env:USERPROFILE '.venvs\fed-fmnist\Scripts\python.exe'
if (-not (Test-Path $PY)) { $PY = (Get-Command python).Source }
```

Terminal del monitor:

```powershell
& $PY -m dashboard.server
```

Abre http://127.0.0.1:8080. También puedes ejecutar INICIAR_DASHBOARD.cmd:
busca ese entorno automáticamente o utiliza Python del PATH. Acepta la
variable FEDERATED_PYTHON para indicar otro intérprete.

Terminal de tu cliente:

```powershell
& $PY -m client.client --config client\config.json
```

El panel **Procesos iniciados por consola** muestra dataset, partición, destino,
muestras, PID y estados de conexión, reintento, espera y entrenamiento. Funciona
aunque el coordinador sea remoto y aún no responda. El monitor empieza una vez
cargados el modelo y los datos; los errores anteriores aparecen en consola.

En la máquina del coordinador:

```powershell
& $PY -m server.server --config server\config.json --wait-all
```

**--wait-all** exige todos los clientes esperados antes de iniciar. Sin ese
argumento se respeta el JSON existente: actualmente min_clients es 1 y
start_timeout_s es 30; puede iniciar con un cliente al agotarse la ventana.
El dashboard no modifica esa configuración.

El servidor aparece antes de la primera ronda, esperando sus clientes. El
selector empieza en **En vivo · esperar servidor** y detecta nuevas ejecuciones.
Los resultados guardados se consultan seleccionándolos manualmente. Al terminar
una ejecución observada conserva sus resultados hasta detectar el siguiente servidor.

## Máquinas y copias del código

- El panel local observa procesos de este checkout en esta máquina.
- Para la federación completa consulta el dashboard de la máquina del servidor:
  ahí se ven los clientes remotos que completaron HELLO.
- Un cliente con servidor remoto muestra su estado local, sin inventar métricas
  globales que solo posee el coordinador.
- La carpeta anidada Federated_IID_vs_nonIID-master es otra copia. Ejecutar
  código desde ella no activa la instrumentación de este checkout.

Para acceso LAN al dashboard del coordinador:

```powershell
& $PY -m dashboard.server --host 0.0.0.0 --port 8080
```

Abre http://IP_DEL_COORDINADOR:8080. Es de solo lectura y no incluye autenticación;
por defecto solo escucha en localhost. HTTP 8080 y entrenamiento TCP 5000 son
puertos distintos.

## Datasets verificados

La vista **Distribución de datos** descubre dinámicamente los directorios con
meta.json en data/processed. Distingue archivos disponibles, solo metadatos y
datos externos sin integrar. Los cuatro benchmarks ya preparados se describen
en [EXAMEN_AVANCE.md](../EXAMEN_AVANCE.md).

| Dataset | Ubicación | Estado |
|---|---|---|
| Fashion-MNIST | data/processed/fashion_mnist, iid y noniid | Archivos presentes; flujo actual configurado |
| KMNIST | data/processed/kmnist | Preparado: IID y Dirichlet, CNN |
| UCI HAR | data/processed/uci_har | Preparado: IID y Dirichlet, MLP tabular, seis clases |
| MNIST | data/processed/mnist | Preparado desde el archivo local: IID y Dirichlet, CNN |
| Sign Language MNIST | %USERPROFILE%/Downloads/sing_mnist | CSV externos; sin integrar |

Los cuatro benchmarks son Fashion-MNIST, KMNIST, UCI HAR y MNIST.
Sign Language MNIST permanece como archivo externo opcional, sin integrar.
Cada entrenamiento utiliza uno de los cuatro datasets en sus cuatro clientes;
no se mezclan cuatro tareas distintas en una misma federación.

El cliente reporta dataset y partition en HELLO como campos opcionales.
Se infieren desde meta.json y rutas legacy o se declaran en la configuración.
El código lee normalización, forma de entrada y clases desde meta.json.
Los benchmarks de imágenes usan CNN y diez clases; UCI HAR usa mlp_tabular
con 561 variables y seis clases. El handshake evita mezclar datasets declarados
distintos. Sign Language MNIST todavía requiere otra adaptación.

La distribución original admite los dos formatos locales:
cliente: {clase: cantidad} y cliente: {counts: {...}, total: ...}.

## Métricas y almacenamiento

Las curvas muestran accuracy/loss global sobre test. La accuracy local se
calcula en el shard del cliente y no equivale a esa evaluación global.
El coordinador escribe live_status.json junto a los CSV y artefactos originales.
El cliente escribe .monitor/clients/, excluido de Git, sin claves, muestras ni pesos.

El frontend consulta cada 1,5 segundos. El heartbeat se renueva cada 2 segundos;
tras 10 segundos sin señal, el proceso se considera desactualizado. Un cierre
limpio distingue completado, interrumpido y error; un cierre forzado conserva
la última lectura hasta que expire. No se instrumenta cada minibatch.

El dashboard usa la biblioteca estándar de Python y HTML/CSS/JavaScript sin CDN.
No requiere Node ni instalar dependencias adicionales. El entrenamiento sí
requiere las dependencias del repositorio.

## Verificación

```powershell
& $PY -m unittest dashboard.test_dashboard -v
& $PY tools/smoke_local.py --rounds 2
& $PY tools/smoke_local.py --strategy logits --rounds 2
```

Opcionalmente comprueba sintaxis con node --check dashboard/web/app.js.

La regresión visual opcional se ejecuta con `python -m tools.check_dashboard`.
Requiere `requirements-dev.txt`, Edge o Chromium instalado y una ejecución
guardada de cada arquitectura. Comprueba navegación, modos de agregación,
distribuciones, CSV, móvil y recuperación de conexión. En Linux instala el
navegador con `python -m playwright install chromium` si aún no está disponible.


## Grafo de cada experimento

La vista general muestra todos los clientes registrados, el coordinador y el
agregador de la ronda. Se adapta a CenFL y al cálculo delegado con relay central,
para los cuatro datasets, IID o Dirichlet, FedAvg o logits, los tres métodos de
agregación y las tres políticas de elección. En logits incluye el conjunto público.
Las etiquetas muestran la configuración registrada, incluido α cuando corresponde.

El selector «Ronda del grafo» permite consultar aportes y elecciones de una ronda
anterior. «Ahora · en vivo» sigue la última observación. Las ejecuciones guardadas
se identifican como históricas. Los colores usan estados y aportes registrados;
las flechas describen el flujo lógico, no tráfico de paquetes medido. No se dibujan
enlaces P2P ni arquitecturas futuras que el backend todavía no registra.


En vivo, las flechas avanzan en la dirección de los envíos observados y los nodos
pulsan mientras entrenan o agregan. El servidor conserva las últimas 100 fases con
su ronda y marca de tiempo: permite visualizar durante 3 segundos operaciones que
terminan entre consultas del monitor (cada 1,5 s). No se mide cada paquete TCP.
Las animaciones se detienen en históricos, al terminar, al expirar el heartbeat o
al perder conexión con el monitor. Se respeta la preferencia de movimiento reducido.

## Presentación y movimiento

El monitor incluye mini gráficas en las métricas, un mapa con partículas en los
enlaces activos, el progreso global, las fases registradas de cada ronda y las
últimas transiciones con su hora. Los bytes enviados y recibidos son acumulados
de tramas de aplicación hasta la última evaluación registrada, no una tasa de red.

«Modo presentación» amplía el espacio para el experimento y oculta la navegación.
Para salir pulsa el mismo botón o Escape. «Movimiento activado» permite detener las
animaciones sin interrumpir el entrenamiento ni la actualización de los valores.
La preferencia de movimiento reducido del sistema tiene prioridad.

Después de actualizar este código, reinicia el proceso del dashboard para habilitar
la hoja de estilos local `studio.css`, y recarga el navegador con Ctrl+F5.
