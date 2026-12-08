# Artículo del examen

`articulo.pdf` es la versión compilada. El proyecto utiliza la clase y los recursos oficiales de MDPI con la opción `engproc`. [Plantilla oficial](https://www.mdpi.com/authors/latex)

Para regenerar el PDF, abre una terminal en esta carpeta y ejecuta dos veces:

```powershell
pdflatex -interaction=nonstopmode -halt-on-error articulo.tex
```

Conserva `Definitions/` y `results/` junto a `articulo.tex`. En Overleaf, selecciona `articulo.tex` como documento principal y pdfLaTeX como compilador.

`results/replications.csv` contiene las 732 ejecuciones. `results/conditions.csv` agrupa las tres semillas por condición y presenta medias y desviaciones estándar muestrales. Las columnas `valid_updates_total` y `training_bytes` permiten reproducir AV/MiB en cada réplica federada. El cálculo y el procedimiento para repetir las corridas están descritos en la guía del repositorio. [Guía de reproducción y defensa](../EXAMEN_FINAL.md)
