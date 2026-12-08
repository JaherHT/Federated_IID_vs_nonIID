# Final Project Paper

`articulo.pdf` is the compiled English manuscript. It uses the official MDPI class and assets with the `engproc` option. [Official template](https://www.mdpi.com/authors/latex)

To compile the manuscript, open a terminal in this directory and run the following command twice.

```powershell
pdflatex -interaction=nonstopmode -halt-on-error articulo.tex
```

Keep `Definitions/`, `figures/`, `results/`, and `revision/` alongside `articulo.tex`. On Overleaf, set `articulo.tex` as the main document and select pdfLaTeX. `figures/` contains the editable topology, model, protocol, failover and physical testbed diagrams.

`results/replications.csv` contains the 732 runs. `results/conditions.csv` groups three seeds per condition and reports means and sample standard deviations. The columns `valid_updates_total` and `training_bytes` reproduce the valid updates per MiB metric for each federated run. [Reproduction and demonstration guide](../EXAMEN_FINAL.md)

`revision/` includes full-pool UCI HAR traces and endpoint metrics, paired seed
effects, numerical checkpoint comparisons, pilot latency quantiles, controlled
TCP faults, and a separate discrete-event study. The emulation plan declares
the assumed capacities and fault distributions. See the [revision guide](../REVISION.md)
for exact reproduction commands and remaining physical-device and editorial work.
