# Paper and experimental evidence

**Resource-Aware Aggregator Selection in Coordinator-Assisted Federated
Learning under Non-IID Data** is the English manuscript in the MDPI
Engineering Proceedings format. [Compiled PDF](articulo.pdf) ·
[LaTeX source](articulo.tex) · [Official template](https://www.mdpi.com/authors/latex)

The scientific revision is archived at Git tag `exam-review-v1`. It contains
the code, experimental plans, manuscript, and evidence. Use the
[revision guide (Spanish)](../REVISION.md) for exact commands and the
proposed LAN testbed. The [exam guide (Spanish)](../EXAMEN_FINAL.md)
covers the live demonstration.

## Build the paper

From the repository root, run pdfLaTeX until references stabilize, usually
twice.

```powershell
Set-Location paper
pdflatex -interaction=nonstopmode -halt-on-error articulo.tex
pdflatex -interaction=nonstopmode -halt-on-error articulo.tex
```

On Overleaf, upload `articulo.tex` together with `Definitions/`, `figures/`,
`results/`, and `revision/`. Select `articulo.tex` as the main document and
pdfLaTeX as the compiler. The diagrams in `figures/` are editable TikZ source.

## Results and their scope

| Evidence | Design | Files |
| --- | --- | --- |
| Factorial pilot | 732 short runs across four datasets. Three seeds per condition, 256 training and 512 test examples, two passes. | [Replications](results/replications.csv), [condition summaries](results/conditions.csv), [plan](results/plan.json) |
| Full-pool convergence | 25 runs on the complete private pool and official test set of UCI HAR. Five seeds, 50 passes, FedAvg at α = 0.5 in federated modes. | [Learning curves](revision/convergence.pdf), [run metrics](revision/convergence_runs.csv), [paired effects](revision/paired_effects.csv) |
| TCP recovery | 27 three-round tests covering a disconnect, two consecutive timeouts, and an invalid aggregation result. | [Fault trials](revision/tcp_fault_runs.csv) |
| Scale checks | Ten two-pass runs, including federated checks with 8 and 16 loopback clients. | [Protocol checks](revision/scale_smoke.csv) |
| Selector simulation | 2,520 simulations with modeled CPU, memory, network, and faults. Includes 4, 8, and 16 candidates, term ablations, and weight sensitivity. | [Model plan](revision/emulation_plan.json), [ablations](revision/emulation.pdf), [scaling](revision/emulation_scale.pdf), [summaries](revision/emulation_summary.csv) |
| Numerical and timing audits | Final checkpoint distances for matched runs and empirical latency distributions for the pilot. | [Pilot checkpoint pairs](revision/pilot_checkpoint_pairs.csv), [extended pairs](revision/convergence_checkpoint_pairs.csv), [latency distribution](revision/pilot_latency_cdf.pdf), [outliers](revision/pilot_latency_spikes.csv) |

Training and TCP measurements ran on one host over loopback. The selector
simulation varies device capacities and fault probabilities. The physical
LAN testbed diagram describes planned validation. Remaining work includes
full-pool image experiments and measurements on separate devices. Author
affiliations, correspondence, funding, and conflict declarations are
pending confirmation by the team.

All 540 pilot checkpoint pairs matched exactly. The extended study matched
8 of 15 pairs exactly and recorded the distances for the others. The adaptive
policy showed no round-time advantage on the loopback host. In the model its
service-time benefit depends on how well the score's inputs track absolute
device and network capacity.

## Reproduce the numbers

The `results/` CSVs give per-run measurements and three-seed summaries for
complete pilot conditions. Divide `valid_updates_total` by
`training_bytes / 1048576` to reproduce valid updates per MiB for any
federated pilot run with nonzero traffic and complete counters.

The revision CSVs record test accuracy and F1 by pass, time and bytes to
first reach 90% test accuracy, and paired bootstrap intervals. The
[convergence plan](revision/convergence_plan.json) records software versions,
training parameters, and seeds. The analysis uses local checkpoints and
traces reconstructed by the published commands. [Reproduction commands](../REVISION.md#reproducir-la-revisión)
