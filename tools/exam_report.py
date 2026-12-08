"""Export reproducible tables and figures from completed exam-study runs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.aggregation import EXAM_METHODS
from common.telemetry import communication_totals
from tools.exam_study import GROUP, POLICIES, conditions, save_csv, summarize


NAMES = {'fashion_mnist': 'Fashion-MNIST', 'kmnist': 'KMNIST', 'uci_har': 'UCI HAR', 'mnist': 'MNIST'}
METHODS = dict(zip(EXAM_METHODS, ('FedAvg', 'Mediana', 'Mediana geométrica')))
POLICY = dict(zip(POLICIES, ('Round-robin', 'Lotería', 'Adaptativa')))
COLORS = ('#257189', '#ef9556', '#376451', '#855795')


def metric(row, name, factor=1, digits=2):
    if not row or name+'_mean' not in row:
        return '--'
    result = f'{row[name+"_mean"]*factor:.{digits}f}'
    deviation = row[name+'_sd']
    return result+f' $\\pm$ {deviation*factor:.{digits}f}' if deviation is not None else result


def table(path, columns, headers, rows):
    path.write_text('\n'.join([f'\\begin{{tabular}}{{{columns}}}\\toprule',
                              ' & '.join(headers)+r' \\', r'\midrule',
                              *(' & '.join(map(str, row))+r' \\' for row in rows),
                              r'\bottomrule', r'\end{tabular}', '']), encoding='utf-8')


def figures(destination, datasets, lookup):
    levels = [None, 10., 1., .5, .1]
    labels = ['IID', '10', '1', '0.5', '0.1']
    fig, axes = plt.subplots(2, 2, figsize=(7, 4.6), layout='constrained')
    for ax, dataset in zip(axes.flat, datasets):
        for method, color in zip(EXAM_METHODS, COLORS):
            points = [lookup.get((dataset, 'centralized', a, method, None)) for a in levels]
            indexes = [i for i, row in enumerate(points) if row and row['n']==3]
            if indexes:
                ax.errorbar(indexes, [points[i]['macro_f1_mean'] for i in indexes],
                            yerr=[points[i]['macro_f1_sd'] for i in indexes], marker='o', lw=1.4,
                            capsize=2, label=METHODS[method], color=color)
        ax.set(title=NAMES[dataset], xticks=range(len(levels)), xticklabels=labels, ylabel='F1 macro', ylim=(0, 1))
        ax.grid(axis='y', alpha=.25)
    axes.flat[0].legend(fontsize=7, loc='upper right')
    fig.supxlabel('Partición: IID o α de Dirichlet', fontsize=10)
    fig.savefig(destination/'heterogeneity.pdf', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout='constrained')
    labels = ['CenFL', *POLICY.values()]
    for i, (dataset, color) in enumerate(zip(datasets, COLORS)):
        points = [lookup.get((dataset, 'centralized', .5, 'fedavg', None))]
        points += [lookup.get((dataset, 'delegated', .5, 'fedavg', policy)) for policy in POLICIES]
        xs = [j+(i-(len(datasets)-1)/2)*.17 for j,row in enumerate(points) if row and row['n']==3]
        valid = [row for row in points if row and row['n']==3]
        for ax, key, scale, label in zip(axes, ('round_seconds','application_bytes'), (1000, 1/2**20),
                                         ('Tiempo medio por ronda (ms)', 'Tramas hasta última evaluación (MiB)')):
            ax.bar(xs, [r[key+'_mean']*scale for r in valid], width=.16,
                   yerr=[r[key+'_sd']*scale for r in valid], capsize=2, color=color, label=NAMES[dataset])
            ax.set(ylabel=label, xticks=range(len(labels)), xticklabels=labels)
            ax.tick_params(axis='x', labelrotation=20, labelsize=8)
            ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(destination/'communication.pdf', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.65), layout='constrained')
    for dataset, color in zip(datasets, COLORS):
        points = [lookup.get((dataset, 'centralized', a, 'fedavg', None)) for a in levels]
        indexes = [i for i, row in enumerate(points) if row]
        for ax, key, label in zip(axes, ('entropy','js_divergence'), ('Entropía normalizada', 'Divergencia Jensen–Shannon')):
            ax.errorbar(indexes, [points[i][key+'_mean'] for i in indexes], yerr=[points[i][key+'_sd'] for i in indexes],
                        marker='o', lw=1.4, capsize=2, label=NAMES[dataset], color=color)
            ax.set(ylabel=label, xlabel='Partición o α')
            ax.set_xticks(range(len(levels)), ['IID', '10', '1', '0.5', '0.1'])
            ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(destination/'distribution.pdf', bbox_inches='tight')
    plt.close(fig)


def export(study, destination):
    plan = json.loads((study/'plan.json').read_text())
    rows = json.loads((study/'results.json').read_text())
    for row in rows:
        if row['architecture']=='traditional' or 'updates_per_mib' in row:
            continue
        # The pilot predates the metric. Recompute it from its actual round CSV.
        with (study/row['run']/'server'/'metrics.csv').open(encoding='utf-8', newline='') as handle:
            trace = [{key: int(r[key]) for key in ('round','updates_ok','bytes_sent_total','bytes_received_total')}
                     for r in csv.DictReader(handle)]
        row.update(communication_totals(trace))
    datasets = plan['datasets']
    planned = len(list(conditions(datasets, plan['profile'])))
    destination.mkdir(parents=True, exist_ok=True)
    results = summarize(rows)
    complete = [row for row in results if row['n'] == 3]
    lookup = {tuple(row[g] for g in GROUP): row for row in complete}
    # Copy only measured scalar data, independent of local paths or key files.
    save_csv(destination/'replications.csv', rows)
    save_csv(destination/'conditions.csv', results)
    (destination/'plan.json').write_text(json.dumps(plan, indent=2), encoding='utf-8')
    macro = {'RunCount': len(rows), 'PlannedCount': planned, 'CompleteCount': len(complete),
             'StudyRounds': plan['rounds'], 'TrainSize': rows[0]['train_samples'], 'TestSize': rows[0]['test_samples']}
    (destination/'values.tex').write_text(''.join(f'\\newcommand{{\\{key}}}{{{value}}}\n' for key,value in macro.items()), encoding='utf-8')
    baseline = []
    for dataset in datasets:
        references = [('Tradicional', 'traditional', None, None, None), ('CenFL', 'centralized', .5, 'fedavg', None)]
        references += [(POLICY[p], 'delegated', .5, 'fedavg', p) for p in POLICIES]
        for label, arch, alpha, method, policy in references:
            row = lookup.get((dataset, arch, alpha, method, policy))
            baseline.append([NAMES[dataset], label, metric(row, 'accuracy', 100, 1), metric(row, 'macro_f1', digits=3),
                             metric(row, 'application_bytes', 1/2**20, 2), metric(row, 'round_seconds', 1000, 0)])
    table(destination/'baseline.tex', 'llrrrr', ['Dataset', 'Paradigma/política', 'Exactitud (\\%)', 'F1 macro', 'MiB', 'ms/ronda'], baseline)
    crossing = []
    for dataset, method in product(datasets, EXAM_METHODS):
        central = lookup.get((dataset, 'centralized', .5, method, None))
        delegated = [lookup.get((dataset, 'delegated', .5, method, p)) for p in POLICIES]
        crossing.append([NAMES[dataset], METHODS[method], metric(central, 'macro_f1', digits=3),
                         *(metric(r,'macro_f1',digits=3) for r in delegated)])
    table(destination/'crossing.tex', 'llrrrr', ['Dataset', 'Método', 'CenFL', *POLICY.values()], crossing)
    fairness = []
    for dataset,policy in product(datasets,POLICIES):
        row = lookup.get((dataset, 'delegated', .5, 'fedavg', policy))
        fairness.append([NAMES[dataset],POLICY[policy],metric(row,'jain',digits=3),
                         metric(row,'handoffs',digits=1),metric(row,'delegation_seconds',1000,1)])
    table(destination/'fairness.tex','llrrr',['Dataset','Política','Jain','Cambios','Ida/vuelta (ms)'],fairness)
    efficiency = []
    for dataset, method in product(datasets, EXAM_METHODS):
        groups = [lookup.get((dataset, 'centralized', .5, method, None))]
        groups += [lookup.get((dataset, 'delegated', .5, method, policy)) for policy in POLICIES]
        efficiency.append([NAMES[dataset], METHODS[method], *(metric(row, 'updates_per_mib') for row in groups)])
    table(destination/'efficiency.tex', 'llrrrr', ['Dataset', 'Método', 'CenFL', *POLICY.values()], efficiency)
    comparisons = []
    changes, timing_deltas = [], []
    for dataset in datasets:
        mild = lookup.get((dataset, 'centralized', 10., 'fedavg', None))
        severe = lookup.get((dataset, 'centralized', .1, 'fedavg', None))
        rr = lookup.get((dataset, 'delegated', .5, 'fedavg', 'round_robin'))
        adaptive = lookup.get((dataset, 'delegated', .5, 'fedavg', 'adaptive'))
        lottery = lookup.get((dataset, 'delegated', .5, 'fedavg', 'lottery'))
        compare = lambda a, b, field, scale: f'{(a[field+"_mean"]-b[field+"_mean"])*scale:+.2f}' if a and b else '--'
        comparisons.append([NAMES[dataset], compare(severe,mild,'macro_f1',100), compare(adaptive,rr,'round_seconds',1000),
                            compare(adaptive,lottery,'round_seconds',1000)])
        if mild and severe:
            changes.append((dataset, (severe['macro_f1_mean']-mild['macro_f1_mean'])*100))
        if adaptive and rr and lottery:
            timing_deltas.append((adaptive['round_seconds_mean']-rr['round_seconds_mean'],
                                  adaptive['round_seconds_mean']-lottery['round_seconds_mean']))
    table(destination/'changes.tex','lrrr',['Dataset','$\\Delta$ F1 (pp)','$\\Delta$ vs. RR (ms)','$\\Delta$ vs. lotería (ms)'],comparisons)
    anchor = next((row for row in rows if row['dataset']=='fashion_mnist' and row['alpha']==.5 and
                   row['method']=='fedavg' and row['policy']=='adaptive' and row['seed']==42), None)
    if anchor:
        trace = json.loads((study/anchor['run']/'server'/'summary.json').read_text())['aggregation_history']
        decision = next(e for e in trace if e['status']=='completed')
        (destination/'score_example.json').write_text(json.dumps(decision, indent=2), encoding='utf-8')
        terms = ('cpu_free', 'ram_free', 'network', 'reliability', 'fairness')
        score_rows = [[f"{cid}{' (elegido)' if cid==decision['selected'] else ''}",
                       *(f'{parts[key]:.4f}' for key in terms), f'{decision["scores"][cid]:.4f}']
                      for cid,parts in decision.get('score_terms', {}).items()]
    else:
        score_rows = [['Pendiente', '--', '--', '--', '--', '--', '--']]
    table(destination/'score.tex', 'lrrrrrr', ['Cliente','CPU','RAM','RTT','Fiabilidad','Equidad','Score'], score_rows)
    figures(destination,datasets,lookup)
    paired = defaultdict(list)
    for row in rows:
        if row['architecture']!='traditional':
            paired[(row['dataset'],row['seed'],row['alpha'],row['method'])].append(row)
    matched = [group for group in paired.values() if len(group)==4]
    if matched:
        differences = [max(r['macro_f1'] for r in group)-min(r['macro_f1'] for r in group) for group in matched]
        bytes_ratios = [mean(r['application_bytes'] for r in group if r['architecture']=='delegated')
                        /next(r['application_bytes'] for r in group if r['architecture']=='centralized') for group in matched]
        (destination/'observations.tex').write_text(
            f'En {len(matched)} bloques emparejados completos, la amplitud máxima de F1 macro entre CenFL y las tres políticas '
            f'fue {max(differences):.4f}. El cociente medio de bytes delegados respecto a CenFL fue {mean(bytes_ratios):.2f} '
            'para esos mismos bloques. Se trata del costo de la topología con retransmisión central, medido en loopback.\n', encoding='utf-8')
    else:
        (destination/'observations.tex').write_text('Los bloques emparejados se reportarán conforme finalicen las réplicas.\n', encoding='utf-8')
    analysis = []
    if changes:
        largest = max(changes, key=lambda result: abs(result[1]))
        analysis.append(f'Al pasar de $\\alpha=10$ a $\\alpha=0.1$, el F1 macro de CenFL con FedAvg disminuyó en '
                        f'{sum(delta<0 for _,delta in changes)} de {len(changes)} datasets. '
                        f'El mayor cambio absoluto ocurrió en {NAMES[largest[0]]} ({largest[1]:+.2f} pp).')
    if timing_deltas:
        analysis.append(f'La adaptativa tuvo menor tiempo medio de ronda que round-robin en '
                        f'{sum(rr<0 for rr,_ in timing_deltas)} de {len(timing_deltas)} datasets y que la lotería en '
                        f'{sum(lottery<0 for _,lottery in timing_deltas)} de {len(timing_deltas)}. Estos contrastes son descriptivos.')
    fed_times = [r['round_seconds'] for r in rows if r['architecture']!='traditional']
    if fed_times and max(fed_times)>10*median(fed_times):
        analysis.append(f'En las corridas federadas, la mediana del tiempo medio de ronda fue {median(fed_times):.2f} s '
                        f'y el máximo fue {max(fed_times):.2f} s. Conservamos todas las corridas y sus desviaciones. '
                        'La dispersión limita las comparaciones de tiempo en el host compartido.')
    ratios = []
    for group in matched:
        reference = next(r.get('updates_per_mib') for r in group if r['architecture']=='centralized')
        delegated = [r.get('updates_per_mib') for r in group if r['architecture']=='delegated']
        if reference and all(v is not None for v in delegated):
            ratios.append(mean(delegated)/reference)
    if ratios:
        analysis.append(f'En los {len(ratios)} bloques comparables, la media del cociente de aportes válidos por MiB '
                        f'de la delegación frente a CenFL fue {mean(ratios):.2f}. '
                        'La retransmisión de los deltas redujo el rendimiento de la comunicación con el mismo número de aportes.')
    (destination/'analysis.tex').write_text('\n\n'.join(analysis)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.study, args.destination)


if __name__ == '__main__':
    main()
