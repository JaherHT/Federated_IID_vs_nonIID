"""Export reproducible tables and figures from completed exam-study runs."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from common.aggregation import EXAM_METHODS
from common.telemetry import communication_totals
from tools.exam_study import GROUP, POLICIES, conditions, save_csv, summarize


NAMES = {'fashion_mnist': 'Fashion-MNIST', 'kmnist': 'KMNIST', 'uci_har': 'UCI HAR', 'mnist': 'MNIST'}
METHODS = dict(zip(EXAM_METHODS, ('FedAvg', 'Coordinate median', 'Geometric median')))
POLICY = dict(zip(POLICIES, ('Round-robin', 'Lottery', 'Adaptive')))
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
            indexes = [i for i, row in enumerate(points) if row]
            if indexes:
                ax.errorbar(indexes, [points[i]['macro_f1_mean'] for i in indexes],
                            yerr=[points[i]['macro_f1_sd'] or 0 for i in indexes], marker='o', lw=1.4,
                            capsize=2, label=METHODS[method], color=color)
        ax.set(title=NAMES[dataset], xticks=range(len(levels)), xticklabels=labels, ylabel='Macro F1', ylim=(0, 1))
        ax.grid(axis='y', alpha=.25)
    axes.flat[0].legend(fontsize=7, loc='upper right')
    fig.supxlabel('Partition: IID or Dirichlet α', fontsize=10)
    fig.savefig(destination/'heterogeneity.pdf', bbox_inches='tight')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7, 2.8), layout='constrained')
    labels = ['CenFL', *POLICY.values()]
    for i, (dataset, color) in enumerate(zip(datasets, COLORS)):
        points = [lookup.get((dataset, 'centralized', .5, 'fedavg', None))]
        points += [lookup.get((dataset, 'delegated', .5, 'fedavg', policy)) for policy in POLICIES]
        xs = [j+(i-(len(datasets)-1)/2)*.17 for j,row in enumerate(points) if row]
        valid = [row for row in points if row]
        for ax, key, scale, label in zip(axes, ('round_seconds','application_bytes'), (1000, 1/2**20),
                                         ('Mean round time (ms)', 'Application traffic (MiB)')):
            ax.bar(xs, [r[key+'_mean']*scale for r in valid], width=.16,
                   yerr=[(r[key+'_sd'] or 0)*scale for r in valid], capsize=2, color=color, label=NAMES[dataset])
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
        for ax, key, label in zip(axes, ('entropy','js_divergence'), ('Normalized entropy', 'Jensen–Shannon divergence')):
            ax.errorbar(indexes, [points[i][key+'_mean'] for i in indexes], yerr=[points[i][key+'_sd'] or 0 for i in indexes],
                        marker='o', lw=1.4, capsize=2, label=NAMES[dataset], color=color)
            ax.set(ylabel=label, xlabel='Partition or Dirichlet α')
            ax.set_xticks(range(len(levels)), ['IID', '10', '1', '0.5', '0.1'])
            ax.grid(axis='y', alpha=.2)
    axes[0].legend(fontsize=7)
    fig.savefig(destination/'distribution.pdf', bbox_inches='tight')
    plt.close(fig)


def trace_figures(study, destination, rows, dataset, seeds):
    """Show observed allocations and learning curves for one documented anchor."""
    runs = [r for r in rows if r['dataset'] == dataset]
    levels = [(None, 'IID'), (.5, 'Dirichlet α = 0.5'), (.1, 'Dirichlet α = 0.1')]
    counts = []
    for alpha, label in levels:
        replica = next((r for r in runs if r['architecture']=='centralized' and r['method']=='fedavg'
                        and r['seed']==seeds[0] and r['alpha']==alpha), None)
        if replica:
            config = json.loads((study/replica['run']/'server'/'run_config.json').read_text())
            clients = config['config']['experiment']['distributions']
            class_ids = sorted({k for c in clients.values() for k in c['counts']}, key=int)
            matrix = [[int(clients[c]['counts'].get(k, 0)) for k in class_ids] for c in sorted(clients)]
            counts.append((label, matrix))
    if counts:
        vmax = max(max(row) for _, matrix in counts for row in matrix)
        fig, axes = plt.subplots(1, len(counts), figsize=(8, 2.4), squeeze=False, layout='constrained')
        for ax, (label, matrix) in zip(axes.flat, counts):
            image = ax.imshow(matrix, aspect='auto', cmap='Blues', vmin=0, vmax=vmax)
            ax.set(title=label, xlabel='Class index', xticks=range(len(matrix[0])))
            ax.set_yticks(range(len(matrix)), [f'c{i+1}' for i in range(len(matrix))])
            for y, client in enumerate(matrix):
                for x, value in enumerate(client):
                    ax.text(x, y, value, ha='center', va='center', fontsize=6,
                            color='white' if value>vmax*.57 else '#183549')
        axes[0, 0].set_ylabel('Client')
        fig.colorbar(image, ax=axes.ravel().tolist(), label='Training examples', shrink=.9)
        fig.savefig(destination/'client_partitions.pdf', bbox_inches='tight')
        plt.close(fig)

    variants = [('Pooled training', 'traditional', None, COLORS[0], 's'),
                ('CenFL', 'centralized', None, COLORS[1], 'o'),
                ('Delegated, adaptive', 'delegated', 'adaptive', COLORS[2], '^')]
    fig, ax = plt.subplots(figsize=(6.1, 2.7), layout='constrained')
    for label, architecture, policy, color, marker in variants:
        traditional = architecture == 'traditional'
        replications = [r for r in runs if r['architecture']==architecture and r['policy']==policy
                        and (traditional or (r['alpha']==.5 and r['method']=='fedavg'))]
        if len(replications) != len(seeds):
            continue
        by_round = defaultdict(list)
        for replica in replications:
            run_dir = study/replica['run']
            filename = run_dir/'learning.csv' if traditional else run_dir/'server'/'metrics.csv'
            with filename.open(encoding='utf-8', newline='') as handle:
                for record in csv.DictReader(handle):
                    by_round[int(record['round'])].append(float(record['accuracy' if traditional else 'test_acc']))
        steps = sorted(k for k,v in by_round.items() if len(v)==len(seeds))
        averages = [mean(by_round[k]) for k in steps]
        deviations = [stdev(by_round[k]) if len(seeds)>1 else 0 for k in steps]
        ax.errorbar(steps, averages, yerr=deviations, label=label, color=color, marker=marker,
                    markersize=6, markerfacecolor='none', linestyle='--' if policy else '-', capsize=3)
    ax.set(xlabel='Pooled epoch or federated round', ylabel='Test accuracy', ylim=(0, 1))
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.grid(axis='y', alpha=.25)
    ax.legend(frameon=False, loc='upper left', fontsize=8)
    fig.savefig(destination/'learning_trace.pdf', bbox_inches='tight')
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
    seeds = plan['seeds']
    planned = len(list(conditions(datasets, plan['profile'], seeds)))
    destination.mkdir(parents=True, exist_ok=True)
    results = summarize(rows)
    complete = [row for row in results if row['n'] == len(seeds)]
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
        references = [('Pooled training', 'traditional', None, None, None), ('CenFL', 'centralized', .5, 'fedavg', None)]
        references += [(POLICY[p], 'delegated', .5, 'fedavg', p) for p in POLICIES]
        for label, arch, alpha, method, policy in references:
            row = lookup.get((dataset, arch, alpha, method, policy))
            baseline.append([NAMES[dataset], label, metric(row, 'accuracy', 100, 1), metric(row, 'macro_f1', digits=3),
                             metric(row, 'application_bytes', 1/2**20, 2), metric(row, 'round_seconds', 1000, 0)])
    table(destination/'baseline.tex', 'llrrrr', ['Dataset', 'Paradigm/policy', 'Accuracy (\\%)', 'Macro F1', 'MiB', 'ms/round'], baseline)
    crossing = []
    for dataset, method in product(datasets, EXAM_METHODS):
        central = lookup.get((dataset, 'centralized', .5, method, None))
        delegated = [lookup.get((dataset, 'delegated', .5, method, p)) for p in POLICIES]
        crossing.append([NAMES[dataset], METHODS[method], metric(central, 'macro_f1', digits=3),
                         *(metric(r,'macro_f1',digits=3) for r in delegated)])
    table(destination/'crossing.tex', 'llrrrr', ['Dataset', 'Method', 'CenFL', *POLICY.values()], crossing)
    fairness = []
    for dataset,policy in product(datasets,POLICIES):
        row = lookup.get((dataset, 'delegated', .5, 'fedavg', policy))
        fairness.append([NAMES[dataset],POLICY[policy],metric(row,'jain',digits=3),
                         metric(row,'handoffs',digits=1),metric(row,'delegation_seconds',1000,1)])
    table(destination/'fairness.tex','llrrr',['Dataset','Policy','Jain','Changes','Job time (ms)'],fairness)
    efficiency = []
    for dataset, method in product(datasets, EXAM_METHODS):
        groups = [lookup.get((dataset, 'centralized', .5, method, None))]
        groups += [lookup.get((dataset, 'delegated', .5, method, policy)) for policy in POLICIES]
        efficiency.append([NAMES[dataset], METHODS[method], *(metric(row, 'updates_per_mib') for row in groups)])
    table(destination/'efficiency.tex', 'llrrrr', ['Dataset', 'Method', 'CenFL', *POLICY.values()], efficiency)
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
    table(destination/'changes.tex','lrrr',['Dataset','$\\Delta$ F1 (pp)','$\\Delta$ vs. RR (ms)','$\\Delta$ vs. lottery (ms)'],comparisons)
    anchor = next((row for row in rows if row['dataset']=='fashion_mnist' and row['alpha']==.5 and
                   row['method']=='fedavg' and row['policy']=='adaptive' and row['seed']==seeds[0]), None)
    if anchor:
        trace = json.loads((study/anchor['run']/'server'/'summary.json').read_text())['aggregation_history']
        decision = next(e for e in trace if e['status']=='completed')
        (destination/'score_example.json').write_text(json.dumps(decision, indent=2), encoding='utf-8')
        terms = ('cpu_free', 'ram_free', 'network', 'reliability', 'fairness')
        score_rows = [[f"{cid}{' (selected)' if cid==decision['selected'] else ''}",
                       *(f'{parts[key]:.4f}' for key in terms), f'{decision["scores"][cid]:.4f}']
                      for cid,parts in decision.get('score_terms', {}).items()]
    else:
        score_rows = [['Pending', '--', '--', '--', '--', '--', '--']]
    table(destination/'score.tex', 'lrrrrrr', ['Client','CPU','RAM','RTT','Reliability','Fairness','Score'], score_rows)
    figures(destination,datasets,lookup)
    trace_figures(study, destination, rows, datasets[0], seeds)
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
            f'Across {len(matched)} complete matched blocks, the largest macro F1 spread between CenFL and the three delegated policies '
            f'was {max(differences):.4f}. Delegated execution used {mean(bytes_ratios):.2f} times as many application bytes as CenFL on average '
            'across these blocks on loopback.\n', encoding='utf-8')
    else:
        (destination/'observations.tex').write_text('Matched estimates require complete replications.\n', encoding='utf-8')
    analysis = []
    if changes:
        largest = max(changes, key=lambda result: abs(result[1]))
        analysis.append(f'When $\\alpha$ decreased from 10 to 0.1, CenFL with FedAvg had lower macro F1 in '
                        f'{sum(delta<0 for _,delta in changes)} of {len(changes)} datasets. '
                        f'The largest absolute change occurred on {NAMES[largest[0]]} ({largest[1]:+.2f} percentage points).')
    if timing_deltas:
        analysis.append(f'Adaptive selection had a lower mean round time than round-robin on '
                        f'{sum(rr<0 for rr,_ in timing_deltas)} of {len(timing_deltas)} datasets and than lottery on '
                        f'{sum(lottery<0 for _,lottery in timing_deltas)} of {len(timing_deltas)}. These comparisons are descriptive.')
    fed_times = [r['round_seconds'] for r in rows if r['architecture']!='traditional']
    if fed_times and max(fed_times)>10*median(fed_times):
        analysis.append(f'Across federated runs, median per-run mean round time was {median(fed_times):.2f} s '
                        f'and the maximum was {max(fed_times):.2f} s. All runs contribute to the reported statistics. '
                        'Timing variability limits comparisons on the shared host.')
    ratios = []
    for group in matched:
        reference = next(r.get('updates_per_mib') for r in group if r['architecture']=='centralized')
        delegated = [r.get('updates_per_mib') for r in group if r['architecture']=='delegated']
        if reference and all(v is not None for v in delegated):
            ratios.append(mean(delegated)/reference)
    if ratios:
        analysis.append(f'Across {len(ratios)} matched blocks, delegated execution achieved {mean(ratios):.2f} times the valid updates '
                        'per MiB of CenFL on average. Relaying individual updates increased traffic for the same number of accepted updates.')
    (destination/'analysis.tex').write_text('\n\n'.join(analysis)+'\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    export(args.study, args.destination)


if __name__ == '__main__':
    main()
