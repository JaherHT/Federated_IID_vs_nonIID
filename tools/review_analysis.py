"""Produce revision evidence from measured runs and the separate selector model."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common.telemetry import MIB
from tools.exam_study import save_csv, write_json

TARGET = .90
LABELS = {'traditional':'Pooled', 'centralized':'CenFL', 'round_robin':'Round-robin',
          'lottery':'Lottery', 'adaptive':'Adaptive', 'only_network':'Only RTT',
          'only_cpu_free':'Only CPU', 'profile_cost':'Profile-cost reference'}
COLORS = {'traditional':'#376451', 'centralized':'#257189', 'round_robin':'#855795',
          'lottery':'#ad672e', 'adaptive':'#9b4146'}
FAULT_LABELS = {'disconnect': 'Disconnect', 'two_timeouts': 'Two timeouts',
                'invalid_result': 'Invalid result'}


def csv_rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def final_model_audit(study, rows):
    references = {(r['dataset'],r['seed'],r['alpha'],r['method']):r
                  for r in rows if r['architecture']=='centralized'}
    models, pairs = {}, []

    def weights(row):
        path = study/row['run']/'server'/'model_final.pt'
        return torch.load(path, map_location='cpu', weights_only=True)

    for row in rows:
        if row['architecture'] != 'delegated':
            continue
        key = (row['dataset'],row['seed'],row['alpha'],row['method'])
        if key not in references:
            continue
        if key not in models:
            models[key] = weights(references[key])
        central, delegated = models[key], weights(row)
        if central.keys() != delegated.keys():
            raise ValueError(f'Incompatible state dicts: {key}')
        squared, maximum, exact = 0., 0., True
        for name, parameter in central.items():
            other = delegated[name]
            if parameter.shape != other.shape or parameter.dtype != other.dtype:
                raise ValueError(f'Incompatible parameter {name}: {key}')
            delta = parameter.to(torch.float64) - other.to(torch.float64)
            squared += delta.square().sum().item()
            maximum = max(maximum, delta.abs().max().item())
            exact &= torch.equal(parameter, other)
        pairs.append(dict(dataset=key[0],seed=key[1],alpha=key[2],method=key[3],policy=row['policy'],
                          endpoint_l2=squared**.5,endpoint_max_abs=maximum,exact=exact))
    return pairs


def latency_audit(study, rows, output):
    groups = defaultdict(list)
    spikes = []
    for run in rows:
        if run['architecture']=='traditional':
            continue
        group = run['policy'] or 'centralized'
        folder = study/run['run']/'server'
        metrics = csv_rows(folder/'metrics.csv')
        selected = [r for r in metrics if int(r['round'])>0]
        for row in selected:
            seconds = float(row['wall_s'])
            groups[group].append(seconds)
            if seconds < 5:
                continue
            live = json.loads((folder/'live_status.json').read_text())
            round_id = int(row['round'])
            events = [e for e in live.get('phase_history',[]) if e['round'] == round_id]
            intervals = [(b['at']-a['at'],a['phase'],b['phase'])
                         for a,b in zip(events,events[1:]) if b['at']>=a['at']]
            longest = max(intervals, default=(None,None,None))
            local = [float(r['train_seconds']) for r in csv_rows(folder/'client_metrics.csv')
                     if int(r['round'])==round_id and r['status']=='ok' and r['train_seconds']]
            spikes.append({'run':run['run'],'round':round_id,'round_s':seconds,
                           'longest_logged_gap_s':longest[0],'from_phase':longest[1],'to_phase':longest[2],
                           'max_reported_local_training_s':max(local,default=None)})
    summary = []
    fig, axes = plt.subplots(1, 2, figsize=(8, 2.85), layout='constrained')
    for policy, values in groups.items():
        q1, med, q3, p95 = np.percentile(values,[25,50,75,95])
        summary.append({'policy':policy,'n_rounds':len(values),'mean_s':mean(values),'median_s':med,
                        'q1_s':q1,'q3_s':q3,'iqr_s':q3-q1,'p95_s':p95,'max_s':max(values)})
        ordered = sorted(values)
        rank = np.arange(1, len(values)+1) / len(values)
        for ax in axes:
            ax.step(ordered, rank, where='post', label=LABELS[policy], color=COLORS[policy])
            ax.set(xscale='log', xlabel='Round duration (s)')
            ax.grid(alpha=.2)
    axes[0].set(ylabel='Fraction of rounds', title='All pilot rounds')
    axes[1].set(ylim=(.95,1.001), title='Upper 5%')
    axes[0].legend(loc='lower right', frameon=False, fontsize=8)
    fig.savefig(output/'pilot_latency_cdf.pdf', bbox_inches='tight')
    plt.close(fig)
    return summary, sorted(spikes, key=lambda r:r['round_s'], reverse=True)


def convergence_traces(study, runs):
    rows, totals = [], []
    for run in runs:
        path = study/run['run']
        mode = run['policy'] or run['architecture']
        traditional = mode=='traditional'
        metrics = csv_rows(path/'learning.csv' if traditional else path/'server'/'metrics.csv')
        client_rows = [] if traditional else csv_rows(path/'server'/'client_metrics.csv')
        local = defaultdict(list)
        for row in client_rows:
            if row['status']=='ok' and row['local_loss']:
                local[int(row['round'])].append((int(row['n_train']),float(row['local_loss'])))
        initial_bytes = 0 if traditional else sum(int(metrics[0][f'bytes_{direction}_total']) for direction in ('sent','received'))
        wall, samples, cpu, target_time, target_bytes, target_round = 0., 0, 0., None, None, None
        round_times = []
        for record in metrics:
            step = int(record['round'])
            traffic = 0 if traditional else sum(int(record[f'bytes_{direction}_total']) for direction in ('sent','received'))-initial_bytes
            wall += float(record['wall_s']) if step else 0
            if step:
                round_times.append(float(record['wall_s']))
            cpu += float(record.get('coordinator_thread_cpu_s') or 0)
            counts = local[step]
            batch_samples = sum(n for n,_ in counts)
            samples += batch_samples
            accuracy = float(record['accuracy' if traditional else 'test_acc'])
            if accuracy>=TARGET and target_round is None:
                target_round, target_time, target_bytes = step, wall, traffic
            rows.append({'mode':mode,'seed':run['seed'],'round':step,'accuracy':accuracy,
                         'macro_f1':float(record['macro_f1' if traditional else 'test_f1_macro']),
                         'test_loss':float(record['loss' if traditional else 'test_loss']),
                         'training_loss':sum(n*loss for n,loss in counts)/batch_samples if batch_samples else None,
                         'aggregation_seconds':record.get('aggregation_seconds') or None,
                         'cumulative_round_s':wall,'training_bytes':traffic,'samples_processed':samples or None})
        assignments = defaultdict(int)
        for cid in run.get('aggregators','').split(','):
            if cid:
                assignments[cid] += 1
        totals.append({'mode':mode,'seed':run['seed'],'rounds':int(metrics[-1]['round']),
                       'final_accuracy':accuracy,'final_macro_f1':rows[-1]['macro_f1'],
                       'mean_round_s':run['round_seconds'],'training_bytes':traffic,
                       'median_round_s':median(round_times),
                       'p95_round_s':np.percentile(round_times, 95),
                       'mean_aggregation_s':run.get('aggregation_seconds'),
                       'mean_delegation_s':run.get('delegation_seconds'),
                       'coordinator_thread_cpu_s':cpu if not traditional else None,
                       'rounds_per_s':int(metrics[-1]['round'])/wall,
                       'samples_per_mib':samples*MIB/traffic if traffic else None,
                       'time_to_90_s':target_time,'bytes_to_90':target_bytes,'round_to_90':target_round,
                       'jain_assignments':run.get('jain'),
                       'assignment_counts':json.dumps({f'c{i}':assignments[f'c{i}'] for i in range(1,5)}) if assignments else ''})
    return rows, totals


def paired_effects(totals):
    by_mode = defaultdict(dict)
    for row in totals:
        by_mode[row['mode']][row['seed']] = row
    results = []
    rng = np.random.default_rng(20261208)
    for reference in ('centralized','round_robin','lottery'):
        seeds = sorted(by_mode['adaptive'].keys() & by_mode[reference].keys())
        if len(seeds)<2:
            continue
        for field in ('mean_round_s','final_macro_f1','coordinator_thread_cpu_s'):
            diffs = np.array([by_mode['adaptive'][s][field]-by_mode[reference][s][field] for s in seeds])
            observed = diffs.mean()
            lo,hi = np.percentile(rng.choice(diffs,(10000,len(diffs)),replace=True).mean(axis=1),[2.5,97.5])
            deviation = diffs.std(ddof=1)
            results.append({'reference':reference,'metric':field,'n_pairs':len(seeds),
                            'mean_difference':observed,'ci95_lo':lo,'ci95_hi':hi,
                            'cohen_dz':observed/deviation if deviation>0 else None})
    return results


def convergence_figure(rows, output):
    fig, axes = plt.subplots(3, 2, figsize=(8, 7.4), layout='constrained')
    panels = [('round','accuracy','Pass / round','Test accuracy'),
              ('round','macro_f1','Pass / round','Macro F1'),
              ('round','training_loss','Federated round','Local training loss'),
              ('cumulative_round_s','accuracy','Recorded round time (s)','Test accuracy'),
              ('training_bytes','accuracy','Application traffic (MiB)','Test accuracy')]
    for ax, (xkey,ykey,xlabel,ylabel) in zip(axes.flat,panels):
        for mode,color in COLORS.items():
            selected = [r for r in rows if r['mode']==mode and r[ykey] is not None]
            if not selected or (xkey=='training_bytes' and mode=='traditional'):
                continue
            per_round = defaultdict(list)
            for r in selected:
                per_round[r['round']].append(r)
            x, y = [], []
            for step in sorted(per_round):
                batch = per_round[step]
                x.append(mean(r[xkey] for r in batch)/(MIB if xkey=='training_bytes' else 1))
                y.append(mean(r[ykey] for r in batch))
            style = '--' if mode=='lottery' else ':' if mode=='adaptive' else '-'
            ax.plot(x,y,color=color,label=LABELS[mode],linestyle=style,lw=1.35)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        ax.grid(alpha=.2)
    handles, labels = axes[0,0].get_legend_handles_labels()
    axes[-1,-1].legend(handles,labels,frameon=False,loc='upper left')
    axes[-1,-1].axis('off')
    for i,ax in enumerate(axes.flat[:5]):
        ax.set_title(f'({chr(97+i)})', loc='left')
    fig.savefig(output/'convergence.pdf', bbox_inches='tight')
    plt.close(fig)


def emulation_summary(output):
    groups = defaultdict(list)
    for row in csv_rows(output/'emulation_runs.csv'):
        groups[(row['profile'],row['candidate_count'],row['fault_probability'],row['policy'])].append(row)
    fields = ('ms_per_completed','completion_fraction','jain_assignments','jain_busy_time','mean_recovery_ms')
    summary = []
    for key, rows in groups.items():
        entry = dict(zip(('profile','candidate_count','fault_probability','policy'), key), n=len(rows))
        for field in fields:
            values = [float(row[field]) for row in rows if row[field]]
            entry[field] = mean(values) if values else None
            entry[field+'_sd'] = stdev(values) if len(values)>1 else None
        summary.append(entry)
    save_csv(output/'emulation_summary.csv', summary)
    selected = { (r['profile'],r['policy']):r for r in summary if r['candidate_count']=='4' and r['fault_probability']=='0.1'}
    fig, axes = plt.subplots(2,1,figsize=(8,5.7),layout='constrained')
    names = ('round_robin','lottery','adaptive','only_cpu_free','only_network','profile_cost')
    profiles = ('homogeneous','aligned','conflicting')
    for i,profile in enumerate(profiles):
        vals = [selected[profile,name] for name in names]
        axes[0].bar(np.arange(len(names))+(i-1)*.23,[v['ms_per_completed'] for v in vals],width=.22,
                    yerr=[v['ms_per_completed_sd'] for v in vals], capsize=2,label=profile.title())
    axes[0].set(xticks=range(len(names)),xticklabels=[LABELS[n] for n in names],ylabel='Modeled ms / completed job')
    axes[0].legend(fontsize=8)
    axes[0].tick_params(axis='x',labelsize=8)
    variants = ('no_cpu_free','no_ram_free','no_network','no_reliability','no_fairness','uniform','cpu_heavy','rtt_heavy')
    labels = ('No CPU','No RAM','No RTT','No reliability','No fairness','Uniform','CPU-heavy','RTT-heavy')
    for profile in profiles:
        base = selected[profile,'adaptive']['ms_per_completed']
        axes[1].plot(range(len(variants)),[selected[profile,k]['ms_per_completed']-base for k in variants],
                     marker='o',markersize=3,label=profile.title())
    axes[1].set(xticks=range(len(variants)),xticklabels=labels,ylabel='Change from full score (ms)')
    axes[1].tick_params(axis='x',labelrotation=18,labelsize=8)
    axes[1].axhline(0, color='black', lw=.7)
    axes[1].legend(fontsize=8)
    fig.savefig(output/'emulation.pdf', bbox_inches='tight')
    plt.close(fig)

    indexed = {(r['profile'],r['candidate_count'],r['fault_probability'],r['policy']):r for r in summary}
    rates = ('0.0','0.05','0.1','0.2')
    x = [100*float(rate) for rate in rates]
    fig, axes = plt.subplots(2,3,figsize=(9,5.2),layout='constrained',sharex=True)
    for column, count in enumerate(('4','8','16')):
        for metric, row in (('ms_per_completed',0), ('completion_fraction',1)):
            ax = axes[row,column]
            for policy in ('round_robin','lottery','adaptive','profile_cost'):
                entries = [indexed['conflicting',count,rate,policy] for rate in rates]
                scale = 100 if row else 1
                ax.plot(x,[v[metric]*scale for v in entries],marker='o',ms=3,lw=1.2,label=LABELS[policy],
                        color=COLORS.get(policy,'#376451'))
            ax.grid(alpha=.2)
            ax.set_xticks(x)
        axes[0,column].set_title(f'{count} candidates')
        axes[1,column].set_xlabel('Fault probability (%)')
        axes[1,column].set_ylim(96.7,100.15)
    axes[0,0].set_ylabel('Modeled ms / completed job')
    axes[1,0].set_ylabel('Completed jobs (%)')
    axes[0,0].legend(fontsize=7,frameon=False)
    fig.savefig(output/'emulation_scale.pdf', bbox_inches='tight')
    plt.close(fig)
    return selected


def latex_table(path, columns, headings, rows):
    lines = [r'\begin{tabular}{' + columns + '}', r'\toprule',
             ' & '.join(headings) + r' \\', r'\midrule']
    lines.extend(' & '.join(map(str, row)) + r' \\' for row in rows)
    lines += [r'\bottomrule', r'\end{tabular}']
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def manuscript_evidence(output, totals, effects, pairs, emulation, latency):
    def number(value, digits=2):
        return '---' if value is None else f'{value:.{digits}f}'

    def avg(rows, field, digits=2, divisor=1):
        values = [float(r[field])/divisor for r in rows if r[field] not in ('', None)]
        return number(mean(values), digits) if values else '---'

    table_rows = []
    for mode, label in LABELS.items():
        rows = [r for r in totals if r['mode']==mode]
        if not rows:
            continue
        target = sum(r['round_to_90'] is not None for r in rows)
        f1 = [r['final_macro_f1'] for r in rows]
        f1_sd = stdev(f1) if len(f1)>1 else None
        final_f1 = number(mean(f1), 3) + (r' $\pm$ ' + number(f1_sd,3) if f1_sd is not None else '')
        table_rows.append([label, final_f1, str(target)+'/'+str(len(rows)), avg(rows,'time_to_90_s'),
                           avg(rows,'bytes_to_90',1,MIB), avg(rows,'rounds_per_s'),
                           avg(rows,'samples_per_mib',0), avg(rows,'coordinator_thread_cpu_s',1),
                           avg(rows,'jain_assignments',3)])
    latex_table(output/'convergence.tex','lrrrrrrrr',
                ['Mode','Macro F1','Hits',r's to 90\%',r'MiB to 90\%','Rounds/s','Samples/MiB',
                 'CPU s','$J$'],table_rows)

    table_rows = []
    for row in effects:
        kind, unit, digits = {'mean_round_s':('Round time','s',3),
                              'final_macro_f1':('Final macro F1','',5),
                              'coordinator_thread_cpu_s':('Coordinator CPU','s',2)}[row['metric']]
        table_rows.append([LABELS[row['reference']], kind+' '+unit, row['n_pairs'],
                           number(row['mean_difference'],digits),
                           '['+number(row['ci95_lo'],digits)+', '+number(row['ci95_hi'],digits)+']',
                           number(row['cohen_dz'])])
    latex_table(output/'effects.tex','llrrrr',['Reference','Metric','Pairs','Mean change',
                                               r'95\% interval','$d_z$'], table_rows)

    def largest(field):
        return max((row[field] for row in pairs), default=0)

    output.joinpath('checkpoints.tex').write_text(
        f"In the extended study, {sum(r['exact'] for r in pairs)} of {len(pairs)} "
        f"paired final checkpoints coincide exactly. The largest endpoint L2 and "
        f"absolute coordinate differences are {largest('endpoint_l2'):.4g} and "
        f"{largest('endpoint_max_abs'):.4g}, respectively.\n", encoding='utf-8')

    latex_table(output/'latency.tex','lrrrrr',['Mode','Mean','Median','IQR','P95','Max'],
                [[LABELS[r['policy']],*[number(r[key],3) for key in
                  ('mean_s','median_s','iqr_s','p95_s','max_s')]] for r in latency])

    chosen = ('round_robin','lottery','adaptive','only_cpu_free','only_network','profile_cost')
    table_rows = [[LABELS[policy], *[number(emulation[p,policy]['ms_per_completed'],1)
                    for p in ('homogeneous','aligned','conflicting')]] for policy in chosen]
    latex_table(output/'emulation.tex','lrrr',['Policy','Homogeneous','Aligned','Conflicting'],table_rows)

    faults_path = output/'tcp_fault_runs.csv'
    if faults_path.is_file():
        faults = csv_rows(faults_path)
        table_rows = []
        for scenario, label in FAULT_LABELS.items():
            for policy in ('round_robin','lottery','adaptive'):
                rows = [r for r in faults if r['scenario']==scenario and r['policy']==policy]
                durations = [float(r['recovery_s']) for r in rows]
                completed = sum(int(r['rounds_completed'])==3 for r in rows)
                table_rows.append([label, LABELS[policy], f'{completed}/{len(rows)}',
                                   number(median(durations),3) if durations else '---',
                                   avg(rows,'later_contributors',0)])
        latex_table(output/'faults.tex','llrrr',['Scenario','Policy','All rounds','Recovery (s)',
                    'Later updates/round'],table_rows)


def scale_smoke_runs(studies):
    rows = []
    for study in studies:
        plan = json.loads((study/'plan.json').read_text())
        runs = json.loads((study/'results.json').read_text())
        for run in runs:
            updates = []
            if run['architecture'] != 'traditional':
                metrics = csv_rows(study/run['run']/'server'/'metrics.csv')
                updates = [int(row['updates_ok']) for row in metrics if int(row['round'])>0]
            rows.append({key: run[key] for key in ('dataset','seed','rounds','train_samples','test_samples',
                                                   'architecture','policy','accuracy','application_bytes')}
                        | {'federated_client_count':plan['clients'] if updates else None,
                           'min_updates_per_round':min(updates,default=None)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--convergence', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--scale-smoke', type=Path, nargs='+', default=[])
    args = parser.parse_args()
    out = args.output
    torch.set_num_threads(1)
    pilot = json.loads((args.pilot/'results.json').read_text())
    pairs = final_model_audit(args.pilot,pilot)
    latency,spikes = latency_audit(args.pilot,pilot,out)
    save_csv(out/'pilot_checkpoint_pairs.csv',pairs)
    save_csv(out/'pilot_latency.csv',latency)
    save_csv(out/'pilot_latency_spikes.csv',spikes)
    runs = json.loads((args.convergence/'results.json').read_text())
    plan = json.loads((args.convergence/'plan.json').read_text())
    expected = len(plan['datasets'])*len(plan['seeds'])*5
    if len(runs)!=expected:
        parser.error(f'Convergence study is incomplete: {len(runs)} of {expected} runs')
    ticks, totals = convergence_traces(args.convergence,runs)
    save_csv(out/'convergence_trace.csv',ticks)
    save_csv(out/'convergence_runs.csv',totals)
    extended_pairs = final_model_audit(args.convergence,runs)
    effects = paired_effects(totals)
    save_csv(out/'convergence_checkpoint_pairs.csv',extended_pairs)
    save_csv(out/'paired_effects.csv',effects)
    convergence_figure(ticks,out)
    emulation = emulation_summary(out)
    manuscript_evidence(out,totals,effects,extended_pairs,emulation,latency)
    write_json(out/'convergence_plan.json',plan)
    if args.scale_smoke:
        save_csv(out/'scale_smoke.csv',scale_smoke_runs(args.scale_smoke))
    print(f'{len(pairs)} pilot checkpoint comparisons, {len(totals)} extended runs, {len(spikes)} pilot rounds >= 5 s')


if __name__ == '__main__':
    main()
