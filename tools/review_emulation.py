"""Selector sensitivity under explicit synthetic service profiles, without training.

Use the implemented selection rule on common random workloads. The clock is a
discrete-event cost model; outputs are not TCP measurements or device benchmarks.
"""
import argparse
from itertools import product
from pathlib import Path
from statistics import mean

import numpy as np

from common.selection import AggregatorSelector, SCORE_WEIGHTS
from tools.exam_study import save_csv, write_json

SEEDS = (42, 43, 44, 45, 46)
PROFILES = {
    # CPU busy %, RAM busy %, RTT ms, relative CPU, RAM MiB, link Mbit/s
    'homogeneous': [(35, 40, 15, 1.0, 1024, 40)] * 4,
    'aligned': [(18, 30, 9, 2.1, 2048, 85), (42, 55, 22, 1.4, 1024, 48),
                (68, 68, 44, .8, 768, 26), (75, 84, 70, .55, 512, 14)],
    'conflicting': [(12, 24, 8, .45, 512, 15), (58, 44, 26, 2.1, 2048, 90),
                    (48, 65, 45, 1.25, 1024, 55), (33, 81, 15, .83, 512, 35)],
}


def normalized(values):
    scale = sum(values.values())
    return {key: val/scale for key, val in values.items()}


def variants():
    rules = {'adaptive': SCORE_WEIGHTS}
    rules.update({f'no_{term}': normalized({**SCORE_WEIGHTS, term: 0}) for term in SCORE_WEIGHTS})
    for name in ('cpu_free', 'network'):
        rules[f'only_{name}'] = {term: float(term == name) for term in SCORE_WEIGHTS}
    rules['uniform'] = {key: .2 for key in SCORE_WEIGHTS}
    rules['cpu_heavy'] = normalized({**SCORE_WEIGHTS, 'cpu_free': .60})
    rules['rtt_heavy'] = normalized({**SCORE_WEIGHTS, 'network': .50})
    return {**rules, 'round_robin': None, 'lottery': None, 'profile_cost': None}


def jain(values):
    return sum(values)**2/(len(values)*sum(v*v for v in values)) if any(values) else None


def workload(profile, count, rounds, seed):
    rng = np.random.default_rng(seed)
    ids = [f'c{i:02}' for i in range(count)]
    profiles = PROFILES[profile]
    # Rotate profile identity so that round-robin is not favored by one fixed order.
    classes = rng.permutation(np.arange(count) % 4)
    for _ in range(rounds):
        observations, costs, draws = [], {}, {}
        for cid, cls in zip(ids, classes):
            cpu, ram, rtt, capacity, memory, bandwidth = profiles[cls]
            cpu = float(np.clip(cpu+rng.normal(0, 5), 0, 95))
            ram = float(np.clip(ram+rng.normal(0, 2), 0, 95))
            rtt = float(max(1, rtt+rng.normal(0, 2)))
            reliability = float(np.clip(.99-.0007*cpu+rng.normal(0,.01), .80, 1))
            observations.append({'id': cid, 'cpu': cpu, 'ram': ram, 'latency_ms': rtt, 'reliability': reliability})
            # 64 KiB per update plus a 64 KiB response. The 128 MiB working-set
            # threshold models a memory-pressure penalty; neither value is a measurement.
            transfer = (count+1)*65536*8/(1000*bandwidth)
            memory_penalty = 60 if memory*(1-ram/100)<128 else 0
            costs[cid] = rtt+transfer+12/(capacity*(1-cpu/100))+memory_penalty
            draws[cid] = rng.random()
        yield observations, costs, draws


def trial(schedule, count, seed, rate, policy, weights):
    ids = [row['id'] for row in schedule[0][0]]
    selector = AggregatorSelector(ids, seed, weights=weights)
    completed = dict.fromkeys(ids,0)
    busy = dict.fromkeys(ids,0.)
    budget, failures, recovered, recovery_delays = 0., 0, 0, []
    for candidates, costs, draws in schedule:
        eligible, round_time, failures_this_round = candidates[:], 0., 0
        while eligible:
            if policy == 'profile_cost':
                cid = min((c['id'] for c in eligible), key=lambda c: (costs[c], c))
            else:
                cid = selector.select(eligible, 'adaptive' if weights is not None else policy)
            if draws[cid] >= rate:
                round_time += costs[cid]
                busy[cid] += costs[cid]
                completed[cid] += 1
                if failures_this_round:
                    recovered += 1
                    recovery_delays.append(round_time)
                break
            round_time += 250
            busy[cid] += 250
            failures += 1
            failures_this_round += 1
            eligible = [c for c in eligible if c['id'] != cid]
        budget += round_time
    success = sum(completed.values())
    return {'completed':success,'failed_attempts':failures,'recovered_rounds':recovered,
            'mean_service_ms': budget/len(schedule), 'ms_per_completed': budget/success if success else None,
            'completion_fraction': success/len(schedule),
            'mean_recovery_ms': mean(recovery_delays) if recovery_delays else None,
            'jain_assignments':jain(list(completed.values())), 'jain_busy_time':jain(list(busy.values())),
            'candidate_count':count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rules = variants()
    rows = []
    rates = (0., .05, .10, .20)
    for profile, count, seed in product(PROFILES, (4,8,16), SEEDS):
        schedule = list(workload(profile, count, 100, seed))
        for rate, (policy, weights) in product(rates, rules.items()):
            rows.append({'profile':profile,'seed':seed,'fault_probability':rate,'policy':policy,'rounds':len(schedule),
                         **trial(schedule,count,seed,rate,policy,weights)})
    save_csv(args.output/'emulation_runs.csv', rows)
    write_json(args.output/'emulation_plan.json', {'seeds':SEEDS,'rounds':100,'failure_rates':rates,
               'profiles':PROFILES,'weights':rules,'failure_timeout_ms':250,
               'payload_bytes_per_update_or_response':65536,'kind':'discrete_event_model'})
    print(f'{len(rows)} simulated selector runs')


if __name__=='__main__':
    main()
