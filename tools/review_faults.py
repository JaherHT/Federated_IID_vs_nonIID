"""Repeat deliberate aggregator faults over the real loopback TCP training path."""
import argparse
import csv
import hashlib
import json
import time
from itertools import product
from pathlib import Path
from statistics import mean
from threading import Lock
from types import SimpleNamespace

import torch
from cryptography.fernet import Fernet

from client.client import Client
from common.protocol import ProtocolError
from tools.exam_study import POLICIES, ROOT, federated, prepare_partition, prepare_pool, save_csv, write_json

TIMEOUT = .75
FAULTS = {'disconnect': 1, 'two_timeouts': 2, 'invalid_result': 1}


class FaultPlan:
    def __init__(self, scenario):
        self.scenario = scenario
        self.remaining = FAULTS[scenario]
        self.lock = Lock()

    def claim(self, round_number):
        with self.lock:
            if round_number == 1 and self.remaining > 0:
                self.remaining -= 1
                return True
        return False


class FaultClient(Client):
    def __init__(self, cfg, *, plan, **kwargs):
        super().__init__(cfg, **kwargs)
        self.plan = plan
        self.injected = False

    def connected_loop(self):
        try:
            return super().connected_loop()
        except (OSError, ProtocolError, EOFError):
            if not self.injected:
                raise

    def handle_aggregation(self, message, conn):
        if not self.plan.claim(message['round']):
            return super().handle_aggregation(message, conn)
        self.injected = True
        if self.plan.scenario == 'disconnect':
            conn.close()
            raise ConnectionResetError('Deliberate aggregator disconnect')
        if self.plan.scenario == 'two_timeouts':
            # Withhold the response long enough for the production deadline.
            time.sleep(TIMEOUT + .55)
            return
        # A correctly framed response with an invalid delta dictionary.
        conn.send({'type':'AGGREGATE_RESULT','round':message['round'],'token':message['token'],
                   'client_id':self.client_id,'method':message['method'],'ok':True,
                   'contributors':[r['client_id'] for r in message['updates']],
                   'total_samples':sum(r['n_train'] for r in message['updates']),
                   'aggregation_seconds':0.,'result':{}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = 'uci_har'
    pool = output/'inputs'/dataset
    meta = prepare_pool(ROOT/'data/processed'/dataset, pool, 256, 512)
    key = output/'secret.key'
    if not key.exists():
        key.write_bytes(Fernet.generate_key())
    pool_hash = hashlib.sha256((pool/'train.npz').read_bytes()).hexdigest()
    rows = []
    for seed in (42,43,44):
        split, distribution = prepare_partition(dataset, pool, seed, .5, meta['num_classes'])
        for scenario, policy in product(FAULTS, POLICIES):
            run = output/f'{scenario}_{policy}_{seed}'
            plan = FaultPlan(scenario)
            spec = {'seed':seed,'alpha':.5,'method':'fedavg','architecture':'delegated','policy':policy}

            def factory(cfg, **kwargs):
                return FaultClient(cfg, plan=plan, **kwargs)

            result = federated(dataset, pool, split, distribution, meta, 'mlp_tabular', spec,
                               SimpleNamespace(rounds=3), run, key, pool_hash,
                               client_factory=factory, aggregation_timeout=TIMEOUT, require_all=False)
            summary = json.loads((run/'server'/'summary.json').read_text())
            attempts = summary['aggregation_history']
            failed = [e for e in attempts if e['status']=='failed']
            successes = [e for e in attempts if e['status']=='completed']
            assert plan.remaining == 0 and len(failed) == FAULTS[scenario]
            assert len(successes[0]['contributors']) == 4 and successes[0]['round'] == 1
            completed_at = successes[0]['completed_at']
            row = {'scenario':scenario,'policy':policy,'seed':seed,'rounds_completed':len(successes),
                   'failed_attempts': len(failed), 'first_aggregator':failed[0]['selected'],
                   'replacement':successes[0]['selected'],
                   'recovery_s':completed_at-failed[0]['selected_at'],
                   'failure_reasons':' | '.join(e['error'] for e in failed),
                   'round1_contributors':len(successes[0]['contributors']),
                   'later_contributors':mean(len(e['contributors']) for e in successes[1:]),
                   'application_bytes':result['application_bytes']}
            rows.append(row)
            args.evidence.mkdir(parents=True, exist_ok=True)
            save_csv(args.evidence/'tcp_fault_runs.csv', rows)
            print(scenario, policy, seed, row['failure_reasons'], flush=True)


if __name__=='__main__':
    main()
