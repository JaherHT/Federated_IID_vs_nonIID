"""Run paired exam experiments using the production server/client TCP protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from cryptography.fernet import Fernet

from client.client import Client
from common.aggregation import EXAM_METHODS
from common.data import make_loader, load_meta
from common.model import build_model
from common.monitoring import RunMonitor
from common.telemetry import communication_totals
from data.benchmark_sources import (class_counts, dirichlet_partition,
                                    js_divergence_base2, normalized_entropy)
from server.server import Server
from tools.configure_benchmark import DATASETS, ROOT

SEEDS = (42, 43, 44)
PARTITIONS = (.5, .1, 1., 10., None)
POLICIES = ('round_robin', 'lottery', 'adaptive')
CLIENT_IDS = ('c1', 'c2', 'c3', 'c4')
TRAINING = {'local_epochs': 1, 'batch_size': 64, 'lr': .001, 'optimizer': 'adam'}
GROUP = ('dataset', 'architecture', 'alpha', 'method', 'policy')
METRICS = ('accuracy', 'macro_f1', 'loss', 'round_seconds', 'study_seconds', 'updates_per_mib',
           'bytes_sent', 'bytes_received', 'application_bytes', 'aggregation_seconds',
           'delegation_seconds', 'jain', 'handoffs', 'failed_attempts', 'entropy', 'js_divergence')


def write_json(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')
    for attempt in range(10):
        try:
            temporary.replace(path)
            return
        except PermissionError:
            # A concurrent reader can briefly prevent replacement on Windows.
            if attempt == 9:
                raise
            time.sleep(.03 * (attempt+1))


def save_csv(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare_pool(source, target, train_limit, test_limit):
    target.mkdir(parents=True, exist_ok=True)
    meta = load_meta(source / 'train.npz')
    write_json(target / 'meta.json', meta)
    for name, limit, seed in [('train', train_limit, 2026), ('test', test_limit, 2027), ('public', 128, 2028)]:
        with np.load(source / f'{name}.npz') as original:
            size = len(original['X'])
            indices = np.sort(np.random.default_rng(seed).permutation(size)[:limit]) if limit and limit < size else slice(None)
            np.savez(target / f'{name}.npz', **{key: original[key][indices] for key in original.files})
    return meta


def prepare_partition(dataset, pool, seed, alpha, classes, *, client_ids=CLIENT_IDS):
    split = pool / f'seed{seed}_' / ('iid' if alpha is None else f'alpha{alpha:g}')
    split.mkdir(parents=True, exist_ok=True)
    with np.load(pool / 'train.npz') as data:
        x, y, idx = data['X'], data['y'], data['idx']
    if alpha is None:
        shards = np.array_split(np.random.default_rng(seed).permutation(len(y)), len(client_ids))
    else:
        shards, _ = dirichlet_partition(y, len(client_ids), alpha, seed, classes,
                                        dataset_salt=DATASETS.index(dataset)+1,
                                        min_samples=max(8, int(.05 * len(y) / len(client_ids))))
    if not np.array_equal(np.sort(np.concatenate(shards)), np.arange(len(y))):
        raise RuntimeError('Partición incompleta o con duplicados')
    distribution = {}
    population = np.bincount(y, minlength=classes)
    for client, indices in zip(client_ids, shards):
        np.savez(split / f'{client}.npz', X=x[indices], y=y[indices], idx=idx[indices])
        counts = np.bincount(y[indices], minlength=classes)
        distribution[client] = {'counts': class_counts(y[indices], classes), 'total': len(indices),
                                'entropy': normalized_entropy(counts),
                                'js_divergence': js_divergence_base2(counts, population)}
    return split, distribution


@torch.no_grad()
def quality(model, data, classes):
    model.eval()
    matrix = torch.zeros((classes, classes), dtype=torch.long)
    total_loss = 0.
    for x, y in make_loader(data, batch_size=512, shuffle=False):
        logits = model(x)
        total_loss += torch.nn.functional.cross_entropy(logits, y, reduction='sum').item()
        matrix += torch.bincount(y * classes + logits.argmax(1), minlength=classes**2).reshape(classes, classes)
    true_positive = matrix.diag()
    denominator = matrix.sum(0) + matrix.sum(1)
    total = matrix.sum().item()
    return {'accuracy': true_positive.sum().item()/total, 'macro_f1': (2*true_positive/denominator.clamp(min=1)).mean().item(),
            'loss': total_loss/total}


def traditional(pool, meta, arch, seed, rounds, output, on_epoch=None):
    torch.manual_seed(seed)
    model = build_model(arch, meta['num_classes'], meta['input_shape'])
    loader = make_loader(pool / 'train.npz', batch_size=TRAINING['batch_size'],
                         generator=torch.Generator().manual_seed(seed))
    rows = []
    started = time.perf_counter()
    for epoch in range(rounds+1):
        step = time.perf_counter()
        if on_epoch:
            on_epoch(epoch, 'collecting' if epoch else 'evaluating')
        if epoch:
            # Match FedAvg clients' per-round optimizer reset and example passes.
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=TRAINING['lr'])
            for x, y in loader:
                optimizer.zero_grad()
                torch.nn.functional.cross_entropy(model(x), y).backward()
                optimizer.step()
        if on_epoch and epoch:
            on_epoch(epoch, 'evaluating')
        rows.append({'round': epoch, **quality(model, pool/'test.npz', meta['num_classes']),
                     'wall_s': time.perf_counter()-step})
        if on_epoch:
            on_epoch(epoch, 'recorded', rows[-1])
    output.mkdir(parents=True, exist_ok=True)
    save_csv(output/'learning.csv', rows)
    if on_epoch:
        torch.save(model.state_dict(), output/'model_final.pt')
    return {**{k: rows[-1][k] for k in ('accuracy', 'macro_f1', 'loss')},
            'round_seconds': mean(r['wall_s'] for r in rows[1:]), 'study_seconds': time.perf_counter()-started,
            'bytes_sent': 0, 'bytes_received': 0, 'application_bytes': 0}


def run_client(client, server):
    deadline = time.monotonic()+15
    while server.monitor.state['phase'] != 'waiting_clients':
        if time.monotonic() >= deadline or server.end_reason != 'completed':
            raise TimeoutError('El coordinador no está escuchando')
        time.sleep(.01)
    client.monitor.start()
    reason = 'error'
    try:
        client.connected_loop()
        reason = 'completed'
    finally:
        client.monitor.close(reason)


def federated(dataset, pool, split, distribution, meta, arch, condition, args, output, key, pool_hash,
              *, client_factory=Client, aggregation_timeout=15, require_all=True, client_ids=CLIENT_IDS):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    seed, alpha = condition['seed'], condition['alpha']
    partition = 'iid' if alpha is None else 'non-iid'
    encryption = {'enabled': True, 'key_file': str(key)}
    server = Server({'dataset': dataset, 'seed': seed, 'strategy': 'fedavg',
                     'architecture': condition['architecture'],
                     'aggregation': {'method': condition['method'], 'policy': condition['policy'] or 'adaptive',
                                     'timeout_s': aggregation_timeout},
                     'rounds': args.rounds, 'expected_clients': len(client_ids),
                     'expected_client_ids': list(client_ids), 'min_clients': len(client_ids),
                     'start_timeout_s': 20, 'wait_all': True, 'round_timeout_s': 90,
                     'network': {'host': '127.0.0.1', 'port': port},
                     'training': TRAINING, 'model': {'architecture': arch}, 'encryption': encryption,
                     'paths': {'test_file': str(pool/'test.npz'), 'public_file': str(pool/'public.npz'),
                               'out_dir': str(output/'server')},
                     'experiment': {'partition': partition, 'alpha': alpha, 'seed': seed,
                                    'pool_sha256': pool_hash, 'distributions': distribution}})
    clients = []
    for offset, cid in enumerate(client_ids, 1):
        client = client_factory({'client_id': cid, 'server_host': '127.0.0.1', 'server_port': port,
                         'architecture': arch, 'dataset': dataset, 'partition': partition, 'seed': seed+offset,
                         'shard_file': str(split/f'{cid}.npz'), 'public_file': str(pool/'public.npz'),
                         'encryption': encryption, 'out_dir': str(output/'clients'/cid)}, configure_logging=False)
        client.monitor = RunMonitor(output/'clients'/cid, **client.monitor.state)
        clients.append(client)

    logger = logging.getLogger()
    old_handlers, old_level = logger.handlers[:], logger.level
    started = time.perf_counter()
    try:
        with ThreadPoolExecutor(max_workers=len(client_ids) + 1) as workers:
            coordinator = workers.submit(server.run)
            tasks = [workers.submit(run_client, client, server) for client in clients]
            coordinator.result()
            for task in tasks:
                task.result()
    finally:
        for handler in logger.handlers:
            if handler not in old_handlers:
                handler.close()
        logger.handlers[:] = old_handlers
        logger.setLevel(old_level)
    duration = time.perf_counter()-started
    rows = server.metrics_rows[1:]
    min_updates = len(client_ids) if require_all else 1
    if len(rows) != args.rounds or any(r['updates_ok'] < min_updates for r in rows):
        raise RuntimeError('Faltan rondas o aportes en una condición controlada')
    last = rows[-1]
    history = server.aggregation_history
    chosen = [e['selected'] for e in history if e['status'] == 'completed']
    delegated = condition['architecture'] == 'delegated'
    if delegated and (len(chosen) != args.rounds or any(cid not in client_ids for cid in chosen)):
        raise RuntimeError('Cada ronda delegada requiere un cálculo confirmado de un cliente')
    if not delegated and (history or any(r['aggregator'] != 'server' for r in rows)):
        raise RuntimeError('Agregador inválido en CenFL')
    roles = [chosen.count(cid) for cid in client_ids]
    return {**quality(server.model, pool/'test.npz', meta['num_classes']),
            **communication_totals(server.metrics_rows),
            'round_seconds': mean(r['wall_s'] for r in rows), 'study_seconds': duration,
            'bytes_sent': last['bytes_sent_total'], 'bytes_received': last['bytes_received_total'],
            'application_bytes': last['bytes_sent_total']+last['bytes_received_total'],
            'aggregation_seconds': mean(r['aggregation_seconds'] for r in rows),
            'delegation_seconds': mean(e['request_seconds'] for e in history if e['status']=='completed') if chosen else None,
            'jain': len(chosen)**2/(len(roles)*sum(n*n for n in roles)) if chosen else None,
            'handoffs': sum(a!=b for a,b in zip(chosen, chosen[1:])) if chosen else None,
            'failed_attempts': sum(e['status']=='failed' for e in history), 'aggregators': ','.join(chosen),
            'entropy': mean(c['entropy'] for c in distribution.values()),
            'js_divergence': mean(c['js_divergence'] for c in distribution.values())}


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in GROUP), []).append(row)
    summary = []
    for key, runs in groups.items():
        entry = {**dict(zip(GROUP, key)), 'n': len(runs), 'seeds': ','.join(str(r['seed']) for r in runs)}
        for name in METRICS:
            values = [r[name] for r in runs if r.get(name) is not None]
            if values:
                entry[name+'_mean'] = mean(values)
                entry[name+'_sd'] = stdev(values) if len(values)>1 else None
        summary.append(entry)
    return summary


def conditions(datasets, profile, seeds=SEEDS):
    if profile == 'convergence':
        policies = [('traditional', None), ('centralized', None), *[('delegated', p) for p in POLICIES]]
        for dataset, seed in product(datasets, seeds):
            offset = seeds.index(seed) % len(policies)
            for architecture, policy in policies[offset:] + policies[:offset]:
                alpha, method = (None, None) if architecture == 'traditional' else (.5, 'fedavg')
                yield dataset, seed, architecture, alpha, method, policy
        return
    for dataset, seed in product(datasets, seeds):
        yield (dataset, seed, 'traditional', None, None, None)
    for alpha in PARTITIONS:
        methods = EXAM_METHODS if profile == 'full' or alpha == .5 else ('fedavg',)
        for dataset, method, seed in product(datasets, methods, seeds):
            yield (dataset, seed, 'centralized', alpha, method, None)
            for policy in POLICIES:
                yield (dataset, seed, 'delegated', alpha, method, policy)


def execute(args):
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    args.output.mkdir(parents=True, exist_ok=True)
    plan = {'profile': args.profile, 'rounds': args.rounds, 'train_limit': args.train_limit, 'test_limit': args.test_limit,
            'datasets': args.datasets, 'seeds': args.seeds, 'threads': args.threads, 'training': TRAINING,
            'platform': platform.platform(), 'torch': torch.__version__, 'numpy': np.__version__}
    client_ids = tuple(f'c{i}' for i in range(1, args.clients + 1))
    if args.clients != len(CLIENT_IDS):
        plan['clients'] = args.clients
    plan_path = args.output/'plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text()) != json.loads(json.dumps(plan)):
        raise ValueError('El plan no coincide con los resultados existentes. Usa otro directorio.')
    write_json(plan_path, plan)
    key = args.output/'secret.key'
    if not key.exists():
        key.write_bytes(Fernet.generate_key())
    pools, partitions, rows = {}, {}, []
    matrix = list(conditions(args.datasets, args.profile, args.seeds))
    print(f'Matriz de {len(matrix)} ejecuciones en {args.output}', flush=True)
    for index, (dataset, seed, architecture, alpha, method, policy) in enumerate(matrix, 1):
        spec = dict(zip(('dataset','seed','architecture','alpha','method','policy'), (dataset,seed,architecture,alpha,method,policy)))
        name = f'{architecture}_{"iid" if alpha is None else f"a{alpha:g}"}_{method}_{policy}_s{seed}'
        output = args.output/dataset/name
        result_path = output/'result.json'
        if result_path.exists():
            rows.append(json.loads(result_path.read_text()))
            continue
        if dataset not in pools:
            pool = args.output/'inputs'/dataset
            meta = prepare_pool(ROOT/'data/processed'/dataset, pool, args.train_limit, args.test_limit)
            arch = 'mlp_tabular' if meta['modality']=='tabular' else 'cnn'
            pools[dataset] = pool, meta, arch, hashlib.sha256((pool/'train.npz').read_bytes()).hexdigest()
        pool, meta, arch, pool_hash = pools[dataset]
        with np.load(pool/'train.npz') as train, np.load(pool/'test.npz') as test:
            sizes = {'train_samples': len(train['y']), 'test_samples': len(test['y'])}
        if architecture == 'traditional':
            values = traditional(pool, meta, arch, seed, args.rounds, output)
        else:
            partition_key = (dataset, seed, alpha)
            if partition_key not in partitions:
                partitions[partition_key] = prepare_partition(dataset, pool, seed, alpha, meta['num_classes'],
                                                             client_ids=client_ids)
            split, distribution = partitions[partition_key]
            values = federated(dataset, pool, split, distribution, meta, arch, spec, args, output, key, pool_hash,
                               client_ids=client_ids)
        row = {**spec, **sizes, 'rounds': args.rounds, 'model': arch, 'pool_sha256': pool_hash,
               'run': output.relative_to(args.output).as_posix(), **values}
        write_json(result_path, row)
        rows.append(row)
        write_json(args.output/'results.json', rows)
        print(f'[{index}/{len(matrix)}] {dataset}/{name} accuracy={row["accuracy"]:.4f}', flush=True)
    write_json(args.output/'results.json', rows)
    save_csv(args.output/'results.csv', rows)
    save_csv(args.output/'summary.csv', summarize(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=list(DATASETS))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', choices=('pilot', 'full', 'convergence'), default='full')
    parser.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    parser.add_argument('--clients', type=int, choices=(4, 8, 16), default=4)
    parser.add_argument('--rounds', type=int, default=4)
    parser.add_argument('--train-limit', type=int, default=0, help='0 usa todo el pool privado')
    parser.add_argument('--test-limit', type=int, default=0, help='0 usa todo el test oficial')
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    min_train = args.clients * 8
    if min(args.rounds, args.threads) < 1 or args.train_limit < 0 or 0 < args.train_limit < min_train or args.test_limit < 0:
        parser.error(f'Indica rondas e hilos positivos y al menos {min_train} muestras de entrenamiento, o 0 para el pool completo')
    if len(set(args.datasets)) != len(args.datasets):
        parser.error('Los datasets no se pueden repetir')
    if min(args.seeds) < 0 or len(set(args.seeds)) != len(args.seeds):
        parser.error('Las semillas deben ser distintas y no negativas')
    args.output = args.output.resolve()
    execute(args)


if __name__ == '__main__':
    main()
