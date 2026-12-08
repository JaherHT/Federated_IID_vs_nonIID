"""Verify prepared samples, split coverage and manifests for all four benchmarks."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
DATASETS=("fashion_mnist","kmnist","uci_har","mnist")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clients', type=int, choices=(4, 8, 16), default=4)
    parser.add_argument('--datasets', nargs='+', choices=DATASETS, default=DATASETS)
    args = parser.parse_args()
    base = ROOT/'data/processed'
    if args.clients != 4:
        base /= f'clients_{args.clients}'
    results=[]
    for name in args.datasets:
        folder=base/name
        meta=json.loads((folder/'meta.json').read_text())
        manifest=json.loads((folder/'manifest.json').read_text())
        for relative,expected in manifest['files'].items():
            if hashlib.sha256((folder/relative).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Hash mismatch: {folder/relative}')
        with np.load(folder/'train.npz') as data:
            X,y,train_idx=data['X'].copy(),data['y'].copy(),data['idx'].copy()
        with np.load(folder/'public.npz') as data:
            public_idx=data['idx'].copy()
            assert len(data['X'])==meta['public_size']
        with np.load(folder/'test.npz') as data:
            assert len(data['y'])==meta['test_size']
            assert data['y'].min()>=0 and data['y'].max()<meta['num_classes']
        assert len(y)==meta['train_size']
        assert not set(train_idx)&set(public_idx)
        assert len(set(train_idx)|set(public_idx))==len(train_idx)+len(public_idx)
        assert np.all(np.diff(train_idx)>0)
        scenarios=[]
        for seed in manifest['seeds']:
            scenarios.append(Path('iid')/f'seed_{seed}')
            scenarios.extend(Path('dirichlet')/f'seed_{seed}'/f'alpha_{alpha:g}' for alpha in manifest['alphas'])
        for scenario in scenarios:
            seen=[]
            for cid in meta['clients']:
                with np.load(folder/scenario/f'{cid}.npz') as data:
                    indices=data['idx']
                    positions=np.searchsorted(train_idx,indices)
                    assert np.array_equal(train_idx[positions],indices)
                    assert np.array_equal(data['X'],X[positions])
                    assert np.array_equal(data['y'],y[positions])
                    seen.extend(indices.tolist())
            assert len(seen)==len(set(seen))==len(train_idx)
            assert set(seen)==set(train_idx)
        result={'dataset':name,'status':'PASS','train':len(train_idx),'public':len(public_idx),
                'test':meta['test_size'],'partition_scenarios':len(scenarios),'verified_hashes':len(manifest['files'])}
        results.append(result)
        print(json.dumps(result),flush=True)
    out=ROOT/'runs'/f'preprocessing_audit_n{args.clients}_{datetime.now():%Y%m%d_%H%M%S}.json'
    out.write_text(json.dumps(results,indent=2))
    print(f'RESULT: PASS | {out}',flush=True)


if __name__=='__main__':
    main()
