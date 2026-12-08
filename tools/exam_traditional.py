"""Train the pooled-data reference and expose its epochs to the dashboard."""
import argparse
import csv
import time
from datetime import datetime

import torch

from common.data import load_meta
from common.monitoring import RunMonitor
from tools.exam_study import DATASETS, ROOT, TRAINING, traditional, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, default='fashion_mnist')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=4)
    parser.add_argument('--epoch-delay', type=float, default=0, help='Pausa opcional para la demostración visual')
    args = parser.parse_args()
    if args.epochs < 1 or not 0 <= args.epoch_delay <= 30 or args.seed < 0:
        parser.error('Indica épocas positivas, semilla no negativa y pausa entre cero y 30 segundos')
    torch.set_num_threads(2)
    pool = ROOT/'data/processed'/args.dataset
    if not (pool/'train.npz').is_file():
        parser.error(f'Primero prepara {args.dataset} con python -m data.prepare_benchmarks --datasets {args.dataset}')
    meta = load_meta(pool/'train.npz')
    arch = 'mlp_tabular' if meta['modality']=='tabular' else 'cnn'
    output = ROOT/'runs'/f'tradicional_{args.dataset}_{datetime.now():%Y%m%d_%H%M%S_%f}'
    output.mkdir()
    write_json(output/'run_config.json', {'dataset': args.dataset, 'strategy': 'supervised',
               'model_architecture': arch, 'config': {'architecture': 'traditional', 'rounds': args.epochs,
               'seed': args.seed, 'expected_clients': 0, 'training': TRAINING, 'encryption': {'enabled': False}}})
    monitor = RunMonitor(output, role='server', dataset=args.dataset, architecture='traditional',
                         strategy='supervised', total_rounds=args.epochs, expected_clients=0)
    print(f'Tradicional {args.dataset} | {args.epochs} épocas | {output}', flush=True)
    monitor.start()
    reason = 'error'
    try:
        with (output/'metrics.csv').open('w', encoding='utf-8', newline='') as file:
            fields = ['round', 'test_acc', 'test_loss', 'test_f1_macro', 'wall_s', 'bytes_sent_total', 'bytes_received_total']
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()

            def on_epoch(epoch, phase, row=None):
                if row is None:
                    fields = {'phase': phase, 'round': epoch}
                    if phase=='collecting' or epoch==0:
                        fields['round_started_at'] = time.time()
                    monitor.update(**fields)
                    return
                writer.writerow({'round': epoch, 'test_acc': row['accuracy'], 'test_loss': row['loss'],
                                 'test_f1_macro': row['macro_f1'], 'wall_s': row['wall_s'],
                                 'bytes_sent_total': 0, 'bytes_received_total': 0})
                file.flush()
                monitor.update(last_completed_round=epoch)
                print(f'Época {epoch}: accuracy={row["accuracy"]:.4f} F1 macro={row["macro_f1"]:.4f}', flush=True)
                if args.epoch_delay and epoch < args.epochs:
                    monitor.update(phase='round_pause')
                    time.sleep(args.epoch_delay)

            summary = traditional(pool, meta, arch, args.seed, args.epochs, output, on_epoch=on_epoch)
        write_json(output/'summary.json', {**summary,'rounds_completed': args.epochs, 'ended': {'reason': 'completed'}})
        reason = 'completed'
    except KeyboardInterrupt:
        reason = 'interrupted'
    finally:
        monitor.close(reason)


if __name__ == '__main__':
    main()
