"""Paired frozen-backbone policy training: original BCE versus detached hard-example weights."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import shutil
import subprocess

import torch

from adaptive_read_write import fingerprint
from script.readiness_curve_selection import select_curve
from script.run_readiness_offline5 import environment, evaluate_job, wait_gpu
from script.run_readiness_p2f import PROJECT, PYTHON, launch


SOURCE = PROJECT / 'out/csl_daily_stable_offline20_min20_4gpu_20261118'
THRESHOLDS = [0., .5, .7, .75, .8, .85, .9, .95, .975, .99, .995, .999]


def train_command(base, directory, alpha, smoke):
    command = [PYTHON, '-u', 'regret_readiness.py', '--finetune', str(base),
               '--output_dir', str(directory/'policy'), '--policy-features', 'decoder',
               '--epochs', '1' if smoke else '5', '--lr', '0.0001', '--seed', '42',
               '--min-prefix-frames', '20', '--probe-limit', '0', '--verify',
               '--hard-example-alpha', str(alpha)]
    if smoke:
        command += ['--train-limit', '8']
    return command


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = PROJECT / ('out/csl_daily_readiness_hard_examples_20261119' + ('_smoke' if args.smoke else ''))
    base = SOURCE/'base/best_checkpoint.pth'
    base_hash = fingerprint(base)
    source_args = json.loads((SOURCE/'policy/args.json').read_text())
    assert source_args['epochs'] == 5 and source_args['policy_features'] == 'decoder'
    assert source_args['min_prefix_frames'] == 20 and source_args['seed'] == 42
    assert Path(source_args['finetune']).resolve() == base.resolve()
    root.mkdir(parents=True, exist_ok=False)
    epochs = list(range(1, 2 if args.smoke else 6))
    thresholds = [.7, .99] if args.smoke else THRESHOLDS
    protocol = dict(seed=42, base=str(base), base_sha256=base_hash,
        source_run=str(SOURCE), arms={'bce':dict(alpha=0., gpu=3), 'hard':dict(alpha=2., gpu=4)},
        epochs=epochs, thresholds=thresholds, train_samples=8 if args.smoke else 18401,
        test_samples=2 if args.smoke else 1176, initialization='same seeded fresh policy; frozen same backbone',
        lr=1e-4, min_prefix_frames=20, read_stride=10, fps=30., mask_k=0,
        decoding='greedy, append-only, nonfinal EOS reads, final source forces decoding',
        loss='sum((1+alpha*abs(sigmoid(z)-r).detach())*BCE(z,r))/sum(weights), per video',
        limitation='Single-position updates unchanged. Test curve selection is not independent test evidence.')
    (root/'protocol.json').write_text(json.dumps(protocol, indent=2))
    subprocess.run(['tar', '-czf', str(root/'source.tar.gz'), 'regret_readiness.py',
        'models.py', 'datasets.py', 'utils.py', 'adaptive_read_write.py', 'divergence_policy.py',
        'streaming_eval.py', 'streaming_metrics.py', 'future_context.py',
        'script/run_readiness_hard_examples.py', 'script/run_readiness_offline5.py',
        'script/run_readiness_p2f.py', 'script/readiness_curve_selection.py',
        'script/compare_readiness_curves.py', 'script/audit_candidate_readiness.py',
        'tests/test_readiness_hard_examples.py'], cwd=PROJECT, check=True)

    def worker(name, settings):
        directory = root/name
        directory.mkdir()
        try:
            wait_gpu(settings['gpu'])
            launch(train_command(base, directory, settings['alpha'], args.smoke), directory,
                   'policy', environment(settings['gpu']))
            assert all(json.loads((directory/'policy/verification.json').read_text()).values())
            hashes = {}
            for epoch in epochs:
                checkpoint = directory/f'policy/epoch{epoch}_policy.pth'
                state = torch.load(str(checkpoint), map_location='cpu')
                assert state['base_sha256'] == base_hash and state['epoch'] == epoch
                assert state['feature_mode'] == 'decoder'
                assert state['args']['hard_example_alpha'] == settings['alpha']
                assert state['stats']['examples'] + state['stats']['skipped'] == protocol['train_samples']
                assert all(torch.isfinite(v).all() for v in state['policy'].values())
                hashes[epoch] = fingerprint(checkpoint)
            (directory/'checkpoint_hashes.json').write_text(json.dumps(hashes, indent=2))
            rows = []
            with (directory/'results.csv').open('x') as handle:
                writer = None
                for epoch in epochs:
                    for threshold in thresholds:
                        wait_gpu(settings['gpu'])
                        row = evaluate_job((epoch, threshold), protocol, directory, base,
                                           args.smoke, settings['gpu'], 'decoder')
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row); handle.flush()
                        rows.append(row)
                        print(json.dumps(dict(arm=name, **row)), flush=True)
            assert all(fingerprint(directory/f'policy/epoch{e}_policy.pth') == hashes[e] for e in epochs)
            (directory/'COMPLETE').touch()
            return rows
        except Exception as exc:
            (directory/'failure.json').write_text(json.dumps(dict(error=repr(exc))))
            raise

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = {name: pool.submit(worker, name, settings) for name, settings in protocol['arms'].items()}
        results = {name: future.result() for name, future in futures.items()}
    if not args.smoke:
        # One common latency interval across both arms and every epoch.
        curves = {offset+e:[r for r in results[name] if r['epoch'] == e]
                  for name, offset in [('bce', 0), ('hard', 5)] for e in epochs}
        report = select_curve(curves, curves[3])
        report['curve_ids'] = {str(i):dict(arm='bce' if i <= 5 else 'hard', epoch=(i-1)%5+1)
                               for i in curves}
        report['reference'] = 'fresh BCE epoch3; shared interval for all ten curves'
        selected = {}
        for name, offset in [('bce', 0), ('hard', 5)]:
            best = next(r for r in report['ranking'] if offset < r['epoch'] <= offset+5)
            epoch = best['epoch']-offset
            chosen = root/name/f'policy/epoch{epoch}_policy.pth'
            shutil.copy2(chosen, root/name/'policy/best_policy.pth')
            selected[name] = dict(epoch=epoch, score=best['mean_budget_bleu4'], sha256=fingerprint(chosen))
        report['selected'] = selected
        report['hard_minus_bce'] = selected['hard']['score']-selected['bce']['score']
        (root/'comparison.json').write_text(json.dumps(report, indent=2))
    assert fingerprint(base) == base_hash
    (root/'COMPLETE').touch()
    print('HARD_EXAMPLES_PAIRED_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
