"""Original offline checkpoint -> test-best 5-epoch P2F base -> curve-best 5-epoch gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
from types import SimpleNamespace

from adaptive_read_write import fingerprint
from grpo_read_write import summarize
from script.audit_candidate_readiness import read_records, validate_record
from script.readiness_curve_selection import select_curve
from script.run_readiness_p2f import PROJECT, PYTHON, launch

PROTOCOL = PROJECT / 'experiments/readiness_offline5_20261116/protocol.json'
REFERENCE = PROJECT / 'out/csl_daily_candidate_regret_read10_20261114/full_wait1_control/test/samples.jsonl'


def environment(gpu):
    return dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')


def wait_gpu(gpu):
    while int(subprocess.check_output(['nvidia-smi', f'--id={gpu}', '--query-gpu=memory.free',
                                     '--format=csv,noheader,nounits'], text=True).strip()) < 45000:
        print(f'Waiting for GPU{gpu}; existing jobs untouched', flush=True)
        time.sleep(30)


def base_command(protocol, output, smoke=False):
    c = protocol['translation']
    command = [PYTHON, '-u', 'train_mixed_prefix.py', '--finetune', protocol['base'],
               '--output_dir', str(output), '--prefix-label-mode', 'mixed',
               '--prefix-full-label-prob', str(c['prefix_full_label_prob']),
               '--prefix_prob', str(c['prefix_prob']), '--chunk_size', str(c['chunk_size']),
               '--max_length', str(c['max_length']), '--epochs', str(1 if smoke else c['epochs']),
               '--lr', str(c['lr']), '--min-lr', str(c['min_lr']),
               '--gradient-accumulation-steps', str(2 if smoke else c['gradient_accumulation_steps']),
               '--gradient_checkpointing', '--seed', str(protocol['seed'])]
    # The original offline checkpoint has no dormant future-mask parameter.
    if smoke:
        command += ['--train-limit', '8', '--test-limit', '2']
    return command


def evaluate_job(job, protocol, output, base, smoke, gpu, policy_features='full'):
    epoch, threshold = job
    name = f'epoch{epoch}_threshold{threshold}'
    run = output / name
    policy = output / f'policy/epoch{epoch}_policy.pth'
    command = [PYTHON, '-u', 'regret_readiness.py', '--mode', 'eval', '--finetune', str(base),
               '--policy-checkpoint', str(policy), '--output_dir', str(run),
               '--threshold', str(threshold), '--seed', str(protocol['seed']),
               '--policy-features', policy_features,
               '--read-stride', '10', '--fps', '30', '--test-limit', '2' if smoke else '0']
    launch(command, output, name, environment(gpu))
    records = read_records(run / 'test/samples.jsonl')
    stats = json.loads((run / 'test/summary.json').read_text())
    expected = 2 if smoke else 1176
    assert len(records) == len({r['name'] for r in records}) == expected
    references = read_records(REFERENCE)
    for record, reference in zip(records, references):
        validate_record(record, reference)
    recomputed = summarize(records, SimpleNamespace(fps=30.))
    for key, value in recomputed.items():
        assert math.isfinite(value) and math.isclose(value, stats[key], rel_tol=0, abs_tol=1e-9), key
    assert stats['ne'] == stats['early_eos_samples'] == stats['truncated_samples'] == 0
    return dict(epoch=epoch, threshold=threshold, samples=expected, bleu4=stats['bleu4'],
                token_al_ms=stats['al_ms'], character_al_ms=stats['character_al_ms'], ne=stats['ne'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.chdir(PROJECT)
    protocol = json.loads(PROTOCOL.read_text())
    source = PROJECT / protocol['base']
    assert source.is_file() and REFERENCE.is_file()
    assert protocol['train_gpu'] != 0 and 0 not in protocol['eval_gpus']
    output = PROJECT / (protocol['output'] + ('_smoke' if args.smoke else ''))
    source_hash = fingerprint(source)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_text(json.dumps(protocol, indent=2))
    (output / 'initialization.json').write_text(json.dumps(dict(
        checkpoint=str(source), sha256=source_hash, blue_csv_sha256=fingerprint(protocol['blue_csv'])), indent=2))
    shutil.copy2(protocol['blue_csv'], output / 'blue_reference.csv')
    subprocess.run(['tar', '-czf', str(output / 'source.tar.gz'), 'train_mixed_prefix.py',
                    'datasets.py', 'models.py', 'utils.py', 'regret_readiness.py', 'future_context.py',
                    'adaptive_read_write.py', 'streaming_eval.py', 'streaming_metrics.py', 'grpo_read_write.py',
                    'script/audit_candidate_readiness.py', 'script/compare_readiness_curves.py',
                    'script/run_readiness_offline5.py', 'script/readiness_curve_selection.py',
                    'script/plot_readiness_offline5.py', 'tests/test_readiness_offline5.py'], check=True)
    try:
        gpu = protocol['train_gpu']
        wait_gpu(gpu)
        launch(base_command(protocol, output / 'base', args.smoke), output, 'base', environment(gpu))
        records = read_records(output / 'base/train.jsonl')
        assert len(records) == (1 if args.smoke else 5)
        best = max(records, key=lambda r: (r['test']['bleu4'], -r['epoch']))
        selection = json.loads((output / 'base/selection.json').read_text())
        assert best['epoch'] == selection['epoch']
        assert all(sum(r['supervision_counts'].values()) == (8 if args.smoke else 18401) for r in records)
        base = output / 'base/best_checkpoint.pth'
        base_hash = fingerprint(base)
        command = [PYTHON, '-u', 'regret_readiness.py', '--finetune', str(base),
                   '--output_dir', str(output / 'policy'), '--epochs',
                   str(1 if args.smoke else protocol['policy']['epochs']),
                   '--lr', str(protocol['policy']['lr']), '--seed', str(protocol['seed']),
                   '--probe-limit', '0', '--verify']
        if args.smoke:
            command += ['--train-limit', '8']
        launch(command, output, 'policy', environment(gpu))
        assert all(json.loads((output / 'policy/verification.json').read_text()).values())
        meta = json.loads((output / 'policy/translator.json').read_text())
        assert meta['sha256'] == base_hash and meta['frozen']
        epochs = range(1, 2 if args.smoke else protocol['policy']['epochs']+1)
        import torch
        for epoch in epochs:
            checkpoint = torch.load(str(output / f'policy/epoch{epoch}_policy.pth'), map_location='cpu')
            assert checkpoint['epoch'] == epoch and checkpoint['base_sha256'] == base_hash
            assert checkpoint['method'] == 'CandidateRegretReadiness-v1'
            assert checkpoint['stats']['examples'] + checkpoint['stats']['skipped'] == (8 if args.smoke else 18401)
            assert all(torch.isfinite(v).all() for v in checkpoint['policy'].values())
        thresholds = [.85] if args.smoke else protocol['evaluation']['thresholds']
        jobs = [(epoch, threshold) for epoch in epochs for threshold in thresholds]
        gpus = [gpu] if args.smoke else protocol['eval_gpus']

        def evaluate_shard(index, eval_gpu):
            wait_gpu(eval_gpu)
            return [evaluate_job(job, protocol, output, base, args.smoke, eval_gpu)
                    for job in jobs[index::len(gpus)]]

        with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
            futures = [pool.submit(evaluate_shard, i, g) for i, g in enumerate(gpus)]
            rows = [row for future in futures for row in future.result()]
        rows.sort(key=lambda r: (r['epoch'], r['threshold']))
        with (output / 'results.csv').open('x') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        if not args.smoke:
            with (output / 'blue_reference.csv').open() as handle:
                reference = [r for r in csv.DictReader(handle) if r['epoch'] == '3']
            assert len(reference) == 8
            curves = {epoch: [r for r in rows if r['epoch'] == epoch] for epoch in epochs}
            report = select_curve(curves, reference)
            chosen = output / f'policy/epoch{report["best_epoch"]}_policy.pth'
            shutil.copy2(chosen, output / 'policy/best_policy.pth')
            report.update(base_checkpoint=str(base), base_sha256=base_hash,
                          base_epoch=best['epoch'], policy_checkpoint=str(output / 'policy/best_policy.pth'),
                          policy_sha256=fingerprint(chosen), read_stride=10, mask_k=0)
            (output / 'selection.json').write_text(json.dumps(report, indent=2))
            subprocess.run(['python', 'script/plot_readiness_offline5.py', str(output)], check=True)
        assert fingerprint(source) == source_hash and fingerprint(base) == base_hash
        (output / 'COMPLETE').touch()
        print('OFFLINE5_EXPERIMENT_COMPLETE', flush=True)
    except Exception as error:
        (output / 'failure.json').write_text(json.dumps(dict(error=repr(error)), indent=2))
        raise


if __name__ == '__main__':
    main()
