"""Paired P2F fine-tuning, unchanged readiness training, and fixed-threshold tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
import sys
from pathlib import Path
import subprocess
import time

from script.audit_candidate_readiness import read_records, validate_record
from adaptive_read_write import fingerprint

PROJECT = Path(__file__).resolve().parents[1]
PYTHON = sys.executable
PROTOCOL = PROJECT / 'experiments/readiness_p2f_20261115/protocol.json'


def base_command(protocol, arm, output, smoke=False):
    config = protocol['translation']
    command = [PYTHON, '-u', 'train_mixed_prefix.py', '--finetune', protocol['base'],
               '--output_dir', str(output), '--future_aware', '--prefix-label-mode', 'mixed',
               '--prefix-full-label-prob', str(arm['prefix_full_label_prob']),
               '--epochs', str(1 if smoke else config['epochs']), '--lr', str(config['lr']),
               '--min-lr', str(config['min_lr']), '--prefix_prob', str(config['prefix_prob']),
               '--chunk_size', str(config['chunk_size']), '--max_length', str(config['max_length']),
               '--gradient-accumulation-steps', str(2 if smoke else config['gradient_accumulation_steps']),
               '--gradient_checkpointing', '--seed', str(protocol['seed'])]
    if smoke:
        command += ['--train-limit', '8', '--test-limit', '2']
    return command


def launch(command, directory, name, env):
    (directory / f'{name}.command.json').write_text(json.dumps(command, indent=2))
    print(f'START GPU{env["CUDA_VISIBLE_DEVICES"]} {directory.name}/{name}', flush=True)
    with (directory / f'{name}.log').open('x') as handle:
        subprocess.run(command, cwd=PROJECT, env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def worker(protocol, arm, output, smoke, resume_policy=False):
    directory = output / arm['name']
    if not resume_policy:
        directory.mkdir()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(arm['gpu']), OMP_NUM_THREADS='2',
               MKL_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false')
    while int(subprocess.check_output(['nvidia-smi', f'--id={arm["gpu"]}',
              '--query-gpu=memory.free', '--format=csv,noheader,nounits'], text=True).strip()) < 45000:
        print(f'Waiting for GPU{arm["gpu"]}; no existing task stopped', flush=True)
        time.sleep(30)
    try:
        if not resume_policy:
            launch(base_command(protocol, arm, directory / 'base', smoke), directory, 'base', env)
        # Deliberately do not select the diagnostic test-best checkpoint.
        base = directory / 'base/last_checkpoint.pth'
        assert base.is_file()
        common = [PYTHON, '-u', 'regret_readiness.py', '--finetune', str(base),
                  '--seed', str(protocol['seed'])]
        command = common + ['--output_dir', str(directory / 'policy'), '--epochs',
                            str(1 if smoke else protocol['policy']['epochs']),
                            '--lr', str(protocol['policy']['lr']), '--probe-limit', '0', '--verify']
        if smoke:
            command += ['--train-limit', '8']
        launch(command, directory, 'policy', env)
        assert all(json.loads((directory / 'policy/verification.json').read_text()).values())
        epoch = 1 if smoke else protocol['policy']['epochs']
        policy = directory / f'policy/epoch{epoch}_policy.pth'
        rows = []
        baseline = read_records(PROJECT / 'out/csl_daily_candidate_regret_read10_20261114/full_wait1_control/test/samples.jsonl')
        thresholds = [.85] if smoke else protocol['evaluation']['thresholds']
        for threshold in thresholds:
            name = f'threshold{threshold}'
            run = directory / name
            launch(common + ['--mode', 'eval', '--policy-checkpoint', str(policy),
                   '--threshold', str(threshold), '--output_dir', str(run),
                   '--test-limit', '2' if smoke else '0'], directory, name, env)
            stats = json.loads((run / 'test/summary.json').read_text())
            records = read_records(run / 'test/samples.jsonl')
            assert len(records) == len({r['name'] for r in records}) == (2 if smoke else 1176)
            assert stats['ne'] == stats['early_eos_samples'] == stats['truncated_samples'] == 0
            for record, reference in zip(records, baseline):
                validate_record(record, reference)
            rows.append(dict(arm=arm['name'], threshold=threshold, samples=len(records),
                             bleu4=stats['bleu4'], token_al_ms=stats['al_ms'],
                             character_al_ms=stats['character_al_ms'], ne=stats['ne']))
            with (directory / 'results.csv').open('w') as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        (directory / 'status.json').write_text(json.dumps(dict(status='complete')))
        return rows
    except Exception as error:
        (directory / 'status.json').write_text(json.dumps(dict(status='failed', error=str(error))))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    os.chdir(PROJECT)
    protocol = json.loads(PROTOCOL.read_text())
    digest = fingerprint(protocol['base'])
    assert digest == protocol['base_sha256']
    output = PROJECT / (protocol['output'] + ('_smoke' if args.smoke else ''))
    output.mkdir(parents=True, exist_ok=False)
    (output / 'protocol.json').write_bytes(PROTOCOL.read_bytes())
    subprocess.run(['tar', '-czf', str(output / 'source.tar.gz'), 'train_mixed_prefix.py',
                    'datasets.py', 'models.py', 'utils.py', 'regret_readiness.py',
                    'streaming_eval.py', 'streaming_metrics.py', 'grpo_read_write.py',
                    'script/run_readiness_p2f.py', 'script/plot_readiness_p2f.py',
                    'tests/test_readiness_p2f.py'], check=True)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, protocol, arm, output, args.smoke) for arm in protocol['arms']]
        rows = [row for future in futures for row in future.result()]
    with (output / 'results.csv').open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if not args.smoke:
        subprocess.run(['python', 'script/plot_readiness_p2f.py', str(output)], cwd=PROJECT, check=True)
    (output / 'COMPLETE').touch()
    print('PAIRED_P2F_EXPERIMENT_COMPLETE', flush=True)


if __name__ == '__main__':
    main()
