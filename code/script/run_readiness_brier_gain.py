"""Frozen Uni-Sign Brier-gain gate: 5 epochs, full-dev curve selection, then test."""
import argparse
import csv
import json
import math
import shutil
import subprocess
from types import SimpleNamespace

import torch

from adaptive_read_write import fingerprint
from grpo_read_write import summarize
from regret_readiness import GAIN_METHODS
from script.audit_candidate_readiness import read_records, validate_record
from script.readiness_curve_selection import select_curve
from script.run_readiness_hard_examples import SOURCE, train_command
from script.run_readiness_offline5 import REFERENCE, environment, wait_gpu
from script.run_readiness_p2f import PROJECT, PYTHON, launch


THRESHOLDS = [-.1, 0., .01, .025, .05, .075, .1, .2, .3, .5, 1., 2.]


def evaluate_point(root, base, epoch, threshold, split, smoke, *, gpu=3, policy_checkpoint=None):
    name = f'{split}_epoch{epoch}_threshold{threshold}'
    run = root/name
    command = [PYTHON, '-u', 'regret_readiness.py', '--mode', 'eval', '--eval-split', split,
        '--finetune', str(base), '--policy-checkpoint', str(policy_checkpoint or root/f'policy/epoch{epoch}_policy.pth'),
        '--output_dir', str(run), '--policy-features', 'decoder', '--threshold', str(threshold),
        '--read-stride', '10', '--fps', '30', '--seed', '42', '--test-limit', '2' if smoke else '0']
    wait_gpu(gpu)
    launch(command, root, name, environment(gpu))
    records = read_records(run/split/'samples.jsonl')
    summary = json.loads((run/split/'summary.json').read_text())
    expected = 2 if smoke else (1077 if split == 'dev' else 1176)
    assert len(records) == len({r['name'] for r in records}) == expected
    reference = read_records(REFERENCE) if split == 'test' else records
    for record, target in zip(records, reference):
        validate_record(record, target)
        eos = record['steps'][-1]['candidate']
        for step in record['steps']:
            if not step['forced'] and step['candidate'] != eos:
                assert (step['action'] == 'READ') == (step['risk_reduction'] > threshold)
    assert summary['eval_split'] == split and summary['policy_supervision'] == 'brier_gain'
    assert summary['method'] == GAIN_METHODS['brier_gain']
    assert summary['ne'] == summary['early_eos_samples'] == summary['truncated_samples'] == 0
    for key, value in summarize(records, SimpleNamespace(fps=30.)).items():
        assert math.isfinite(value) and math.isclose(value, summary[key], rel_tol=0, abs_tol=1e-9)
    return dict(epoch=epoch, threshold=threshold, split=split, samples=expected,
                bleu4=summary['bleu4'], token_al_ms=summary['al_ms'],
                character_al_ms=summary['character_al_ms'], ne=summary['ne'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    root = PROJECT/('out/csl_daily_readiness_brier_gain_20261120'+('_smoke' if args.smoke else ''))
    root.mkdir(parents=True, exist_ok=False)
    base = SOURCE/'base/best_checkpoint.pth'
    base_hash = fingerprint(base)
    epochs = list(range(1, 2 if args.smoke else 6))
    thresholds = [-2., 2.] if args.smoke else THRESHOLDS
    protocol = dict(base=str(base), base_sha256=base_hash, gpu=3, seed=42, epochs=epochs,
        train_samples=8 if args.smoke else 18401, dev_samples=2 if args.smoke else 1077,
        test_samples=2 if args.smoke else 1176, calibration_samples=8 if args.smoke else 256,
        policy_supervision='brier_gain', target='sum_v(p_prefix[v]-onehot(y)[v])^2 - sum_v(p_full[v]-onehot(y)[v])^2',
        precision='FP32 full-vocabulary softmax and reductions; no division by vocabulary size',
        signed_target=True, target_range=[-2,2], output_activation='identity; no sigmoid',
        loss='unweighted MSE, mean valid positions per video; single-video optimizer updates',
        history='same reference history in both branches; no generated training histories',
        features='prefix Decoder last hidden state, layer-normalized; 768->128 GELU->1 MLP',
        translator_frozen=True, lr=1e-4, weight_decay=1e-4, clip_grad=1., min_prefix_frames=20,
        max_length=100000, read_stride=10, fps=30., mask_k=0, thresholds=thresholds,
        inference='READ iff raw gain > gamma; equality WRITE; greedy append-only; multiple writes per prefix; '
                  'nonfinal EOS READ; final source bypasses gate',
        excluded_positions='reference padding/EOS and prefix EOS candidates',
        selection='epoch by complete dev BLEU-TokenAL curve; fixed threshold grid on selected epoch test',
        test_used_for_policy_selection=False,
        controls=['out/csl_daily_readiness_reference_risk_20261120/risk',
                  'out/csl_daily_readiness_reference_risk_20261120/candidate_ref',
                  'out/csl_daily_reina_policy_20261120'],
        limitations=['Full-context gain is not next-chunk gain or correctness probability',
                     'Reference-history training / generated-history inference exposure bias',
                     'Minimum training prefix20 vs inference10 retained for matched comparison',
                     'Underlying existing backbone was test-selected; not an independent end-to-end test'])
    (root/'protocol.json').write_text(json.dumps(protocol, indent=2))
    subprocess.run(['tar', '-czf', str(root/'source.tar.gz'), 'regret_readiness.py',
        'models.py', 'datasets.py', 'utils.py', 'adaptive_read_write.py', 'divergence_policy.py',
        'streaming_eval.py', 'streaming_metrics.py', 'future_context.py', 'grpo_read_write.py',
        'script/run_readiness_brier_gain.py', 'script/run_readiness_hard_examples.py',
        'script/run_readiness_offline5.py', 'script/run_readiness_p2f.py',
        'script/readiness_curve_selection.py', 'script/compare_readiness_curves.py',
        'script/audit_candidate_readiness.py', 'tests/test_readiness_brier_gain.py'], cwd=PROJECT, check=True)
    try:
        command = train_command(base, root, 0., args.smoke) + [
            '--policy-supervision', 'brier_gain', '--history-mode', 'reference']
        wait_gpu(3)
        launch(command, root, 'policy', environment(3))
        assert all(json.loads((root/'policy/verification.json').read_text()).values())
        hashes = {}
        for epoch in epochs:
            path = root/f'policy/epoch{epoch}_policy.pth'
            state = torch.load(path, map_location='cpu')
            assert state['base_sha256'] == base_hash and state['epoch'] == epoch
            assert state['method'] == GAIN_METHODS['brier_gain']
            assert state['args']['history_mode'] == 'reference'
            assert state['stats']['examples'] + state['stats']['skipped'] == protocol['train_samples']
            assert state['stats']['generated_examples'] == 0
            assert all(torch.isfinite(v).all() for v in state['policy'].values())
            hashes[epoch] = fingerprint(path)
            diagnostic = list(command)
            diagnostic[diagnostic.index('--output_dir')+1] = str(root/f'calibration_epoch{epoch}')
            wait_gpu(3)
            launch(diagnostic + ['--mode', 'diagnose', '--policy-checkpoint', str(path),
                '--diagnostic-limit', str(protocol['calibration_samples'])],
                root, f'calibration_epoch{epoch}', environment(3))
        (root/'checkpoint_hashes.json').write_text(json.dumps(hashes, indent=2))
        rows = []
        with (root/'dev_results.csv').open('x') as handle:
            writer = None
            for epoch in epochs:
                for threshold in thresholds:
                    row = evaluate_point(root, base, epoch, threshold, 'dev', args.smoke)
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader()
                    writer.writerow(row); handle.flush(); rows.append(row)
                    print(json.dumps(row), flush=True)
        curves = {e:[r for r in rows if r['epoch']==e] for e in epochs}
        report = select_curve(curves, curves[1])
        report.update(selection_split='dev', reference='Brier-gain epoch1 dev',
                      test_used_for_policy_selection=False,
                      limitation='Existing backbone was previously test-selected')
        best = root/f'policy/epoch{report["best_epoch"]}_policy.pth'
        shutil.copy2(best, root/'policy/best_policy.pth')
        (root/'selection.json').write_text(json.dumps(report, indent=2))
        with (root/'test_results.csv').open('x') as handle:
            writer = None
            for threshold in thresholds:
                row = evaluate_point(root, base, report['best_epoch'], threshold, 'test', args.smoke)
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row)); writer.writeheader()
                writer.writerow(row); handle.flush()
                print(json.dumps(row), flush=True)
        assert fingerprint(base) == base_hash
        assert all(fingerprint(root/f'policy/epoch{e}_policy.pth')==hashes[e] for e in epochs)
        (root/'COMPLETE').touch()
        print('BRIER_GAIN_COMPLETE', flush=True)
    except Exception as error:
        (root/'failure.json').write_text(json.dumps(dict(error=repr(error)), indent=2))
        raise


if __name__ == '__main__':
    main()
