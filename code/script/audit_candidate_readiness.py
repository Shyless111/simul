"""Audit completed readiness runs against the fixed full-test wait1 control."""
import argparse
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace


def read_json(path):
    return json.loads(path.read_text())


def read_records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def validate_record(record, baseline, *, max_new_tokens=None):
    assert (record['name'], record['frames'], record['reference']) == (
        baseline['name'], baseline['frames'], baseline['reference'])
    steps = record['steps']
    assert steps
    terminal = steps[-1]
    assert terminal['frames'] == record['frames']
    if record['truncated']:
        assert max_new_tokens is not None and len(terminal['visible_tokens']) == max_new_tokens
        assert record['eos_frame'] is None
        if terminal['action'] == 'TRUNCATED':
            assert len(steps) >= 2 and steps[-2]['action'] == 'WRITE'
            assert steps[-2]['frames'] < record['frames']
        else:
            assert terminal['action'] == 'WRITE'
    else:
        assert record['eos_frame'] == record['frames'] and terminal['action'] == 'EOS'
        assert max_new_tokens is None or len(terminal['visible_tokens']) < max_new_tokens
    previous_ids, previous_text, previous_frame = [], '', 0
    for step in steps:
        ids, text, frame = step['visible_tokens'], step['visible'], step['frames']
        assert previous_frame <= frame <= record['frames']
        assert frame > 0 and (frame % 10 == 0 or frame == record['frames'])
        assert ids[:len(previous_ids)] == previous_ids and text.startswith(previous_text)
        if step['action'] == 'WRITE':
            assert ids == previous_ids + [step['candidate']]
        else:
            assert step['action'] in ('READ', 'EOS', 'TRUNCATED') and ids == previous_ids
            assert text == previous_text
            if step['action'] != 'READ':
                assert step is terminal
        previous_ids, previous_text, previous_frame = ids, text, frame
    assert record['prediction'] == previous_text


def audit(root, output):
    import torch
    from adaptive_read_write import fingerprint
    from grpo_read_write import canonical, summarize
    from regret_readiness import METHOD
    from train_read_write_policy import score_record

    assert not output.exists(), 'Choose a new audit output directory'
    control = root / 'full_wait1_control/test'
    baseline = read_records(control / 'samples.jsonl')
    baseline_stats = read_json(control / 'summary.json')
    assert len(baseline) == len({r['name'] for r in baseline}) == 1176
    assert baseline_stats['bleu4'] == 17.040077206221913
    assert baseline_stats['character_al_ms'] == 744.606207322832
    base_hash = fingerprint(read_json(root / 'train/translator.json')['checkpoint'])
    points = {root / f'full_epoch{epoch}_threshold{threshold}': (epoch, threshold, 42)
              for epoch in (1, 2, 3) for threshold in (0.7, 0.85, 0.95)}
    points[root / 'seed43/test_threshold0.85'] = (1, 0.85, 43)
    expected = list(points)
    early = root / 'early_epoch1_threshold0.85'
    points[early] = (1, 0.85, 42)
    completed = [path for path in [early] + expected if (path / 'test/summary.json').exists()]
    rows = []
    for path in completed:
        args = read_json(path / 'args.json')
        stats = read_json(path / 'test/summary.json')
        assert (args['read_stride'], args['fps'], args['max_length']) == (10, 30., 100000)
        assert args['future_mask_count'] == args['distill_weight'] == 0
        assert not args['rgb_support'] and not args['control_wait1'] and args['test_limit'] == 0
        assert args['finetune'] == read_json(root / 'train/translator.json')['checkpoint']
        state = torch.load(args['policy_checkpoint'], map_location='cpu', weights_only=False)
        assert state['method'] == METHOD and state['base_sha256'] == base_hash
        assert state['args']['seed'] == args['seed']
        assert (state['epoch'], args['threshold'], args['seed']) == points[path]
        records = read_records(path / 'test/samples.jsonl')
        assert len(records) == len({r['name'] for r in records}) == 1176
        for record, reference in zip(records, baseline):
            validate_record(record, reference)
            score_record(record, reference['reference'])
        recomputed = summarize(records, SimpleNamespace(fps=30.))
        for key, value in recomputed.items():
            assert math.isfinite(value) and math.isclose(value, stats[key], rel_tol=0, abs_tol=1e-9), (path, key)
        assert stats['method'] == METHOD and stats['threshold'] == args['threshold']
        assert stats['read_stride'] == 10 and stats['mask_k'] == 0 and stats['fps'] == 30.
        assert stats['ne'] == stats['truncated_samples'] == stats['early_eos_samples'] == 0
        first_text = sum(next((s['frames'] for s in r['steps'] if canonical(s['visible'])), r['frames'])
                         / 30 * 1000 for r in records) / len(records)
        rows.append(dict(run=path.name, seed=args['seed'], epoch=state['epoch'], threshold=args['threshold'],
                         samples=1176, bleu4=stats['bleu4'], character_al_ms=stats['character_al_ms'],
                         first_text_ms=first_text, ne=stats['ne'],
                         bleu4_delta=stats['bleu4'] - baseline_stats['bleu4'],
                         character_al_ms_delta=stats['character_al_ms'] - baseline_stats['character_al_ms'],
                         steps=sum(len(r['steps']) for r in records),
                         samples_sha256=fingerprint(path / 'test/samples.jsonl'),
                         policy_checkpoint=args['policy_checkpoint'],
                         policy_sha256=fingerprint(args['policy_checkpoint'])))
        print(f'AUDITED {path}: BLEU4={stats["bleu4"]:.6f} characterAL={stats["character_al_ms"]:.3f}', flush=True)
    assert rows, 'No completed candidate evaluation'
    output.mkdir(parents=True)
    report = dict(baseline=baseline_stats, baseline_sha256=base_hash, audited=rows,
                  planned_remaining=[str(p) for p in expected if not (p / 'test/summary.json').exists()],
                  limits=['Exploratory reuse of test; not an independent held-out comparison',
                          'First-text latency is reported separately; RTF is unmeasured',
                          'Early epoch1 .85 and scheduled epoch1 .85 are duplicate evaluations, not replication'])
    (output / 'audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    with (output / 'results.csv').open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    audit(args.root, args.output)
