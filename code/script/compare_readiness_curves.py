"""Compare observed operating points at shared token-AL budgets without interpolation."""
import csv
import math


def at_budget(points, budget):
    if not points or not math.isfinite(budget):
        raise ValueError('A finite budget and measured curve are required')
    values = [(float(p['token_al_ms']), float(p['bleu4']), p) for p in points]
    if not all(math.isfinite(al) and math.isfinite(bleu) for al, bleu, _ in values):
        raise ValueError('Curve contains nonfinite metrics')
    if not min(al for al, _, _ in values) <= budget <= max(al for al, _, _ in values):
        return None
    # The selected point is measured, not an interpolated prediction of a new run.
    return max((p for al, _, p in values if al <= budget),
               key=lambda p: (float(p['bleu4']), -float(p['token_al_ms'])))


def write_comparison(groups, budgets, output):
    rows = []
    for budget in budgets:
        selected = {name: at_budget(points, budget) for name, points in groups.items()}
        for name, point in selected.items():
            row = dict(budget_ms=budget, method=name, covered=point is not None,
                       threshold=point.get('threshold', '') if point else '',
                       wait_k=point.get('wait_k', '') if point else '',
                       bleu4=point['bleu4'] if point else '',
                       measured_token_al_ms=point['token_al_ms'] if point else '')
            for comparator in ('original_readiness_epoch3', 'continuation_control', 'fixed_waitk'):
                reference = selected[comparator]
                row[f'bleu4_delta_vs_{comparator}'] = (
                    float(point['bleu4']) - float(reference['bleu4'])
                    if point is not None and reference is not None else '')
            rows.append(row)
    with output.open('x') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
