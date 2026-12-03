"""Select a policy by measured BLEU under latency budgets on a shared interval."""
import math

from script.compare_readiness_curves import at_budget


def select_curve(curves, reference=None, *, interval_ms=None):
    if not curves or (reference is not None and not reference):
        raise ValueError('Policy curves and any supplied reference must be nonempty')
    groups = list(curves.values())
    if reference is not None:
        groups.append(reference)
    for points in groups:
        values = [(float(p['token_al_ms']), float(p['bleu4'])) for p in points]
        if len(values) < 2 or not all(math.isfinite(v) for pair in values for v in pair):
            raise ValueError('Each curve needs at least two finite measured points')
    lower = max(min(float(p['token_al_ms']) for p in points) for points in groups)
    upper = min(max(float(p['token_al_ms']) for p in points) for points in groups)
    if interval_ms is not None:
        start, stop = interval_ms
        if not lower <= start < stop <= upper:
            raise ValueError('Fixed interval must be covered by every measured curve')
        lower, upper = start, stop
    if not lower < upper:
        raise ValueError('Curves have no shared positive-width latency interval')
    boundaries = sorted({lower, upper} | {
        float(p['token_al_ms']) for points in groups for p in points
        if lower < float(p['token_al_ms']) < upper})

    def quality(points, budget):
        return float(at_budget(points, budget)['bleu4'])

    def area(points):
        # Integrate the best measured quality achievable at each budget, no interpolation.
        return sum((right-left) * quality(points, left)
                   for left, right in zip(boundaries, boundaries[1:])) / (upper-lower)

    reference_score = area(reference) if reference is not None else None
    ranking = []
    for epoch, points in curves.items():
        score = area(points)
        entry = dict(epoch=int(epoch), mean_budget_bleu4=score)
        if reference is not None:
            deltas = [quality(points, x)-quality(reference, x) for x in boundaries]
            entry.update(delta_vs_blue=score-reference_score, minimum_budget_delta_vs_blue=min(deltas),
                         dominates_blue=min(deltas) >= 0 and max(deltas) > 0)
        ranking.append(entry)
    ranking.sort(key=lambda r: (-r['mean_budget_bleu4'], r['epoch']))
    report = dict(criterion='normalized area of best measured BLEU within shared Token-AL interval',
                  interval_ms=[lower, upper], best_epoch=ranking[0]['epoch'], ranking=ranking,
                  independent_test=False, interpolated=False)
    if reference is not None:
        report['reference_mean_budget_bleu4'] = reference_score
    return report
