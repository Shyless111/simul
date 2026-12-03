"""X2-inspired character-centered credit assigned to WAIT...WRITE segments.

SLT has no forced-aligned target-character endpoints. Correct characters use
absolute commit frame/(video_frames+1), not the ASR paper's leftover latency.
"""

import torch

from grpo_read_write import canonical


def edit_alignment(reference, hypothesis):
    """Deterministic Levenshtein alignment; deletion keeps the next hypothesis index."""
    n, m = len(reference), len(hypothesis)
    distance = [list(range(m + 1))] + [[i] + [0] * m for i in range(1, n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance[i][j] = min(distance[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]),
                                 distance[i - 1][j] + 1, distance[i][j - 1] + 1)
    i, j, operations = n, m, []
    while i or j:
        if i and j and distance[i][j] == distance[i - 1][j - 1] + (reference[i - 1] != hypothesis[j - 1]):
            operations.append(('match' if reference[i - 1] == hypothesis[j - 1] else 'substitute', i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i and distance[i][j] == distance[i - 1][j] + 1:
            operations.append(('delete', i - 1, j))
            i -= 1
        else:
            operations.append(('insert', i, j - 1))
            j -= 1
    return list(reversed(operations))


def commit_segments(record, trajectory):
    """A segment ends at WRITE; preceding READs share its character credit.

    All forced EOF writes are merged: prior learned READs receive credit for the
    whole EOF flush rather than only the first character. EOF itself has no grad.
    """
    segments, character_segments, character_frames = [], [], []
    pending, action_index, previous, eof_segment = [], 0, '', None
    for step in record['steps']:
        if step['action'] == 'FINISHED':
            continue
        if not step['forced']:
            if action_index >= len(trajectory['actions']) or int(trajectory['frames'][action_index]) != step['frames']:
                raise ValueError('Action/frame mapping differs from rollout')
            pending.append(action_index)
            action_index += 1
        if step['action'] == 'READ':
            continue
        if step['action'] != 'WRITE':
            raise ValueError('Expected Mask0 READ/WRITE steps')
        if step['forced'] and eof_segment is not None:
            segment = eof_segment
        else:
            segment = len(segments)
            segments.append(dict(actions=list(pending), frame=step['frames']))
            pending = []
            if step['forced']:
                eof_segment = segment
        visible = canonical(step['visible'])
        if not visible.startswith(previous):
            raise ValueError('Character-level hard commit was revised')
        count = len(visible) - len(previous)
        character_segments.extend([segment] * count)
        character_frames.extend([step['frames']] * count)
        previous = visible
    if pending or action_index != len(trajectory['actions']) or not segments:
        raise ValueError('Unassigned policy decisions')
    if previous != canonical(record['prediction']):
        raise ValueError('Final displayed text differs from hypothesis')
    return segments, character_segments, character_frames


def segment_advantages(records, trajectories, reference, latency_weight=.1):
    """Center SAME-reference-character scores, without standard-deviation scaling."""
    reference = canonical(reference)
    if len(records) < 2 or len(records) != len(trajectories) or not reference or not 0 <= latency_weight < 1:
        raise ValueError('Invalid character-credit group')
    if any(r['frames'] != records[0]['frames'] or r['frames'] <= 0 for r in records):
        raise ValueError('Trajectories must describe one video')
    descriptions = []
    for record, trajectory in zip(records, trajectories):
        segments, char_segments, char_frames = commit_segments(record, trajectory)
        scores = torch.full((len(reference),), -1.)
        assigned = [-1] * len(reference)
        insertions = [0] * len(segments)
        operations = edit_alignment(reference, canonical(record['prediction']))
        for operation, ref_index, hyp_index in operations:
            if operation == 'insert':
                insertions[char_segments[hyp_index]] += 1
                continue
            segment = char_segments[hyp_index] if hyp_index < len(char_segments) else len(segments) - 1
            assigned[ref_index] = segment
            if operation == 'match' and not record['truncated']:
                scores[ref_index] = -latency_weight * char_frames[hyp_index] / (record['frames'] + 1)
        if any(index < 0 for index in assigned):
            raise ValueError('Reference character was not assigned')
        descriptions.append(dict(segments=segments, reference_segments=assigned, insertions=insertions,
                                 character_scores=scores.tolist(), alignment=operations))
    scores = torch.tensor([d['character_scores'] for d in descriptions])
    character_advantages = scores - scores.mean(0)
    insertion_mean = sum(sum(d['insertions']) for d in descriptions) / len(descriptions)
    result, segment_credit = [], []
    for k, (description, trajectory) in enumerate(zip(descriptions, trajectories)):
        credit = torch.zeros(len(description['segments']))
        ref_counts = torch.zeros_like(credit)
        for j, segment in enumerate(description['reference_segments']):
            credit[segment] += character_advantages[k, j]
            ref_counts[segment] += 1
        # Insertion penalties have no reference char. Center their total across
        # the group, distributing the baseline by assigned reference-char count.
        credit -= torch.tensor(description['insertions'])
        credit += insertion_mean * ref_counts / len(reference)
        action_credit = torch.zeros(len(trajectory['actions']))
        for segment, value in zip(description['segments'], credit):
            action_credit[segment['actions']] = value
        result.append(action_credit)
        segment_credit.append(credit.tolist())
    audit = dict(reference=reference, character_scores=scores.tolist(),
                 centered_character_scores=character_advantages.tolist(),
                 mean_insertions=insertion_mean, descriptions=descriptions, segment_credit=segment_credit,
                 latency_definition='absolute_commit_frame/(video_frames+1); no forced-alignment endpoints')
    return result, audit


def edit_error_summary(records):
    counts = dict(match=0, substitute=0, delete=0, insert=0)
    total = 0
    for record in records:
        reference = canonical(record['reference'])
        total += len(reference)
        for operation, _, _ in edit_alignment(reference, canonical(record['prediction'])):
            counts[operation] += 1
    return dict(reference_character_error_rate=100 * (counts['substitute'] + counts['delete'] + counts['insert']) / max(1, total),
                reference_characters=total, character_edit_counts=counts)
