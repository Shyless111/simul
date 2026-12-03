"""Token-level latency and stability metrics for re-translation."""


def longest_common_prefix_length(left, right):
    length = 0
    for left_token, right_token in zip(left, right):
        if left_token != right_token:
            break
        length += 1
    return length


def normalized_erasure(outputs):
    """Deleted intermediate tokens per token in the final output."""
    if not outputs or not outputs[-1]:
        return 0.0

    erased = 0
    for previous, current in zip(outputs, outputs[1:]):
        erased += len(previous) - longest_common_prefix_length(previous, current)
    return erased / len(outputs[-1])


def stabilization_steps(outputs):
    """Return the 1-based step at which each final token prefix stabilizes."""
    if not outputs:
        return []

    final = outputs[-1]
    delays = []
    for token_index in range(len(final)):
        final_prefix = final[:token_index + 1]
        last_unstable_step = -1
        for step, output in enumerate(outputs):
            if output[:token_index + 1] != final_prefix:
                last_unstable_step = step
        delays.append(last_unstable_step + 2)
    return delays


def average_lagging(outputs, source_positions, fps=30.0):
    """Content-delay Average Lagging in milliseconds.

    ``source_positions[i]`` is the number of video frames observed for
    ``outputs[i]``. Token emission time is the first step after which the final
    prefix ending at that token never changes again.
    """
    if len(outputs) != len(source_positions):
        raise ValueError('outputs and source_positions must have equal length')
    if not outputs or not outputs[-1]:
        return 0.0
    if fps <= 0:
        raise ValueError('fps must be positive')

    final_source_length = source_positions[-1]
    final_target_length = len(outputs[-1])
    if final_source_length <= 0:
        raise ValueError('source positions must end at a positive value')

    delays = [source_positions[step - 1] for step in stabilization_steps(outputs)]
    cutoff = next(
        (index + 1 for index, delay in enumerate(delays)
         if delay == final_source_length),
        final_target_length,
    )
    target_per_frame = final_target_length / final_source_length
    lag_frames = sum(
        delays[index] - index / target_per_frame
        for index in range(cutoff)
    ) / cutoff
    return lag_frames / fps * 1000.0
