"""Training-free visual/text controls for revisable subtitles."""
from streaming_metrics import longest_common_prefix_length


def stability(current, previous):
    return longest_common_prefix_length(current, previous) / max(1, len(current))


def adaptive_beta(distance, text_stability, minimum, maximum):
    return minimum + (maximum - minimum) * (1 - distance) * text_stability


