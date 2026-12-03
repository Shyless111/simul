"""Iterative ROUGE-L, preserving rouge.Rouge's default exclusive union scoring."""


def _lcs_words(reference, hypothesis):
    table = [[0] * (len(hypothesis) + 1) for _ in range(len(reference) + 1)]
    for i, word in enumerate(reference, 1):
        for j, other in enumerate(hypothesis, 1):
            table[i][j] = (table[i - 1][j - 1] + 1 if word == other
                           else max(table[i - 1][j], table[i][j - 1]))
    i, j = len(reference), len(hypothesis)
    words = set()
    while i and j:
        if reference[i - 1] == hypothesis[j - 1]:
            words.add(reference[i - 1])
            i, j = i - 1, j - 1
        elif table[i - 1][j] > table[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return words


def rouge_l_f(hypothesis, reference):
    # Match the existing library's period splitting, whitespace and exclusive=True.
    hyp = [' '.join(sentence.split()).split(' ') for sentence in hypothesis.split('.') if sentence]
    ref = [' '.join(sentence.split()).split(' ') for sentence in reference.split('.') if sentence]
    if not hyp or not ref:
        return 0.
    hyp_words = set(word for sentence in hyp for word in sentence)
    ref_words = set(word for sentence in ref for word in sentence)
    union = set()
    for sentence in ref:
        for candidate in hyp:
            union.update(_lcs_words(sentence, candidate))
    precision, recall = len(union) / len(hyp_words), len(union) / len(ref_words)
    return 2 * precision * recall / (precision + recall + 1e-8)
