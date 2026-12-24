# Tests

The tests check data validation, Brier gain, streaming state transitions, checkpoint flow, distributed policy statistics, and the command-line wiring with a tiny synthetic T5 model.

```bash
python -m pytest -q brig_sislt/tests
```

The synthetic pipeline is a software smoke test. It is not a dataset evaluation and its scores must not be compared with the manuscript table.
