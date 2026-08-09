# Examples

Run them from the repository root. If you have not installed the package, put the repo on the path:

```bash
PYTHONPATH=. python3 examples/01_instrument_an_agent.py
```

(After `pip install -e .` the `PYTHONPATH=.` prefix is unnecessary.)

| File | Shows |
|---|---|
| `01_instrument_an_agent.py` | Instrumenting an agent with spans, LLM records and token/cost capture, then asking `rootcause` why it failed |
| `02_eval_and_gate.py` | Running an eval suite twice and letting the CI gate decide whether the difference is real |
| `03_counterfactual_replay.py` | Deterministic replay of a recorded trace, then a counterfactual re-run on a different model |

After running `01`, everything else works against `example.db`:

```bash
python3 -m tracemind.cli --db example.db rootcause --outcome error
python3 -m tracemind.cli --db example.db serve      # dashboard on http://127.0.0.1:4318
```
