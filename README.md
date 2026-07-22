# tft-eval-harness

A small, reproducible evaluation harness for the [distil labs TFT (Training from Traces) benchmark](https://github.com/distil-labs/distil-tft-benchmarking).

The benchmark publishes per-example predictions with five platform-computed scores but no code to reproduce them. This harness reads the raw `answer` and `prediction` tool-call strings and recomputes the metrics from scratch, so the numbers can be checked and broken down locally.

## What it does

- Reproduces the benchmark's `tool_call_equivalence` exactly (100% agreement across every row, which also serves as a correctness check on the parser).
- Splits that single score into the parts it hides:
  - `tool_selection`: did the model pick the right function
  - `argument_f1`: F1 over the argument key-value pairs
  - `timing`: responded when it should have acted, or acted when a response was due
- Reports a per-tool selection breakdown and a failure taxonomy.

## What it found (scenario 2, noisy labels)

```
metric                    base    original       tuned
------------------------------------------------------
exact_match              0.051       0.922       0.128
tool_selection           0.577       0.974       0.974
argument_f1              0.089       0.922       0.183
missed_action            0.064       0.013       0.013
premature_action         0.346       0.013       0.013
```

Two things the single equivalence score hides:

- The tuned model's low exact-match is an argument problem, not a tool problem. It selects the right tool 97% of the time; the gap is almost all rephrased `respond_to_user` messages.
- The base model's dominant failure is premature action: 35% of the time it calls a service tool when it should just respond. Training nearly removes it.

## Run it

The harness scores the prediction files that ship in the benchmark repo.

```bash
git clone https://github.com/distil-labs/distil-tft-benchmarking
python eval_harness.py distil-tft-benchmarking/scenario-2-noisy-labels/distil-workspace
```

It runs a self-check on every invocation and uses only the Python standard library.

## Scope

Scenario 2 is the only scenario in the benchmark that ships model predictions, so that is what runs here. The harness scores any directory of `*-predictions*.jsonl` files, so it extends to the other scenarios as soon as their predictions are published.
