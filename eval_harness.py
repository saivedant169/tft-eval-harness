"""Reproducible evaluation for the TFT tool-calling benchmark.

The benchmark ships per-example predictions with five platform-computed scores
(rouge, tool_call_equivalence, binary_tool_call, staged_tool_call,
llm-as-a-judge) but no code to reproduce or extend them. This harness reads the
raw ``answer`` and ``prediction`` tool-call strings and recomputes a metric
suite from scratch, so the numbers can be checked and broken down locally.

Metrics:
  exact_match     gold and predicted tool call are identical (name and args)
  tool_selection  correct function name, arguments ignored
  argument_f1     F1 over the (key, value) argument pairs
  timing          responded when an action was due, or acted when a response was

It also reports a per-tool selection breakdown, a failure taxonomy, and the
agreement between exact_match here and the platform's tool_call_equivalence,
which doubles as a correctness check on the parser.

Prediction files come in two on-disk shapes, both handled:
    {"name": ..., "parameters": {...}}
    <tool_call>\n{"name": ..., "arguments": {...}}\n</tool_call>

Usage:
    python eval_harness.py [DIR]

DIR defaults to scenario-2-noisy-labels/distil-workspace. Every file matching
*-predictions*.jsonl in DIR is scored and printed side by side.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from glob import glob
from pathlib import Path

# respond_to_user returns text to the user; the rest act against the service.
RESPOND = "respond_to_user"
SERVICE_TOOLS = frozenset({"FindRestaurants", "ReserveRestaurant"})

_WRAPPED = re.compile(r"<tool_call>\s*(\{.*\})\s*</tool_call>", re.DOTALL)


@dataclass(frozen=True)
class Call:
    name: str
    args: tuple  # sorted (key, json_value) pairs, so Calls compare and hash cleanly


def parse_call(raw):
    """Parse a tool-call string into a Call, or return None if it cannot be read.

    Accepts the bare object and the <tool_call>-wrapped object, and treats
    "arguments" and "parameters" as the same field.
    """
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    match = _WRAPPED.search(text)
    if match:
        text = match.group(1)
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    if not isinstance(obj, dict) or "name" not in obj:
        return None
    args = obj.get("arguments")
    if args is None:
        args = obj.get("parameters", {})
    if not isinstance(args, dict):
        args = {}
    pairs = tuple(sorted((str(k), json.dumps(v, sort_keys=True)) for k, v in args.items()))
    return Call(str(obj["name"]), pairs)


def is_action(call):
    return call is not None and call.name in SERVICE_TOOLS


def exact_match(gold, pred):
    return int(gold is not None and pred is not None and gold == pred)


def tool_selection(gold, pred):
    return int(gold is not None and pred is not None and gold.name == pred.name)


def argument_f1(gold, pred):
    """F1 over argument (key, value) pairs. Returns 1.0 when both take none."""
    if gold is None or pred is None:
        return 0.0
    g, p = set(gold.args), set(pred.args)
    if not g and not p:
        return 1.0
    shared = len(g & p)
    if shared == 0:
        return 0.0
    precision = shared / len(p)
    recall = shared / len(g)
    return 2 * precision * recall / (precision + recall)


def timing_label(gold, pred):
    """missed_action, premature_action, or "" (also "" when pred is unparseable)."""
    if gold is None or pred is None:
        return ""
    if is_action(gold) and not is_action(pred):
        return "missed_action"
    if not is_action(gold) and is_action(pred):
        return "premature_action"
    return ""


def failure_kind(gold, pred):
    if gold is None:
        return "no_gold"
    if pred is None:
        return "unparseable"
    if gold == pred:
        return "correct"
    if gold.name != pred.name:
        return timing_label(gold, pred) or "wrong_tool"
    return "wrong_arguments"


def load(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evaluate(records):
    """Score a list of prediction records. Returns a flat summary dict."""
    n = len(records)
    if n == 0:
        raise ValueError("no records to evaluate")

    totals = Counter()
    arg_f1_sum = 0.0
    failures = Counter()
    per_tool = defaultdict(lambda: {"n": 0, "selected": 0})
    tce_agree = 0
    tce_total = 0

    for row in records:
        gold = parse_call(row.get("answer"))
        pred = parse_call(row.get("prediction"))

        totals["exact"] += exact_match(gold, pred)
        totals["selection"] += tool_selection(gold, pred)
        arg_f1_sum += argument_f1(gold, pred)
        label = timing_label(gold, pred)
        if label:
            totals[label] += 1
        failures[failure_kind(gold, pred)] += 1

        if gold is not None:
            per_tool[gold.name]["n"] += 1
            per_tool[gold.name]["selected"] += tool_selection(gold, pred)

        # Cross-check our exact_match against the platform's own score.
        if "tool_call_equivalence" in row:
            tce_total += 1
            if exact_match(gold, pred) == int(round(row["tool_call_equivalence"])):
                tce_agree += 1

    return {
        "n": n,
        "exact_match": totals["exact"] / n,
        "tool_selection": totals["selection"] / n,
        "argument_f1": arg_f1_sum / n,
        "missed_action": totals["missed_action"] / n,
        "premature_action": totals["premature_action"] / n,
        "failures": dict(failures),
        "per_tool": {k: v["selected"] / v["n"] for k, v in per_tool.items()},
        "tce_agreement": (tce_agree / tce_total) if tce_total else None,
    }


def _short(path):
    return Path(path).stem.replace("-predictions-download", "").replace("-model", "").replace("-predictions", "")


def report(directory):
    directory = Path(directory)
    files = sorted(glob(str(directory / "*-predictions*.jsonl")))
    if not files:
        raise SystemExit(f"no *-predictions*.jsonl files in {directory}")

    scored = [(_short(f), evaluate(load(f))) for f in files]

    rows = ["exact_match", "tool_selection", "argument_f1", "missed_action", "premature_action"]
    width = max(len(r) for r in rows) + 2
    header = "metric".ljust(width) + "".join(name.rjust(12) for name, _ in scored)
    print(header)
    print("-" * len(header))
    for metric in rows:
        line = metric.ljust(width) + "".join(f"{summary[metric]:12.3f}" for _, summary in scored)
        print(line)

    print("\nper-tool selection accuracy")
    tools = sorted({t for _, s in scored for t in s["per_tool"]})
    for tool in tools:
        line = tool.ljust(width) + "".join(f"{summary['per_tool'].get(tool, float('nan')):12.3f}" for _, summary in scored)
        print(line)

    print("\nfailure counts")
    kinds = sorted({k for _, s in scored for k in s["failures"]})
    for kind in kinds:
        line = kind.ljust(width) + "".join(f"{summary['failures'].get(kind, 0):12d}" for _, summary in scored)
        print(line)

    print("\nparser check (exact_match vs platform tool_call_equivalence)")
    for name, summary in scored:
        agree = summary["tce_agreement"]
        print(f"  {name:>10}: {'n/a' if agree is None else f'{agree:.3f}'} agreement over {summary['n']} rows")


def _self_test():
    respond = '{"name": "respond_to_user", "parameters": {"message": "hi"}}'
    wrapped = '<tool_call>\n{"name": "respond_to_user", "arguments": {"message": "hi"}}\n</tool_call>'
    find = '{"name": "FindRestaurants", "parameters": {"city": "Napa", "cuisine": "Thai"}}'

    # bare and wrapped forms of the same call must parse equal
    assert parse_call(respond) == parse_call(wrapped)
    assert exact_match(parse_call(respond), parse_call(wrapped)) == 1

    # tool selection ignores arguments; argument_f1 catches the difference
    a = parse_call('{"name": "FindRestaurants", "parameters": {"city": "Napa", "cuisine": "Thai"}}')
    b = parse_call('{"name": "FindRestaurants", "parameters": {"city": "Napa", "cuisine": "Italian"}}')
    assert tool_selection(a, b) == 1 and exact_match(a, b) == 0
    assert abs(argument_f1(a, b) - 0.5) < 1e-9  # one of two pairs shared

    # timing: gold acts, pred responds -> missed; the reverse -> premature
    assert timing_label(parse_call(find), parse_call(respond)) == "missed_action"
    assert timing_label(parse_call(respond), parse_call(find)) == "premature_action"

    # unparseable predictions are handled, not crashed on
    assert parse_call("not json") is None
    assert exact_match(parse_call(respond), None) == 0
    assert failure_kind(parse_call(respond), None) == "unparseable"


if __name__ == "__main__":
    _self_test()
    target = sys.argv[1] if len(sys.argv) > 1 else "scenario-2-noisy-labels/distil-workspace"
    report(target)
