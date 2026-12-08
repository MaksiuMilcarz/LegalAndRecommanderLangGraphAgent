#!/usr/bin/env python3
"""Deterministic experiment ledger, paired bootstrap statistics, and RUNS.md generator.

Zero external dependencies (Python 3.9+ stdlib only).
Handles both stochastic evaluators (multi-run MDE) and deterministic evaluators
(finite-sample per-example standard error / paired bootstrap CI).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for hashing: {path}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def load_scores(path: str) -> list[float]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [float(x) for x in data]
    if isinstance(data, dict):
        if "scores" in data and isinstance(data["scores"], list):
            return [float(x) for x in data["scores"]]
        return [float(data[k]) for k in sorted(data.keys())]
    raise ValueError(f"Unsupported score JSON format in {path}: expected list or dict")


def load_ledger(ledger_path: Path) -> list[dict[str, Any]]:
    if not ledger_path.exists():
        return []
    records: list[dict[str, Any]] = []
    for idx, line in enumerate(ledger_path.read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON on line {idx} of {ledger_path}: {exc}") from exc
    return records


def cmd_init(args: argparse.Namespace) -> int:
    root = Path(args.dir).resolve()
    for sub in ("work/harness", "work/variants", "work/logs", "work/artifacts"):
        (root / sub).mkdir(parents=True, exist_ok=True)

    created = []
    ledger = root / "LEDGER.jsonl"
    if not ledger.exists():
        ledger.write_text("", encoding="utf-8")
        created.append("LEDGER.jsonl")

    state_md = root / "STATE.md"
    if not state_md.exists():
        state_md.write_text(
            "# Project State\n\n"
            "## 1. Goal, Metric & Policy\n"
            "- **Objective (direction, units):** \n"
            "- **Exact Metric Command:** `` | **Baseline:** ``\n"
            "- **Ceiling / Irreducible Floors:** \n"
            "- **Data & Legitimacy Policy:** \n\n"
            "## 2. Structural Ideas & Decisions\n"
            "<!-- Track top structural hypotheses (EV/cost) and key decisions -->\n",
            encoding="utf-8",
        )
        created.append("STATE.md")

    print(f"Initialized ML optimization workspace at {root} (created: {', '.join(created) or 'dirs only'})")
    return 0


def cmd_log(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_ledger(ledger_path)

    exp_id = args.id or f"E-{len(records) + 1:04d}"
    record: dict[str, Any] = {
        "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "id": exp_id,
        "phase": args.phase,
        "name": args.name,
        "base_hash": sha256_file(args.base),
        "variant_hash": sha256_file(args.variant),
        "overrides": json.loads(args.overrides),
        "dataset": args.dataset,
        "command": args.command,
        "metrics": json.loads(args.metrics),
        "cost": json.loads(args.cost),
        "verdict": args.verdict,
        "notes": args.notes,
    }

    with ledger_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True) + "\n")

    print(f"Logged {exp_id} [{args.phase}] {args.name} verdict={args.verdict} metrics={record['metrics']}")
    return 0


def paired_bootstrap_ci(deltas: list[float], n_boot: int, seed: int) -> tuple[float, float]:
    n = len(deltas)
    if n == 0:
        return (0.0, 0.0)
    if n == 1:
        return (deltas[0], deltas[0])
    rng = random.Random(seed)
    means: list[float] = []
    for _ in range(n_boot):
        total = 0.0
        for _ in range(n):
            total += deltas[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    lo_idx = max(0, int(0.025 * n_boot))
    hi_idx = min(n_boot - 1, int(0.975 * n_boot))
    return (means[lo_idx], means[hi_idx])


def cmd_compare(args: argparse.Namespace) -> int:
    if args.noise_floor:
        all_runs = [load_scores(p) for p in args.noise_floor]
        if not all_runs or not all_runs[0]:
            raise ValueError("Score files for --noise-floor cannot be empty")
        run_means = [statistics.fmean(r) for r in all_runs]
        mean_val = statistics.fmean(run_means)

        # Stochastic run-to-run variance (0.0 if single run or deterministic evaluator).
        run_std = statistics.stdev(run_means) if len(run_means) >= 2 else 0.0
        run_mde = 2.0 * run_std

        # Finite-sample standard error across examples (valid even when evaluator is deterministic!).
        first = all_runs[0]
        sample_se = (statistics.stdev(first) / math.sqrt(len(first))) if len(first) >= 2 else 0.0
        sample_mde = 2.0 * sample_se

        effective_mde = max(run_mde, sample_mde)
        source = "stochastic_runs" if run_mde > sample_mde else "finite_sample_se"
        warnings: list[str] = []
        if 1 < len(run_means) < 5 and run_std > 0:
            warnings.append(f"Only k={len(run_means)} stochastic runs; prefer k>=5 for stable run-to-run MDE.")
        if len(run_means) >= 2 and run_std == 0.0:
            warnings.append("Evaluator is deterministic across runs (run_std=0); using finite-sample per-example SE for MDE.")

        result = {
            "runs": len(run_means),
            "n_examples": len(first),
            "mean": round(mean_val, 8),
            "run_std_of_mean": round(run_std, 8),
            "finite_sample_se": round(sample_se, 8),
            "effective_mde_2sigma": round(effective_mde, 8),
            "mde_source": source,
            "warnings": warnings,
        }
        print(json.dumps(result, indent=2))
        return 0

    if not args.baseline or not args.candidate:
        raise ValueError("Provide --baseline and --candidate (or --noise-floor)")

    base = load_scores(args.baseline)
    cand = load_scores(args.candidate)
    if len(base) != len(cand):
        raise ValueError(f"Unpaired lengths: baseline={len(base)} vs candidate={len(cand)}")
    if not base:
        raise ValueError("Score arrays are empty")

    sign = 1.0 if args.direction == "maximize" else -1.0
    gains = [sign * (c - b) for b, c in zip(base, cand)]
    mean_base = statistics.fmean(base)
    mean_cand = statistics.fmean(cand)
    mean_gain = statistics.fmean(gains)
    median_gain = statistics.median(gains)
    paired_se = (statistics.stdev(gains) / math.sqrt(len(gains))) if len(gains) >= 2 else 0.0
    ci_lo, ci_hi = paired_bootstrap_ci(gains, args.n_boot, args.seed)

    # Worst-5% tail check (in direction of worse score).
    k = max(1, math.ceil(0.05 * len(base)))
    worst_base = sorted(sign * x for x in base)[:k]
    worst_cand = sorted(sign * x for x in cand)[:k]
    tail_gain = statistics.fmean(worst_cand) - statistics.fmean(worst_base)

    # If --mde omitted, default to paired finite-sample 2*SE.
    effective_mde = args.mde if args.mde is not None else (2.0 * paired_se)
    threshold = max(effective_mde, args.min_effect)

    if args.constraint_regression:
        verdict = "reject"
        reason = "hard constraint regression"
    elif mean_gain > threshold and ci_lo > 0.0:
        verdict = "keep"
        reason = f"paired gain {mean_gain:.6g} > threshold {threshold:.6g} and 95% CI > 0"
    elif mean_gain <= 0.0 or ci_hi <= 0.0:
        verdict = "reject"
        reason = f"no positive improvement (gain={mean_gain:.6g}, ci95=[{ci_lo:.6g}, {ci_hi:.6g}])"
    else:
        verdict = "inconclusive"
        reason = f"gain {mean_gain:.6g} within threshold ({threshold:.6g}) or CI crosses 0"

    out = {
        "n": len(base),
        "direction": args.direction,
        "baseline_mean": round(mean_base, 8),
        "candidate_mean": round(mean_cand, 8),
        "paired_gain_mean": round(mean_gain, 8),
        "paired_gain_median": round(median_gain, 8),
        "paired_se": round(paired_se, 8),
        "ci95_gain": [round(ci_lo, 8), round(ci_hi, 8)],
        "worst_5pct_tail_gain": round(tail_gain, 8),
        "improved_fraction": round(sum(1 for g in gains if g > 0) / len(gains), 4),
        "threshold": round(threshold, 8),
        "verdict": verdict,
        "reason": reason,
    }
    print(json.dumps(out, indent=2))
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    ledger_path = Path(args.ledger)
    records = load_ledger(ledger_path)
    if not records:
        print("Ledger is empty.")
        return 0

    metric = args.metric
    reverse = args.direction == "maximize"

    def metric_val(rec: dict[str, Any]) -> float:
        v = rec.get("metrics", {}).get(metric)
        if v is None:
            return float("-inf") if reverse else float("inf")
        return float(v)

    base_rec = next((r for r in records if r.get("id") == args.baseline_id), records[0])
    base_val = base_rec.get("metrics", {}).get(metric)
    ordered = sorted(records, key=metric_val, reverse=reverse)

    lines = [
        f"# Experiment Runs (`{metric}`, {args.direction})",
        "",
        f"> Auto-generated from `{ledger_path.name}` ({len(records)} runs). Baseline: `{base_rec['id']}` = `{base_val}`.",
        "",
        f"| ID | Phase | Name | {metric} | Delta vs {base_rec['id']} | Dataset | Verdict | Notes |",
        "|---|---|---|---:|---:|---|---|---|",
    ]
    for r in ordered:
        v = r.get("metrics", {}).get(metric)
        delta_str = f"{float(v) - float(base_val):+.6g}" if (v is not None and base_val is not None) else "—"
        v_str = f"{float(v):.6g}" if v is not None else "—"
        notes = str(r.get("notes", "")).replace("|", "/")[:60]
        lines.append(
            f"| {r['id']} | {r.get('phase', '')} | {r.get('name', '')} | {v_str} | {delta_str} "
            f"| {r.get('dataset', '')} | {r.get('verdict', '')} | {notes} |"
        )

    out_path = Path(args.output)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    preview = "\n".join(lines[: min(len(lines), 16)])
    print(f"Wrote {out_path} ({len(records)} runs).\n{preview}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Deterministic ML experiment ledger & paired stats CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Initialize work dirs, LEDGER.jsonl, and STATE.md if missing")
    p_init.add_argument("dir", nargs="?", default=".")
    p_init.set_defaults(func=cmd_init)

    p_log = sub.add_parser("log", help="Append a validated record to LEDGER.jsonl")
    p_log.add_argument("--ledger", default="LEDGER.jsonl")
    p_log.add_argument("--id", default=None)
    p_log.add_argument("--phase", required=True, choices=["baseline", "param", "structure", "verify"])
    p_log.add_argument("--name", required=True)
    p_log.add_argument("--metrics", required=True, help='JSON dict, e.g. \'{"score": 0.91}\'')
    p_log.add_argument("--verdict", required=True, choices=["keep", "reject", "inconclusive", "baseline"])
    p_log.add_argument("--dataset", default="dev")
    p_log.add_argument("--command", default="")
    p_log.add_argument("--overrides", default="{}")
    p_log.add_argument("--cost", default="{}")
    p_log.add_argument("--base", default=None)
    p_log.add_argument("--variant", default=None)
    p_log.add_argument("--notes", default="")
    p_log.set_defaults(func=cmd_log)

    p_cmp = sub.add_parser("compare", help="Paired bootstrap comparison or noise-floor MDE")
    p_cmp.add_argument("--baseline", help="JSON file of per-example baseline scores")
    p_cmp.add_argument("--candidate", help="JSON file of per-example candidate scores")
    p_cmp.add_argument("--noise-floor", nargs="+", help="1+ baseline score JSON files (handles deterministic & stochastic)")
    p_cmp.add_argument("--direction", default="maximize", choices=["maximize", "minimize"])
    p_cmp.add_argument("--mde", type=float, default=None, help="Override MDE (default: paired 2*SE)")
    p_cmp.add_argument("--min-effect", type=float, default=0.0)
    p_cmp.add_argument("--constraint-regression", action="store_true")
    p_cmp.add_argument("--n-boot", type=int, default=2000)
    p_cmp.add_argument("--seed", type=int, default=0)
    p_cmp.set_defaults(func=cmd_compare)

    p_sum = sub.add_parser("summary", help="Generate RUNS.md sorted leaderboard from LEDGER.jsonl")
    p_sum.add_argument("--ledger", default="LEDGER.jsonl")
    p_sum.add_argument("--output", default="RUNS.md")
    p_sum.add_argument("--metric", required=True)
    p_sum.add_argument("--direction", default="maximize", choices=["maximize", "minimize"])
    p_sum.add_argument("--baseline-id", default=None)
    p_sum.set_defaults(func=cmd_summary)

    return p


def main() -> int:
    args = build_parser().parse_args()
    try:
        return args.func(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
