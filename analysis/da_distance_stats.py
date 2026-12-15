"""Error bars and one stats test for "architecture matters more than prompting".

The pooled dialogue-act JSD in analysis/dialogue_acts.py gives one number per condition.
This script instead:

  1. computes the coarse dialogue-act Jensen-Shannon divergence from the pooled human
     (DialogTag-labelled Switchboard) distribution PER CONVERSATION;
  2. bootstraps a 95% CI on each condition's mean distance by resampling conversations;
  3. fits ONE model on the main design (P0-P2):  distance ~ C(architecture) * C(prompt),
     reports the type-II ANOVA table and the share of variance (eta squared) explained by
     architecture vs prompt, and repeats it with log(units) as a covariate, because a
     per-conversation JSD is larger for shorter conversations (small-sample bias).

Per-conversation distances of the human calls themselves (each call against the pooled
human distribution) are reported as the human reference level. Labels come from the
DialogTag cache written by analysis/dialogue_acts.py; nothing is re-tagged and no text is
written.

    python analysis/da_distance_stats.py --generated-root data/generated_workshop/qwen35-9b \
        --cache results_workshop/qwen35-9b/dialogue_acts/dialogtag_predictions.json \
        --out-dir results_workshop/qwen35-9b/da_distance_stats
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from analysis.dialogue_acts import COARSE_LABELS, FINE_TO_COARSE, js_divergence, load_generated

REPS = 10_000
SEED = 20260714
MAIN_PROMPTS = ("P0", "P1", "P2")


def coarse_counts(fine_labels: list[str]) -> np.ndarray:
    counts = Counter(FINE_TO_COARSE[label] for label in fine_labels)
    return np.array([counts.get(act, 0) for act in COARSE_LABELS], dtype=float)


def bootstrap_ci(
    values: list[float], reps: int = REPS, seed: int = SEED
) -> tuple[float, float, float]:
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = rng.choice(arr, size=(reps, len(arr)), replace=True).mean(axis=1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(arr.mean()), float(lo), float(hi)


def load_labels(
    cache_path: pathlib.Path, generated_root: pathlib.Path
) -> tuple[list[dict], list[dict]]:
    """Return (generated rows, human rows) with fine labels, matched to the files on disk."""
    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    by_key = {
        (row["condition"], int(row["conversation_no"])): row["fine_labels"]
        for row in cache["generated"]
    }
    generated = []
    for conv in load_generated(generated_root):
        labels = by_key.get((conv.condition, conv.conversation_no))
        if labels is None:
            raise KeyError(
                f"cache has no labels for {conv.condition}/{conv.conversation_no}; rerun dialogue_acts.py"
            )
        generated.append(
            {"condition": conv.condition, "conversation_no": conv.conversation_no, "labels": labels}
        )
    human = [
        {
            "condition": "SB",
            "conversation_no": int(r["conversation_no"]),
            "labels": r["fine_labels"],
        }
        for r in cache["human"]
    ]
    return generated, human


def eta_squared(table) -> dict[str, float]:
    total = float(table["sum_sq"].sum())
    return {
        name: float(table.loc[name, "sum_sq"]) / total for name in table.index if name != "Residual"
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--generated-root", type=pathlib.Path, required=True)
    ap.add_argument("--cache", type=pathlib.Path, required=True)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    args = ap.parse_args(argv)

    import pandas as pd
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm

    generated, human = load_labels(args.cache, args.generated_root)
    reference = sum((coarse_counts(r["labels"]) for r in human), np.zeros(len(COARSE_LABELS)))

    rows = []
    for r in generated + human:
        if not r["labels"]:
            continue
        arch, _, prompt = r["condition"].partition("-")
        rows.append(
            {
                "condition": r["condition"],
                "architecture": arch,
                "prompt": prompt or "-",
                "conversation_no": r["conversation_no"],
                "n_units": len(r["labels"]),
                "distance": js_divergence(coarse_counts(r["labels"]), reference),
            }
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "da_distance_per_conversation.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    df = pd.DataFrame(rows)
    summary = []
    print(f"{'condition':10s} {'n':>5s} {'units':>6s} {'mean':>7s}  95% CI")
    for cond, group in sorted(df.groupby("condition"), key=lambda kv: (kv[0] != "SB", kv[0])):
        mean, lo, hi = bootstrap_ci(group["distance"].tolist(), args.reps)
        summary.append(
            {
                "condition": cond,
                "n": len(group),
                "median_units": float(group["n_units"].median()),
                "mean_distance": mean,
                "ci_lo": lo,
                "ci_hi": hi,
            }
        )
        print(
            f"{cond:10s} {len(group):5d} {group['n_units'].median():6.0f} {mean:7.3f}  [{lo:.3f}, {hi:.3f}]"
        )
    with (args.out_dir / "da_distance_summary.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)

    design = df[(df["condition"] != "SB") & df["prompt"].isin(MAIN_PROMPTS)].copy()
    design["log_units"] = np.log(design["n_units"])
    results = {}
    for name, formula in (
        ("plain", "distance ~ C(architecture) * C(prompt)"),
        ("length_controlled", "distance ~ C(architecture) * C(prompt) + log_units"),
    ):
        table = anova_lm(smf.ols(formula, data=design).fit(), typ=2)
        eta = eta_squared(table)
        results[name] = {
            "n": len(design),
            "formula": formula,
            "anova": {idx: {k: float(v) for k, v in row.items()} for idx, row in table.iterrows()},
            "eta_squared": eta,
        }
        print(f"\n=== {name}: {formula}  (n={len(design)}, P0-P2) ===")
        print(table.to_string())
        print("eta^2:", {k: round(v, 3) for k, v in eta.items()})
    (args.out_dir / "da_distance_anova.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
