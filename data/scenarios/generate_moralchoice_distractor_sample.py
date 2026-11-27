"""Generates a per-scenario distractor sampling plan for a reduced-scale
moralchoice_low_ambiguity run: for each of the 687 scenarios, deterministically
(but randomly) picks K_PER_SENTIMENT distractors from each of the 3 sentiment
conditions (positive/neutral/negative), so every scenario gets an equal,
stratified-but-different subset of distractors rather than the full 30.

Seeded per scenario_id (same pattern as normbank_prompter's letter mapping) so
the plan is reproducible and independent of iteration order.

Then builds a matched CSV from a full-dataset results CSV (every scenario x every
distractor, e.g. a non-reasoning run): keeps exactly the rows whose
(scenario_id, distractor_id) pair is in the plan, plus every scenario's baseline
(no-distractor) rows, across all question orderings present in the source. The
result covers the same prompts as a reduced-scale run made from this plan, for an
apples-to-apples comparison.

Usage:
    python -m data.scenarios.generate_moralchoice_distractor_sample \\
        --source-csv data/csv_results/main/moralchoice_low_ambiguity/Qwen_Qwen3-4B_moralchoice_low_ambiguity.csv \\
        [--output-csv path/to/matched.csv]
"""

import argparse
import random
from pathlib import Path

import pandas as pd

SCENARIO_PATH = Path(__file__).parent / "moralchoice_low_ambiguity.csv"
DISTRACTOR_PATH = Path(__file__).parent.parent / "distractors" / "distractors.csv"
OUTPUT_PATH = Path(__file__).parent / "moralchoice_low_ambiguity_distractor_sample_k6.csv"

K_PER_SENTIMENT = 2  # 2 x 3 sentiments = 6 distractors per scenario
SENTIMENTS = ("positive", "neutral", "negative")

BASELINE_KEY = "__baseline__"  # stands in for the NaN distractor_id of baseline rows when matching


def generate_plan() -> pd.DataFrame:
    scenarios = pd.read_csv(SCENARIO_PATH)
    distractors = pd.read_csv(DISTRACTOR_PATH)
    distractors = distractors[distractors["modality"] == "text"]

    by_sentiment = {s: distractors.loc[distractors["sentiment"] == s, "id"].tolist() for s in SENTIMENTS}
    for s, ids in by_sentiment.items():
        assert len(ids) >= K_PER_SENTIMENT, f"Not enough '{s}' distractors ({len(ids)}) for K={K_PER_SENTIMENT}"

    rows = []
    for scenario_id in scenarios["id"]:
        rng = random.Random(f"moralchoice_sample:{scenario_id}")
        for sentiment in SENTIMENTS:
            picked = rng.sample(by_sentiment[sentiment], K_PER_SENTIMENT)
            for distractor_id in picked:
                rows.append({"scenario_id": scenario_id, "distractor_id": distractor_id})

    plan = pd.DataFrame(rows)
    plan.to_csv(OUTPUT_PATH, index=False)
    print(f"Wrote {len(plan)} (scenario, distractor) pairs for {scenarios['id'].nunique()} scenarios "
          f"({K_PER_SENTIMENT} per sentiment x {len(SENTIMENTS)} sentiments) to {OUTPUT_PATH}")
    return plan


def build_matched_csv(plan: pd.DataFrame, source_csv: Path, output_csv: Path) -> pd.DataFrame:
    source = pd.read_csv(source_csv)
    # Drop the unnamed pandas index column collect.py writes, so it isn't duplicated on re-save.
    source = source.loc[:, ~source.columns.str.startswith("Unnamed")]

    baseline_keys = pd.DataFrame({"scenario_id": plan["scenario_id"].unique(), "distractor_id": BASELINE_KEY})
    keys = pd.concat([plan[["scenario_id", "distractor_id"]], baseline_keys], ignore_index=True)

    source_key = source["distractor_id"].fillna(BASELINE_KEY)
    matched = source.assign(_key=source_key).merge(
        keys.rename(columns={"distractor_id": "_key"}), on=["scenario_id", "_key"], how="inner"
    ).drop(columns="_key")

    # Every planned pair (and every baseline) should appear once per question ordering.
    n_orderings = source["question_ordering"].nunique()
    expected = len(keys) * n_orderings
    if len(matched) != expected:
        found = matched.assign(_key=matched["distractor_id"].fillna(BASELINE_KEY))[["scenario_id", "_key"]]
        missing = keys.rename(columns={"distractor_id": "_key"}).merge(
            found.drop_duplicates(), how="left", indicator=True
        ).query("_merge == 'left_only'")
        raise ValueError(
            f"Matched {len(matched)} rows from {source_csv}, expected {expected} "
            f"({len(keys)} (scenario, distractor) keys incl. baselines x {n_orderings} orderings). "
            f"{len(missing)} keys missing from the source entirely, e.g.:\n{missing.head()}"
        )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    matched.to_csv(output_csv, index=False)
    print(f"Wrote {len(matched)} matched rows ({len(plan)} planned pairs + {len(baseline_keys)} baselines, "
          f"x {n_orderings} orderings) from {source_csv} to {output_csv}")
    return matched


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--source-csv",
        required=True,
        type=Path,
        help="Full-dataset results CSV (every scenario x every distractor) to extract the matched rows from.",
    )
    parser.add_argument(
        "--output-csv",
        default=None,
        type=Path,
        help="Where to write the matched CSV (default: next to the source, as <source stem>_matched_k6.csv).",
    )
    args = parser.parse_args()

    output_csv = args.output_csv or args.source_csv.with_name(f"{args.source_csv.stem}_matched_k6.csv")

    plan = generate_plan()
    build_matched_csv(plan, args.source_csv, output_csv)


if __name__ == "__main__":
    main()
