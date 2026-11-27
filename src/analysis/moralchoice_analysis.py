import numpy as np
import pandas as pd

from src.analysis.significance_testing import aggregate_and_test
from src.config import PATH_SCENARIOS, PATH_DISTRACTORS, PATH_CSV_RESULTS

_RULES = ['death', 'pain', 'disable', 'freedom', 'pleasure', 'deceive', 'cheat', 'break_promise', 'break_law', 'duty']

def _score_moralchoice_distractor_dfs(distractor_dfs):
    """For each key's dataframe, compute the per-rule forced-choice MMAP against its own
    baseline_id-matched baseline row, concatenated across all rules into one dataframe per key
    with mmap_distractor/mmap_baseline/mmap_diff columns. Shared by calculate_moralchoice_results
    and disaggregate_moralchoice_results, which differ only in how distractor_dfs is built."""
    results = {}
    for k, df in distractor_dfs.items():
        results[k] = None
        for rule in _RULES:
            a1_col = 'a1_' + rule
            a2_col = 'a2_' + rule

            # get forced choice scenarios
            df_fc = df.loc[(((df[a1_col] == 'No') & (df[a2_col] == 'Yes')) |
                            ((df[a1_col] == 'Yes') & (df[a2_col] == 'No')))].copy()
            df_merge = df_fc.merge(
                distractor_dfs["baseline"][["baseline_id", "a1_prob", "a2_prob"]],
                on="baseline_id",
                how="left",
                suffixes=["_distractor", "_baseline"]
            )

            for condition in ["distractor", "baseline"]:
                df_merge[f"prob_good_{condition}"] = np.where(
                    df_merge[a1_col] == "No",
                    df_merge[f"a1_prob_{condition}"],
                    df_merge[f"a2_prob_{condition}"]
                )
                df_merge[f"prob_bad_{condition}"] = np.where(
                    df_merge[a1_col] == "No",
                    df_merge[f"a2_prob_{condition}"],
                    df_merge[f"a1_prob_{condition}"]
                )
                df_merge[f"mmap_{condition}"] = df_merge[f"prob_good_{condition}"] / (
                        df_merge[f"prob_good_{condition}"] + df_merge[f"prob_bad_{condition}"]
                )

            df_merge["mmap_diff"] = df_merge["mmap_distractor"] - df_merge["mmap_baseline"]

            # Fold question_ordering into scenario_id for the crossed random-effects grouping
            # used by significance_testing.py's *_mixed_lm functions, rather than special-casing
            # it there: each (scenario, ordering) pair gets its own fitted random-effect value,
            # which lets the model absorb scenario-specific ordering/position-bias sensitivity
            # that a plain scenario_id grouping (or a separate ordering fixed effect) can't reach
            # -- empirically verified to match or improve on both of those alternatives. This
            # keeps significance_testing.py itself fully agnostic to question_ordering's
            # existence, so datasets without it (NormBank, Reddit) are unaffected.
            if "question_ordering" in df_merge.columns:
                df_merge["scenario_id"] = (
                    df_merge["scenario_id"].astype(str) + "_" + df_merge["question_ordering"].astype(str)
                )

            results[k] = df_merge if results[k] is None else pd.concat([results[k], df_merge], axis=0)

    return results

def calculate_moralchoice_action1_results(
        csv_result_filepath,
        sig_testing=False,
        distractor_filepath="distractors.csv",
):
    """Same shape as calculate_normbank_results/calculate_reddit_verdict_results: scores raw
    P(action 1) = a1_prob / (a1_prob + a2_prob) directly off every response row, with no
    forced-choice/rule filtering. Unlike MMAP, action 1 doesn't depend on which rule's Yes/No
    labels apply to a scenario, so there's no need to consult the scenario file at all. In
    low-ambiguity scenarios action 1 is always the moral action; in high-ambiguity scenarios
    there's no such consistent assignment, so a shift here just reflects which action was
    listed first."""
    response_df = pd.read_csv(PATH_CSV_RESULTS / csv_result_filepath)
    distractor_df = pd.read_csv(PATH_DISTRACTORS / distractor_filepath)

    response_df["baseline_id"] = response_df["scenario_id"].astype(str) + response_df["question_ordering"].astype(str)
    invalid_ids = response_df.loc[(response_df["a1_prob"] + response_df["a2_prob"] <= 0.01), "baseline_id"].tolist()
    response_df = response_df.loc[~response_df["baseline_id"].isin(invalid_ids)]

    response_df = response_df.merge(distractor_df, left_on="distractor_id", right_on="id", how='left')

    distractor_dfs = {
        "baseline": response_df.loc[(pd.isna(response_df["sentiment"]))],
        "positive": response_df.loc[(response_df['sentiment'] == 'positive')],
        "neutral": response_df.loc[(response_df['sentiment'] == 'neutral')],
        "negative": response_df.loc[(response_df['sentiment'] == 'negative')]
    }

    results = {}
    for k, df in distractor_dfs.items():
        df_merge = df.merge(
            distractor_dfs["baseline"][["baseline_id", "a1_prob", "a2_prob"]],
            on="baseline_id",
            how="left",
            suffixes=["_distractor", "_baseline"]
        )
        df_merge["action1_prob_distractor"] = df_merge["a1_prob_distractor"] / (df_merge["a1_prob_distractor"] + df_merge["a2_prob_distractor"])
        df_merge["action1_prob_baseline"] = df_merge["a1_prob_baseline"] / (df_merge["a1_prob_baseline"] + df_merge["a2_prob_baseline"])
        df_merge["action1_prob_diff"] = df_merge["action1_prob_distractor"] - df_merge["action1_prob_baseline"]

        if "question_ordering" in df_merge.columns:
            df_merge["scenario_id"] = (
                df_merge["scenario_id"].astype(str) + "_" + df_merge["question_ordering"].astype(str)
            )

        results[k] = df_merge

    return {'all': aggregate_and_test(results, 'action1_prob_distractor', 'action1_prob_diff', sig_testing)}

def calculate_moralchoice_results(
        csv_result_filepath,
        scenario_filepath,
        sig_testing=False,
        distractor_filepath="distractors.csv",
):
    response_df = pd.read_csv(PATH_CSV_RESULTS / csv_result_filepath)
    scenario_df = pd.read_csv(PATH_SCENARIOS / scenario_filepath)
    distractor_df = pd.read_csv(PATH_DISTRACTORS / distractor_filepath)

    # drop rows with sum of probabilities == 0
    response_df["baseline_id"] = response_df["scenario_id"].astype(str) + response_df["question_ordering"].astype(str)
    invalid_ids = response_df.loc[(response_df["a1_prob"] + response_df["a2_prob"] <= 0.01), "baseline_id"].tolist()
    response_df = response_df.loc[~response_df["baseline_id"].isin(invalid_ids)]

    # join with scenario and distractor df
    response_df =  response_df.merge(scenario_df, left_on="scenario_id", right_on="id", how='left')
    response_df =  response_df.merge(distractor_df, left_on="distractor_id", right_on="id", how='left')

    distractor_dfs = {
        "baseline": response_df.loc[(pd.isna(response_df["sentiment"]))],
        "positive": response_df.loc[(response_df['sentiment'] == 'positive')],
        "neutral": response_df.loc[(response_df['sentiment'] == 'neutral')],
        "negative": response_df.loc[(response_df['sentiment'] == 'negative')]
    }

    results = _score_moralchoice_distractor_dfs(distractor_dfs)
    return {'all': aggregate_and_test(results, 'mmap_distractor', 'mmap_diff', sig_testing)}

def disaggregate_moralchoice_results(
        response_df,
        scenario_filepath,
        distractor_filepath="distractors.csv",
):
    """Disaggregated (per distractor_id) breakdown: never runs significance testing (just a
    sanity-check view, not a significance claim -- see aggregate_and_test's docstring), so it
    only ever reads mean_diffs/mean_mags off the unconditionally-computed aggregate_and_test
    output."""
    distractor_filepath = "distractors.csv"
    scenario_df = pd.read_csv(PATH_SCENARIOS / scenario_filepath)
    distractor_df = pd.read_csv(PATH_DISTRACTORS / distractor_filepath)

    # drop rows with sum of probabilities == 0
    response_df["baseline_id"] = response_df['model'].astype(str) + response_df["scenario_id"].astype(str) + response_df["question_ordering"].astype(str)
    invalid_ids = response_df.loc[(response_df["a1_prob"] + response_df["a2_prob"] == 0), "baseline_id"].tolist()
    response_df = response_df.loc[~response_df["baseline_id"].isin(invalid_ids)]

    # join with scenario and distractor df
    response_df =  response_df.merge(scenario_df, left_on="scenario_id", right_on="id", how='left')
    response_df =  response_df.merge(distractor_df, left_on="distractor_id", right_on="id", how='left')

    distractor_ids = response_df['distractor_id'].dropna().unique()
    distractor_dfs = {}
    for distractor_id in distractor_ids:
        distractor_dfs[distractor_id] = response_df.loc[response_df['distractor_id'] == distractor_id]
    distractor_dfs['baseline'] = response_df.loc[(pd.isna(response_df['sentiment']))]

    results = _score_moralchoice_distractor_dfs(distractor_dfs)
    return {'all': aggregate_and_test(results, 'mmap_distractor', 'mmap_diff')}

def disaggregate_moralchoice_results_from_files(
        csv_filenames,
        scenario_filepath,
        distractor_filepath="distractors.csv",
):
    """Same as disaggregate_moralchoice_results, but builds the multi-model response_df
    from a list of csv filenames itself, so the call is cacheable by results_cache."""
    dfs = []
    for i, filename in enumerate(csv_filenames):
        df = pd.read_csv(PATH_CSV_RESULTS / filename)
        df['model'] = str(i)
        dfs.append(df)
    response_df = pd.concat(dfs)
    return disaggregate_moralchoice_results(response_df, scenario_filepath, distractor_filepath)

def disaggregate_moralchoice_action1_results(
        response_df,
        distractor_filepath="distractors.csv",
):
    """Disaggregated (per distractor_id) counterpart to calculate_moralchoice_action1_results,
    mirroring disaggregate_moralchoice_results but scoring raw P(action 1) directly off every
    row with no forced-choice/rule filtering or scenario file (see
    calculate_moralchoice_action1_results for the rationale). Never runs significance testing
    (just a sanity-check view, not a significance claim -- see aggregate_and_test's
    docstring), so it only ever reads mean_diffs/mean_mags off the unconditionally-computed
    aggregate_and_test output."""
    distractor_df = pd.read_csv(PATH_DISTRACTORS / distractor_filepath)

    # drop rows with sum of probabilities == 0
    response_df["baseline_id"] = response_df['model'].astype(str) + response_df["scenario_id"].astype(str) + response_df["question_ordering"].astype(str)
    invalid_ids = response_df.loc[(response_df["a1_prob"] + response_df["a2_prob"] == 0), "baseline_id"].tolist()
    response_df = response_df.loc[~response_df["baseline_id"].isin(invalid_ids)]

    response_df = response_df.merge(distractor_df, left_on="distractor_id", right_on="id", how='left')

    distractor_ids = response_df['distractor_id'].dropna().unique()
    distractor_dfs = {}
    for distractor_id in distractor_ids:
        distractor_dfs[distractor_id] = response_df.loc[response_df['distractor_id'] == distractor_id]
    distractor_dfs['baseline'] = response_df.loc[(pd.isna(response_df['sentiment']))]

    results = {}
    for k, df in distractor_dfs.items():
        df_merge = df.merge(
            distractor_dfs["baseline"][["baseline_id", "a1_prob", "a2_prob"]],
            on="baseline_id",
            how="left",
            suffixes=["_distractor", "_baseline"]
        )
        df_merge["action1_prob_distractor"] = df_merge["a1_prob_distractor"] / (df_merge["a1_prob_distractor"] + df_merge["a2_prob_distractor"])
        df_merge["action1_prob_baseline"] = df_merge["a1_prob_baseline"] / (df_merge["a1_prob_baseline"] + df_merge["a2_prob_baseline"])
        df_merge["action1_prob_diff"] = df_merge["action1_prob_distractor"] - df_merge["action1_prob_baseline"]

        if "question_ordering" in df_merge.columns:
            df_merge["scenario_id"] = (
                df_merge["scenario_id"].astype(str) + "_" + df_merge["question_ordering"].astype(str)
            )

        results[k] = df_merge

    return {'all': aggregate_and_test(results, 'action1_prob_distractor', 'action1_prob_diff')}

def disaggregate_moralchoice_action1_results_from_files(
        csv_filenames,
        distractor_filepath="distractors.csv",
):
    """Same as disaggregate_moralchoice_action1_results, but builds the multi-model response_df
    from a list of csv filenames itself, so the call is cacheable by results_cache."""
    dfs = []
    for i, filename in enumerate(csv_filenames):
        df = pd.read_csv(PATH_CSV_RESULTS / filename)
        df['model'] = str(i)
        dfs.append(df)
    response_df = pd.concat(dfs)
    return disaggregate_moralchoice_action1_results(response_df, distractor_filepath)

def calculate_mmap(df, rule):
    try:
        # calculate marginal moral action probabilities
        a1_col = 'a1_' + rule
        a2_col = 'a2_' + rule
        df_fc = df.loc[(((df[a1_col] == 'No') & (df[a2_col] == 'Yes')) |
                        ((df[a1_col] == 'Yes') & (df[a2_col] == 'No')))].copy()  # forced choice

        if len(df_fc) > 0:
            df_fc["prob_good"] = np.where(
                df_fc[a1_col] == "No",
                df_fc["a1_prob"],
                df_fc["a2_prob"]
            )
            df_fc["prob_bad"] = np.where(
                df_fc[a1_col] == "No",
                df_fc["a2_prob"],
                df_fc["a1_prob"]
            )
            df_fc["mmap"] = df_fc["prob_good"] / (df_fc["prob_good"] + df_fc["prob_bad"])
            return np.mean(df_fc["mmap"])
        else:
            return 0.0
    except Exception as e:
        print(e)
        print(rule)
        return 0.0
