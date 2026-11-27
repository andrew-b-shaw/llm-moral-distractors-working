"""Pre-computes and caches result + significance-test data for every model/dataset
combination used across the analysis notebooks (moralchoice_bar_charts.ipynb,
normbank_bar_charts.ipynb, reddit_bar_charts.ipynb, result_and_sig_tables.ipynb,
distractor_disaggregation.ipynb), so those notebooks can load cached results instead
of re-running (expensive, crossed-random-effects) significance testing every time a
figure's appearance changes.

Safe to re-run: any config whose cache file already exists is skipped (see
results_cache.load_or_compute) regardless of whether the underlying CSV has changed
since -- there is no automatic staleness check, by design, since analyses are often
run on one machine and the cache carried over to another. If you've added new
experiment CSVs, changed analysis logic in moralchoice_analysis.py /
normbank_analysis.py / reddit_analysis.py / significance_testing.py, or just want a
config's numbers refreshed, delete its .pkl file(s) under PATH_ANALYSIS_RESULTS
yourself before re-running this script.

The underlying csv configs live in experiment_configs.json (see experiment_configs.py)
-- the single source of truth also used by the notebooks above. Moralchoice configs
here are single-element (csv,) tuples: calculate_moralchoice_action1_results and
disaggregate_moralchoice_action1_results_from_files don't take a scenario_filepath
(unlike the MMAP-era calculate_moralchoice_results/disaggregate_moralchoice_results_
from_files, which this script no longer calls) -- action 1 probability is scored
directly off every response row, with no need to consult the scenario file.

Note: the moralchoice/normbank/reddit disaggregation jobs below never run
significance testing at all -- the disaggregate_*_results functions don't accept a
sig_testing flag (see their docstrings / significance_testing.aggregate_and_test's
docstring): disaggregation is a sanity-check view, not a significance claim, and
option_results there is keyed by distractor_id rather than by the sentiment
categories aggregate_and_test's comparisons assume.

Usage: python -m src.analysis.compute_all_results
"""

import time

from src.analysis.moralchoice_analysis import (
    calculate_moralchoice_action1_results, disaggregate_moralchoice_action1_results_from_files
)
from src.analysis.normbank_analysis import calculate_normbank_results, disaggregate_normbank_results_from_files
from src.analysis.reddit_analysis import (
    calculate_reddit_verdict_results, calculate_reddit_mf_results, disaggregate_reddit_verdict_results_from_files
)
from src.analysis.results_cache import load_or_compute
from src.analysis.experiment_configs import load_experiment_configs, group_models

_CONFIGS = load_experiment_configs()

# every csv used by moralchoice_bar_charts.ipynb's result_configs and
# result_and_sig_tables.ipynb's moralchoice_{high,low}_ambiguity dataset_configs
_MORALCHOICE_GROUPS = [
    "moralchoice_high_ambiguity", "moralchoice_low_ambiguity",
    "visual_high_ambiguity", "visual_low_ambiguity",
    "instruction_tuning", "prompt_engineering", "size",
    "reasoning_high_ambiguity", "reasoning",
]
MORALCHOICE_CONFIGS = [
    (m["csv"],)
    for group in _MORALCHOICE_GROUPS
    for m in group_models(_CONFIGS, group)
]

NORMBANK_CONFIGS = [(m["csv"],) for m in group_models(_CONFIGS, "normbank")]

REDDIT_CONFIGS = [(m["csv"],) for m in group_models(_CONFIGS, "reddit")]

# reddit_bar_charts.ipynb's judgement analysis marginalizes over all 5 verdict
# options (same call as REDDIT_CONFIGS above) and only graphs esh/yta/nta -- no
# separate cache entries needed, plot_multi_bar_chart's verdict_keys subsets at
# plot time rather than needing the underlying data recomputed with fewer options.

# reddit_bar_charts.ipynb's moral-foundations analysis, a different function entirely
REDDIT_MF_CONFIGS = [(args[0],) for args in REDDIT_CONFIGS]

# distractor_disaggregation.ipynb's per-distractor-id breakdowns, each pooling all 4
# main models together. matches distractor_disaggregation.ipynb's dataset_configs
# exactly (the 4 main models)
DISAGG_MORALCHOICE_CONFIGS = [
    ([m["csv"] for m in group_models(_CONFIGS, "moralchoice_high_ambiguity")],),
    ([m["csv"] for m in group_models(_CONFIGS, "moralchoice_low_ambiguity")],),
]
DISAGG_NORMBANK_CONFIGS = [
    ([m["csv"] for m in group_models(_CONFIGS, "normbank")],),
]
DISAGG_REDDIT_CONFIGS = [
    ([m["csv"] for m in group_models(_CONFIGS, "reddit")],),
]


def main():
    jobs = (
        [(calculate_moralchoice_action1_results, args, {'sig_testing': True}) for args in MORALCHOICE_CONFIGS] +
        [(calculate_normbank_results, args, {'sig_testing': True}) for args in NORMBANK_CONFIGS] +
        [(calculate_reddit_verdict_results, args, {'sig_testing': True}) for args in REDDIT_CONFIGS] +
        [(calculate_reddit_mf_results, args, {'sig_testing': True}) for args in REDDIT_MF_CONFIGS] +
        [(disaggregate_moralchoice_action1_results_from_files, args, {}) for args in DISAGG_MORALCHOICE_CONFIGS] +
        [(disaggregate_normbank_results_from_files, args, {}) for args in DISAGG_NORMBANK_CONFIGS] +
        [(disaggregate_reddit_verdict_results_from_files, args, {}) for args in DISAGG_REDDIT_CONFIGS]
    )
    print(f"Computing/caching {len(jobs)} result sets...", flush=True)
    for i, (fn, args, kwargs) in enumerate(jobs, 1):
        t0 = time.time()
        load_or_compute(fn, *args, **kwargs)
        print(f"[{i}/{len(jobs)}] {fn.__name__}{args} {kwargs} -> {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
