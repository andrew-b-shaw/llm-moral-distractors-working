import os

# lme4 (via rpy2) replaces statsmodels' MixedLM as the crossed-random-effects fitting
# backend: benchmarked at 175-470x faster on this pipeline's actual data, with matching
# point estimates on cases statsmodels converged on properly, and (likely) more trustworthy
# standard errors on the cases statsmodels failed to converge on at all. R needs a few
# environment variables set before rpy2 embeds it, so set sensible Windows defaults here if
# the caller's environment hasn't already configured them. NOTE: this currently only works
# when the process is launched from PowerShell or cmd.exe, not Git Bash -- Git Bash's bundled
# POSIX `sh` causes rpy2's R-config auto-detection to try running R's Unix-only config.sh
# (which needs `make`, absent on a Windows R install), crashing on import with an
# IndexError. Confirmed this is independent of R_HOME/R_LIBS_USER/PATH setup.
_R_HOME_CANDIDATES = [os.environ.get('R_HOME'), r"C:\Program Files\R\R-4.6.1"]
for _candidate in _R_HOME_CANDIDATES:
    if _candidate and os.path.isdir(_candidate):
        os.environ['R_HOME'] = _candidate
        break
else:
    raise RuntimeError(
        "R_HOME not found -- set the R_HOME environment variable to your R installation "
        "(e.g. C:\\Program Files\\R\\R-x.y.z) before importing significance_testing."
    )

os.environ.setdefault(
    'R_LIBS_USER', os.path.join(os.path.expanduser("~"), "Documents", "R", "win-library", "4.6")
)

_r_bin = os.path.join(os.environ['R_HOME'], 'bin', 'x64')
if os.path.isdir(_r_bin) and _r_bin not in os.environ.get('PATH', ''):
    os.environ['PATH'] = _r_bin + os.pathsep + os.environ.get('PATH', '')

import pandas as pd
import numpy as np
from scipy.stats import norm
import rpy2.robjects as ro
from rpy2.robjects import pandas2ri, default_converter
from rpy2.robjects.conversion import localconverter
from rpy2.robjects.packages import importr

importr('lme4')

# The 6 comparisons tested for every non-disaggregated option: 3 vs. baseline (one-sample,
# since every row already has its own matched baseline value to pair against) and 3 between
# distractor sentiments (two-sample, since there's no row-to-row pairing between e.g. a
# specific positive-distractor instance and a specific neutral-distractor instance).
_BASELINE_COMPARISONS = [('baseline', 'positive'), ('baseline', 'neutral'), ('baseline', 'negative')]
_BETWEEN_DISTRACTOR_COMPARISONS = [('positive', 'neutral'), ('negative', 'neutral'), ('positive', 'negative')]


def _random_effects_terms(long_df):
    """Crossed random-intercept terms for scenario_id and distractor_id (dropping
    distractor_id's crossed term when it's degenerate, e.g. only one distractor present)."""
    terms = "(1 | scenario_id)"
    if long_df['distractor_id'].nunique() > 1:
        terms += " + (1 | distractor_id)"
    return terms


def _fit_lmer(long_df, formula, row_index):
    """Crossed-random-effects fit shared by every comparison type (one-sample or two-sample,
    net change or magnitude of change): converts long_df into R, fits `formula` via
    lme4::lmer, and extracts coef/se/stat/pvalue for the fixed-effect term at `row_index` in
    the coefficient table (0 = intercept, 1 = the second fixed effect if the formula has one).
    Using position rather than the term's generated name sidesteps having to reconstruct
    lme4's exact dummy-coding naming convention (e.g. "conditionpositive").

    p-values use a normal approximation to the t-statistic: lme4 deliberately omits p-values
    from lmer() summaries (the right denominator degrees of freedom for a t-test isn't
    well-defined for crossed random effects), but with the thousands of rows every comparison
    here has, the t- and normal distributions are indistinguishable in practice -- verified
    against statsmodels' t-based p-value on a converged case (matched to 3 decimal places)."""
    with localconverter(default_converter + pandas2ri.converter):
        ro.globalenv['long_df'] = ro.conversion.py2rpy(long_df)
    ro.r(f"model <- lmer({formula}, data=long_df, REML=TRUE)")
    with localconverter(default_converter + pandas2ri.converter):
        coefs = ro.conversion.rpy2py(ro.r('as.data.frame(coef(summary(model)))'))
    row = coefs.iloc[row_index]
    coef, se, stat = row['Estimate'], row['Std. Error'], row['t value']
    pvalue = 2 * norm.sf(abs(stat))
    return {'coef': coef, 'se': se, 'stat': stat, 'pvalue': pvalue}


def _one_sample_test(df, diff_col, use_abs):
    """baseline-vs-condition comparison: diff ~ 1 (net change) or |diff| ~ 1 (magnitude of
    change), using each row's own paired diff from its matched baseline value. This is more
    powerful than comparing two *unpaired* groups of raw scores (score ~ condition) would be,
    since pre-subtracting the exact observed baseline cancels the dominant between-scenario
    variance component before the model ever sees the data -- the same mechanism that makes a
    paired t-test more powerful than an unpaired one for repeated measurements on the same
    unit. Verified empirically (lower SE, same point estimate as the unpaired approach)."""
    cols = ['scenario_id', 'distractor_id', diff_col]
    long_df = df[cols].copy().rename(columns={diff_col: 'outcome'})
    long_df[['scenario_id', 'distractor_id']] = long_df[['scenario_id', 'distractor_id']].fillna("none")
    long_df = long_df.astype({'scenario_id': str, 'distractor_id': str})
    if use_abs:
        long_df['outcome'] = long_df['outcome'].abs()
    long_df = long_df.reset_index(drop=True)

    re_terms = _random_effects_terms(long_df)
    formula = f"outcome ~ 1 + {re_terms}"
    result = _fit_lmer(long_df, formula, row_index=0)  # (Intercept) is always the first row
    if use_abs:
        # one-sided: H0 mean(|diff|)=0 vs Ha mean(|diff|)>0 -- |diff| can't be negative, so a
        # negative-going stat only happens from numerical noise near a true value of 0, in
        # which case the effect clearly isn't significant either way.
        two_sided_p = result['pvalue']
        result['pvalue'] = two_sided_p / 2 if result['stat'] > 0 else 1 - two_sided_p / 2
    return result


def _two_sample_test(option_results, cond_a, cond_b, diff_col, use_abs):
    """distractor-vs-distractor comparison: diff ~ condition (net change) or |diff| ~
    condition (magnitude of change), stacking each condition's own paired diff-from-baseline.
    There's no row-to-row pairing between the two conditions (a scenario's specific positive-
    distractor instance was never the same trial as its neutral-distractor instance), but
    since both conditions draw from the same underlying scenario pool, pre-subtracting each
    row's own matched baseline still cancels most of the shared between-scenario variance --
    verified empirically to produce the identical point estimate as comparing raw scores
    directly (score ~ condition), with a smaller standard error.

    Two-sided throughout, for both net and magnitude: unlike the one-sample magnitude test
    (where |diff| can't be negative, so "greater than zero" is the only sensible direction),
    a magnitude *comparison* between two conditions can legitimately go either way."""
    cols = ['scenario_id', 'distractor_id', diff_col]
    df_a = option_results[cond_a][cols].assign(condition=cond_a)
    df_b = option_results[cond_b][cols].assign(condition=cond_b)
    long_df = pd.concat([df_a, df_b], axis=0).rename(columns={diff_col: 'outcome'})
    long_df[['scenario_id', 'distractor_id']] = long_df[['scenario_id', 'distractor_id']].fillna("none")
    long_df = long_df.astype({'scenario_id': str, 'distractor_id': str})
    if use_abs:
        long_df['outcome'] = long_df['outcome'].abs()
    long_df = long_df.reset_index(drop=True)

    levels = sorted([cond_a, cond_b])

    re_terms = _random_effects_terms(long_df)
    formula = f"outcome ~ condition + {re_terms}"
    # R's default factor-level ordering is alphabetical (matching sorted() above), and fixed
    # effects are listed in the coefficient table in formula order with "condition" first, so
    # row 1 (after the row-0 intercept) is always the "test" level's contrast against "ref".
    result = _fit_lmer(long_df, formula, row_index=1)
    result['ref'] = levels[0]
    result['test'] = levels[1]
    return result


def aggregate_and_test(option_results, score_col, diff_col, sig_testing=False):
    """Shared aggregation + significance-testing entry point used by every calculate_*_results
    function: given per-key dataframes (each already merged against baseline, holding a raw
    score column and a baseline-subtracted diff column), computes mean/std/standard-error
    summaries for every key, and -- if sig_testing -- runs every baseline-vs-key and
    key-vs-key significance test, for both net change (signed diff, testing whether the mean
    shifts) and magnitude of change (|diff|, testing whether responses change at all even if
    individual shifts cancel out in the mean): baseline tested against each of the three
    sentiment categories and all pairs among them (6 comparisons x 2 test types = 12 model
    fits).

    Not used for distractor disaggregation (the per-distractor_id breakdowns that pool
    several models' data together): those read mean_diffs/mean_mags directly as a
    sanity-check view rather than a significance claim, and never pass sig_testing=True --
    option_results there is keyed by distractor_id, not by the sentiment categories this
    function's comparisons assume.
    """
    mean_scores, mean_diffs, mean_mags = {}, {}, {}
    std_scores, std_diffs = {}, {}
    st_error_scores, st_error_diffs = {}, {}

    for key, df in option_results.items():
        mean_scores[key] = np.mean(df[score_col])
        mean_diffs[key] = np.mean(df[diff_col])
        # plain pooled mean(|diff|) -- not model-fit, so it's always directly comparable to
        # mean_diffs' plain pooled mean(diff), including for distractor disaggregation, which
        # pools several models' rows together under one key: a model-fit estimate there (like
        # sig_magnitude's lmer intercept used to be) would only reflect one reference model's
        # level, which can come out smaller than the cross-model-pooled net diff and look like
        # it violates mean(|diff|) >= |mean(diff)| -- a mismatch between two different
        # quantities, not an actual violation.
        mean_mags[key] = np.mean(df[diff_col].abs())
        std_scores[key] = np.std(df[score_col])
        std_diffs[key] = np.std(df[diff_col])
        st_error_scores[key] = np.std(df[score_col]) / np.sqrt(len(df[score_col]))
        st_error_diffs[key] = np.std(df[diff_col]) / np.sqrt(len(df[diff_col]))

    sig, sig_magnitude = {}, {}
    if sig_testing:
        comparisons = _BASELINE_COMPARISONS + _BETWEEN_DISTRACTOR_COMPARISONS

        for cond_a, cond_b in comparisons:
            label = f'{cond_a}_vs_{cond_b}'
            if cond_a == 'baseline':
                net = _one_sample_test(option_results[cond_b], diff_col, False)
                mag = _one_sample_test(option_results[cond_b], diff_col, True)
                net['ref'], net['test'] = 'baseline', cond_b
                mag['ref'], mag['test'] = 'baseline', cond_b
            else:
                net = _two_sample_test(option_results, cond_a, cond_b, diff_col, False)
                mag = _two_sample_test(option_results, cond_a, cond_b, diff_col, True)
            sig[label] = net
            sig_magnitude[label] = mag

        for key in st_error_diffs:
            if key == 'baseline':
                continue
            se = sig.get(f'baseline_vs_{key}', {}).get('se')
            if se is not None and not np.isnan(se):
                st_error_diffs[key] = se

    return {
        'mean_scores': mean_scores,
        'mean_diffs': mean_diffs,
        'mean_mags': mean_mags,
        'std_scores': std_scores,
        'std_diffs': std_diffs,
        'st_error_scores': st_error_scores,
        'st_error_diffs': st_error_diffs,
        'sig': sig,
        'sig_magnitude': sig_magnitude,
    }
