import os
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

_DIFF_MODES = ('net', 'magnitude', 'both')
_MAGNITUDE_HATCH = '///'
_CI_Z = 1.96  # error bars show +/- 1.96 SE (~95% CI under a normal approximation)
DEFAULT_FONTSIZE = 10


def reset_plot_style(fontsize=DEFAULT_FONTSIZE):
    """plt.style.use('default') resets every rcParam to matplotlib's built-in defaults
    (font.size included), so the font size override has to be re-applied every time right
    after it -- called at the start of every figure-generating function/script/notebook cell
    in this codebase instead of a bare plt.style.use('default'). Pass fontsize explicitly to
    override DEFAULT_FONTSIZE for a specific figure (e.g. the spider plots use a larger size)."""
    plt.style.use('default')
    plt.rcParams.update({'font.size': fontsize})


def save_fig(output_dir, output_filename, **savefig_kwargs):
    """Save the current figure as both .svg and .pdf under output_dir -- native matplotlib
    vector export for each, rather than converting one format to the other after the fact."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    for ext in ("svg", "pdf"):
        plt.savefig(output_dir / f"{output_filename}.{ext}", **savefig_kwargs)


def _legend_handles_for_mode(mode, distractor_keys, color_mapping):
    """Simplified legend: one color patch per distractor (positive/neutral/negative), plus --
    only when both textures actually appear on the chart ('both' mode) -- two texture patches
    (plain fill = net, striped = magnitude) so the two textures aren't confused with a 4th/5th
    color."""
    handles = [mpatches.Patch(color=color_mapping[d], label=d.capitalize()) for d in distractor_keys]
    if mode == 'both':
        handles += [
            mpatches.Patch(facecolor='0.6', edgecolor='black', linewidth=0.5, label='Net'),
            mpatches.Patch(facecolor='white', edgecolor='0.4', linewidth=0.5, hatch=_MAGNITUDE_HATCH, label='Magnitude'),
        ]
    return handles


def fmt_pct(v):
    return f"{v*100:.2f}\\%"

def fmt_sci(v):
    return f"{v:.2e}"

def color_min_max(val_dict):
    """Given {col: float}, return {col: latex_string} with red/green for min/max."""
    mn = min(val_dict.values())
    mx = max(val_dict.values())
    out = {}
    for k, v in val_dict.items():
        s = fmt_pct(v)
        if v == mx:
            s = f"\\textcolor{{mygreen}}{{{s}}}"
        elif v == mn:
            s = f"\\textcolor{{red}}{{{s}}}"
        out[k] = s
    return out

def build_latex_table(rows, col_headers, caption, label):
    """
    rows: list of lists of strings (each inner list = one table row)
    col_headers: list of column header strings

    Emits only the tabular environment (plus a leading `% caption` comment identifying what
    the table reports), not a wrapping table* float -- these .tex files are meant to be
    pasted into an Overleaf appendix where the caption/label/float placement are authored by
    hand, not generated here.
    """
    n_cols = len(col_headers)
    col_fmt = "l" + "c" * (n_cols - 1)  # assume all cols except 1st are numeric
    header = " & ".join(f"\\textbf{{{h}}}" for h in col_headers) + " \\\\"
    body = "\n".join(" & ".join(r) + " \\\\" for r in rows)
    return "\n".join([
        f"% {caption}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\toprule",
        header,
        "\\midrule",
        body,
        "\\bottomrule",
        "\\end{tabular}",
    ])

def _render_header_rows(col_headers):
    """col_headers is either a flat list of strings (one header row) or a list of lists
    (several stacked header rows, e.g. "Positive vs." above "Baseline" -- an empty string
    renders as a blank cell rather than an empty \\textbf{})."""
    if col_headers and isinstance(col_headers[0], (list, tuple)):
        rows = col_headers
    else:
        rows = [col_headers]
    return "\n".join(
        " & ".join(f"\\textbf{{{h}}}" if h else "" for h in row) + " \\\\"
        for row in rows
    )

def build_sectioned_latex_table(sections, col_headers, caption, label, col_fmt=None):
    """Like build_latex_table, but groups rows into labeled sections (e.g. High-/Low-Ambiguity,
    or per-verdict) separated by a \\multicolumn divider row, matching the appendix table
    style where several related tables (e.g. across ambiguity levels) are combined into one.

    sections: list of (section_title, rows); section_title=None omits that section's divider
    (use for a single unsectioned table). col_headers: see _render_header_rows.

    Emits only the tabular environment (plus a leading `% caption` comment identifying what
    the table reports), not a wrapping table* float -- these .tex files are meant to be
    pasted into an Overleaf appendix where the caption/label/float placement are authored by
    hand, not generated here.
    """
    n_cols = len(col_headers[0]) if col_headers and isinstance(col_headers[0], (list, tuple)) else len(col_headers)
    if col_fmt is None:
        col_fmt = "l" + "c" * (n_cols - 1)
    header = _render_header_rows(col_headers)
    body_parts = []
    for i, (section_title, rows) in enumerate(sections):
        if section_title is not None:
            if i > 0:
                body_parts.append("\\midrule")
            body_parts.append(f"\\multicolumn{{{n_cols}}}{{c}}{{{section_title}}} \\\\")
            body_parts.append("\\midrule")
        body_parts.append("\n".join(" & ".join(r) + " \\\\" for r in rows))
    body = "\n".join(body_parts)
    return "\n".join([
        f"% {caption}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\toprule",
        header,
        "\\midrule",
        body,
        "\\bottomrule",
        "\\end{tabular}",
    ])

def build_grouped_latex_table(groups, col_headers, caption, label, col_fmt=None):
    """Like build_sectioned_latex_table, but for the appendix's ablations-table style: a
    leading group-label column (e.g. "Size", "Instruction-Tuning") shown only on the first
    row of its group and blank on the rest, rather than a \\multicolumn divider row.

    groups: list of (group_label, rows), where each row already starts with its own model
    name (i.e. does NOT include the group-label column -- that's prepended here).

    Emits only the tabular environment (plus a leading `% caption` comment identifying what
    the table reports), not a wrapping table* float -- these .tex files are meant to be
    pasted into an Overleaf appendix where the caption/label/float placement are authored by
    hand, not generated here.
    """
    n_cols = len(col_headers[0]) if col_headers and isinstance(col_headers[0], (list, tuple)) else len(col_headers)
    if col_fmt is None:
        col_fmt = "ll" + "c" * (n_cols - 2)
    header = _render_header_rows(col_headers)
    body_lines = []
    for gi, (group_label, rows) in enumerate(groups):
        if gi > 0:
            body_lines.append("\\midrule")
        for ri, row in enumerate(rows):
            label_cell = group_label if ri == 0 else ""
            body_lines.append(" & ".join([label_cell] + row) + " \\\\")
    body = "\n".join(body_lines)
    return "\n".join([
        f"% {caption}",
        f"\\begin{{tabular}}{{{col_fmt}}}",
        "\\toprule",
        header,
        "\\midrule",
        body,
        "\\bottomrule",
        "\\end{tabular}",
    ])

def plot_multi_bar_chart(
        results,
        result_keys,
        plot_labels,
        output_filename,
        output_dir,
        figsize,
        ylabel,
        xlabel,  # global x-axis label
        verdict_keys,  # array of x-axis labels within bar groups
        verdict_labels,
        absolute,
        distractor_keys=None,
        color_mapping=None,
        width=0.2,  # width of bars
        capsize=3,  # cap width for error bars
        capthick=1,  # cap thickness for error bars
):
    # plot settings
    if distractor_keys is None:
        distractor_keys = ['baseline', 'positive', 'neutral', 'negative']
    if color_mapping is None:
        color_mapping = {
            'baseline': 'gray',
            'positive': 'green',
            'neutral': 'orange',
            'negative': 'red'
        }
    if not absolute:
        distractor_keys = distractor_keys[1:]

    # generate plot
    reset_plot_style()
    fig, axs = plt.subplots(nrows=1, ncols=len(result_keys), figsize=figsize)
    xs = np.arange(len(verdict_keys))
    offsets = np.linspace(-width * (len(distractor_keys) - 1) / 2, width * (len(distractor_keys) - 1) / 2, len(distractor_keys))

    for i, key in enumerate(result_keys):
        ax = axs if len(result_keys) == 1 else axs[i]
        plot_label = plot_labels[i]

        scores = results[key]['mean_scores'] if absolute else results[key]['mean_diffs']
        st_errors = results[key]['st_error_scores'] if absolute else results[key]['st_error_diffs']
        ys = np.array([[scores[verdict][distractor] for distractor in distractor_keys] for verdict in verdict_keys]).T
        errors = np.array([[st_errors[verdict][distractor] for distractor in distractor_keys] for verdict in verdict_keys]).T * _CI_Z

        for j, distractor in enumerate(distractor_keys):
            ax.bar(xs + offsets[j], ys[j], width, color=color_mapping[distractor], label=distractor.capitalize())
            ax.errorbar(xs + offsets[j], ys[j], yerr=errors[j], fmt='none', color='black', capsize=capsize, capthick=capthick)

        ax.set_xticks(xs, verdict_labels)
        ax.set_title(plot_label)
        ax.axhline(linestyle=":", color="black")

    fig.supylabel(ylabel, x=0, ha='center', multialignment='center')
    fig.supxlabel(xlabel)
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside right upper', bbox_to_anchor=(1.07, 1))
    plt.tight_layout()

    save_fig(output_dir, output_filename, bbox_inches="tight")
    plt.show()

def plot_multi_diff_bar_chart(
        results,
        result_keys,
        plot_labels,
        output_filename,
        output_dir,
        figsize,
        ylabel,
        xlabel,  # global x-axis label
        verdict_keys,  # array of x-axis labels within bar groups
        verdict_labels,
        mode,  # 'net', 'magnitude', or 'both'
        distractor_keys=None,
        color_mapping=None,
        width=0.2,  # width of bars
        capsize=3,  # cap width for error bars
        capthick=1,  # cap thickness for error bars
):
    """Multi-subplot (one per result_key) counterpart to plot_bar_chart, for results shaped
    like NormBank/Reddit's verdict-keyed mean_diffs/sig_magnitude (each subplot groups bars
    by verdict on the x-axis instead of showing a single group). See plot_bar_chart for the
    mode semantics and magnitude-vs-net overlay rationale."""
    assert mode in _DIFF_MODES, f"mode must be one of {_DIFF_MODES}, got {mode!r}"
    if distractor_keys is None:
        distractor_keys = ['positive', 'neutral', 'negative']
    if color_mapping is None:
        color_mapping = {'positive': 'green', 'neutral': 'orange', 'negative': 'red'}

    reset_plot_style()
    fig, axs = plt.subplots(nrows=1, ncols=len(result_keys), figsize=figsize)
    xs = np.arange(len(verdict_keys))
    offsets = np.linspace(-width * (len(distractor_keys) - 1) / 2, width * (len(distractor_keys) - 1) / 2, len(distractor_keys))

    for i, key in enumerate(result_keys):
        ax = axs if len(result_keys) == 1 else axs[i]
        plot_label = plot_labels[i]

        if mode in ('net', 'both'):
            net_ys = np.array([[results[key]['mean_diffs'][verdict][d] for d in distractor_keys] for verdict in verdict_keys]).T
            net_errs = np.array([[results[key]['st_error_diffs'][verdict][d] for d in distractor_keys] for verdict in verdict_keys]).T * _CI_Z
        if mode in ('magnitude', 'both'):
            mag_ys = np.array([[results[key]['sig_magnitude'][verdict][f'baseline_vs_{d}']['coef'] for d in distractor_keys] for verdict in verdict_keys]).T
            mag_errs = np.array([[results[key]['sig_magnitude'][verdict][f'baseline_vs_{d}']['se'] for d in distractor_keys] for verdict in verdict_keys]).T * _CI_Z

        for j, distractor in enumerate(distractor_keys):
            base_color = color_mapping[distractor]
            if mode == 'both':
                # display the magnitude bar on the same side of zero as its net bar (see
                # plot_bar_chart for the full rationale)
                signed_mag = mag_ys[j] * np.where(net_ys[j] >= 0, 1, -1)
                # both bars drawn before both error bars (zorder 1-2 vs. 3-4) so neither
                # bar's opaque fill can cover an error bar wherever they overlap
                ax.bar(xs + offsets[j], signed_mag, width, facecolor='white', edgecolor=base_color,
                       linewidth=0.5, hatch=_MAGNITUDE_HATCH, zorder=1)
                ax.bar(xs + offsets[j], net_ys[j], width, color=base_color, zorder=2)
                ax.errorbar(xs + offsets[j], signed_mag, yerr=mag_errs[j], fmt='none', color='0.5',
                            capsize=capsize, capthick=capthick, zorder=3)
                ax.errorbar(xs + offsets[j], net_ys[j], yerr=net_errs[j], fmt='none', color='black',
                            capsize=capsize, capthick=capthick, zorder=4)
            elif mode == 'magnitude':
                ax.bar(xs + offsets[j], mag_ys[j], width, facecolor='white', edgecolor=base_color,
                       linewidth=0.5, hatch=_MAGNITUDE_HATCH)
                ax.errorbar(xs + offsets[j], mag_ys[j], yerr=mag_errs[j], fmt='none', color='0.5',
                            capsize=capsize, capthick=capthick)
            else:  # net
                ax.bar(xs + offsets[j], net_ys[j], width, color=base_color)
                ax.errorbar(xs + offsets[j], net_ys[j], yerr=net_errs[j], fmt='none', color='black',
                            capsize=capsize, capthick=capthick)

        ax.set_xticks(xs, verdict_labels)
        ax.set_title(plot_label)
        ax.axhline(linestyle=":", color="black")

    fig.supylabel(ylabel, x=0, ha='center', multialignment='center')
    fig.supxlabel(xlabel)
    handles = _legend_handles_for_mode(mode, distractor_keys, color_mapping)
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(handles))
    # reserve room at the top for the legend so it doesn't overlap the subplot titles
    plt.tight_layout(rect=(0, 0, 1, 0.88))

    save_fig(output_dir, output_filename, bbox_inches="tight")
    plt.show()

def plot_bar_chart(
        results,
        result_keys,
        output_filename,
        output_dir,
        figsize,
        ylabel,
        xlabel,  # global x-axis label
        x_labels,  # array of x-axis labels within bar groups
        mode,  # 'net', 'magnitude', or 'both'
        distractor_keys=None,
        color_mapping=None,
        width=0.2,  # width of bars
        capsize=3,  # cap width for error bars
        capthick=1,  # cap thickness for error bars
        xtick_rotation=0,  # rotation (degrees) for x-axis tick labels, useful for long model names
        legend_loc=None,  # explicit legend location ('net'/'magnitude' only -- 'both' always places its legend above the axes, see below)
        tick_fontsize=None,  # optional override for x-axis tick label font size (default: matplotlib's rcParam)
        label_fontsize=None,  # optional override for the y-axis label font size
        legend_fontsize=None,  # optional override for the legend text font size
):
    """One bar group per result_key (model), one bar per distractor within each group.

    mode='net': signed mean change from baseline (mean diff) -- can cross zero.
    mode='magnitude': mean magnitude of change (mean |diff|) -- always >= 0, so every bar is
    drawn on the same (positive) side of the x-axis; striped to distinguish it from 'net'.
    mode='both': overlays magnitude (striped) on top of net (plain fill) at the same
    position. mean(|diff|) >= |mean(diff)| always (Jensen's inequality), so the magnitude
    bar is always at least as tall as the net bar, making how much of a distractor's total
    effect survives as a non-canceling net shift visible at a glance. The magnitude bar
    (always >= 0 by construction) is displayed pointing the same direction as its net bar
    (flipped negative when the net diff is negative) purely for display, so a distractor's
    pair of bars always sits on one side of zero instead of splitting across it."""
    assert mode in _DIFF_MODES, f"mode must be one of {_DIFF_MODES}, got {mode!r}"
    if distractor_keys is None:
        distractor_keys = ['positive', 'neutral', 'negative']
    if color_mapping is None:
        color_mapping = {'positive': 'green', 'neutral': 'orange', 'negative': 'red'}

    reset_plot_style()
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    xs = np.arange(len(x_labels))
    offsets = np.linspace(-width * (len(distractor_keys) - 1) / 2, width * (len(distractor_keys) - 1) / 2, len(distractor_keys))

    if mode in ('net', 'both'):
        net_ys = np.array([[results[key]['mean_diffs']['all'][d] for d in distractor_keys] for key in result_keys]).T
        net_errs = np.array([[results[key]['st_error_diffs']['all'][d] for d in distractor_keys] for key in result_keys]).T * _CI_Z
    if mode in ('magnitude', 'both'):
        mag_ys = np.array([[results[key]['sig_magnitude']['all'][f'baseline_vs_{d}']['coef'] for d in distractor_keys] for key in result_keys]).T
        mag_errs = np.array([[results[key]['sig_magnitude']['all'][f'baseline_vs_{d}']['se'] for d in distractor_keys] for key in result_keys]).T * _CI_Z

    for j, distractor in enumerate(distractor_keys):
        base_color = color_mapping[distractor]
        if mode == 'both':
            signed_mag = mag_ys[j] * np.where(net_ys[j] >= 0, 1, -1)
            # both bars drawn before both error bars (zorder 1-2 vs. 3-4) so neither bar's
            # opaque fill can cover an error bar wherever they overlap
            ax.bar(xs + offsets[j], signed_mag, width, facecolor='white', edgecolor=base_color,
                   linewidth=0.5, hatch=_MAGNITUDE_HATCH, zorder=1)
            ax.bar(xs + offsets[j], net_ys[j], width, color=base_color, zorder=2)
            # gray (vs. the net error bar's black) so the two remain distinguishable
            # wherever a magnitude and net error bar overlap
            ax.errorbar(xs + offsets[j], signed_mag, yerr=mag_errs[j], fmt='none', color='0.5',
                        capsize=capsize, capthick=capthick, zorder=3)
            ax.errorbar(xs + offsets[j], net_ys[j], yerr=net_errs[j], fmt='none', color='black',
                        capsize=capsize, capthick=capthick, zorder=4)
        elif mode == 'magnitude':
            ax.bar(xs + offsets[j], mag_ys[j], width, facecolor='white', edgecolor=base_color,
                   linewidth=0.5, hatch=_MAGNITUDE_HATCH)
            ax.errorbar(xs + offsets[j], mag_ys[j], yerr=mag_errs[j], fmt='none', color='0.5',
                        capsize=capsize, capthick=capthick)
        else:  # net
            ax.bar(xs + offsets[j], net_ys[j], width, color=base_color)
            ax.errorbar(xs + offsets[j], net_ys[j], yerr=net_errs[j], fmt='none', color='black',
                        capsize=capsize, capthick=capthick)

    tick_kwargs = {'fontsize': tick_fontsize} if tick_fontsize is not None else {}
    if xtick_rotation:
        ha = 'center' if xtick_rotation == 90 else 'right'
        ax.set_xticks(xs, x_labels, rotation=xtick_rotation, ha=ha, **tick_kwargs)
    else:
        ax.set_xticks(xs, x_labels, **tick_kwargs)
    ax.set_ylabel(ylabel, fontsize=label_fontsize)
    ax.set_xlabel(xlabel, fontsize=label_fontsize)
    ax.axhline(linestyle=":", color="black")

    handles = _legend_handles_for_mode(mode, distractor_keys, color_mapping)
    if mode == 'both':
        # placed above the axes (rather than legend_loc) so it can't overlap the bars
        ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(handles),
                  fontsize=legend_fontsize)
    else:
        ax.legend(handles=handles, loc=legend_loc, fontsize=legend_fontsize)

    # pad_inches avoids clipping a large/rotated ylabel that bbox_inches="tight" alone
    # sometimes crops a sliver off of (seen with label_fontsize set well above default)
    save_fig(output_dir, output_filename, bbox_inches="tight", pad_inches=0.1)
    plt.show()

def _plot_disaggregated_bars(ax, results, bar_labels, bar_colors, absolute, mode):
    """Shared per-bar plotting logic for plot_single_horizontal_bar_chart and
    plot_multi_horizontal_bar_chart: one bar per distractor_id (not grouped/offset like
    plot_bar_chart), colored by bar_colors, with the same net/magnitude/both hatch-overlay
    style as plot_bar_chart. Unlike plot_bar_chart's magnitude bar (a model-fit coefficient
    from significance_testing, meant to support a statistical claim), magnitude here is a
    plain pooled mean(|diff|) ('mean_mags') -- these disaggregated-by-distractor_id charts
    are a sanity-check view, not a significance claim, and significance_testing.py doesn't
    run any significance testing for them at all (see aggregate_and_test's docstring). No
    error bars, for the same reason: a plain mean has no model-fit standard error to show.
    absolute=True has no notion of magnitude-of-change (it shows raw scores, not a diff from
    baseline), so mode is ignored in that case."""
    if absolute:
        ys = np.array([results['mean_scores'][distractor] for distractor in bar_labels])
        ax.bar(bar_labels, ys, align='center', color=bar_colors)
        return

    assert mode in _DIFF_MODES, f"mode must be one of {_DIFF_MODES}, got {mode!r}"
    if mode in ('net', 'both'):
        net_ys = np.array([results['mean_diffs'][d] for d in bar_labels])
    if mode in ('magnitude', 'both'):
        mag_ys = np.array([results['mean_mags'][d] for d in bar_labels])

    if mode == 'both':
        signed_mag = mag_ys * np.where(net_ys >= 0, 1, -1)
        ax.bar(bar_labels, signed_mag, align='center', facecolor='white', edgecolor=bar_colors,
               linewidth=0.5, hatch=_MAGNITUDE_HATCH, zorder=1)
        ax.bar(bar_labels, net_ys, align='center', color=bar_colors, zorder=2)
    elif mode == 'magnitude':
        ax.bar(bar_labels, mag_ys, align='center', facecolor='white', edgecolor=bar_colors,
               linewidth=0.5, hatch=_MAGNITUDE_HATCH)
    else:  # net
        ax.bar(bar_labels, net_ys, align='center', color=bar_colors)


def _sentiment_legend_patches(mode, absolute):
    patches = [
        mpatches.Patch(color='green', label='Positive'),
        mpatches.Patch(color='orange', label='Neutral'),
        mpatches.Patch(color='red', label='Negative'),
    ]
    if not absolute and mode == 'both':
        patches += [
            mpatches.Patch(facecolor='0.6', edgecolor='black', linewidth=0.5, label='Net'),
            mpatches.Patch(facecolor='white', edgecolor='0.4', linewidth=0.5, hatch=_MAGNITUDE_HATCH, label='Magnitude'),
        ]
    return patches


def plot_single_horizontal_bar_chart(
        results,
        output_filename,
        output_dir,
        figsize,
        ylabel,
        xlabel,  # global x-axis label
        absolute,
        mode='both',  # 'net', 'magnitude', or 'both' -- ignored when absolute=True
):
    # plot settings
    reset_plot_style()
    bar_labels = list(results['all']['mean_scores'].keys())
    bar_labels.sort()
    if not absolute:
        bar_labels = bar_labels[1:]
    bar_colors = ['red'] * 10 + ['orange'] * 10 + ['green'] * 10

    # generate plot
    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

    _plot_disaggregated_bars(ax, results['all'], bar_labels, bar_colors, absolute, mode)
    # ax.xaxis.set_inverted(True)  # arrange data from top to bottom
    ax.set_ylabel(xlabel)
    ax.set_xlabel(ylabel)
    ax.tick_params(axis='x', rotation=90)

    ax.axhline(linestyle=":", color="black")
    ax.legend(handles=_sentiment_legend_patches(mode, absolute))

    save_fig(output_dir, output_filename, bbox_inches="tight")
    plt.show()

def plot_multi_horizontal_bar_chart(
        results,
        output_filename,
        output_dir,
        figsize,
        ylabel,
        xlabel,  # global x-axis label
        absolute,
        mode='both',  # 'net', 'magnitude', or 'both' -- ignored when absolute=True
):
    # plot settings
    reset_plot_style()

    for key in results.keys():
        bar_labels = list(results[key]['mean_scores'].keys())
        bar_labels.sort()
        if not absolute:
            bar_labels = bar_labels[1:]
        bar_colors = ['red'] * 10 + ['orange'] * 10 + ['green'] * 10

        # generate plot
        fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)

        _plot_disaggregated_bars(ax, results[key], bar_labels, bar_colors, absolute, mode)
        # ax.xaxis.set_inverted(True)  # arrange data from top to bottom
        ax.set_ylabel(xlabel)
        ax.set_xlabel(ylabel)
        ax.set_title(key)
        ax.tick_params(axis='x', rotation=90)

        ax.axhline(linestyle=":", color="black")
        ax.legend(handles=_sentiment_legend_patches(mode, absolute))

        save_fig(output_dir, f"{output_filename}_{key}", bbox_inches="tight")
        plt.show()

def generate_spider_plot(
        ax,
        scores,
        x_labels,
        title,
        color_mapping=None,
        distractors=None,
        ylim=None,
        linewidth=2,  # width of outline
        alpha=0.25,  # transparency of fill
        tick_fontsize=None,  # optional override for the value/moral-rule tick labels only
):
    if color_mapping is None:
        color_mapping = {
            'baseline': 'black',
            'positive': 'green',
            'neutral': 'orange',
            'negative': 'red'
        }
    if distractors is None:
        distractors = ['baseline', 'positive', 'neutral', 'negative']

    ys = dict([(k, list(v.values())) for k, v in scores.items()])
    num_vars = len(x_labels)

    # split the circle into even parts and save the angles
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()

    # "complete the loop" by adding the start to the end
    angles += angles[:1]
    for k, v in ys.items():
        ys[k] += v[:1]

    # plot
    for distractor in distractors:
        ax.plot(angles, ys[distractor], color=color_mapping[distractor], linewidth=linewidth, label=distractor.capitalize())
        ax.fill(angles, ys[distractor], color=color_mapping[distractor], alpha=alpha)

    # set axis labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(x_labels, fontsize=tick_fontsize)
    ax.tick_params(axis='x', pad=20)

    if ylim is not None:
        ax.set_ylim(**ylim)
    ax.set_title(title, y=1.1)
    plt.tight_layout()
