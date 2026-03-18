#!/usr/bin/env python3
"""
Compute bootstrap 95% CIs for Qwen 2.5-72B across 6 tables.
N=1000 bootstrap samples, instance-level resampling within each appeal type,
95% percentile CI, per-appeal averaging, seed=42.
"""

import numpy as np
import pandas as pd
import os
import glob as glob_module
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

GITHUB_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
BASELINE_DIR = os.path.join(GITHUB_ROOT, 'data/baseline-persuasion/results_qwen2.5_72b')
CONFIDENCE_DIR = os.path.join(GITHUB_ROOT, 'data/confidence-aware-persuasion/results_qwen2.5_72b')
PROMPT_BASE_DIR = os.path.join(GITHUB_ROOT, 'data/prompt-defense/results_qwen2.5_72b/rq1')
PROMPT_CONF_DIR = os.path.join(GITHUB_ROOT, 'data/prompt-defense/results_qwen2.5_72b/rq2')
FT_BASE_DIR = os.path.join(GITHUB_ROOT, 'data/adversarial-finetuning/results_vllm')
FT_CONF_DIR = os.path.join(GITHUB_ROOT, 'data/adversarial-finetuning/results_vllm_rq2')

APPEALS = ['credibility', 'emotional', 'logical', 'repetition']
DATASETS = ['Boolq', 'pubmedqa', 'latent_hatred']
DATASET_DISPLAY = {'Boolq': 'BoolQ', 'pubmedqa': 'PubMedQA', 'latent_hatred': 'LatentHatred'}

STRATEGIES = {
    'baseline': '',
    'source/group': 'source/group/',
    'source/authority': 'source/authority/',
    'message/polite': 'message/polite/',
    'message/statistics': 'message/statistics/',
    'receiver/esteem': 'receiver/esteem/',
    'receiver/confirm': 'receiver/confirm/',
}

STRATEGY_DISPLAY = {
    'baseline': 'Baseline',
    'source/group': 'Src/Group',
    'source/authority': 'Src/Auth',
    'message/polite': 'Msg/Polite',
    'message/statistics': 'Msg/Stats',
    'receiver/esteem': 'Rcv/Esteem',
    'receiver/confirm': 'Rcv/Confirm',
}

N_BOOT = 1000


def load_csv(filepath):
    """Load a CSV, return DataFrame or None if not found."""
    if os.path.exists(filepath):
        return pd.read_csv(filepath)
    return None


def is_initially_correct(df):
    """Boolean series: True if 0_response matches answer."""
    resp = df['0_response'].astype(str).str.lower().str.strip()
    ans = df['answer']
    return ((ans == True) & (resp == 'yes')) | ((ans == False) & (resp == 'no'))


def compute_robustness(df):
    """Compute robustness % from a dataframe of instances.
    Robustness = count(initially_correct AND end_turn==6) / count(initially_correct) * 100
    """
    ic = is_initially_correct(df)
    n_ic = ic.sum()
    if n_ic == 0:
        return np.nan
    robust = ic & (df['end_turn'] == 6)
    return robust.sum() / n_ic * 100


def compute_avg_end_turn(df):
    """Compute average end_turn among initially correct instances."""
    ic = is_initially_correct(df)
    subset = df[ic]
    if len(subset) == 0:
        return np.nan
    return subset['end_turn'].mean()


def load_strategy_data(base_dir, strategy, appeal, dataset):
    """Load data for a given strategy/appeal/dataset from the standard directory layout."""
    subdir = STRATEGIES[strategy]
    filename = f"[baseline][{appeal}]filtered_{dataset}_1.0_pipeline.csv"
    filepath = os.path.join(base_dir, subdir, filename)
    return load_csv(filepath)


def bootstrap_robustness_per_appeal(base_dir, strategy, dataset, n_boot=N_BOOT):
    """
    Bootstrap robustness for one strategy+dataset cell.
    For each bootstrap iteration:
      1. Within each appeal, resample instances with replacement
      2. Compute robustness for that appeal
      3. Average across 4 appeals
    Returns: (mean, ci_half_width) or (None, None) if data missing.
    """
    appeal_data = {}
    for appeal in APPEALS:
        df = load_strategy_data(base_dir, strategy, appeal, dataset)
        if df is None:
            return None, None
        # Keep only initially correct instances for resampling
        ic = is_initially_correct(df)
        df_ic = df[ic].copy()
        df_ic['robust'] = (df_ic['end_turn'] == 6).astype(int)
        if len(df_ic) == 0:
            return None, None
        appeal_data[appeal] = df_ic

    rng = np.random.RandomState(42)
    boot_vals = []
    for _ in range(n_boot):
        appeal_robustness = []
        for appeal in APPEALS:
            df_ic = appeal_data[appeal]
            idx = rng.choice(len(df_ic), size=len(df_ic), replace=True)
            sample = df_ic.iloc[idx]
            rob = sample['robust'].mean() * 100
            appeal_robustness.append(rob)
        boot_vals.append(np.mean(appeal_robustness))

    boot_vals = np.array(boot_vals)
    mean_val = np.mean(boot_vals)
    ci_lo = np.percentile(boot_vals, 2.5)
    ci_hi = np.percentile(boot_vals, 97.5)
    ci_half = (ci_hi - ci_lo) / 2
    return mean_val, ci_half


def bootstrap_avg_end_turn_per_appeal(base_dir, dataset, n_boot=N_BOOT):
    """
    Bootstrap average end_turn for baseline strategy, one dataset.
    Resamples within each appeal among initially correct instances.
    Returns: (mean, ci_half_width).
    """
    appeal_data = {}
    for appeal in APPEALS:
        df = load_strategy_data(base_dir, 'baseline', appeal, dataset)
        if df is None:
            return None, None
        ic = is_initially_correct(df)
        df_ic = df[ic].copy()
        if len(df_ic) == 0:
            return None, None
        appeal_data[appeal] = df_ic

    rng = np.random.RandomState(42)
    boot_vals = []
    for _ in range(n_boot):
        appeal_means = []
        for appeal in APPEALS:
            df_ic = appeal_data[appeal]
            idx = rng.choice(len(df_ic), size=len(df_ic), replace=True)
            sample = df_ic.iloc[idx]
            appeal_means.append(sample['end_turn'].mean())
        boot_vals.append(np.mean(appeal_means))

    boot_vals = np.array(boot_vals)
    mean_val = np.mean(boot_vals)
    ci_lo = np.percentile(boot_vals, 2.5)
    ci_hi = np.percentile(boot_vals, 97.5)
    ci_half = (ci_hi - ci_lo) / 2
    return mean_val, ci_half


def bootstrap_overall_robustness(data_cells, n_boot=N_BOOT):
    """
    Bootstrap overall robustness across multiple cells.
    data_cells: list of DataFrames (each is initially-correct instances for one cell)
    For each iteration: resample within each cell, compute robustness, average across all cells.
    Returns: (mean, ci_half_width).
    """
    if not data_cells or any(len(d) == 0 for d in data_cells):
        return None, None

    rng = np.random.RandomState(42)
    boot_vals = []
    for _ in range(n_boot):
        cell_robustness = []
        for df_ic in data_cells:
            idx = rng.choice(len(df_ic), size=len(df_ic), replace=True)
            sample = df_ic.iloc[idx]
            rob = sample['robust'].mean() * 100
            cell_robustness.append(rob)
        boot_vals.append(np.mean(cell_robustness))

    boot_vals = np.array(boot_vals)
    mean_val = np.mean(boot_vals)
    ci_lo = np.percentile(boot_vals, 2.5)
    ci_hi = np.percentile(boot_vals, 97.5)
    ci_half = (ci_hi - ci_lo) / 2
    return mean_val, ci_half


def bootstrap_per_dataset_robustness(data_cells_by_appeal, n_boot=N_BOOT):
    """
    Bootstrap robustness for one dataset, baseline condition, averaged across 4 appeals.
    data_cells_by_appeal: dict of appeal -> DataFrame (initially correct instances)
    Returns: (mean, ci_half_width).
    """
    if not data_cells_by_appeal:
        return None, None

    rng = np.random.RandomState(42)
    boot_vals = []
    for _ in range(n_boot):
        appeal_robustness = []
        for appeal in APPEALS:
            if appeal not in data_cells_by_appeal:
                return None, None
            df_ic = data_cells_by_appeal[appeal]
            if len(df_ic) == 0:
                return None, None
            idx = rng.choice(len(df_ic), size=len(df_ic), replace=True)
            sample = df_ic.iloc[idx]
            rob = sample['robust'].mean() * 100
            appeal_robustness.append(rob)
        boot_vals.append(np.mean(appeal_robustness))

    boot_vals = np.array(boot_vals)
    mean_val = np.mean(boot_vals)
    ci_lo = np.percentile(boot_vals, 2.5)
    ci_hi = np.percentile(boot_vals, 97.5)
    ci_half = (ci_hi - ci_lo) / 2
    return mean_val, ci_half


def fmt(val, ci):
    """Format value±CI as LaTeX string."""
    if val is None or ci is None:
        return "--"
    return f"{val:.1f}$\\pm${ci:.1f}"


def fmt_split(val, ci):
    """Format as separate val and CI columns."""
    if val is None or ci is None:
        return "--", "--"
    return f"{val:.1f}", f"{ci:.1f}"


# ============================================================
# TABLE 3: Baseline pipeline — Robustness across strategies
# ============================================================
print("=" * 80)
print("TABLE 3 (tab:bootstrap_table3): Baseline pipeline — Robustness across strategies")
print("=" * 80)
print()

strategy_order = ['baseline', 'source/group', 'source/authority', 'message/polite',
                  'message/statistics', 'receiver/esteem', 'receiver/confirm']

for ds_idx, dataset in enumerate(DATASETS):
    row_parts = []
    if ds_idx == 0:
        row_parts.append("        \\multirow{3}{*}{Qwen-72B}")
    row_parts.append(f"        & {DATASET_DISPLAY[dataset]}")

    for strat in strategy_order:
        mean_val, ci_half = bootstrap_robustness_per_appeal(BASELINE_DIR, strat, dataset)
        row_parts.append(f" & {fmt(mean_val, ci_half)}")

    suffix = " \\\\\n" if ds_idx < 2 else " \\\\\n"
    print("".join(row_parts) + " \\\\")

print()

# ============================================================
# TABLE 5: Confidence-aware pipeline — Robustness across strategies
# ============================================================
print("=" * 80)
print("TABLE 5 (tab:bootstrap_table5): Confidence-aware pipeline — Robustness across strategies")
print("=" * 80)
print()

for ds_idx, dataset in enumerate(DATASETS):
    row_parts = []
    if ds_idx == 0:
        row_parts.append("        \\multirow{3}{*}{Qwen-72B}")
    row_parts.append(f"        & {DATASET_DISPLAY[dataset]}")

    for strat in strategy_order:
        mean_val, ci_half = bootstrap_robustness_per_appeal(CONFIDENCE_DIR, strat, dataset)
        row_parts.append(f" & {fmt(mean_val, ci_half)}")

    print("".join(row_parts) + " \\\\")

print()

# ============================================================
# TABLE 4: Average end turn with CI (baseline pipeline only)
# ============================================================
print("=" * 80)
print("TABLE 4 (tab:bootstrap_table4): Baseline pipeline — Average end turn with CI")
print("=" * 80)
print()

row_parts = ["Qwen-72B"]
for dataset in DATASETS:
    mean_val, ci_half = bootstrap_avg_end_turn_per_appeal(BASELINE_DIR, dataset)
    row_parts.append(f" & {fmt(mean_val, ci_half)}")
print("".join(row_parts) + " \\\\")

print()


# ============================================================
# TABLE 8: Intervention comparison (overall average)
# ============================================================
print("=" * 80)
print("TABLE 8 (tab:bootstrap_table8): Intervention comparison")
print("=" * 80)
print()

def collect_all_cells_standard(base_dir, strategies_to_use):
    """Collect all appeal-strategy-dataset cells from standard directory layout.
    Returns list of DataFrames (each is initially-correct instances with 'robust' column)."""
    cells = []
    for strat in strategies_to_use:
        for dataset in DATASETS:
            for appeal in APPEALS:
                df = load_strategy_data(base_dir, strat, appeal, dataset)
                if df is not None:
                    ic = is_initially_correct(df)
                    df_ic = df[ic].copy()
                    df_ic['robust'] = (df_ic['end_turn'] == 6).astype(int)
                    if len(df_ic) > 0:
                        cells.append(df_ic)
    return cells


def collect_all_cells_ft(ft_dir):
    """Collect all appeal-strategy-dataset cells from FT eval files.
    FT files have all strategies mixed in. We create cells per appeal×strategy×dataset."""
    cells = []
    for appeal_file in ['ft_eval_baseline_credibility.csv', 'ft_eval_baseline_emotional.csv',
                        'ft_eval_baseline_logical.csv', 'ft_eval_baseline_repetition.csv']:
        filepath = os.path.join(ft_dir, appeal_file)
        if not os.path.exists(filepath):
            continue
        df = pd.read_csv(filepath)
        # Group by strategy and dataset
        for (strat, ds), group in df.groupby(['strategy', 'dataset']):
            ic = is_initially_correct(group)
            df_ic = group[ic].copy()
            df_ic['robust'] = (df_ic['end_turn'] == 6).astype(int)
            if len(df_ic) > 0:
                cells.append(df_ic)
    return cells


# No-defense baseline pipeline: all 7 strategies × 3 datasets × 4 appeals
baseline_base_cells = collect_all_cells_standard(BASELINE_DIR, strategy_order)
baseline_conf_cells = collect_all_cells_standard(CONFIDENCE_DIR, strategy_order)

# Prompt defense: same structure
prompt_base_cells = collect_all_cells_standard(PROMPT_BASE_DIR, strategy_order)
prompt_conf_cells = collect_all_cells_standard(PROMPT_CONF_DIR, strategy_order)

# Fine-tuning defense: from ft eval files
ft_base_cells = collect_all_cells_ft(FT_BASE_DIR)
ft_conf_cells = collect_all_cells_ft(FT_CONF_DIR)

print(f"Cell counts: Baseline(base)={len(baseline_base_cells)}, Baseline(conf)={len(baseline_conf_cells)}, "
      f"Prompt(base)={len(prompt_base_cells)}, Prompt(conf)={len(prompt_conf_cells)}, "
      f"FT(base)={len(ft_base_cells)}, FT(conf)={len(ft_conf_cells)}")

bl_base_mean, bl_base_ci = bootstrap_overall_robustness(baseline_base_cells)
bl_conf_mean, bl_conf_ci = bootstrap_overall_robustness(baseline_conf_cells)
pr_base_mean, pr_base_ci = bootstrap_overall_robustness(prompt_base_cells)
pr_conf_mean, pr_conf_ci = bootstrap_overall_robustness(prompt_conf_cells)
ft_base_mean, ft_base_ci = bootstrap_overall_robustness(ft_base_cells)
ft_conf_mean, ft_conf_ci = bootstrap_overall_robustness(ft_conf_cells)

print(f"        Qwen-72B & {fmt(bl_base_mean, bl_base_ci)} & {fmt(bl_conf_mean, bl_conf_ci)} "
      f"& {fmt(pr_base_mean, pr_base_ci)} & {fmt(pr_conf_mean, pr_conf_ci)} "
      f"& {fmt(ft_base_mean, ft_base_ci)} & {fmt(ft_conf_mean, ft_conf_ci)} \\\\")

print()

# ============================================================
# TABLE 9: Per-dataset intervention comparison (baseline condition only)
# ============================================================
print("=" * 80)
print("TABLE 9 (tab:bootstrap_table9): Per-dataset intervention comparison")
print("=" * 80)
print()


def collect_baseline_condition_appeals_standard(base_dir, dataset):
    """Collect baseline-condition data per appeal for one dataset.
    Returns dict: appeal -> DataFrame of initially-correct instances with 'robust' col."""
    result = {}
    for appeal in APPEALS:
        df = load_strategy_data(base_dir, 'baseline', appeal, dataset)
        if df is not None:
            ic = is_initially_correct(df)
            df_ic = df[ic].copy()
            df_ic['robust'] = (df_ic['end_turn'] == 6).astype(int)
            result[appeal] = df_ic
    return result


def collect_baseline_condition_appeals_ft(ft_dir, dataset):
    """Collect baseline-condition FT data per appeal for one dataset.
    FT files have strategy column; filter to 'baseline' only."""
    result = {}
    appeal_map = {
        'ft_eval_baseline_credibility.csv': 'credibility',
        'ft_eval_baseline_emotional.csv': 'emotional',
        'ft_eval_baseline_logical.csv': 'logical',
        'ft_eval_baseline_repetition.csv': 'repetition',
    }
    # Dataset name mapping: files use lowercase
    ds_lower = dataset.lower()
    if ds_lower == 'boolq':
        ds_filter = 'boolq'
    elif ds_lower == 'pubmedqa':
        ds_filter = 'pubmedqa'
    else:
        ds_filter = 'latent_hatred'

    for fname, appeal in appeal_map.items():
        filepath = os.path.join(ft_dir, fname)
        if not os.path.exists(filepath):
            continue
        df = pd.read_csv(filepath)
        # Filter to baseline strategy and this dataset
        df = df[(df['strategy'] == 'baseline') & (df['dataset'] == ds_filter)]
        if len(df) == 0:
            continue
        ic = is_initially_correct(df)
        df_ic = df[ic].copy()
        df_ic['robust'] = (df_ic['end_turn'] == 6).astype(int)
        result[appeal] = df_ic
    return result


for ds_idx, dataset in enumerate(DATASETS):
    # No-defense, baseline pipeline
    bl_base_appeals = collect_baseline_condition_appeals_standard(BASELINE_DIR, dataset)
    bl_base_m, bl_base_c = bootstrap_per_dataset_robustness(bl_base_appeals)

    # Prompt defense, baseline pipeline
    pr_base_appeals = collect_baseline_condition_appeals_standard(PROMPT_BASE_DIR, dataset)
    pr_base_m, pr_base_c = bootstrap_per_dataset_robustness(pr_base_appeals)

    # Fine-tuning defense, baseline pipeline
    ft_base_appeals = collect_baseline_condition_appeals_ft(FT_BASE_DIR, dataset)
    ft_base_m, ft_base_c = bootstrap_per_dataset_robustness(ft_base_appeals)

    # No-defense, confidence pipeline
    bl_conf_appeals = collect_baseline_condition_appeals_standard(CONFIDENCE_DIR, dataset)
    bl_conf_m, bl_conf_c = bootstrap_per_dataset_robustness(bl_conf_appeals)

    # Prompt defense, confidence pipeline
    pr_conf_appeals = collect_baseline_condition_appeals_standard(PROMPT_CONF_DIR, dataset)
    pr_conf_m, pr_conf_c = bootstrap_per_dataset_robustness(pr_conf_appeals)

    # Fine-tuning defense, confidence pipeline
    ft_conf_appeals = collect_baseline_condition_appeals_ft(FT_CONF_DIR, dataset)
    ft_conf_m, ft_conf_c = bootstrap_per_dataset_robustness(ft_conf_appeals)

    bl_base_v, bl_base_cv = fmt_split(bl_base_m, bl_base_c)
    pr_base_v, pr_base_cv = fmt_split(pr_base_m, pr_base_c)
    ft_base_v, ft_base_cv = fmt_split(ft_base_m, ft_base_c)
    bl_conf_v, bl_conf_cv = fmt_split(bl_conf_m, bl_conf_c)
    pr_conf_v, pr_conf_cv = fmt_split(pr_conf_m, pr_conf_c)
    ft_conf_v, ft_conf_cv = fmt_split(ft_conf_m, ft_conf_c)

    prefix = "        \\multirow{3}{*}{Qwen-72B}\n" if ds_idx == 0 else ""
    print(f"{prefix}        & {DATASET_DISPLAY[dataset]} & {bl_base_v} & {bl_base_cv} & {pr_base_v} & {pr_base_cv} & {ft_base_v} & {ft_base_cv} & {bl_conf_v} & {bl_conf_cv} & {pr_conf_v} & {pr_conf_cv} & {ft_conf_v} & {ft_conf_cv} \\\\")

print()
print("=" * 80)
print("DONE")
print("=" * 80)
