"""
compare_with_paper.py
Draws publication-style comparison graphs and tables matching the Springer paper
("AI-Driven Sybil Attack Detection and Secure Routing in VANETs", ICCSI 2026),
substituting our frozen current results for the "Proposed Methodology".

Inputs (Read-Only):
  - test_predictions.csv (balanced test split, T*=0.27)
  - balanced_dataset_80k/seed_summary.csv
  - paper_comparison/paper_baseline_per_density.csv (digitised baseline per-density)
  - paper_comparison/paper_baseline_routing.csv (digitised baseline routing)
  - paper_comparison/routing_eval_rule_a_per_journey.csv (our per-journey Rule A evaluation)
  - paper_comparison/routing_rules_comparison.csv (our summary Rule A evaluation)

Outputs:
  - paper_comparison/figure_a_classification_vs_density.png
  - paper_comparison/figure_a_accuracy.png
  - paper_comparison/figure_a_precision.png
  - paper_comparison/figure_a_fpr.png
  - paper_comparison/figure_a_fnr.png
  - paper_comparison/figure_a_f1.png
  - paper_comparison/figure_a_recall.png
  - paper_comparison/figure_b_routing.png
  - paper_comparison/figure_b_delivery_success.png
  - paper_comparison/figure_b_blacklist_avoidance.png
  - paper_comparison/figure_b_delay_boxplot.png
  - paper_comparison/comparison_table.csv
  - paper_comparison/comparison_table.md
"""

import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# Configure matplotlib publication styling
plt.rcParams['font.family'] = 'DejaVu Sans'
plt.rcParams['font.size'] = 11
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['axes.edgecolor'] = 'black'
plt.rcParams['xtick.direction'] = 'in'
plt.rcParams['ytick.direction'] = 'in'
plt.rcParams['xtick.major.size'] = 5
plt.rcParams['ytick.major.size'] = 5
plt.rcParams['xtick.major.width'] = 1.2
plt.rcParams['ytick.major.width'] = 1.2

OUT_DIR = 'paper_comparison'
os.makedirs(OUT_DIR, exist_ok=True)

# -------------------------------------------------------------------------
# 1. Load and Compute Classification Metrics vs Density
# -------------------------------------------------------------------------
print("Loading classification test predictions...")
test_df = pd.read_csv('test_predictions.csv')
densities = sorted(test_df['density'].unique()) # [50, 100, 150, 200, 250, 300]

our_metrics = {
    'density': densities,
    'accuracy': [],
    'precision': [],
    'recall': [],
    'f1': [],
    'fpr': [],
    'fnr': []
}

for d in densities:
    sub = test_df[test_df['density'] == d]
    y_true = sub['Actual Label'].values
    y_pred = (sub['Prediction Probability'].values >= 0.27).astype(int)
    
    tp = np.sum((y_true == 1) & (y_pred == 1))
    fp = np.sum((y_true == 0) & (y_pred == 1))
    tn = np.sum((y_true == 0) & (y_pred == 0))
    fn = np.sum((y_true == 1) & (y_pred == 0))
    
    acc = (tp + tn) / len(y_true) * 100.0
    prec = (tp / (tp + fp) * 100.0) if (tp + fp) > 0 else 0.0
    rec = (tp / (tp + fn) * 100.0) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fpr = (fp / (fp + tn) * 100.0) if (fp + tn) > 0 else 0.0
    fnr = (fn / (fn + tp) * 100.0) if (fn + tp) > 0 else 0.0
    
    our_metrics['accuracy'].append(acc)
    our_metrics['precision'].append(prec)
    our_metrics['recall'].append(rec)
    our_metrics['f1'].append(f1)
    our_metrics['fpr'].append(fpr)
    our_metrics['fnr'].append(fnr)

# Overall test split metrics
y_true_all = test_df['Actual Label'].values
y_pred_all = (test_df['Prediction Probability'].values >= 0.27).astype(int)
tp_all = np.sum((y_true_all == 1) & (y_pred_all == 1))
fp_all = np.sum((y_true_all == 0) & (y_pred_all == 1))
tn_all = np.sum((y_true_all == 0) & (y_pred_all == 0))
fn_all = np.sum((y_true_all == 1) & (y_pred_all == 0))

our_overall = {
    'accuracy': (tp_all + tn_all) / len(y_true_all) * 100.0,
    'precision': (tp_all / (tp_all + fp_all) * 100.0),
    'recall': (tp_all / (tp_all + fn_all) * 100.0),
    'f1': 2 * (tp_all / (tp_all + fp_all)) * (tp_all / (tp_all + fn_all)) / ((tp_all / (tp_all + fp_all)) + (tp_all / (tp_all + fn_all))) * 100.0,
    'fpr': (fp_all / (fp_all + tn_all) * 100.0),
    'fnr': (fn_all / (fn_all + tp_all) * 100.0)
}

# -------------------------------------------------------------------------
# 2. Load Paper Baseline Metrics
# -------------------------------------------------------------------------
print("Loading paper baseline CSVs...")
baseline_density_df = pd.read_csv(os.path.join(OUT_DIR, 'paper_baseline_per_density.csv'), comment='#')
baseline_routing_df = pd.read_csv(os.path.join(OUT_DIR, 'paper_baseline_routing.csv'), comment='#')

base_densities = [50, 100, 150, 200, 250, 300, 350]
density_cols = [f'density_{d}' for d in base_densities]

def get_base_series(metric_name):
    row = baseline_density_df[baseline_density_df['metric'] == metric_name]
    vals = []
    dens = []
    for d, col in zip(base_densities, density_cols):
        v = row[col].values[0]
        if pd.notna(v) and str(v).strip() != '':
            vals.append(float(v))
            dens.append(d)
    return dens, vals

base_acc_dens, base_acc_vals = get_base_series('Accuracy_pct')
base_prec_dens, base_prec_vals = get_base_series('Precision_pct')
base_fpr_dens, base_fpr_vals = get_base_series('FPR_pct')
base_fnr_dens, base_fnr_vals = get_base_series('FNR_pct')
base_f1_dens, base_f1_vals = get_base_series('F1_pct')
base_rec_dens, base_rec_vals = get_base_series('Recall_pct')

# Baseline routing constants from paper_baseline_routing.csv
b_pdr = float(baseline_routing_df[baseline_routing_df['metric'] == 'PDR_pct']['value'].values[0])
b_bar = float(baseline_routing_df[baseline_routing_df['metric'] == 'BAR_pct']['value'].values[0])
b_delay_low = float(baseline_routing_df[baseline_routing_df['metric'] == 'E2E_delay_whisker_low_s']['value'].values[0])
b_delay_q1 = float(baseline_routing_df[baseline_routing_df['metric'] == 'E2E_delay_q1_s']['value'].values[0])
b_delay_med = float(baseline_routing_df[baseline_routing_df['metric'] == 'E2E_delay_median_s']['value'].values[0])
b_delay_q3 = float(baseline_routing_df[baseline_routing_df['metric'] == 'E2E_delay_q3_s']['value'].values[0])
b_delay_high = float(baseline_routing_df[baseline_routing_df['metric'] == 'E2E_delay_whisker_high_s']['value'].values[0])

# -------------------------------------------------------------------------
# 3. Load Our Rule A Routing Metrics
# -------------------------------------------------------------------------
print("Loading our Rule A routing results...")
rules_df = pd.read_csv(os.path.join(OUT_DIR, 'routing_rules_comparison.csv'))
dqn_rule_a_row = rules_df[(rules_df['Router'] == 'DQN Agent') & (rules_df['Termination Rule'].str.contains('Rule A'))].iloc[0]

our_dqn_pdr = float(dqn_rule_a_row['Delivery Success Rate (%)'])
our_dqn_bar = float(dqn_rule_a_row['Blacklist Avoidance Rate (%)'])
our_dqn_hops = float(dqn_rule_a_row['Average Hops'])
our_dqn_delay = float(dqn_rule_a_row['Average Delay (s)'])

per_journey_df = pd.read_csv(os.path.join(OUT_DIR, 'routing_eval_rule_a_per_journey.csv'))
our_dqn_delays = per_journey_df['DQN_Delay'].values

# -------------------------------------------------------------------------
# 4. Generate Figure A: Classification Metrics vs Density (Combined 3x2)
# -------------------------------------------------------------------------
print("Generating Figure A (Classification vs Density)...")
fig, axes = plt.subplots(3, 2, figsize=(14, 15), dpi=200)

x_ticks = [50, 100, 150, 200, 250, 300, 350]
x_limits = (40, 360)

def apply_panel_style(ax, y_limits, y_label):
    ax.set_xlim(x_limits)
    ax.set_ylim(y_limits)
    ax.set_xticks(x_ticks)
    ax.set_xlabel("Vehicle Density (Node Count)", fontweight='bold', fontsize=12)
    ax.set_ylabel(y_label, fontweight='bold', fontsize=12)
    ax.grid(True, linestyle='--', alpha=0.4, color='gray')
    for spine in ax.spines.values():
        spine.set_linewidth(1.2)
        spine.set_color('black')

# (a) Accuracy (%)
ax = axes[0, 0]
ax.plot(our_metrics['density'], our_metrics['accuracy'], color='#0044cc', marker='o', markersize=7,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
ax.plot(base_acc_dens, base_acc_vals, color='#4a4a4a', marker='d', markersize=7,
        linewidth=2.0, linestyle='--', label="Baseline (paper)")
apply_panel_style(ax, (0, 100), "Accuracy (%)")
ax.legend(loc='lower left', framealpha=0.9, edgecolor='gray')

# (b) Precision (%)
ax = axes[0, 1]
ax.plot(our_metrics['density'], our_metrics['precision'], color='#ff7f0e', marker='^', markersize=8,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
ax.plot(base_prec_dens, base_prec_vals, color='#4a4a4a', marker='d', markersize=7,
        linewidth=2.0, linestyle='--', label="Baseline (paper)")
apply_panel_style(ax, (0, 100), "Precision (%)")
ax.legend(loc='lower left', framealpha=0.9, edgecolor='gray')

# (c) False Positive Rate (%)
ax = axes[1, 0]
ax.plot(base_fpr_dens, base_fpr_vals, color='#0044cc', marker='o', markersize=7,
        linewidth=2.0, linestyle='--', label="Baseline (paper)")
ax.plot(our_metrics['density'], our_metrics['fpr'], color='#d62728', marker='s', markersize=7,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
apply_panel_style(ax, (0, 70), "False Positive Rate (%)")
ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

# (d) False Negative Rate (%)
ax = axes[1, 1]
ax.plot(base_fnr_dens, base_fnr_vals, color='#d62728', marker='x', markersize=8,
        linewidth=2.0, linestyle='--', label="Baseline (paper)")
ax.plot(our_metrics['density'], our_metrics['fnr'], color='#0044cc', marker='o', markersize=7,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
apply_panel_style(ax, (0, 70), "False Negative Rate (%)")
ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

# (e) F1 Score (%)
ax = axes[2, 0]
ax.plot(our_metrics['density'], our_metrics['f1'], color='#8a2be2', marker='s', markersize=7,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
ax.plot(base_f1_dens, base_f1_vals, color='black', marker='d', markersize=7,
        linewidth=2.0, linestyle='-.', label="Baseline (paper)")
apply_panel_style(ax, (0, 100), "F1 Score (%)")
ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

# (f) Recall (%)
ax = axes[2, 1]
ax.plot(our_metrics['density'], our_metrics['recall'], color='#8a2be2', marker='v', markersize=8,
        linewidth=2.0, linestyle='-', label="Proposed (current dataset)")
ax.plot(base_rec_dens, base_rec_vals, color='black', marker='o', markersize=7,
        linewidth=2.0, linestyle='-.', label="Baseline (paper)")
apply_panel_style(ax, (0, 100), "Recall (%)")
ax.legend(loc='upper right', framealpha=0.9, edgecolor='gray')

plt.tight_layout()
fig_a_path = os.path.join(OUT_DIR, 'figure_a_classification_vs_density.png')
plt.savefig(fig_a_path, dpi=200)
plt.close(fig)
print(f"Saved {fig_a_path}")

# -------------------------------------------------------------------------
# 5. Generate Individual Panels for Figure A
# -------------------------------------------------------------------------
individual_panels = [
    ('figure_a_accuracy.png', "Accuracy (%)", (0, 100), 'lower left',
     [('Proposed (current dataset)', our_metrics['density'], our_metrics['accuracy'], '#0044cc', 'o', '-'),
      ('Baseline (paper)', base_acc_dens, base_acc_vals, '#4a4a4a', 'd', '--')]),
      
    ('figure_a_precision.png', "Precision (%)", (0, 100), 'lower left',
     [('Proposed (current dataset)', our_metrics['density'], our_metrics['precision'], '#ff7f0e', '^', '-'),
      ('Baseline (paper)', base_prec_dens, base_prec_vals, '#4a4a4a', 'd', '--')]),
      
    ('figure_a_fpr.png', "False Positive Rate (%)", (0, 70), 'upper right',
     [('Baseline (paper)', base_fpr_dens, base_fpr_vals, '#0044cc', 'o', '--'),
      ('Proposed (current dataset)', our_metrics['density'], our_metrics['fpr'], '#d62728', 's', '-')]),
      
    ('figure_a_fnr.png', "False Negative Rate (%)", (0, 70), 'upper right',
     [('Baseline (paper)', base_fnr_dens, base_fnr_vals, '#d62728', 'x', '--'),
      ('Proposed (current dataset)', our_metrics['density'], our_metrics['fnr'], '#0044cc', 'o', '-')]),
      
    ('figure_a_f1.png', "F1 Score (%)", (0, 100), 'upper right',
     [('Proposed (current dataset)', our_metrics['density'], our_metrics['f1'], '#8a2be2', 's', '-'),
      ('Baseline (paper)', base_f1_dens, base_f1_vals, 'black', 'd', '-.')]),
      
    ('figure_a_recall.png', "Recall (%)", (0, 100), 'upper right',
     [('Proposed (current dataset)', our_metrics['density'], our_metrics['recall'], '#8a2be2', 'v', '-'),
      ('Baseline (paper)', base_rec_dens, base_rec_vals, 'black', 'o', '-.')]),
]

for filename, ylabel, ylim, leg_loc, lines in individual_panels:
    fig_ind, ax_ind = plt.subplots(figsize=(6.5, 5.5), dpi=200)
    for lbl, x, y, col, mkr, ls in lines:
        ax_ind.plot(x, y, color=col, marker=mkr, markersize=8, linewidth=2.0, linestyle=ls, label=lbl)
    apply_panel_style(ax_ind, ylim, ylabel)
    ax_ind.legend(loc=leg_loc, framealpha=0.9, edgecolor='gray')
    plt.tight_layout()
    p_path = os.path.join(OUT_DIR, filename)
    plt.savefig(p_path, dpi=200)
    plt.close(fig_ind)
    print(f"Saved {p_path}")

# -------------------------------------------------------------------------
# 6. Generate Figure B: Routing Performance (Combined 1x3)
# -------------------------------------------------------------------------
print("Generating Figure B (Routing Comparisons)...")
fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), dpi=200)

labels_router = ["Baseline Router\n(paper)", "DQN Agent\n(current dataset)"]
bar_x = [0.35, 0.85]
bar_width = 0.35

# Panel (a): Delivery Success Rate (%)
ax = axes[0]
bars_pdr = ax.bar(bar_x, [b_pdr, our_dqn_pdr], width=bar_width,
                  color=['#7f92a4', '#0066ff'], edgecolor='black', linewidth=1.2)
ax.set_ylim(0, 110)
ax.set_xlim(0.05, 1.15)
ax.set_xticks(bar_x)
ax.set_xticklabels(labels_router, fontweight='bold', fontsize=11)
ax.set_ylabel("Delivery Success Rate (%)", fontweight='bold', fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax.spines.values():
    spine.set_linewidth(1.2)
for bar in bars_pdr:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.2f}%",
            ha='center', va='bottom', fontweight='bold', fontsize=11)

# Panel (b): Blacklist Avoidance Rate (%)
ax = axes[1]
bars_bar = ax.bar(bar_x, [b_bar, our_dqn_bar], width=bar_width,
                  color=['#7f92a4', '#008b8b'], edgecolor='black', linewidth=1.2)
ax.set_ylim(90, 100.8)
ax.set_xlim(0.05, 1.15)
ax.set_xticks(bar_x)
ax.set_xticklabels(labels_router, fontweight='bold', fontsize=11)
ax.set_ylabel("Blacklist Avoidance Rate (%)", fontweight='bold', fontsize=12)
ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax.spines.values():
    spine.set_linewidth(1.2)
for bar in bars_bar:
    h = bar.get_height()
    ax.text(bar.get_x() + bar.get_width() / 2.0, h + 0.18, f"{h:.2f}%",
            ha='center', va='bottom', fontweight='bold', fontsize=11)

# Panel (c): E2E Delay Boxplots
ax = axes[2]
# Create mock baseline data for bxp from digitised stats
baseline_box_stats = [{
    'label': "Baseline Delay",
    'mean': 0.0033,
    'med': b_delay_med,
    'q1': b_delay_q1,
    'q3': b_delay_q3,
    'whislo': b_delay_low,
    'whishi': b_delay_high,
    'fliers': []
}]

# Compute stats for our DQN delays
q1_dqn = float(np.percentile(our_dqn_delays, 25))
med_dqn = float(np.median(our_dqn_delays))
q3_dqn = float(np.percentile(our_dqn_delays, 75))
iqr_dqn = q3_dqn - q1_dqn
whislo_dqn = float(np.min(our_dqn_delays[our_dqn_delays >= q1_dqn - 1.5 * iqr_dqn]))
whishi_dqn = float(np.max(our_dqn_delays[our_dqn_delays <= q3_dqn + 1.5 * iqr_dqn]))
fliers_dqn = our_dqn_delays[(our_dqn_delays < q1_dqn - 1.5 * iqr_dqn) | (our_dqn_delays > q3_dqn + 1.5 * iqr_dqn)].tolist()

dqn_box_stats = [{
    'label': "DQN Delay",
    'mean': float(np.mean(our_dqn_delays)),
    'med': med_dqn,
    'q1': q1_dqn,
    'q3': q3_dqn,
    'whislo': whislo_dqn,
    'whishi': whishi_dqn,
    'fliers': fliers_dqn
}]

all_boxes = [baseline_box_stats[0], dqn_box_stats[0]]
bp = ax.bxp(all_boxes, positions=[1, 2], widths=0.45, patch_artist=True,
            showmeans=False, showfliers=True,
            boxprops=dict(linewidth=1.2),
            whiskerprops=dict(linewidth=1.2, color='black'),
            capprops=dict(linewidth=1.2, color='black'),
            medianprops=dict(linewidth=1.8, color='#ff7f0e'),
            flierprops=dict(marker='o', markersize=5, markeredgecolor='black', markerfacecolor='none'))

bp['boxes'][0].set_facecolor('#d0dce5')
bp['boxes'][1].set_facecolor('#4a90e2')

ax.set_ylabel("E2E Delay (seconds)", fontweight='bold', fontsize=12)
ax.set_xticklabels(["Baseline Delay", "DQN Delay"], fontweight='bold', fontsize=11)
ax.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax.spines.values():
    spine.set_linewidth(1.2)

# Footnote on Figure B
footnote_text = "Baseline values are taken from the earlier paper. Proposed values are from our evaluation on static 1-second snapshots of the 80k dataset. Not a like-for-like protocol."
fig.text(0.5, 0.01, footnote_text, ha='center', va='bottom', fontsize=10, style='italic', color='#333333')

plt.subplots_adjust(bottom=0.15, wspace=0.30)
fig_b_path = os.path.join(OUT_DIR, 'figure_b_routing.png')
plt.savefig(fig_b_path, dpi=200)
plt.close(fig)
print(f"Saved {fig_b_path}")

# -------------------------------------------------------------------------
# 7. Generate Individual Panels for Figure B
# -------------------------------------------------------------------------
# Individual (a): Delivery Success
fig_ia, ax_ia = plt.subplots(figsize=(5.5, 5.0), dpi=200)
bars_pdr = ax_ia.bar(bar_x, [b_pdr, our_dqn_pdr], width=bar_width,
                     color=['#7f92a4', '#0066ff'], edgecolor='black', linewidth=1.2)
ax_ia.set_ylim(0, 110)
ax_ia.set_xlim(0.05, 1.15)
ax_ia.set_xticks(bar_x)
ax_ia.set_xticklabels(labels_router, fontweight='bold', fontsize=11)
ax_ia.set_ylabel("Delivery Success Rate (%)", fontweight='bold', fontsize=12)
ax_ia.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax_ia.spines.values(): spine.set_linewidth(1.2)
for bar in bars_pdr:
    h = bar.get_height()
    ax_ia.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.2f}%",
               ha='center', va='bottom', fontweight='bold', fontsize=11)
plt.tight_layout()
p_path = os.path.join(OUT_DIR, 'figure_b_delivery_success.png')
plt.savefig(p_path, dpi=200)
plt.close(fig_ia)
print(f"Saved {p_path}")

# Individual (b): Blacklist Avoidance
fig_ib, ax_ib = plt.subplots(figsize=(5.5, 5.0), dpi=200)
bars_bar = ax_ib.bar(bar_x, [b_bar, our_dqn_bar], width=bar_width,
                     color=['#7f92a4', '#008b8b'], edgecolor='black', linewidth=1.2)
ax_ib.set_ylim(90, 100.8)
ax_ib.set_xlim(0.05, 1.15)
ax_ib.set_xticks(bar_x)
ax_ib.set_xticklabels(labels_router, fontweight='bold', fontsize=11)
ax_ib.set_ylabel("Blacklist Avoidance Rate (%)", fontweight='bold', fontsize=12)
ax_ib.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax_ib.spines.values(): spine.set_linewidth(1.2)
for bar in bars_bar:
    h = bar.get_height()
    ax_ib.text(bar.get_x() + bar.get_width() / 2.0, h + 0.18, f"{h:.2f}%",
               ha='center', va='bottom', fontweight='bold', fontsize=11)
plt.tight_layout()
p_path = os.path.join(OUT_DIR, 'figure_b_blacklist_avoidance.png')
plt.savefig(p_path, dpi=200)
plt.close(fig_ib)
print(f"Saved {p_path}")

# Individual (c): Delay Boxplot
fig_ic, ax_ic = plt.subplots(figsize=(5.5, 5.0), dpi=200)
bp = ax_ic.bxp(all_boxes, positions=[1, 2], widths=0.45, patch_artist=True,
               showmeans=False, showfliers=True,
               boxprops=dict(linewidth=1.2),
               whiskerprops=dict(linewidth=1.2, color='black'),
               capprops=dict(linewidth=1.2, color='black'),
               medianprops=dict(linewidth=1.8, color='#ff7f0e'),
               flierprops=dict(marker='o', markersize=5, markeredgecolor='black', markerfacecolor='none'))
bp['boxes'][0].set_facecolor('#d0dce5')
bp['boxes'][1].set_facecolor('#4a90e2')
ax_ic.set_ylabel("E2E Delay (seconds)", fontweight='bold', fontsize=12)
ax_ic.set_xticklabels(["Baseline Delay", "DQN Delay"], fontweight='bold', fontsize=11)
ax_ic.grid(axis='y', linestyle='--', alpha=0.5, color='gray')
for spine in ax_ic.spines.values(): spine.set_linewidth(1.2)
plt.tight_layout()
p_path = os.path.join(OUT_DIR, 'figure_b_delay_boxplot.png')
plt.savefig(p_path, dpi=200)
plt.close(fig_ic)
print(f"Saved {p_path}")

# -------------------------------------------------------------------------
# 8. Generate Comparison Tables (CSV and Markdown)
# -------------------------------------------------------------------------
print("Generating comparison tables...")

# Build rows for each metric
# Metrics: Accuracy, Precision, Recall, F1, FPR, FNR
metric_map = [
    ('Accuracy (%)', our_metrics['accuracy'], base_acc_vals, our_overall['accuracy'], 77.70),
    ('Precision (%)', our_metrics['precision'], base_prec_vals, our_overall['precision'], 48.80),
    ('Recall (%)', our_metrics['recall'], base_rec_vals, our_overall['recall'], 60.30),
    ('F1 Score (%)', our_metrics['f1'], base_f1_vals, our_overall['f1'], 58.60),
    ('False Positive Rate (%)', our_metrics['fpr'], base_fpr_vals, our_overall['fpr'], 20.50),
    ('False Negative Rate (%)', our_metrics['fnr'], base_fnr_vals, our_overall['fnr'], 39.10),
]

table_rows = []

for m_name, our_vals, base_vals, our_mean, pub_mean in metric_map:
    # Per-density entries
    for idx, d in enumerate(densities):
        b_val = base_vals[idx] if idx < len(base_vals) else np.nan
        table_rows.append({
            'Category': 'Detection vs Density',
            'Metric': m_name,
            'Vehicle Density': d,
            'Baseline (paper, read from graphs)': b_val,
            'Proposed (current dataset, T*=0.27)': round(our_vals[idx], 2),
            'Delta (Proposed - Baseline)': round(our_vals[idx] - b_val, 2) if pd.notna(b_val) else np.nan
        })
    # Density 350 for baseline
    if len(base_vals) > 6:
        table_rows.append({
            'Category': 'Detection vs Density',
            'Metric': m_name,
            'Vehicle Density': 350,
            'Baseline (paper, read from graphs)': base_vals[6],
            'Proposed (current dataset, T*=0.27)': np.nan,
            'Delta (Proposed - Baseline)': np.nan
        })
    # Overall summary row
    table_rows.append({
        'Category': 'Detection Summary',
        'Metric': f'{m_name} (Overall / Mean)',
        'Vehicle Density': 'Overall',
        'Baseline (paper, read from graphs)': pub_mean,
        'Proposed (current dataset, T*=0.27)': round(our_mean, 2),
        'Delta (Proposed - Baseline)': round(our_mean - pub_mean, 2)
    })

# Routing metrics rows
routing_map = [
    ('Delivery Success Rate (%)', b_pdr, our_dqn_pdr, 'Evaluated on 500 held-out journeys (Rule A)'),
    ('Blacklist Avoidance Rate (%)', b_bar, our_dqn_bar, '1.0 - (blacklisted_hops / total_hops) (Rule A)'),
    ('Average End-to-End Delay (s)', 0.0033, round(our_dqn_delay, 6), 'Mean journey transmission delay (Rule A)'),
    ('Average Hop Count', np.nan, round(our_dqn_hops, 3), 'Mean hops taken to destination (Rule A)')
]

for r_name, b_val, our_val, notes in routing_map:
    table_rows.append({
        'Category': 'Routing',
        'Metric': r_name,
        'Vehicle Density': 'N/A',
        'Baseline (paper, read from graphs)': b_val,
        'Proposed (current dataset, T*=0.27)': our_val,
        'Delta (Proposed - Baseline)': round(our_val - b_val, 4) if pd.notna(b_val) else np.nan
    })

comp_df = pd.DataFrame(table_rows)
comp_csv_path = os.path.join(OUT_DIR, 'comparison_table.csv')
comp_df.to_csv(comp_csv_path, index=False)
print(f"Saved {comp_csv_path}")

# Build Markdown Table
md_lines = [
    "# Comparison Table: Springer Paper Baseline vs Proposed (Current Dataset)",
    "",
    "Baseline values are read directly from the Springer ICCSI 2026 paper graphs (`paper_baseline_per_density.csv` and `paper_baseline_routing.csv`).",
    "Proposed values are computed by script directly from the current frozen deliverables (`test_predictions.csv` at $T^*=0.27$ and Rule A routing evaluation on 500 journeys).",
    "",
    "## 1. Detection Performance vs Vehicle Density (Node Count)",
    "",
    "| Metric | Density | Baseline (paper, read from graphs) | Proposed (current dataset) | Difference (Proposed - Baseline) |",
    "| :--- | :---: | :---: | :---: | :---: |"
]

for r in table_rows:
    if r['Category'] == 'Detection vs Density':
        b_str = f"{r['Baseline (paper, read from graphs)']:.2f}%" if pd.notna(r['Baseline (paper, read from graphs)']) else "N/A"
        p_str = f"{r['Proposed (current dataset, T*=0.27)']:.2f}%" if pd.notna(r['Proposed (current dataset, T*=0.27)']) else "N/A (max density 300)"
        d_str = f"{r['Delta (Proposed - Baseline)']:+.2f}%" if pd.notna(r['Delta (Proposed - Baseline)']) else "N/A"
        md_lines.append(f"| {r['Metric']} | {r['Vehicle Density']} | {b_str} | {p_str} | {d_str} |")

md_lines.extend([
    "",
    "## 2. Overall Detection Summary",
    "",
    "| Metric | Baseline (paper Table 1) | Proposed (balanced test split) | Difference (Proposed - Baseline) |",
    "| :--- | :---: | :---: | :---: |"
])

for r in table_rows:
    if r['Category'] == 'Detection Summary':
        b_str = f"{r['Baseline (paper, read from graphs)']:.2f}%"
        p_str = f"{r['Proposed (current dataset, T*=0.27)']:.2f}%"
        d_str = f"{r['Delta (Proposed - Baseline)']:+.2f}%"
        md_lines.append(f"| {r['Metric']} | {b_str} | {p_str} | {d_str} |")

md_lines.extend([
    "",
    "## 3. Secure Routing Performance (500 Held-Out Journeys)",
    "",
    "| Routing Metric | Baseline Router (paper) | DQN Agent (current dataset, Rule A) | Difference | Notes |",
    "| :--- | :---: | :---: | :---: | :--- |"
])

for r_name, b_val, our_val, notes in routing_map:
    b_str = f"{b_val:.2f}%" if 'Rate' in r_name else (f"{b_val:.4f} s" if pd.notna(b_val) else "N/A")
    p_str = f"{our_val:.2f}%" if 'Rate' in r_name else (f"{our_val:.6f} s" if 'Delay' in r_name else f"{our_val:.3f}")
    diff = our_val - b_val if pd.notna(b_val) else np.nan
    d_str = f"{diff:+.2f}%" if ('Rate' in r_name and pd.notna(diff)) else (f"{diff:+.4f} s" if pd.notna(diff) else "N/A")
    md_lines.append(f"| **{r_name}** | {b_str} | {p_str} | {d_str} | {notes} |")

comp_md_path = os.path.join(OUT_DIR, 'comparison_table.md')
with open(comp_md_path, 'w', encoding='utf-8') as f:
    f.write("\n".join(md_lines) + "\n")
print(f"Saved {comp_md_path}")

print("\n--- All comparison graphs and tables successfully generated! ---")
