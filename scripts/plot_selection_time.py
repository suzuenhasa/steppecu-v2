import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

TSV = '/home/suzunik/steppecu-v2/results/aadr_v66_west_eurasia_selection.tsv'
OUT = '/home/suzunik/steppecu-v2/results/aadr_v66_selection_trajectories.png'

rows = []
with open(TSV) as f:
    hdr = f.readline().rstrip('\n').split('\t')
    n_bins = sum(1 for h in hdr if h.startswith('Bin') and h.endswith('_AF'))
    for line in f:
        p = line.rstrip('\n').split('\t')
        r = {
            'chr': int(p[1]), 'pos': int(p[2]), 'nobs': int(p[5]),
            'z': float(p[10]), 'af_e': float(p[6]), 'af_l': float(p[7]),
            'bins_af': [float(p[12 + b]) for b in range(n_bins)],
            'bins_n':  [int(p[12 + n_bins + b]) for b in range(n_bins)],
        }
        rows.append(r)

# Compute cumulative Manhattan offsets
chr_max = {c: 1 for c in range(1, 23)}
for r in rows:
    if r['pos'] > chr_max[r['chr']]:
        chr_max[r['chr']] = r['pos']
# Use standard GRCh37 chrom lengths for clean spacing
chr_len = {
    1:249e6, 2:243e6, 3:198e6, 4:191e6, 5:181e6, 6:171e6, 7:159e6, 8:146e6,
    9:141e6, 10:136e6, 11:135e6, 12:134e6, 13:115e6, 14:107e6, 15:103e6,
    16:90e6, 17:81e6, 18:78e6, 19:59e6, 20:63e6, 21:48e6, 22:51e6
}
chr_off = {}
acc = 0.0
chr_mid = {}
for c in range(1, 23):
    chr_off[c] = acc
    chr_mid[c] = acc + 0.5 * chr_len[c]
    acc += chr_len[c] + 15e6

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#e6edf3',
    'text.color': '#e6edf3', 'xtick.color': '#9da7b3', 'ytick.color': '#9da7b3',
    'grid.color': '#262c36', 'font.sans-serif': 'DejaVu Sans',
})

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(19, 11.5), dpi=175, gridspec_kw={'height_ratios': [1.05, 1.0]})
fig.suptitle(
    "SteppeCU v2 prs-time — 10,000-Year Genome-Wide Human Natural Selection Scan (13,141 Dated West Eurasians × 575,889 SNPs in 2.14 s GPU)",
    fontsize=14.8, fontweight='bold', color='#f0f6fc', y=0.972
)

# PANEL A: Manhattan plot of |Z_sel| across chr1..chr22
xs = np.array([chr_off[r['chr']] + r['pos'] for r in rows])
zs = np.array([abs(r['z']) for r in rows])
cols = ['#58a6ff' if (r['chr'] % 2 == 1) else '#388bfd' for r in rows]
ax1.scatter(xs, zs, c=cols, s=11, alpha=0.72, edgecolors='none', rasterized=True)

# Iconic peaks to annotate
peaks = [
    (11, 61571478, 'FADS1 (Fatty-Acid Diet)\nZ = 29.0, P = 8e-185', '#56d364', (-1.5e8, 2.3)),
    (6,  32151222, 'HLA / MHC (Immunity)\nZ = 29.0, P = 1e-184', '#ff7b72', (1.2e8, 2.2)),
    (5,  33923272, 'SLC45A2 (Pigment)\nZ = 25.6', '#f778ba', (-0.9e8, 4.3)),
    (5, 131708535, 'SLC22A4 / IRF1\nZ = 25.3', '#d2a8ff', (-1.0e8, -4.8)),
    (4,  38767956, 'TLR1/6/10 (Innate Imm.)\nZ = 24.5', '#ffa657', (-2.4e8, 2.8)),
    (2, 136569848, 'LCT / MCM6 (Lactase)\nZ = 24.4', '#ffd700', (-1.4e8, 3.5)),
    (11, 88911696, 'TYR (Pigment)\nZ = 23.8', '#79c0ff', (1.6e8, 2.0)),
]
row_map = {(r['chr'], r['pos']): r for r in rows}
for ch, pos, lbl, col, (dx, dy) in peaks:
    r = row_map.get((ch, pos))
    if not r:
        continue
    x0 = chr_off[ch] + pos
    y0 = abs(r['z'])
    ax1.scatter([x0], [y0], c=col, s=72, edgecolors='#ffffff', lw=1.0, zorder=9)
    ax1.annotate(lbl, (x0, y0), xytext=(x0 + dx, y0 + dy),
                 fontsize=8.2, fontweight='bold', color=col, ha='center',
                 bbox=dict(boxstyle='round,pad=0.24', fc='#0d1117', ec=col, alpha=0.92, lw=0.95),
                 arrowprops=dict(arrowstyle='->', color=col, lw=1.1), zorder=10)

ax1.set_xticks([chr_mid[c] for c in range(1, 23)])
ax1.set_xticklabels([f'{c}' for c in range(1, 23)], fontsize=8.8)
ax1.set_xlim(-3e7, acc)
ax1.set_ylim(9.5, 33.5)
ax1.grid(True, axis='y', linestyle='--', alpha=0.32)
ax1.set_xlabel('Chromosome (GRCh37)', fontsize=10)
ax1.set_ylabel('|Z_sel| (10,000-Year Linear Time-Trend)', fontsize=10)
ax1.set_title('A. Blind Genome-Wide 10,000-Year Selection Scan (4,542 SNPs with |Z| ≥ 10; 13,141 West Eurasians)',
              fontsize=11.5, fontweight='bold', pad=8)

# PANEL B: 1,000-Year Time-Binned Derived Allele Frequency Trajectories (8,000 BCE -> Present)
# Bins 0..9 are 1000-yr ancient bins [10000..9000 BP]..[1000..0 BP], bin 10 is Modern (0 BP = 1950 CE)
bin_x = np.array([1950 - (9500 - 1000 * b) for b in range(n_bins - 1)] + [1950.0])

traj_loci = [
    (11, 61571478, 'FADS1 (rs174550 — Agricultural Lipid Diet)', '#56d364', False, 'o'),
    (6,  32151222, 'HLA / MHC (chr6:32.15 Mb — Pathogen Immunity)', '#ff7b72', False, 's'),
    (5,  33923272, 'SLC45A2 (chr5:33.92 Mb — Light Pigmentation)', '#f778ba', True, '^'),
    (4,  38767956, 'TLR1/6/10 (chr4:38.77 Mb — Innate Immunity)', '#ffa657', False, 'D'),
    (2, 136569848, 'LCT / MCM6 (chr2:136.57 Mb — Lactase Persistence)', '#ffd700', True, 'v'),
    (11, 88911696, 'TYR (rs1042602 — Skin/Eye Pigmentation)', '#79c0ff', True, 'P'),
]

for ch, pos, lbl, col, flip, mk in traj_loci:
    r = row_map.get((ch, pos))
    if not r:
        continue
    af = np.array(r['bins_af'])
    ns = np.array(r['bins_n'])
    valid = (ns >= 20) & (af >= 0)
    yv = (1.0 - af[valid]) if flip else af[valid]
    se = np.sqrt(np.clip(yv * (1.0 - yv), 1e-4, 0.25) / ns[valid])
    ax2.errorbar(bin_x[valid], yv * 100.0, yerr=1.96 * se * 100.0,
                 color=col, marker=mk, markersize=6.5, lw=2.3, capsize=3, alpha=0.92, label=lbl)

# Era markers
for yr, elbl in [(-6500, 'Neolithic\nFarming'), (-3000, 'Bronze Age\nSteppe'), (-500, 'Iron Age /\nClassical'), (1000, 'Medieval'), (1950, 'Modern')]:
    ax2.axvline(yr, color='#30363d', ls=':', lw=1.0)
    ax2.text(yr, 96.5, elbl, ha='center', va='top', fontsize=8.0, color='#9da7b3',
             bbox=dict(boxstyle='round,pad=0.15', fc='#0d1117', ec='none', alpha=0.75))

ax2.set_xlim(-8100, 2350)
ax2.set_ylim(0, 100)
ax2.grid(True, linestyle='--', alpha=0.3)
ax2.legend(loc='upper left', fontsize=8.6, facecolor='#0d1117', edgecolor='#30363d', framealpha=0.93, ncol=2)
ax2.set_xlabel('Time Period (BCE / CE — 1,000-Year Radiocarbon Bins + Modern West Eurasians)', fontsize=10)
ax2.set_ylabel('Selected / Rising Allele Frequency (%)', fontsize=10)
ax2.set_title('B. 10,000-Year Allele-Frequency Selection Trajectories (95% Confidence Intervals Across 13,141 Genomes)',
              fontsize=11.5, fontweight='bold', pad=8)

plt.tight_layout(rect=[0, 0, 1, 0.945])
plt.savefig(OUT, dpi=175, facecolor='#0d1117')
print("Saved:", OUT)
