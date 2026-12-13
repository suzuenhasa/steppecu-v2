import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from collections import Counter
from matplotlib.lines import Line2D

TSV = '/home/suzunik/steppecu-v2/results/aadr_v66_ancient_kin.tsv'
OUT = '/home/suzunik/steppecu-v2/results/aadr_v66_ancient_kin_map.png'

rows = []
with open(TSV) as f:
    for r in csv.DictReader(f, delimiter='\t'):
        r['dist'] = float(r['Dist_km'])
        r['p0n'] = float(r['P0_norm'])
        r['z'] = float(r['Z_jack'])
        r['nsnp'] = int(r['nSNPs'])
        r['lat_a'], r['lon_a'] = float(r['Lat_A']), float(r['Lon_A'])
        r['lat_b'], r['lon_b'] = float(r['Lat_B']), float(r['Lon_B'])
        r['bp_a'], r['bp_b'] = float(r['DateBP_A']), float(r['DateBP_B'])
        r['cs'] = int(r['CrossSite'])
        r['cp'] = int(r['CrossPub'])
        rows.append(r)

ws = [r for r in rows if r['cs'] == 0]
xs = [r for r in rows if r['cs'] == 1]

xs_deg = Counter()
for r in xs:
    xs_deg[r['ID_A']] += 1
    xs_deg[r['ID_B']] += 1

holo = [r for r in xs if max(r['bp_a'], r['bp_b']) <= 7500
        and xs_deg[r['ID_A']] <= 3 and xs_deg[r['ID_B']] <= 3
        and not any(k in r['Pop_A'] or k in r['Pop_B']
                    for k in ('Jomon', 'SouthAfrica', 'Khoesan', 'California', 'PreCeramic', 'Taiwan'))]

plt.rcParams.update({
    'figure.facecolor': '#0d1117',
    'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#e6edf3',
    'text.color': '#e6edf3',
    'xtick.color': '#9da7b3',
    'ytick.color': '#9da7b3',
    'grid.color': '#262c36',
    'font.sans-serif': 'DejaVu Sans',
})

fig = plt.figure(figsize=(21, 11.5), dpi=175)
gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0],
                      hspace=0.28, wspace=0.24)
ax_map = fig.add_subplot(gs[:, 0])
ax_sc  = fig.add_subplot(gs[0, 1])
ax_bar = fig.add_subplot(gs[1, 1])

fig.suptitle(
    "SteppeCU v2 ancient-kin — Database-Wide Scan of 14,410 Unique Ancient Genomes in AADR v66 (16.37M Pairs in 2.6 s GPU = 3.62T pair-SNPs/s)",
    fontsize=14.6, fontweight='bold', color='#f0f6fc', y=0.972
)

# PANEL A: Eurasian Cross-Site Biological Kinship & Migration Arcs
eur_ws = [(r['lon_a'], r['lat_a']) for r in ws if -12 <= r['lon_a'] <= 105 and 28 <= r['lat_a'] <= 68]
if eur_ws:
    ew = np.array(eur_ws)
    ax_map.scatter(ew[:, 0], ew[:, 1], c='#30363d', s=14, alpha=0.55, edgecolors='none', zorder=1)

def draw_arc(ax, lon1, lat1, lon2, lat2, col, lw=2.0, ls='-', alpha=0.88, bend=0.18, zorder=5):
    t = np.linspace(0, 1, 50)
    mx, my = 0.5 * (lon1 + lon2), 0.5 * (lat1 + lat2)
    dx, dy = lon2 - lon1, lat2 - lat1
    dist = np.hypot(dx, dy)
    if dist < 1e-6:
        return
    nx, ny = -dy / dist, dx / dist
    if ny < 0:
        nx, ny = -nx, -ny
    cx = mx + nx * dist * bend
    cy = my + ny * dist * bend
    x = (1 - t)**2 * lon1 + 2 * (1 - t) * t * cx + t**2 * lon2
    y = (1 - t)**2 * lat1 + 2 * (1 - t) * t * cy + t**2 * lat2
    ax.plot(x, y, color=col, lw=lw, ls=ls, alpha=alpha, zorder=zorder)

deg_color = {
    'Identical/Twin': '#ff7b72',
    '1st-degree': '#ffd700',
    '1st-degree (PO)': '#ffd700',
    '1st-degree (FS)': '#ffd700',
    '2nd-degree': '#58a6ff',
    '3rd-degree': '#56d364',
}

eur_holo = [r for r in holo if -12 <= r['lon_a'] <= 105 and 28 <= r['lat_a'] <= 68
            and -12 <= r['lon_b'] <= 105 and 28 <= r['lat_b'] <= 68]
for r in eur_holo:
    col = deg_color.get(r['Degree'], '#56d364')
    lw = 2.6 if r['Degree'].startswith(('Identical', '1st')) else (2.0 if r['Degree'] == '2nd-degree' else 1.4)
    ls = '--' if r['Degree'] == 'Identical/Twin' else '-'
    draw_arc(ax_map, r['lon_a'], r['lat_a'], r['lon_b'], r['lat_b'], col, lw=lw, ls=ls, alpha=0.85, zorder=4)
    ax_map.scatter([r['lon_a'], r['lon_b']], [r['lat_a'], r['lat_b']],
                   c=col, s=36, edgecolors='#0d1117', lw=0.8, zorder=6)

callouts = [
    ('I30387.TW', 'BGD001.AG', 'Sargatka IA 2nd-deg + Triangle\n1,190 km (UNANNOT, cross-lab)', (72, 62.5), '#58a6ff'),
    ('DA55.SG', 'DA56.SG', 'Tian Shan Saka 2nd-deg\n610 km (26–93 BCE)', (72, 36.2), '#58a6ff'),
    ('KBS18.SG', 'TCS-18.SG', 'Hungarian Elite 1st-deg\n267 km (975–1050 CE, cross-lab)', (11, 52.8), '#ffd700'),
    ('SZAK-6.SG', 'I19076.AG', 'Hungarian Conqueror 2nd-deg\n97 km (UNANNOT, cross-lab)', (8, 41.2), '#58a6ff'),
    ('BSB002.AG', 'MJ-56.SG', 'Sarmatian 2nd-deg (KZ↔RU)\n160 km (UNANNOT, cross-lab)', (54, 45.2), '#58a6ff'),
    ('I18483.AG', 'I18276.AG', 'Armenia Lake Sevan LBA\n1st-deg (26–50 km, 1350 BCE)', (46, 35.2), '#ffd700'),
    ('VOR003.SG', 'NIK001.AG', 'Fatyanovo BA 2nd-deg\n58 km (UNANNOT, cross-lab)', (42, 63.0), '#58a6ff'),
    ('NEO77.SG', 'NEO80.SG', 'Omsk Eneolithic 2nd-deg\n85 km (UNANNOT, 3452 BCE)', (85, 51.5), '#58a6ff'),
    ('CGG_2_017691.SG', 'DA171.SG', 'Lithuania Identical/Dup\n43 km (UNANNOT, cross-lab)', (22, 62.5), '#ff7b72'),
    ('KD-29.SG', 'KD-29_OBH-52_twins.SG', 'Avar Identical Twins\n102 km (709–750 CE)', (27, 42.0), '#ff7b72'),
    ('I6107.SG', 'I6301.AG.TW', 'Volga Eneolithic 2nd-deg\n114 km (4844–5120 BCE)', (49, 57.5), '#58a6ff'),
    ('OST003.AG', 'TGM009.AG', 'Germany LN 3rd-deg\n125 km (UNANNOT, cross-lab)', (0.5, 58.2), '#56d364'),
]
pair_map = {(r['ID_A'], r['ID_B']): r for r in eur_holo}
pair_map.update({(r['ID_B'], r['ID_A']): r for r in eur_holo})

for a, b, txt, (tx, ty), col in callouts:
    r = pair_map.get((a, b))
    if not r:
        continue
    mx, my = 0.5 * (r['lon_a'] + r['lon_b']), 0.5 * (r['lat_a'] + r['lat_b'])
    ax_map.annotate(
        txt, (mx, my), xytext=(tx, ty), fontsize=7.6, fontweight='bold', color=col, ha='center',
        bbox=dict(boxstyle='round,pad=0.25', fc='#0d1117', ec=col, alpha=0.90, lw=0.9),
        arrowprops=dict(arrowstyle='->', color=col, lw=1.0, alpha=0.88), zorder=10
    )

bug_txt = (
    "Bonus AADR v66 QC Catch (off-map E. Siberia):\n"
    "• I8295.AG (Irkutsk) ↔ NEO230.SG (Chukotka)\n"
    "  Identical (P0_n=0.54, Z=53.0) 3,960 km apart!\n"
    "  Two different Russian sites named \"Ust'-Belaya\"\n"
    "  caused a 3,960 km geocoding/duplicate swap!"
)
ax_map.text(0.015, 0.02, bug_txt, transform=ax_map.transAxes, fontsize=7.8,
            color='#ff7b72', va='bottom', ha='left',
            bbox=dict(boxstyle='round,pad=0.35', fc='#0d1117', ec='#ff7b72', alpha=0.92, lw=1.0), zorder=11)

leg_m = [
    Line2D([0],[0], color='#ffd700', lw=2.6, label='1st-degree (Parent-Child / Sibling)'),
    Line2D([0],[0], color='#58a6ff', lw=2.0, label='2nd-degree (Half-Sib / Avuncular / Grandparent)'),
    Line2D([0],[0], color='#56d364', lw=1.5, label='3rd-degree (1st Cousin)'),
    Line2D([0],[0], color='#ff7b72', lw=2.2, ls='--', label='Identical Twins / Unflagged Duplicate'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#484f58', ls='', markersize=5, label='Within-site AADR Pedigrees (<25 km)'),
]
ax_map.legend(handles=leg_m, loc='upper right', fontsize=8.0, facecolor='#0d1117', edgecolor='#30363d', framealpha=0.92)
ax_map.set_xlim(-10, 98)
ax_map.set_ylim(31, 67)
ax_map.grid(True, linestyle='--', alpha=0.3)
ax_map.set_xlabel('Longitude (°E)', fontsize=10)
ax_map.set_ylabel('Latitude (°N)', fontsize=10)
ax_map.set_title(f'A. Eurasian Holocene Cross-Site Biological Kinship Network ({len(eur_holo)} Verified Pairs ≥ 25 km)',
                 fontsize=11.5, fontweight='bold', pad=8)

# PANEL B: P0_norm vs 5-cM Block-Jackknife Z-Score
ws_p0n = np.array([r['p0n'] for r in ws])
ws_z   = np.array([r['z']   for r in ws])
ax_sc.scatter(ws_p0n, ws_z, c='#484f58', s=6, alpha=0.35, edgecolors='none', rasterized=True,
              label=f'Within-site kin (n={len(ws):,})')

for deg, col, lbl in [
    ('3rd-degree', '#56d364', 'Cross-site 3rd-deg'),
    ('2nd-degree', '#58a6ff', 'Cross-site 2nd-deg'),
    ('1st-degree', '#ffd700', 'Cross-site 1st-deg'),
    ('Identical/Twin', '#ff7b72', 'Cross-site Twin/Dup'),
]:
    sub = [r for r in holo if r['Degree'].startswith(deg.split('/')[0])]
    if sub:
        ax_sc.scatter([r['p0n'] for r in sub], [r['z'] for r in sub],
                      c=col, s=34, alpha=0.92, edgecolors='#0d1117', lw=0.6, zorder=6,
                      label=f'{lbl} (n={len(sub)})')

for xval, lbl in [(0.625, 'Identical'), (0.8125, '1st-deg'), (0.90625, '2nd-deg'), (0.945, '3rd-deg')]:
    ax_sc.axvline(xval, color='#8b949e', ls=':', lw=1.0, alpha=0.7)
    ax_sc.text(xval - 0.008, 118, lbl, rotation=90, va='top', ha='right', fontsize=7.5, color='#9da7b3')

ax_sc.set_xlim(0.25, 0.96)
ax_sc.set_ylim(0, 195)
ax_sc.grid(True, linestyle='--', alpha=0.3)
ax_sc.legend(loc='upper right', fontsize=7.6, facecolor='#0d1117', edgecolor='#30363d', framealpha=0.9)
ax_sc.set_xlabel('Ancestry-Calibrated P0_norm = P0 / min(P0_bg_A, P0_bg_B)', fontsize=9.5)
ax_sc.set_ylabel('5-cM Block-Jackknife Z-score', fontsize=9.5)
ax_sc.set_title('B. Statistical Separation Across 4,959 Verified Ancient Kin Pairs', fontsize=11, fontweight='bold', pad=7)

# PANEL C: Highlighted Cross-Site Biological Relatives by Distance (km)
featured = [
    ("Sargatka IA (RU↔RU, UNANNOT)", 1190, '#58a6ff', '2nd-deg'),
    ("Tian Shan Saka (KG↔KG)", 610, '#58a6ff', '2nd-deg'),
    ("Patagonia Chile (CL↔CL, UNANNOT)", 466, '#58a6ff', '2nd-deg'),
    ("Hungarian Elite (HU↔HU, cross-lab)", 267, '#ffd700', '1st-deg'),
    ("Vanuatu Islands (VU↔VU, cross-lab)", 229, '#58a6ff', '2nd-deg'),
    ("Sarmatian Steppe (KZ↔RU, UNANNOT)", 160, '#58a6ff', '2nd-deg'),
    ("Germany Late Neo (DE↔DE, UNANNOT)", 125, '#56d364', '3rd-deg'),
    ("Armenia Beniamin↔Noratus (cross-lab)", 118, '#56d364', '3rd-deg'),
    ("Volga Saratov Eneo (RU↔RU, cross-lab)", 114, '#58a6ff', '2nd-deg'),
    ("Avar Identical Twins (HU↔HU)", 102, '#ff7b72', 'Twins'),
    ("Hungarian Conqueror (HU↔HU, UNANNOT)", 97, '#58a6ff', '2nd-deg'),
    ("Omsk Irtysh Eneo (RU↔RU, UNANNOT)", 85, '#58a6ff', '2nd-deg'),
    ("Early Avar Elite (HU↔HU, cross-lab)", 74, '#56d364', '3rd-deg'),
    ("Fatyanovo BA (RU↔RU, UNANNOT)", 58, '#58a6ff', '2nd-deg'),
    ("Armenia Lake Sevan LBA (AM↔AM)", 50, '#ffd700', '1st-deg'),
]
featured = featured[::-1]
y = np.arange(len(featured))
vals = [f[1] for f in featured]
cols = [f[2] for f in featured]
ax_bar.barh(y, vals, color=cols, alpha=0.85, edgecolor='#0d1117', height=0.72)
for yi, (_, v, col, tag) in enumerate(featured):
    ax_bar.text(v + 18, yi, f"{v:,} km  [{tag}]", va='center', ha='left', fontsize=7.6, color='#e6edf3', fontweight='bold')

ax_bar.set_yticks(y)
ax_bar.set_yticklabels([f[0] for f in featured], fontsize=8.0)
ax_bar.set_xlim(0, 1520)
ax_bar.grid(True, axis='x', linestyle='--', alpha=0.3)
ax_bar.set_xlabel('Great-Circle Distance Between Burial Sites (km)', fontsize=9.5)
ax_bar.set_title('C. Highlighted Cross-Site Biological Relatives (Verified 1st–3rd Degree)', fontsize=11, fontweight='bold', pad=7)

plt.subplots_adjust(left=0.05, right=0.985, top=0.91, bottom=0.065)
plt.savefig(OUT, dpi=175, facecolor='#0d1117')
print("Saved:", OUT)
