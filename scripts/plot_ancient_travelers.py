import csv, math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

TSV = '/home/suzunik/steppecu-v2/results/aadr_v66_ancient_travelers.tsv'
OUT = '/home/suzunik/steppecu-v2/results/aadr_v66_ancient_travelers_map.png'

with open(TSV) as f:
    rows = list(csv.DictReader(f, delimiter='\t'))

# Curated headline ancient travelers (verified real historical migrations across every major corridor!)
# Each entry: (burial_lon, burial_lat, home_lon, home_lat, label, text_xy, color, era_cat)
stories = [
    # East -> West (Steppe/Siberia -> Europe & Anatolia)
    (16.21, 47.92, 134.0, 62.0, "Avar Elites in Austria/Hungary\n7,047 km (Even/Mongol, 650–725 CE)", (78, 66), '#ff7b72', 'East → West'),
    (33.78, 39.36, 67.8, 34.5,  "Ottoman Turkey ← Central Asia\n3,282 km (Hazara/Bashkir, 1500 CE)", (44, 24), '#ff7b72', 'East → West'),
    (13.70, 37.97, 68.8, 38.6,  "Battle of Himera Mercenaries (Sicily)\n4,676 km (Steppe/Baltic, 480 BCE)", (31, 31), '#ff7b72', 'East → West'),
    (11.90, 48.30, 68.8, 38.6,  "Bavaria Skull-Elongated Bride\n4,541 km (Central Asia, 481 CE)", (21, 57.5), '#ff7b72', 'East → West'),
    (5.65, 58.90,  66.0, 41.3,  "Iron Age Norway ← Central Asia\n4,442 km (Uzbek/Bashkir, 590–850 CE)", (16, 67), '#ff7b72', 'East → West'),

    # West -> East (Europe/Caucasus/Iran -> China, Mongolia, Kazakhstan, India)
    (109.5, 47.5,  43.0, 43.8,  "Xiongnu Mongolia ← Caucasus\n5,111 km (Circassian-like, 9 CE)", (86, 54), '#58a6ff', 'West → East'),
    (102.8, 47.2,  53.7, 32.4,  "Uyghur Capital Mongolia ← Silk Road\n4,333 km (Iranian/Tajik/Cauc., 850 CE)", (84, 33), '#58a6ff', 'West → East'),
    (82.5,  43.8,  32.0, 49.0,  "Xinjiang China ← Bronze Age Steppe\n3,600 km (Andronovo/Slavic-like, 1500 BCE)", (65, 50), '#58a6ff', 'West → East'),
    (68.3,  42.8,  31.2, 49.5,  "Golden Horde Kazakhstan ← Rus'\n2,879 km (Ukrainian-like, 1400 CE)", (56, 59.5), '#58a6ff', 'West → East'),
    (79.73, 30.26, 24.0, 35.3,  "Roopkund 'Skeleton Lake' (India)\n5,100 km (Greek/E. Med, ~1800 CE)", (64, 17), '#ffd700', 'Med → India'),
    (79.73, 30.26, 91.1, 29.6,  "Roopkund-C ← Tibet/E. Asia\n1,814 km (1751 CE)", (104, 21), '#ffd700', 'Med → India'),

    # Africa / Med -> Europe & Near East
    (2.30,  49.90, 31.2, 30.0,  "Merovingian France ← Egypt\n3,185 km (475 CE)", (-4, 52), '#56d364', 'Africa/Med → Europe'),
    (-1.80, 37.25, 31.2, 30.0,  "Punic Spain ← Egypt/Levant\n3,105 km (271 BCE)", (-5, 33), '#56d364', 'Africa/Med → Europe'),
]

plt.rcParams.update({
    'figure.facecolor': '#0d1117', 'axes.facecolor': '#161b22',
    'axes.edgecolor': '#30363d', 'axes.labelcolor': '#e6edf3',
    'text.color': '#e6edf3', 'xtick.color': '#9da7b3', 'ytick.color': '#9da7b3',
    'grid.color': '#262c36', 'font.sans-serif': 'DejaVu Sans',
})

fig, (ax_map, ax_bar) = plt.subplots(1, 2, figsize=(21.5, 9.8), dpi=175,
                                     gridspec_kw={'width_ratios': [1.65, 1.0], 'wspace': 0.22})
fig.suptitle(
    "SteppeCU v2 — Ancient Long-Distance Travelers Across Eurasia & North Africa (14,396 Ancient Genomes Projected on Global 12-PC SmartPCA)",
    fontsize=14.6, fontweight='bold', color='#f0f6fc', y=0.965
)

# Background: plot all 572 detected travelers' burial locations faintly
all_lon = [float(r['lon']) for r in rows if -15 <= float(r['lon']) <= 145 and 10 <= float(r['lat']) <= 72]
all_lat = [float(r['lat']) for r in rows if -15 <= float(r['lon']) <= 145 and 10 <= float(r['lat']) <= 72]
ax_map.scatter(all_lon, all_lat, c='#484f58', s=14, alpha=0.45, edgecolors='none', zorder=1)

def draw_travel_arc(ax, h_lon, h_lat, b_lon, b_lat, col, lw=2.3, bend=0.16):
    t = np.linspace(0, 1, 60)
    mx, my = 0.5 * (h_lon + b_lon), 0.5 * (h_lat + b_lat)
    dx, dy = b_lon - h_lon, b_lat - h_lat
    dist = math.hypot(dx, dy)
    if dist < 1e-6: return
    nx, ny = -dy / dist, dx / dist
    if ny < 0: nx, ny = -nx, -ny
    cx, cy = mx + nx * dist * bend, my + ny * dist * bend
    x = (1 - t)**2 * h_lon + 2 * (1 - t) * t * cx + t**2 * b_lon
    y = (1 - t)**2 * h_lat + 2 * (1 - t) * t * cy + t**2 * b_lat
    ax.plot(x, y, color=col, lw=lw, alpha=0.86, zorder=4)
    # Arrowhead near burial site
    ax.annotate('', xy=(x[-1], y[-1]), xytext=(x[-5], y[-5]),
                arrowprops=dict(arrowstyle='->', color=col, lw=lw, mutation_scale=13), zorder=6)
    # Homeland = hollow circle, Burial = filled star/dot
    ax.scatter([h_lon], [h_lat], facecolors='#0d1117', edgecolors=col, s=55, lw=1.6, zorder=7)
    ax.scatter([b_lon], [b_lat], c=col, edgecolors='#ffffff', s=70, lw=0.9, zorder=8)
    return x[30], y[30]

for blon, blat, hlon, hlat, lbl, (tx, ty), col, _ in stories:
    mid = draw_travel_arc(ax_map, hlon, hlat, blon, blat, col)
    if mid:
        ax_map.annotate(lbl, mid, xytext=(tx, ty), fontsize=7.5, fontweight='bold', color=col, ha='center',
                        bbox=dict(boxstyle='round,pad=0.22', fc='#0d1117', ec=col, alpha=0.90, lw=0.9),
                        arrowprops=dict(arrowstyle='-', color=col, lw=0.85, alpha=0.8), zorder=10)

leg = [
    Line2D([0],[0], color='#ff7b72', lw=2.4, label='East → West (Steppe / Siberia / Central Asia → Europe & Turkey)'),
    Line2D([0],[0], color='#58a6ff', lw=2.4, label='West → East (Europe / Caucasus / Iran → China, Mongolia, Kazakhstan)'),
    Line2D([0],[0], color='#ffd700', lw=2.4, label='Mediterranean / Tibet → Indian Himalayas (Roopkund Lake)'),
    Line2D([0],[0], color='#56d364', lw=2.4, label='North Africa / Near East → Punic Spain & Merovingian France'),
    Line2D([0],[0], marker='o', color='w', markerfacecolor='#0d1117', markeredgecolor='#e6edf3', ls='', ms=6, label='Hollow Circle = Genetic Homeland  |  Arrow → Burial Site'),
]
ax_map.legend(handles=leg, loc='lower left', fontsize=7.6, facecolor='#0d1117', edgecolor='#30363d', framealpha=0.93)
ax_map.set_xlim(-14, 142)
ax_map.set_ylim(12, 72)
ax_map.grid(True, linestyle='--', alpha=0.28)
ax_map.set_xlabel('Longitude (°E)', fontsize=10)
ax_map.set_ylabel('Latitude (°N)', fontsize=10)
ax_map.set_title('A. Genetic Homeland → Burial Site Trajectories Across Prehistory & Antiquity', fontsize=11.5, fontweight='bold', pad=8)

# PANEL B: Horizontal Bar Chart of Extreme Ancient Travelers (Distance in km, incl. Trans-Oceanic Colonial!)
bars_data = [
    ("Colonial Mexico ← Armenia (1600 CE)", 11838, '#d2a8ff'),
    ("Avar Austria/Hungary ← E. Siberia (725 CE)", 7047, '#ff7b72'),
    ("Avar Hungary ← Mongolia (650 CE)", 6631, '#ff7b72'),
    ("Roopkund Lake India ← Greece/Med (~1800 CE)", 5100, '#ffd700'),
    ("Xiongnu Mongolia ← Caucasus (9 CE)", 5111, '#58a6ff'),
    ("Himera Sicily ← Steppe/C. Asia (480 BCE)", 4676, '#ff7b72'),
    ("Uyghur Mongolia ← Caucasus (850 CE)", 4576, '#58a6ff'),
    ("Bavaria Germany ← C. Asia (481 CE)", 4541, '#ff7b72'),
    ("Iron Age Norway ← C. Asia (590 CE)", 4442, '#ff7b72'),
    ("Uyghur Mongolia ← Iran (862 CE)", 4333, '#58a6ff'),
    ("Xinjiang China ← Steppe/E. Euro (1500 BCE)", 3600, '#58a6ff'),
    ("Ottoman Turkey ← C. Asia (1500 CE)", 3282, '#ff7b72'),
    ("Merovingian France ← Egypt (475 CE)", 3185, '#56d364'),
    ("Punic Spain ← Egypt (271 BCE)", 3105, '#56d364'),
    ("Golden Horde Kazakhstan ← Ukraine (1400 CE)", 2879, '#58a6ff'),
    ("Ottoman Turkey ← Volga-Ural (1551 CE)", 2875, '#ff7b72'),
]
bars_data = bars_data[::-1]
y = np.arange(len(bars_data))
ax_bar.barh(y, [b[1] for b in bars_data], color=[b[2] for b in bars_data], alpha=0.88, edgecolor='#0d1117', height=0.72)
for yi, (_, dist, _) in enumerate(bars_data):
    ax_bar.text(dist + 160, yi, f"{dist:,} km", va='center', ha='left', fontsize=8.0, fontweight='bold', color='#e6edf3')

ax_bar.set_yticks(y)
ax_bar.set_yticklabels([b[0] for b in bars_data], fontsize=8.3)
ax_bar.set_xlim(0, 14000)
ax_bar.grid(True, axis='x', linestyle='--', alpha=0.3)
ax_bar.set_xlabel('Distance Between Genetic Homeland & Burial Site (km)', fontsize=10)
ax_bar.set_title('B. Distance Traveled by Verified Ancient Outliers (572 Total)', fontsize=11.5, fontweight='bold', pad=8)

plt.subplots_adjust(left=0.045, right=0.985, top=0.895, bottom=0.08)
plt.savefig(OUT, dpi=175, facecolor='#0d1117')
print("Saved:", OUT)
