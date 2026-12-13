import json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle
from PIL import Image

D = sys.argv[1]
plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
INK, MUTED, GRID = '#1b2430', '#5a6573', '#d9dee4'
ACCENT = '#c2410c'      # 강조(느린 구간) 1색
BASE = '#9fb3c8'        # 기본 막대

d = json.load(open(f'{D}/corner.json'))
pts = np.array(d['pts']); rl = np.array(d['raceline'])
img = np.asarray(Image.open(f'{D}/berlin.png').convert('L'))
res, ox, oy = 0.04, -9.285232, -21.2166344
h, w = img.shape
ext = [ox, ox + w * res, oy, oy + h * res]

# 그림 1: 실제 주행 경로를 속도로 색칠 (순차 단일 색상: 연함=느림, 진함=빠름)
fig, ax = plt.subplots(figsize=(6.2, 6.2), dpi=200)
ax.imshow(img, cmap='gray', extent=ext, origin='upper', vmin=0, vmax=255, alpha=0.35)
seg = np.stack([pts[:-1, :2], pts[1:, :2]], axis=1)
jump = np.linalg.norm(pts[1:, :2] - pts[:-1, :2], axis=1) < 0.6
lc = LineCollection(seg[jump], cmap='Blues', norm=plt.Normalize(0, 3.5), linewidths=2.2)
lc.set_array(pts[:-1, 2][jump])
ax.add_collection(lc)
cx, cy = 2.0, -17.15
ax.add_patch(Circle((cx, cy), 1.1, fill=False, ec=ACCENT, lw=2))
ax.annotate('느린 구간 (s 9~12m)\n랩당 약 3.4초\n0.6~0.8m/s', xy=(cx - 0.9, cy - 0.6), xytext=(cx - 2.2, cy - 2.4),
            color=ACCENT, fontsize=9, fontweight='bold', ha='right', va='top',
            bbox=dict(boxstyle='round,pad=0.3', fc='white', ec='none', alpha=0.85),
            arrowprops=dict(arrowstyle='-', color=ACCENT, lw=1.2))
ax.set_xlim(rl[:, 0].min() - 1.5, rl[:, 0].max() + 1.5); ax.set_ylim(rl[:, 1].min() - 1.5, rl[:, 1].max() + 1.5)
ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
for s in ax.spines.values(): s.set_visible(False)
cb = fig.colorbar(lc, ax=ax, fraction=0.035, pad=0.02)
cb.set_label('실제 속도 (m/s)', color=MUTED, fontsize=8); cb.ax.tick_params(labelsize=7, colors=MUTED); cb.outline.set_visible(False)
ax.set_title('장애물 0개 · 9랩 실제 주행 경로 (색 = 속도)', fontsize=10, color=INK, loc='left')
fig.tight_layout(); fig.savefig(f'{D}/fig_map.png', bbox_inches='tight'); plt.close(fig)

# 그림 2: 레이스라인 진행거리 1m 구간별 랩당 체류시간
b = {int(k): v for k, v in d['bins'].items()}
ks = np.array(sorted(b)); vs = np.array([b[k] for k in ks])
fig, ax = plt.subplots(figsize=(7.2, 2.6), dpi=200)
col = [ACCENT if 9 <= k <= 11 else BASE for k in ks]
ax.bar(ks + 0.5, vs, width=0.82, color=col, edgecolor='none')
ax.annotate('s 9~12m: 3.4초', xy=(10.5, vs[ks == 11][0]), xytext=(15, vs.max() * 0.92), fontsize=9, color=ACCENT,
            fontweight='bold', arrowprops=dict(arrowstyle='-', color=ACCENT, lw=1))
ax.set_xlabel('레이스라인 진행거리 s (m) — 한 바퀴 48.8m', fontsize=8, color=MUTED)
ax.set_ylabel('랩당 체류시간 (초)', fontsize=8, color=MUTED)
ax.tick_params(labelsize=7, colors=MUTED)
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
ax.set_xlim(0, ks.max() + 1)
ax.set_title(f'1m 구간별 랩당 체류시간 (합계 {vs.sum():.1f}초)', fontsize=10, color=INK, loc='left')
fig.tight_layout(); fig.savefig(f'{D}/fig_bins.png', bbox_inches='tight'); plt.close(fig)
print('ok')
