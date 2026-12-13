"""frenet 주행 기록에서 느린 구간 분석: 구간(s 1m)별 실제 속도, MLP 원명령 속도, 최종 명령 속도, 투영(안전장치) 개입률, 랩당 체류시간."""
import json, sys, math
import numpy as np
WP = '/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/project/maps/berlin/global_waypoints.json'
w = json.load(open(WP))['global_traj_wpnts_iqp']['wpnts']
S = np.array([p['s_m'] for p in w]); X = np.array([p['x_m'] for p in w]); Y = np.array([p['y_m'] for p in w])
VX = np.array([p.get('vx_mps', np.nan) for p in w]); L = S[-1]
runs = sys.argv[1:]
rows = []
for run in runs:
    c = [json.loads(l) for l in open(f'/home/misys/cmp/{run}/live.jsonl') if '"control"' in l]
    for a, b in zip(c, c[1:]):
        dt = b['wall_time'] - a['wall_time']
        if not (0 < dt < 0.5): continue
        x, y, v = a['state'][0], a['state'][1], a['state'][3]
        if abs(v) < 0.05: continue                      # 정지(출발 전·정체) 제외
        i = int(np.argmin((X - x) ** 2 + (Y - y) ** 2))
        g = a['guard']
        rows.append((S[i], dt, v, g.get('raw_command', [0, np.nan])[1], a['command'][1],
                     1.0 if g.get('projected') else 0.0, g.get('predicted_margin_m', np.nan), VX[i], run))
r = np.array([t[:8] for t in rows], float)
bins = np.arange(0, L + 1, 1.0)
idx = np.digitize(r[:, 0], bins) - 1
laps = {'frenet_obs0': 9, 'frenet_obs1': 8, 'frenet_obs3': 7, 'frenet_s601526rec_obs5': 7}
nl = sum(laps.get(x, 1) for x in runs)
out = []
for k in range(len(bins) - 1):
    m = idx == k
    if m.sum() < 5: continue
    out.append((bins[k], r[m, 1].sum() / nl, r[m, 2].mean(), np.nanmean(r[m, 3]), r[m, 4].mean(), r[m, 5].mean(), np.nanmean(r[m, 6]), np.nanmean(r[m, 7])))
out = np.array(out)
print(f'runs={runs} track={L:.1f}m laps={nl}  lap_time_sum={out[:,1].sum():.2f}s')
print(' s(m)  t/lap  v_act  v_mlp  v_cmd  proj%  margin  v_raceline')
for o in sorted(out, key=lambda o: -o[1])[:12]:
    print(f'{o[0]:5.0f} {o[1]:6.2f} {o[2]:6.2f} {o[3]:6.2f} {o[4]:6.2f} {100*o[5]:5.0f} {o[6]:7.2f} {o[7]:7.2f}')
# 연속 느린 구간 요약: 실제 속도 < 1.5 m/s
slow = out[out[:, 2] < 1.5]
if len(slow):
    print(f'v<1.5m/s 구간 s={slow[:,0].min():.0f}~{slow[:,0].max()+1:.0f}m, 랩당 {slow[:,1].sum():.2f}s, 평균 v_act {slow[:,2].mean():.2f}, v_mlp {np.nanmean(slow[:,3]):.2f}, v_cmd {slow[:,4].mean():.2f}, 투영 {100*slow[:,5].mean():.0f}%, raceline {np.nanmean(slow[:,7]):.2f}')
    # 그 구간을 레이스라인 속도의 70%로 달렸다면 절약되는 시간(가정)
    seg_len = len(slow) * 1.0
    print(f'참고: 해당 {seg_len:.0f}m를 평균 2.0m/s로 통과하면 랩당 {slow[:,1].sum() - seg_len/2.0:.2f}s 단축(단순 계산)')
xy = [(X[np.argmin(abs(S - s0))], Y[np.argmin(abs(S - s0))]) for s0 in (slow[:,0].min(), slow[:,0].max())] if len(slow) else []
print('구간 시작/끝 좌표(map):', [(round(a,2), round(b,2)) for a, b in xy])
