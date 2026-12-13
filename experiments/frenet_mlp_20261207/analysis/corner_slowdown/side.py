import json, numpy as np
WP='/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/project/maps/berlin/global_waypoints.json'
w=json.load(open(WP))['global_traj_wpnts_iqp']['wpnts']
print('keys', sorted(w[0].keys()))
S=np.array([p['s_m'] for p in w]); X=np.array([p['x_m'] for p in w]); Y=np.array([p['y_m'] for p in w])
PSI=np.array([p.get('psi_rad',0) for p in w]); K=np.array([p.get('kappa_radpm',np.nan) for p in w])
DL=np.array([p.get('d_left',np.nan) for p in w]); DR=np.array([p.get('d_right',np.nan) for p in w])
c=[json.loads(l) for l in open('/home/misys/cmp/frenet_obs0/live.jsonl') if '"control"' in l]
out=[]
for r in c:
    x,y,v=r['state'][0],r['state'][1],r['state'][3]
    if abs(v)<0.05: continue
    i=int(np.argmin((X-x)**2+(Y-y)**2))
    if not (9<=S[i]<12): continue
    nx,ny=-np.sin(PSI[i]),np.cos(PSI[i])          # 진행방향 기준 왼쪽 법선 (psi가 진행방향일 때)
    d=(x-X[i])*nx+(y-Y[i])*ny                      # +: 레이스라인보다 왼쪽
    out.append((S[i],d,K[i],DL[i],DR[i],v))
o=np.array(out)
print('n',len(o))
print('kappa mean %.3f (+:좌회전, -:우회전 가정)'%np.nanmean(o[:,2]))
print('d mean %.3f m (+:레이스라인 왼쪽)'%o[:,1].mean())
print('left wall gap %.3f m, right wall gap %.3f m'%(np.nanmean(o[:,3]-o[:,1]),np.nanmean(o[:,4]+o[:,1])))
# psi 정의 확인: 레이스라인 진행방향과 psi 비교
j=int(np.argmin(abs(S-10.5))); dx,dy=X[j+1]-X[j],Y[j+1]-Y[j]
print('psi %.2f vs atan2 dir %.2f'%(PSI[j],np.arctan2(dy,dx)))
