import json, numpy as np
WP='/home/misys/frenet_mlp_source/experiments/frenet_mlp_20261207/project/maps/berlin/global_waypoints.json'
w=json.load(open(WP))['global_traj_wpnts_iqp']['wpnts']
S=np.array([p['s_m'] for p in w]); X=np.array([p['x_m'] for p in w]); Y=np.array([p['y_m'] for p in w])
c=[json.loads(l) for l in open('/home/misys/cmp/frenet_obs0/live.jsonl') if '"control"' in l]
pts=[]; bins={}
for a,b in zip(c,c[1:]):
    dt=b['wall_time']-a['wall_time']; x,y,v=a['state'][0],a['state'][1],a['state'][3]
    if not (0<dt<0.5) or abs(v)<0.05: continue
    i=int(np.argmin((X-x)**2+(Y-y)**2)); k=int(S[i])
    pts.append([round(x,3),round(y,3),round(v,3)])
    bins.setdefault(k,[0,0]); bins[k][0]+=dt; bins[k][1]+=1
json.dump({'pts':pts,'bins':{k:round(v[0]/9,3) for k,v in sorted(bins.items())},'raceline':[[round(a,3),round(b,3)] for a,b in zip(X,Y)],'S':[round(s,2) for s in S]},open('/tmp/corner.json','w'))
print(len(pts))
