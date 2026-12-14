"""Train a new Frenet MLP from recorded Berlin MPCC teacher demonstrations.

This script initializes every parameter from a seeded random distribution. It
does not load any prior model, checkpoint, optimizer state, or normalizer.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = [Path(f'/tmp/frenet_mlp_review/runs/v5teacher_seed{seed}_obs{obs}/live.jsonl')
        for seed, obs in ((602101, 1), (602103, 3), (602105, 5))]
OUT = HERE / 'frenet_mlp_weights.npz'
ART = HERE / 'training_data_v5'
ART.mkdir(exist_ok=True)
CORNER_START, CORNER_FULL, CORNER_END, CORNER_RELEASE = 9.65, 10.45, 12.60, 13.40
CORNER_FLOOR_MPS = 1.55

def forward(p, x):
    h0 = np.maximum(x @ p['0.weight'].T + p['0.bias'], 0)
    h1 = np.maximum(h0 @ p['2.weight'].T + p['2.bias'], 0)
    return h1 @ p['4.weight'].T + p['4.bias'], (x, h0, h1)

def floor_at(station, length):
    s = station % length
    if s < CORNER_START or s >= CORNER_RELEASE: return 0.0
    if s < CORNER_FULL: z = (s-CORNER_START)/(CORNER_FULL-CORNER_START)
    elif s <= CORNER_END: z = 1.0
    else: z = (CORNER_RELEASE-s)/(CORNER_RELEASE-CORNER_END)
    z = min(1.0,max(0.0,z)); return CORNER_FLOOR_MPS*z*z*(3-2*z)

def point_lateral(obj, waypoints, xy, yaw):
    point=np.array([float(obj['x']),float(obj['y'])]); i=int(np.argmin(np.sum((xy-point)**2,axis=1)))
    normal=np.array([-np.sin(yaw[i]),np.cos(yaw[i])]); return float(np.dot(point-xy[i],normal))

def main():
    sample_file = ART / 'teacher_samples.npz'
    rebuild = os.environ.get('TLN_REBUILD_V5_DATA') == '1'
    if sample_file.exists() and not rebuild:
        with np.load(sample_file) as data:
            x = data['input_raw'].astype(np.float32)
            y = data['targets_physical'].astype(np.float32)
            metadata = data['metadata'].astype(np.float32)
            corner_blocked = data['corner_blocked'].astype(bool)
            obstacle_gap_m = data['obstacle_gap_m'].astype(np.float32)
            labels_adjusted = bool(data['corner_labels_adjusted']) if 'corner_labels_adjusted' in data.files else False
    else:
        wp_path = HERE.parents[7] / 'stack_master/maps/berlin/global_waypoints.json'
        wp = json.loads(wp_path.read_text())['global_traj_wpnts_iqp']['wpnts']
        waypoint_xy=np.asarray([[p['x_m'],p['y_m']] for p in wp]); waypoint_yaw=np.asarray([p['psi_rad'] for p in wp])
        track_length=float(wp[-1]['s_m'])
        xs, ys, meta = [], [], []
        blocked_rows=[]; gap_rows=[]
        for path in RUNS:
            if not path.exists():
                raise FileNotFoundError(path)
            for line in path.open():
                try: row = json.loads(line)
                except json.JSONDecodeError: continue
                if row.get('event') != 'control': continue
                t = row.get('teacher') or {}; raw = t.get('training_input_raw'); a = t.get('actions')
                if not t.get('ok') or not raw or len(raw) != 145 or not a or len(a) < 8: continue
                state = row.get('state') or []
                if len(state) < 4: continue
                target = np.zeros((8, 3), np.float32)
                act = np.asarray(a[:8], np.float32)
                target[:, 1] = act[:, 1] - float(state[3])
                target[:, 2] = act[:, 0]
                is_blocked=[]; future_s=float(row.get('route_s') or 0.0)
                objects=row.get('objects') or []
                object_route=[(float(obj.get('s',future_s)),point_lateral(obj,wp,waypoint_xy,waypoint_yaw))
                              for obj in objects if obj.get('s') is not None and obj.get('x') is not None and obj.get('y') is not None]
                gaps=[]
                for k in range(8):
                    future_s=(future_s+max(float(act[k,1]),0.0)*.1)%track_length
                    blocked=False; gap=track_length
                    for object_s,d in object_route:
                        ds=(object_s-future_s)%track_length
                        if 0.0<ds<15.0 and abs(d)<1.0: gap=min(gap,ds)
                        if 0.0<=ds<=3.2 and abs(d)<.78: blocked=True
                    is_blocked.append(blocked)
                    gaps.append(gap if gap<track_length else np.inf)
                xs.append(np.asarray(raw, np.float32)); ys.append(target.ravel())
                meta.append([int(path.parent.name.split('obs')[-1]), float(row.get('route_s') or 0), float(state[3])])
                blocked_rows.append(is_blocked); gap_rows.append(gaps)
        x = np.asarray(xs, np.float32); y = np.asarray(ys, np.float32); metadata = np.asarray(meta, np.float32)
        corner_blocked=np.asarray(blocked_rows,bool); obstacle_gap_m=np.asarray(gap_rows,np.float32)
        labels_adjusted = False
    if len(x) < 500: raise RuntimeError(f'not enough fresh teacher samples: {len(x)}')
    # The MPCC teacher occasionally requests a near stop at the bottom corner
    # even with a clear path. Replace only those clear-corner speed labels with
    # a smooth, curvature-compatible 1.55 m/s floor; preserve obstacle braking.
    wp_path = HERE.parents[7] / 'stack_master/maps/berlin/global_waypoints.json'
    wp = json.loads(wp_path.read_text())['global_traj_wpnts_iqp']['wpnts']; track_length=float(wp[-1]['s_m'])
    targets=y.reshape(-1,8,3).copy()
    if not labels_adjusted:
        for i in range(len(x)):
            future_s=float(metadata[i,1]); current_speed=float(metadata[i,2])
            for k in range(8):
                speed=max(0.0,current_speed+float(targets[i,k,1]))
                future_s=(future_s+speed*.1)%track_length
                floor=floor_at(future_s,track_length)
                if floor>0 and not corner_blocked[i,k]:
                    targets[i,k,1]=max(speed,floor)-current_speed
    y=targets.reshape(-1,24)
    # Deterministic shuffled holdout; no feature or label data from old model.
    rng = np.random.default_rng(505)
    order = rng.permutation(len(x)); cut = max(1, int(.85 * len(x)))
    train, valid = order[:cut], order[cut:]
    xm = x[train].mean(0); xsig = np.maximum(x[train].std(0), 1e-3)
    ym = y[train].mean(0); ysig = np.maximum(y[train].std(0), 1e-3)
    xn = (x - xm) / xsig; yn = (y - ym) / ysig
    dims = (145, 128, 64, 24)
    params = {}
    for layer, fan_in, fan_out in ((0,dims[0],dims[1]),(2,dims[1],dims[2]),(4,dims[2],dims[3])):
        params[f'{layer}.weight'] = rng.normal(0, np.sqrt(2/fan_in), (fan_out,fan_in)).astype(np.float32)
        params[f'{layer}.bias'] = np.zeros(fan_out,np.float32)
    initial = {k:v.copy() for k,v in params.items()}
    names=tuple(params); m={k:np.zeros_like(v) for k,v in params.items()}; v={k:np.zeros_like(a) for k,a in params.items()}
    weights=np.tile(np.array([.02,2.0,1.0],np.float32),8)
    best={k:a.copy() for k,a in params.items()}; best_loss=float('inf'); best_epoch=0; step=0; history=[]
    def loss(ids):
        z,_=forward(params,xn[ids]); e=(z-yn[ids]).reshape(-1,8,3)
        return float(np.mean(e*e*np.array([.02,2.,1.],np.float32)[None,None,:]))
    for epoch in range(350):
        epoch_order=rng.permutation(train)
        for start in range(0,len(epoch_order),128):
            ids=epoch_order[start:start+128]; xb=xn[ids]; yb=yn[ids]
            z,(x0,h0,h1)=forward(params,xb); dz=2*(z-yb)*weights[None,:]/24/len(ids)
            g={}; g['4.weight']=dz.T@h1; g['4.bias']=dz.sum(0)
            d1=(dz@params['4.weight'])*(h1>0); g['2.weight']=d1.T@h0; g['2.bias']=d1.sum(0)
            d0=(d1@params['2.weight'])*(h0>0); g['0.weight']=d0.T@x0; g['0.bias']=d0.sum(0)
            step+=1
            for k in names:
                m[k]=.9*m[k]+.1*g[k]; v[k]=.999*v[k]+.001*g[k]**2
                params[k]-=8e-4*(m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8)
        vl=loss(valid); history.append({'epoch':epoch+1,'validation_weighted_mse':vl})
        if vl < best_loss:
            best_loss=vl; best_epoch=epoch+1; best={k:a.copy() for k,a in params.items()}
        elif epoch+1-best_epoch >= 30: break
    params=best
    np.savez_compressed(OUT,x_mean=xm,x_std=xsig,y_mean=ym.reshape(8,3),y_std=ysig.reshape(8,3),**params)
    np.savez_compressed(ART/'teacher_samples.npz',input_raw=x,targets_physical=y,metadata=metadata,
                        corner_blocked=corner_blocked,obstacle_gap_m=obstacle_gap_m,
                        corner_labels_adjusted=np.array(True),
                        train_indices=train,validation_indices=valid)
    summary={'method':'from_scratch_random_initialization','seed':505,'architecture':list(dims),
      'recording_sessions':[{'map':'berlin','seed':seed,'obstacles':obs} for seed,obs in ((602101,1),(602103,3),(602105,5))],
      'samples':len(x),'train_samples':len(train),'validation_samples':len(valid),'validation_weighted_mse':best_loss,
      'best_epoch':best_epoch,'fresh_normalizer':True,'loaded_previous_weights':False,
      'corner_floor_speed_mps':CORNER_FLOOR_MPS,
      'obstacle_conditions':sorted(set(metadata[:,0].astype(int).tolist())),'history':history}
    (ART/'training_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='history'},indent=2))

if __name__=='__main__': main()
