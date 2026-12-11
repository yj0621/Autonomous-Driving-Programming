"""Shared measured inputs: four LiDAR frames, connected-map widths, four objects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from geometry_from_scan import fit_square, origin_inside_free_rays, refit_supported

from world import preprocess
from perception import nominal_steer as previous_nominal
SPEED_SCALE=4.5
class InputsWide:
 def __init__(self,w):self.w=w;self.ranges=[];self.masks=[];self.memory=[];self.obstacles=[];self.s=None;self.width_cache={};self.previous_v=None;self.dt=.1;self.previous_state=None;self.memory_reset=False
 def _uncached_width(self,s):
  w=self.w;ss=np.atleast_1d(s);p=w.xy(ss);n=w.normal(ss);ds=np.arange(.05,2.51,.05);result=[]
  for sign in [1,-1]:
   points=p[:,None,:]+sign*n[:,None,:]*ds[None,:,None];valid=w.clearance(points[:,:,0],points[:,:,1])>.13;width=np.zeros(len(ss))
   for i,row in enumerate(valid):
    bad=np.flatnonzero(~row);width[i]=ds[bad[0]] if len(bad) else 2.5
   result.append(width)
  return np.stack(result,axis=-1)
 def connected_width(self,s):
  values=np.atleast_1d(s);keys=[round(float(x%self.w.length),2) for x in values]
  for key in keys:
   if key not in self.width_cache:self.width_cache[key]=self._uncached_width(key)[0]
  return np.asarray([self.width_cache[key] for key in keys])
 def push(self,raw,state,last,s_hint=None):
  self.memory_reset=False
  if self.previous_state is not None:
   old=self.previous_state;heading=old[4]+.5*old[5]*self.dt;expected=old[:2]+old[3]*self.dt*np.array([np.cos(heading),np.sin(heading)]);yaw_error=(state[4]-old[4]-old[5]*self.dt+np.pi)%(2*np.pi)-np.pi
   if np.linalg.norm(state[:2]-expected)>.25 or abs(yaw_error)>.18:
    # Old map-frame surfaces are not consistent with a large localization
    # correction. Rebuild from current observations; do not move the vehicle.
    self.memory=[];self.ranges=[];self.masks=[];self.memory_reset=True
  self.previous_state=np.asarray(state).copy()
  w=self.w;s=w.project(*state[:2],hint=s_hint);self.s=s;f=w.route_features(state,previous_steer=last[0],s_hint=s);ds=np.array([0,.5,1,1.5,2,3,4,5]);f[16:32]=(self.connected_width(s+ds)/3).ravel();f[32]=state[3]/SPEED_SCALE
  scan=np.asarray(raw,dtype=float);angles=np.linspace(-2.35,2.35,len(scan));yaw=state[4];co,si=np.cos(yaw),np.sin(yaw);rotation=np.array([[co,-si],[si,co]]);origin=state[:2]+.27*np.array([co,si]);valid=np.isfinite(scan)&(scan>.15)&(scan<8.5);rr=np.nan_to_num(scan,nan=0.,posinf=30.,neginf=0.);points=origin+rr[:,None]*np.c_[np.cos(yaw+angles),np.sin(yaw+angles)];fg=valid&(w.clearance(points[:,0],points[:,1])>.18);mask=np.r_[fg,fg[-1]][::2].astype(np.float32)
  for m in self.memory:m['age']+=1
  ids=np.flatnonzero(fg)
  if len(ids):
   scan_gap=np.linalg.norm(np.diff(points[ids],axis=0),axis=1)
   breaks=np.flatnonzero((np.diff(ids)>2)|(scan_gap>.22))+1
   for group in np.split(ids,breaks):
    if len(group)<3:continue
    centre=np.median(points[group],axis=0);ray=centre-origin;cluster=points[group];centred=cluster-centre;_,_,axes=np.linalg.svd(centred,full_matrices=False);local=centred@axes.T;low,high=np.quantile(local,[.05,.95],axis=0);visible_radius=float(np.clip(np.max(high-low)/2,.06,.6));centre+=visible_radius*ray/max(np.linalg.norm(ray),.01);ahead=(w.track.s-s+w.length/2)%w.length-w.length/2;eligible=np.flatnonzero((ahead>-.8)&(ahead<8.5))
    j=eligible[np.argmin((w.track.x[eligible]-centre[0])**2+(w.track.y[eligible]-centre[1])**2)];so=float(w.track.s[j]);d=float(np.dot(centre-w.xy(so),w.normal(so)));line=w.xy(so)[None,:]+np.linspace(0,1,12)[:,None]*(centre-w.xy(so))[None,:]
    if abs(d)>1.8 or np.min(w.clearance(line[:,0],line[:,1]))<.12:continue
    match=next((m for m in self.memory
                if m['age']<=8 and np.linalg.norm(m['xy']-centre)<.35
                and abs((m.get('s',so)-so+w.length/2)%w.length-w.length/2)<.50
                and abs(m.get('d',d)-d)<.30),None)
    surface=points[group][::max(1,len(group)//30)]
    if match is None:
     fitted,theta,radius=fit_square(surface,centre,float(w.tangent(so)))
     if origin_inside_free_rays(scan,origin,yaw+angles,fitted,theta,radius):
      continue
     self.memory.append({'xy':fitted,'age':0,'points':surface,'frames':[surface],'theta':theta,'half_size':radius,'updates':0,'s':so,'d':d})
    else:
     match['age']=0;match['updates']+=1;match['s']=so;match['d']=d;match['frames']=(match.get('frames',[match['points']])+[surface])[-6:];combined=np.concatenate(match['frames']);match['points']=combined[np.linspace(0,len(combined)-1,min(160,len(combined))).astype(int)]
     if match['updates']%3==0:
      prior=(match['xy'],match['theta'],match['half_size'])
      fitted,theta,radius=fit_square(match['points'],*prior)
      if refit_supported(scan,origin,yaw+angles,(fitted,theta,radius),prior):
       match['xy']=fitted;match['theta']=theta;match['half_size']=float(np.clip(radius,prior[2]-.04,prior[2]+.04))
  # Sensor-pose jitter can create a second track for the same physical surface.
  # Suppress only tracks whose fitted centres and route positions overlap; real
  # separated obstacles remain independent.  Prefer the repeatedly updated,
  # tighter fit without using simulator obstacle identity or size.
  deduplicated=[]
  for candidate in sorted(self.memory,key=lambda m:(-m.get('updates',0),m.get('age',0),m.get('half_size',.2))):
   duplicate=False
   for accepted in deduplicated:
    # Centre overlap is sufficient here: two physical square obstacles cannot
    # occupy the same footprint, while route projection can jitter under the
    # sensor pose and must not prevent duplicate suppression.
    if np.linalg.norm(candidate['xy']-accepted['xy'])<.35:
     duplicate=True;break
   if not duplicate:deduplicated.append(candidate)
  self.memory=deduplicated
  # Retire remembered surfaces contradicted by repeated current free-space
  # measurements (e.g. an obstacle that is no longer present). Never erase a
  # track simply because it is occluded or outside the field of view.
  retained=[]
  for m in self.memory:
   if origin_inside_free_rays(scan,origin,yaw+angles,m['xy'],m['theta'],m['half_size']):
    continue
   relative=m['xy']-origin;distance=float(np.linalg.norm(relative));bearing=(np.arctan2(relative[1],relative[0])-yaw+np.pi)%(2*np.pi)-np.pi
   cone=.5*np.arctan2(m.get('half_size',.2),max(distance,.1));beam=np.flatnonzero(np.abs(angles-bearing)<cone)
   contradicted=(m['age']>0 and len(beam)>=3 and distance<7.
                 and np.median(rr[beam])>distance+1.415*m.get('half_size',.2)+.15)
   m['free_observations']=m.get('free_observations',0)+1 if contradicted else 0
   if m['age']<=30 and m['free_observations']<3:retained.append(m)
  self.memory=retained
  choices=[];observed=[]
  for m in self.memory:
   ahead=(w.track.s-s+w.length/2)%w.length-w.length/2;eligible=np.flatnonzero((ahead>-.8)&(ahead<8.5));j=eligible[np.argmin((w.track.x[eligible]-m['xy'][0])**2+(w.track.y[eligible]-m['xy'][1])**2)];so=float(w.track.s[j]);arc=float(ahead[j])
   delta=m['xy']-w.xy(so);direction=w.path(so,1);direction=direction/max(np.linalg.norm(direction),.01)
   if arc<-.7 or arc>8 or abs(float(np.dot(delta,direction)))>.30:continue
   d=float(np.dot(m['xy']-w.xy(so),w.normal(so)));line=w.xy(so)[None,:]+np.linspace(0,1,12)[:,None]*delta[None,:]
   if abs(d)>1.8 or np.min(w.clearance(line[:,0],line[:,1]))<.12:continue
   radius=float(m.get('half_size',.2))+.03;left,right=self.connected_width(so)[0];local=rotation.T@(m['xy']-state[:2]);descriptor=np.array([local[0]/6,local[1]/3,np.linalg.norm(local)/6,1.,(left-d-radius)/3,(right+d-radius)/3,d/2,arc/6],np.float32);choices.append((max(arc,0),descriptor,float(m.get("theta",w.tangent(so)))) );observed.append({'x':float(m['xy'][0]),'y':float(m['xy'][1]),'theta':float(m.get('theta',w.tangent(so))),'s':so,'half_size':radius})
  self.memory=[m for m in self.memory[-32:] if m['age']<=30];self.obstacles=observed;extra=np.zeros((4,8),np.float32)
  orientation=np.zeros((4,2),np.float32)
  for i,(_,b,theta) in enumerate(sorted(choices,key=lambda x:x[0])[:4]):extra[i]=b;orientation[i]=[np.cos(4*(theta-yaw)),np.sin(4*(theta-yaw))]
  distance=preprocess(raw)
  if not self.ranges:self.ranges=[distance.copy()]*3;self.masks=[mask.copy()]*3
  self.ranges=(self.ranges+[distance])[-4:];self.masks=(self.masks+[mask])[-4:];history=np.stack([np.stack([a,b],axis=-1) for a,b in zip(self.ranges,self.masks)])
  features=np.r_[f,extra.ravel(),(state[5]/5 if len(state)>5 else 0.),last[1]/SPEED_SCALE].astype(np.float32);preview=w.xy(s+np.array([6.,7.,8.,9.]))-state[:2];preview=preview@rotation;future_width=self.connected_width(s+np.array([6.,7.,8.,9.]));beta=0. if abs(state[3])<.5 else np.clip(.17145*state[5]/state[3]-state[3]*state[5]/(1.0489*9.81*5.4562),-.25,.25);acceleration=0. if self.previous_v is None else np.clip((state[3]-self.previous_v)/self.dt,-6.,6.);self.previous_v=float(state[3]);return history,np.r_[features,preview.ravel()/5,future_width.ravel()/3,beta/.25,acceleration/6,orientation.ravel(),state[2]/.4,self.dt/.1].astype(np.float32)

def nominal_steer(f):
 base=np.asarray(f[:34]).copy();base[32]*=SPEED_SCALE/2.8;return previous_nominal(base)
