"""Sensor/map reference planner only: no MPCC solver, action search or command output.
The geometric reference method is copied verbatim from the frozen Teacher.
It does not reproduce CEM-triggered path refinement; that difference is measured.
"""
import numpy as np
from numba import njit
from scipy.interpolate import PchipInterpolator
from frenet_guide import FrenetGuide
from forward_connector import connect
from collision_geometry import WHEELBASE,footprint_gaps

@njit(cache=True)
def reference_safe(reference,body_yaw,sdf,origin,resolution,obstacles):
 for i in range(len(reference)):
  state=np.array([reference[i,0],reference[i,1],0.,0.,body_yaw[i],0.,0.])
  wall,obstacle=footprint_gaps(state,sdf,origin,resolution,obstacles)
  # Interpolation may lose a few millimetres of guide comfort without a
  # physical intersection. MPCC still enforces its original wall floor on
  # every dynamic rollout; do not reject an otherwise usable reference here.
  if wall<0. or obstacle<0.:return False
 return True

class SensorReferencePlanner:
 def __init__(self,w,cruise=3.5):
  self.w=w;self.cruise=cruise;self.guide=FrenetGuide(w);self.connector_reference=None;self.connector_body_yaw=None;self.reference_reused=False;self.cached_guide_kind=None;self.s=None;self.stopped_updates=0
 def plan(self,state,obstacles,progress_hint,previous_command):
  s=self.w.project(*state[:2],hint=self.s if progress_hint is None else progress_hint)
  for _ in range(3):
   tangent=self.w.path(s%self.w.length,1);s+=float(np.clip(np.dot(state[:2]-self.w.xy(s),tangent)/max(np.dot(tangent,tangent),.1),-.2,.2))
  self.stopped_updates=self.stopped_updates+1 if abs(state[3])<.15 and previous_command[1]<.05 else 0
  restart=self.stopped_updates>=5
  if restart:self.stopped_updates=0
  self.s=s
  return self.reference(state,obstacles,s,force_connector=restart)
 def reference(self,state,obstacles,s,force_connector=False):
  w=self.w;boxes=np.array([[b['x'],b['y'],b.get('theta',0.),b.get('half_size',.15)] for b in obstacles],float).reshape(-1,4);self.reference_reused=False
  if self.connector_reference is not None and not force_connector:
   cached=self.connector_reference;index=int(np.argmin(np.sum((cached[:,:2]-state[:2])**2,axis=1)));tail=cached[index:].copy();body=self.connector_body_yaw[index:]
   lateral_error=float(np.linalg.norm(tail[0,:2]-state[:2]));heading_error=(state[4]-body[0]+np.pi)%(2*np.pi)-np.pi
   # Both guide kinds retain a safe corridor instead of changing obstacle
   # sides on small observation updates. Fast DP paths need enough remaining
   # distance for the 2.4 s rollout; low-speed connectors retain their 3 m gate.
   required_extent=3. if self.cached_guide_kind=='forward_connector' else max(3.,2.4*max(state[3],0.)+.6)
   if tail[-1,5]-tail[0,5]>=required_extent and lateral_error<.30 and abs(heading_error)<.6 and reference_safe(tail,body,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],boxes):
    tail[:,5]+=s-tail[0,5];self.connector_reference=tail.copy();self.connector_body_yaw=body.copy();self.guide_kind=self.cached_guide_kind;self.reference_reused=True
    return tail
  self.connector_reference=None;self.connector_body_yaw=None
  ss,d,ok=self.guide.plan(state,obstacles,s)
  self.guide_kind='lateral_dp'
  # A truncated lateral path may end before a blocked corner. Search through
  # that corner early, and do not switch back to another truncated path while
  # following a connector. A full lateral route remains the preferred guide.
  if force_connector or not ok or ss[-1]-s<8.9:
   preview=s+np.arange(0.,6.01,.1);road=np.c_[w.xy(preview),w.tangent(preview)];boxes=np.array([[b['x'],b['y'],b.get('theta',0.),b.get('half_size',.15)] for b in obstacles],float).reshape(-1,4)
   path=connect(state,road,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],boxes)
   # A partial connector can end in a forward-only trap. Commit only a full
   # search horizon; stop before entering an unconnected prefix.
   if len(path)<41:return None
   self.guide_kind='forward_connector';arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(path[:,:2],axis=0),axis=1))];dense=np.arange(0.,arc[-1]+.001,.06);xy=PchipInterpolator(arc,path[:,:2],axis=0)(dense)
   # Contour/heading errors use the direction of centre motion, not body yaw.
   # The connector's slip-aware translation makes those directions differ.
   derivative=np.gradient(xy,.06,axis=0);angle=np.unwrap(np.arctan2(derivative[:,1],derivative[:,0]));curv=np.gradient(angle,.06)/np.maximum(np.linalg.norm(derivative,axis=1),.2);cap=np.full(len(dense),.9);cap[-1]=0.
   for i in range(len(cap)-2,-1,-1):cap[i]=min(cap[i],np.sqrt(cap[i+1]**2+2*1.5*.06))
   reference=np.c_[xy,angle,curv,cap,s+dense];body=np.interp(dense,arc,np.unwrap(path[:,2]))
   if not reference_safe(reference,body,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],boxes):return None
   self.connector_reference=reference.copy();self.connector_body_yaw=body.copy();self.cached_guide_kind=self.guide_kind
   return reference
  extent=min(8.4,ss[-1]-s);dense=s+np.arange(0,extent+.001,.06);offset=PchipInterpolator(ss,d)(dense);xy=w.xy(dense)+w.normal(dense)*offset[:,None];derivative=np.gradient(xy,.06,axis=0);angle=np.unwrap(np.arctan2(derivative[:,1],derivative[:,0]));curv=np.gradient(angle,.06)/np.maximum(np.linalg.norm(derivative,axis=1),.2);cap=np.minimum(self.cruise,np.sqrt(2.1/np.maximum(abs(curv),.025)))
  if ss[-1]-s<8.9:cap[-1]=0.
  # Continuous braking envelope; no arbitrary speed drop simply because an obstacle exists.
  for i in range(len(cap)-2,-1,-1):cap[i]=min(cap[i],np.sqrt(cap[i+1]**2+2*2.0*.06))
  # DP checks its lattice edges. Interpolation can still cut an obstacle
  # corner, so validate the dense path with the DP's body-heading convention.
  reference=np.c_[xy,angle,curv,cap,dense];body=angle-.5*np.arctan(WHEELBASE*curv)
  if not reference_safe(reference,body,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],boxes):
   return self.reference(state,obstacles,s,force_connector=True)
  self.connector_reference=reference.copy();self.connector_body_yaw=body.copy();self.cached_guide_kind=self.guide_kind
  return reference
