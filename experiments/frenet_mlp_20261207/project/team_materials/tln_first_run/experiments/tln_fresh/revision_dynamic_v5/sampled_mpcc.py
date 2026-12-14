"""Sampling MPCC: contour/lag tracking and progress optimization with exact PID/RK4.
Reference path is from static-map / perceived-obstacle DP, never obstacle ground truth.
Teacher/student share measurable inputs. No reverse or teleport recovery in teacher.
"""
from pathlib import Path
import sys,time
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent));sys.path.insert(0,str(root))
import numpy as np,yaml
from numba import njit
from physics import step
from frenet_guide import FrenetGuide
from scipy.interpolate import PchipInterpolator
from world import ROOT
from collision_geometry import WALL_MARGIN, OBSTACLE_COMFORT, WHEELBASE, footprint_gaps
from forward_connector import PREFERRED_WALL_CLEARANCE, connect
def perceived_geometry(w,state,scan,obstacles):
 boxes=np.array([[b['x'],b['y'],b.get('theta',0),b.get('half_size',.18)] for b in obstacles],float).reshape(-1,4);r=np.asarray(scan,dtype=float);a=np.linspace(-2.35,2.35,len(r))+state[4];origin=state[:2]+.27*np.array([np.cos(state[4]),np.sin(state[4])]);points=origin+r[:,None]*np.c_[np.cos(a),np.sin(a)];valid=np.isfinite(points).all(1)&np.isfinite(r)&(r>.05)&(r<7.)
 points=points[valid];points=points[w.clearance(points[:,0],points[:,1])>.10]
 if len(points)>48:points=points[np.linspace(0,len(points)-1,48).astype(int)]
 return np.r_[boxes,np.c_[points,np.zeros((len(points),2))]]
@njit(cache=True)
def clip(x,lo,hi):return min(hi,max(lo,x))
def acceleration_request(speed,target):
 # Recover the jerk-limiter request encoded in rollout's speed target. The
 # average acceleration after the actuator responds is a different state.
 return float(np.clip((target-speed)*(4.755 if target>=speed else 19.02),-3.5,5.))
@njit(cache=True)
def interpolate_knots(knots,j,horizon):
 position=j*(len(knots)-1.)/max(1,horizon-1);interval=min(len(knots)-2,int(position));fraction=position-interval
 return (1-fraction)*knots[interval]+fraction*knots[interval+1]
@njit(cache=True)
def footprint_gap(st,sdf,origin,res,ob):
 wall_gap,obstacle_gap=footprint_gaps(st,sdf,origin,res,ob)
 return min(wall_gap,obstacle_gap)
@njit(cache=True)
def rollout(st,previous,last_accel,ref,knots,params,sdf,origin,res,ob,horizon=24):
 state=st.copy();idx=0;cost=0.;queue0=previous[0];queue1=previous[0];prev=previous.copy();accel=last_accel;actions=np.zeros((horizon,2));trajectory=np.zeros((horizon,7));start_arc=ref[0,5];initial_wall_gap=footprint_gaps(st,sdf,origin,res,ob)[0];travelled=0.
 for j in range(horizon):
  best=1e20;begin=max(0,idx-3);end=min(len(ref),idx+18)
  for i in range(begin,end):
   dist=(state[0]-ref[i,0])**2+(state[1]-ref[i,1])**2
   if dist<best:best=dist;idx=i
  v=state[3];look=min(1.15,max(.60,.55+.15*v));target_idx=min(len(ref)-1,idx+int(look/.06));point=ref[target_idx];dx=point[0]-state[0];dy=point[1]-state[1];beta=0.
  if v>.5:beta=clip(params[4]*state[5]/v-v*state[5]/(params[0]*9.81*params[2]),-.25,.25)
  lateral=-np.sin(state[4]+beta)*dx+np.cos(state[4]+beta)*dy;kappa=2*lateral/max(dx*dx+dy*dy,.10);kus=(1/params[1]-1/params[2])/(params[0]*9.81)
  base=(params[3]+params[4]+kus*v*v)*kappa if v>.5 else np.arctan((params[3]+params[4])*kappa)
  offsets=interpolate_knots(knots,j,horizon);off=offsets[0];shift=offsets[1]
  # Limit steering slew at the 10 Hz control rate.  The previous .16 rad step
  # repeatedly drove the steering from lock to lock before the vehicle settled.
  delta=clip(base+off,max(-.36,prev[0]-.075),min(.36,prev[0]+.075));desired=max(0.,min(5.0,ref[idx,4]+shift));requested=clip(4*(desired-v),-3.5,5.);accel=clip(requested,accel-1.2,accel+1.2);target=clip(v+accel/(4.755 if accel>=0 else 19.02),0.,5.0);u=np.array([delta,target]);actions[j]=u
  for k in range(10):
   effective=queue0;queue0=queue1;queue1=delta;old_x=state[0];old_y=state[1];state=step(state,effective,target,params);travelled+=np.sqrt((state[0]-old_x)**2+(state[1]-old_y)**2)
   if k%5==4:
    wall_gap,obstacle_gap=footprint_gaps(state,sdf,origin,res,ob)
    # Recover a lost comfort margin without ever permitting a negative wall
    # clearance. State-estimation failure must not authorize wall penetration.
    # A stopped car may safely prepare steering before moving away from a
    # wall. Requiring improvement with elapsed time makes even that safe stop
    # infeasible; require comfort recovery with distance actually travelled.
    wall_floor=max(0.,min(WALL_MARGIN,initial_wall_gap-.02+.08*travelled))
    if wall_gap<wall_floor or obstacle_gap<0:return 1e6+1000*(horizon-j)+100*max(0.,wall_floor-wall_gap)+100*max(0.,-obstacle_gap),actions,trajectory
    wall_shortfall=max(0.,.20-wall_gap)
    cost+=20.*wall_shortfall*wall_shortfall+20.*max(0.,OBSTACLE_COMFORT-obstacle_gap)**2+.001/max(obstacle_gap+.015,.015)
  trajectory[j]=state
  co=np.cos(ref[idx,2]);si=np.sin(ref[idx,2]);ex=state[0]-ref[idx,0];ey=state[1]-ref[idx,1];ec=-si*ex+co*ey;el=co*ex+si*ey-max(v,0)*.1;heading=(state[4]+state[6]-ref[idx,2]+np.pi)%(2*np.pi)-np.pi
  # Strong steering-rate and heading damping prevents alternating CEM elites
  # from producing an under-damped left/right correction at speed.
  cost+=85*ec*ec+18*el*el+4.*heading*heading+1.5*(state[3]-ref[idx,4])**2+8.*(delta-prev[0])**2+.4*delta*delta+.015*accel*accel
  prev=u
 cost-=5*(ref[idx,5]-start_arc)
 return cost,actions,trajectory
@njit(cache=True)
def batch(st,previous,accel,ref,samples,params,sdf,origin,res,ob):
 costs=np.zeros(len(samples))
 for i in range(len(samples)):costs[i]=rollout(st,previous,accel,ref,samples[i],params,sdf,origin,res,ob)[0]
 return costs

def control_samples(mean,std,reference_speed,rng):
 samples=np.zeros((32,6,2));samples[0]=mean;samples[11]=.5*mean
 index=2
 # Keep genuine creep/slow commands even when the reference itself is slow.
 # Fixed -2.7 m/s offsets turned every "slow" connector seed into a stop.
 for speed in (0.,.15,.45):
  shift=-5.0 if speed==0. else min(0.,speed-reference_speed)
  for steer in (-.16,0.,.16):
   samples[index,:,0]=steer;samples[index,:,1]=shift;index+=1
 noise=rng.normal(size=(10,6,2))*std
 samples[12:22]=mean+noise;samples[22:]=mean-noise
 samples[:,:,0]=np.clip(samples[:,:,0],-.16,.16)
 samples[:,:,1]=np.clip(samples[:,:,1],-5.0,.2)
 return samples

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
def connector_reference(path, progress, sdf, origin, resolution, boxes):
 arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(path[:, :2], axis=0), axis=1))]
 distances = np.linspace(0., arc[-1], int(np.ceil(arc[-1] / .06)) + 1)
 body = np.interp(distances, arc, np.unwrap(path[:, 2]))
 smoothed = PchipInterpolator(arc, path[:, :2], axis=0)(distances)
 # Cubic interpolation can leave the corridor of the checked motion
 # primitives. Try their polyline before discarding the search result.
 polyline = np.column_stack([np.interp(distances, arc, axis) for axis in path[:, :2].T])
 for xy in (smoothed, polyline):
  direction = np.gradient(xy, distances, axis=0)
  angle = np.unwrap(np.arctan2(direction[:, 1], direction[:, 0]))
  curvature = np.gradient(angle, distances) / np.maximum(np.linalg.norm(direction, axis=1), .2)
  cap = np.minimum(.9, np.sqrt(2. * 1.5 * (arc[-1] - distances)))
  reference = np.c_[xy, angle, curvature, cap, progress + distances]
  if reference_safe(reference, body, sdf, origin, resolution, boxes):
   return reference, body
 return None, None


class SampledMPCC:
 def __init__(self,w,cruise=5.0,seed=123,*,minimum_cached_preview_m=0.):
  self.minimum_cached_preview_m=minimum_cached_preview_m
  self.w=w;self.cruise=cruise;cfg=yaml.safe_load((ROOT/'sim_params.yaml').read_text());keys=['mu','C_Sf','C_Sr','lf','lr','h','m','I','s_min','s_max','sv_min','sv_max','v_switch','a_max','v_min','v_max'];self.params=np.array([cfg[k] for k in keys],float);self.guide=FrenetGuide(w);self.previous=np.zeros(2);self.accel=0.;self.last_v=0.;self.knots=np.zeros((6,2));self.rng=np.random.default_rng(seed);self.s=None;self.last_plan=None;self.connector_reference=None;self.connector_body_yaw=None;self.reference_reused=False;self.stopped_updates=0;self.cached_guide_kind=None
 def reference(self,state,obstacles,s,force_connector=False):
  w=self.w;boxes=np.array([[b['x'],b['y'],b.get('theta',0.),b.get('half_size',.15)] for b in obstacles],float).reshape(-1,4)
  origin=np.array(w.mapcfg['origin'][:2]);resolution=w.mapcfg['resolution']
  self.reference_reused=False;self.reference_failure=None
  if self.connector_reference is not None and not force_connector:
   cached=self.connector_reference;index=int(np.argmin(np.sum((cached[:,:2]-state[:2])**2,axis=1)));tail=cached[index:].copy();body=self.connector_body_yaw[index:]
   lateral_error=float(np.linalg.norm(tail[0,:2]-state[:2]));heading_error=(state[4]-body[0]+np.pi)%(2*np.pi)-np.pi
   # Both guide kinds retain a safe corridor instead of changing obstacle
   # sides on small observation updates. Fast DP paths need enough remaining
   # distance for the 2.4 s rollout; low-speed connectors retain their 3 m gate.
   is_connector=self.cached_guide_kind=='forward_connector'
   required_extent=3. if is_connector else max(3.,2.4*max(state[3],0.)+.6)
   # A clear cached path may start across a wall or obstacle from the current
   # pose. Revalidate the join before reusing the tail.
   join_safe=True
   if is_connector:
    join=np.zeros((3,6))
    join[:,:2]=np.linspace(state[:2],tail[0,:2],3)
    angles=body[0]+np.linspace(heading_error,0.,3)
    join_safe=reference_safe(join,angles,w.signed,origin,resolution,boxes)
   if (tail[-1,5]-tail[0,5]>=required_extent and join_safe
       and lateral_error<(.14 if is_connector else .30)
       and abs(heading_error)<(.35 if is_connector else .6)
       and reference_safe(tail,body,w.signed,origin,resolution,boxes)):
    tail[:,5]+=s-tail[0,5]
    self.connector_reference=tail.copy();self.connector_body_yaw=body.copy();self.guide_kind=self.cached_guide_kind;self.reference_reused=True
    return tail
  self.connector_reference=None;self.connector_body_yaw=None
  ss,d,ok=self.guide.plan(state,obstacles,s)
  self.guide_kind='lateral_dp'
  # A truncated lateral path may end before a blocked corner. Search through
  # that corner early, and do not switch back to another truncated path while
  # following a connector. A full lateral route remains the preferred guide.
  if force_connector or not ok or ss[-1]-s<8.9:
   wall, obstacle=footprint_gaps(state,w.signed,origin,resolution,boxes)
   if wall<0. or obstacle<0.:
    self.reference_failure='initial_wall_overlap' if wall<0. else 'initial_obstacle_overlap'
    return None
   preview=s+np.arange(0.,6.01,.1);road=np.c_[w.xy(preview),w.tangent(preview)]
   self.reference_failure='connector_horizon'
   # Prefer clearance for tracking error. A tight corridor can still be
   # feasible under the physical envelope and its existing map/box buffers.
   for wall_floor in (PREFERRED_WALL_CLEARANCE,WALL_MARGIN,0.):
    path=connect(state,road,w.signed,origin,resolution,boxes,wall_floor)
    if len(path)<41:
     continue
    reference,body=connector_reference(path,s,w.signed,origin,resolution,boxes)
    if reference is None:
     self.reference_failure='connector_dense_clearance'
     continue
    self.guide_kind='forward_connector'
    self.connector_reference=reference.copy();self.connector_body_yaw=body.copy();self.cached_guide_kind=self.guide_kind
    self.reference_failure=None
    return reference
   return None
  reference,body=self.lateral_profile(s,ss,d)
  if not reference_safe(reference,body,w.signed,np.array(w.mapcfg['origin'][:2]),w.mapcfg['resolution'],boxes):
   return self.reference(state,obstacles,s,force_connector=True)
  self.connector_reference=reference.copy();self.connector_body_yaw=body.copy();self.cached_guide_kind=self.guide_kind
  return reference
 def lateral_profile(self,s,ss,d):
  w=self.w
  extent=min(8.4,ss[-1]-s);dense=s+np.arange(0,extent+.001,.06);offset=PchipInterpolator(ss,d)(dense);xy=w.xy(dense)+w.normal(dense)*offset[:,None];derivative=np.gradient(xy,.06,axis=0);angle=np.unwrap(np.arctan2(derivative[:,1],derivative[:,0]));curv=np.gradient(angle,.06)/np.maximum(np.linalg.norm(derivative,axis=1),.2);cap=np.minimum(self.cruise,np.sqrt(2.1/np.maximum(abs(curv),.025)))
  if ss[-1]-s<8.9:cap[-1]=0.
  # Use distance along the driven reference, including lateral detours.
  segment_lengths = np.linalg.norm(np.diff(xy, axis=0), axis=1)
  brake_limit = 2.0
  exit_accel_limit = 2.0
  for i in range(len(cap) - 2, -1, -1):
   cap[i] = min(cap[i], np.sqrt(cap[i+1]**2 + 2 * brake_limit * segment_lengths[i]))
  # Propagate the reachable exit speed from each upstream curvature limit.
  # Launch and current-state acceleration are handled by the dynamic rollout.
  for i, distance in enumerate(segment_lengths, start=1):
   cap[i] = min(cap[i], np.sqrt(cap[i-1]**2 + 2 * exit_accel_limit * distance))
  # DP checks its lattice edges. Interpolation can still cut an obstacle
  # corner, so validate the dense path with the DP's body-heading convention.
  reference=np.c_[xy,angle,curv,cap,dense];body=angle-.5*np.arctan(WHEELBASE*curv)
  return reference,body
 def extend_lateral_preview(self,tail,body,boxes,origin,resolution):
  tail_length=np.linalg.norm(np.diff(tail[:,:2],axis=0),axis=1).sum()
  missing=self.minimum_cached_preview_m-tail_length
  if missing<=1e-9:
   return tail,body

  w=self.w
  endpoint=tail[-1]
  progress=w.project(*endpoint[:2],hint=endpoint[5])
  for _ in range(3):
   tangent=w.path(progress%w.length,1)
   correction=np.dot(endpoint[:2]-w.xy(progress),tangent)
   progress+=float(np.clip(correction/max(np.dot(tangent,tangent),.1),-.2,.2))
  endpoint_state=np.array([endpoint[0],endpoint[1],0.,endpoint[4],body[-1],0.,0.])
  ss,d,ok=self.guide.plan(endpoint_state,(),progress)
  if not ok or ss[-1]-progress<8.9:
   return tail,body

  continuation,continuation_body=self.lateral_profile(progress,ss,d)
  arc=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(continuation[:,:2],axis=0),axis=1))]
  if arc[-1]<missing or np.linalg.norm(continuation[0,:2]-endpoint[:2])>.03:
   return tail,body

  last=int(np.searchsorted(arc,missing))
  extension=continuation[1:last+1].copy()
  step=extension[0,:2]-endpoint[:2]
  heading=np.arctan2(step[1],step[0])
  angle_change=(heading-endpoint[2]+np.pi)%(2*np.pi)-np.pi
  next_change=(extension[0,2]-heading+np.pi)%(2*np.pi)-np.pi
  if max(abs(angle_change),abs(next_change))>1.12*np.linalg.norm(step):
   return tail,body
  extension[:,5]+=endpoint[5]-progress
  extension_body=continuation_body[1:last+1]
  joined_headings=np.r_[body[-1],extension_body]
  joined_samples=np.concatenate((tail[-1:],extension))
  if not reference_safe(joined_samples,joined_headings,w.signed,origin,resolution,boxes):
   return tail,body

  combined=np.concatenate((tail,extension))
  # Keep the existing braking envelope feasible at the join.
  for i in range(len(tail)-1,-1,-1):
   distance=np.linalg.norm(combined[i+1,:2]-combined[i,:2])
   combined[i,4]=min(combined[i,4],np.sqrt(combined[i+1,4]**2+4.*distance))
  return combined,np.concatenate((body,extension_body))
 def act(self,state,scan,obstacles,s=None,scan_state=None):
  start=time.perf_counter();s=self.w.project(*state[:2],hint=self.s if s is None else s)
  # Project the latency-predicted vehicle, not the older sensor pose. Refine
  # between waypoints so the first DP edge remains a full forward interval.
  for _ in range(3):
   tangent=self.w.path(s%self.w.length,1);s+=float(np.clip(np.dot(state[:2]-self.w.xy(s),tangent)/max(np.dot(tangent,tangent),.1),-.2,.2))
  self.stopped_updates=self.stopped_updates+1 if abs(state[3])<.15 and self.previous[1]<.05 else 0
  restart=self.stopped_updates>=5
  if restart:self.stopped_updates=0;self.knots=np.zeros((6,2))
  self.s=s;ref=self.reference(state,obstacles,s,force_connector=restart);ob=perceived_geometry(self.w,state if scan_state is None else scan_state,scan,obstacles);origin=np.array(self.w.mapcfg['origin'][:2]);measured=state.copy()
  if state[3]>.5:measured[6]=np.clip(self.params[4]*state[5]/state[3]-state[3]*state[5]/(self.params[0]*9.81*self.params[2]),-.25,.25)
  else:measured[6]=0.
  self.last_v=state[3]
  if ref is None:
   self.previous=np.array([self.previous[0],0.]);self.last_plan=None;self.accel=acceleration_request(state[3],0.)
   return self.previous.copy(),{'ok':False,'status':'guide_unavailable','guide_ok':False,'acceleration_request':self.accel,'initial_gaps':list(footprint_gaps(measured,self.w.signed,origin,self.w.mapcfg['resolution'],ob)),'solve_ms':(time.perf_counter()-start)*1000,'plan':[],'reference':[],'actions':[]}
  mean=self.knots.copy();std=np.tile([.035,.35],(6,1));best_cost=1e30;best=None;feasible_counts=[];distinct_costs=[];reference_refined=False
  for iteration in range(3):
   # Antithetic pairs reduce random left/right bias while retaining the same
   # 32-rollout compute budget and deterministic mean/zero candidates.
   samples=control_samples(mean,std,float(ref[0,4]),self.rng)
   costs=batch(measured,self.previous,self.accel,ref,samples,self.params,self.w.signed,origin,self.w.mapcfg['resolution'],ob);order=np.argsort(costs);elite=samples[order[:8]]
   feasible_counts.append(int(np.sum(costs<1e6)));distinct_costs.append(int(len(np.unique(costs))))
   if costs[order[0]]<best_cost:best_cost=float(costs[order[0]]);best=samples[order[0]].copy()
   # Geometric DP feasibility does not imply dynamic trackability. Reconnect
   # within the remaining CEM iterations when every candidate fails, keeping
   # the same total budget of 3 x 32 rollouts and the same final safety checks.
   if best_cost>=1e6 and iteration<2 and (self.guide_kind=='lateral_dp' or self.reference_reused):
    previous_kind=self.guide_kind;previous_reused=self.reference_reused
    replacement=self.reference(state,obstacles,s,force_connector=True)
    if replacement is not None:
     ref=replacement;mean=np.zeros((6,2));std=np.tile([.035,.35],(6,1));best_cost=1e30;best=None;reference_refined=True
     continue
    self.guide_kind=previous_kind;self.reference_reused=previous_reused
   mean=elite.mean(0)
   std=np.maximum(elite.std(0),[.004,.03]) if feasible_counts[-1] else np.minimum(std*1.5,[.12,1.2])
  cost,actions,trajectory=rollout(measured,self.previous,self.accel,ref,best,self.params,self.w.signed,origin,self.w.mapcfg['resolution'],ob);ok=cost<1e6
  if ok:
   u=actions[0];positions=np.arange(6)+5./23.;self.knots=np.column_stack([np.interp(positions,np.arange(6),best[:,axis]) for axis in range(2)]);self.last_plan=trajectory
  # AckermannDrive.speed is a target speed, not a per-cycle velocity state.
  # When every rollout is unsafe, request a full forward stop.  The previous
  # fallback subtracted only ~0.18 m/s from the measured speed and could even
  # publish a multi-m/s target after a localization speed spike.
  else:u=np.array([self.previous[0],0.]);self.last_plan=None
  self.accel=acceleration_request(state[3],u[1]);self.previous=u.copy();return u,{'ok':bool(ok),'status':'sampling_contouring_progress' if ok else 'no_collision_free_rollout','guide_ok':True,'guide_kind':self.guide_kind,'reference_refined':reference_refined,'reference_reused':self.reference_reused,'reference_extent_m':float(ref[-1,5]-s),'feasible_counts':feasible_counts,'distinct_costs':distinct_costs,'acceleration_request':self.accel,'initial_gaps':list(footprint_gaps(measured,self.w.signed,origin,self.w.mapcfg['resolution'],ob)),'solve_ms':(time.perf_counter()-start)*1000,'cost':float(cost),'plan':trajectory.tolist() if ok else [],'reference':ref.tolist(),'actions':actions.tolist() if ok else []}
