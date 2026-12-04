"""Compact geometric guide information available without a Teacher solver."""
import numpy as np
GUIDE_DIM=66

def nominal_steering(reference,state,previous,params):
 if reference is None or len(reference)<2:return 0.
 xy=reference[:,:2];v=state[3];idx=np.argmin(np.sum((xy[:18]-state[:2])**2,axis=1));look=min(1.15,max(.6,.55+.15*v));point=xy[min(len(xy)-1,idx+int(look/.06))];dx,dy=point-state[:2]
 beta=np.clip(params[4]*state[5]/v-v*state[5]/(params[0]*9.81*params[2]),-.25,.25) if v>.5 else 0.
 lateral=-np.sin(state[4]+beta)*dx+np.cos(state[4]+beta)*dy;kappa=2*lateral/max(dx*dx+dy*dy,.10);kus=(1/params[1]-1/params[2])/(params[0]*9.81)
 base=(params[3]+params[4]+kus*v*v)*kappa if v>.5 else np.arctan((params[3]+params[4])*kappa)
 return float(np.clip(base,max(-.36,previous-.075),min(.36,previous+.075)))

def encode_guide(reference,measured_state,planned_state,previous_command,params):
 """16egoXY/9,16extentflags,16geometric-speed/3.8,nominalsteer/.36,valid."""
 if reference is None:return np.zeros(GUIDE_DIM,np.float32)
 arc=np.r_[0,np.cumsum(np.linalg.norm(np.diff(reference[:,:2],axis=0),axis=1))];ds=np.linspace(0,9,16)
 xy=np.column_stack([np.interp(ds,arc,reference[:,j]) for j in range(2)]);yaw=measured_state[4];rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
 speeds=np.interp(ds,arc,reference[:,4]);nominal=nominal_steering(reference,planned_state,previous_command[0],params)
 result=np.r_[((xy-measured_state[:2])@rotation/9).ravel(),ds<=arc[-1],speeds/3.8,nominal/.36,1.].astype(np.float32)
 assert result.shape==(GUIDE_DIM,) and np.isfinite(result).all()
 return result
