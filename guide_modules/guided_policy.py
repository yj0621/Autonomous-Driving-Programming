"""One guide-conditioned Rectified Flow controller; no planner/Teacher imports.
The external sensor/map planner supplies66causal features. The residual variant
predicts first-steering correction around the guide nominal; later steering and
all speed coordinates retain the existing absolute representation.
"""
from pathlib import Path
import numpy as np
import torch
from learning.flow_policy.rectified_flow import RectifiedFlow,fixed_latent
from learning.flow_policy.observations import ObservationEncoder
from learning.flow_policy.schema import denormalize
FEATURE_DIM=165
GUIDE_NOMINAL_INDEX=163
GUIDE_VALID_INDEX=164
RESIDUAL_SCALE_RAD=.16
STEERING_SLEW_RAD=.075
REPRESENTATIONS=('guided_absolute_v1','guided_first_residual_v1')

def canonical_to_flow(actions,features,representation):
 if representation not in REPRESENTATIONS:raise ValueError('Unknown representation')
 out=actions.clone()
 if representation=='guided_first_residual_v1':
  out[:,0,0]=(actions[:,0,0]-features[:,GUIDE_NOMINAL_INDEX])*.36/RESIDUAL_SCALE_RAD
 return out

def flow_to_canonical(raw,features,representation):
 if representation not in REPRESENTATIONS:raise ValueError('Unknown representation')
 out=raw.clone()
 if representation=='guided_first_residual_v1':
  out[:,0,0]=features[:,GUIDE_NOMINAL_INDEX]+raw[:,0,0]*RESIDUAL_SCALE_RAD/.36
 return out

def executable_actions(raw,features,representation):
 canonical=flow_to_canonical(raw,features,representation).clamp(-1,1)
 # One common actuator envelope for both candidates, derived from Teacher.
 low=(features[:,3]-STEERING_SLEW_RAD/.36).clamp(-1,1)
 high=(features[:,3]+STEERING_SLEW_RAD/.36).clamp(-1,1)
 canonical[:,0,0]=torch.minimum(torch.maximum(canonical[:,0,0],low),high)
 # No connected reference means a forward stop, never another controller.
 unavailable=features[:,GUIDE_VALID_INDEX]<.5
 canonical[unavailable,:,1]=-1.
 canonical[unavailable,0,0]=features[unavailable,3].clamp(-1,1)
 return canonical

def initialize_from_base(checkpoint,device='cpu'):
 saved=torch.load(checkpoint,map_location=device,weights_only=True);c=saved['config']
 assert c['feature_dim']==99 and c.get('sample_dim',2)==2 and c['architecture']=='rectified_flow_v1'
 model=RectifiedFlow(c['width'],c['depth'],FEATURE_DIM,2).to(device)
 state={k:v.clone() for k,v in saved['state_dict'].items()}
 old=state['state_encoder.0.weight'];extended=old.new_zeros((old.shape[0],FEATURE_DIM));extended[:,:99]=old;state['state_encoder.0.weight']=extended
 model.load_state_dict(state)
 return model,saved

class GuidedObservationEncoder:
 def __init__(self,history_mode='repeat_initial'):
  self.base=ObservationEncoder(history_mode,perception=True)
 def reset(self):self.base.reset()
 def push(self,row):
  original=self.base.push(row)
  if original is None:return None
  guide=np.asarray(row['guide_features'],np.float32)
  if guide.shape!=(66,) or not np.isfinite(guide).all():raise ValueError('Missing guide input')
  return original[0],np.r_[original[1],guide].astype(np.float32)

class GuidedFlowPolicy:
 def __init__(self,checkpoint,device='cpu',allow_untrained=False):
  self.device=torch.device(device)
  if self.device.type=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
  saved=torch.load(checkpoint,map_location=self.device,weights_only=True);self.config=c=saved['config']
  if not c.get('trained',False) and not allow_untrained:raise ValueError('Untrained contract checkpoint cannot be deployed')
  assert c['architecture']=='guide_conditioned_rectified_flow_v1' and c['feature_dim']==FEATURE_DIM
  assert c['horizon']==24 and c['action_dt_s']==.1 and c['euler_steps']==2 and c['noise_seed']==42
  assert c['representation'] in REPRESENTATIONS and c['residual_scale_rad']==RESIDUAL_SCALE_RAD and c['steering_slew_rad']==STEERING_SLEW_RAD
  self.model=RectifiedFlow(c['width'],c['depth'],FEATURE_DIM,2).to(self.device).eval();self.model.load_state_dict(saved['state_dict'])
  self.noise=fixed_latent(2,42).to(self.device);self.observations=GuidedObservationEncoder(c['history_mode'])
 @torch.inference_mode()
 def predict(self,scan,features):
  scan=torch.as_tensor(np.asarray(scan),dtype=torch.float32,device=self.device);features=torch.as_tensor(np.asarray(features),dtype=torch.float32,device=self.device)
  if scan.ndim==2:scan=scan.unsqueeze(0);features=features.unsqueeze(0)
  assert features.shape[-1]==FEATURE_DIM
  raw=self.model.sample(scan,features,self.noise.expand(len(scan),-1,-1),2)
  if not torch.isfinite(raw).all():raise RuntimeError('Nonfinite Flow result')
  self.last_unavailable_count=int((features[:,GUIDE_VALID_INDEX]<.5).sum())
  return denormalize(executable_actions(raw,features,self.config['representation']).cpu().numpy())
 def observe(self,row):
  encoded=self.observations.push(row)
  return None if encoded is None else self.predict(*encoded)[0]
