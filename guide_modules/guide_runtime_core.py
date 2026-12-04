"""Runtime adapter using one perception state for both neural and guide features.
No ROS, ground-truth subscription, Teacher solver or action optimizer is imported.
The caller supplies the same static map/physics configuration as preprocessing.
"""
import time
import numpy as np
from learning.flow_policy.runtime_core import RuntimeObservations
from guide_only import SensorReferencePlanner
from context_features import encode_guide
from physics import step

class GuidedRuntimeObservations(RuntimeObservations):
 def __init__(self,world,perception,params):
  if perception is None:raise ValueError('Guided policy needs sensor perception')
  super().__init__(world,perception);self.params=np.asarray(params,float);self.guide=SensorReferencePlanner(world)
 def build(self,scan,state,previous_command,stamp,now_ns,solve_estimate):
  row=super().build(scan,state,previous_command,stamp,now_ns,solve_estimate)
  planned=np.asarray(state,float).copy();previous=np.asarray(previous_command,float)
  for _ in range(row['compensated_latency_steps']):planned=step(planned,*previous,self.params)
  start=time.perf_counter();reference=self.guide.plan(planned,self.perception.obstacles,self.s,previous)
  features=encode_guide(reference,np.asarray(state),planned,previous,self.params)
  row['guide_features']=features.tolist()
  row['guide']={'available':reference is not None,'kind':getattr(self.guide,'guide_kind',None),'reused':self.guide.reference_reused,'latency_ms':(time.perf_counter()-start)*1000,'source':'sensor_map_geometric_reference','mpcc_called':False}
  return row
