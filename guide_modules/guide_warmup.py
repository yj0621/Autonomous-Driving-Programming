"""Compile guide/dynamics kernels on synthetic geometry before enabling driving.
These arrays are only compiler inputs; no map coordinate or driving rule is used.
"""
import numpy as np
from frenet_guide import search as lateral_search
from forward_connector import connect,search as connector_search
from guide_only import reference_safe
from physics import step

def signature_counts():
 return {name:len(fn.signatures) for name,fn in [('lateral_search',lateral_search),('connect',connect),('connector_search',connector_search),('reference_safe',reference_safe),('physics_step',step)]}

def warm_up(params):
 sdf=np.full((128,128),5.,dtype=np.float64);origin=np.zeros(2,dtype=np.float64);resolution=.1;obstacles=np.empty((0,4),np.float64)
 state=np.array([1.,1.,0.,1.,0.,0.,0.]);road=np.c_[1.+np.arange(37)*.25,np.ones(37)];normal=np.tile([0.,1.],(37,1))
 lateral_search(road,normal,state[:2],float(state[4]),0.,sdf,origin,resolution,obstacles)
 connector_road=np.c_[1.+np.arange(61)*.1,np.ones(61),np.zeros(61)];connect(state,connector_road,sdf,origin,resolution,obstacles)
 ref=np.array([[1.,1.,0.,0.,1.,0.],[1.06,1.,0.,0.,1.,.06]])
 reference_safe(ref,np.zeros(2),sdf,origin,resolution,obstacles)
 step(state,np.float64(0.),np.float64(1.),np.asarray(params,np.float64))
 return signature_counts()
