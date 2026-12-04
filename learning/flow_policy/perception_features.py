"""Sensor/map perception context, without an avoidance plan or teacher command."""
import numpy as np

PERCEPTION_DIM = 56


def perception_features(inputs, state):
    """32 local corridor widths + four tracked LiDAR obstacle descriptors (6 each)."""
    widths=inputs.connected_width(inputs.s+np.linspace(0.,9.,16)).ravel()/3.
    yaw=state[4];rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]])
    ordered=sorted(inputs.obstacles,key=lambda b:np.linalg.norm(np.array([b['x'],b['y']])-state[:2]))[:4]
    objects=np.zeros((4,6),dtype=np.float32)
    for i,b in enumerate(ordered):
        xy=(np.array([b['x'],b['y']])-state[:2])@rotation
        angle=4*(b.get('theta',0.)-yaw)
        objects[i]=[xy[0]/9.,xy[1]/3.,b['half_size'],np.cos(angle),np.sin(angle),1.]
    out=np.r_[widths,objects.ravel()].astype(np.float32)
    if out.shape!=(PERCEPTION_DIM,) or not np.isfinite(out).all():raise ValueError('Invalid perception features')
    return out
