#!/usr/bin/env python3
"""One sensor/map geometric planner and one learned Flow controller. No MPCC solver or controller switching."""
from pathlib import Path
import sys
BUNDLE=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(BUNDLE))
sys.path.insert(0,str(BUNDLE/'experiments/tln_fresh'))
sys.path.insert(0,str(BUNDLE/'experiments/tln_fresh/revision_dynamic_v5'))
sys.path.insert(0,str(BUNDLE/'guide_modules'))
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import yaml
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseWithCovarianceStamped
from ackermann_msgs.msg import AckermannDriveStamped
from world import World
from guided_policy import GuidedFlowPolicy
from guide_runtime_core import GuidedRuntimeObservations
from guide_warmup import warm_up
from inputs import InputsWide
from learning.flow_policy.runtime_core import RuntimeObservations


class BCLive(Node):
    def __init__(self,args):
        # Keep the existing infrastructure's audited controller identity.
        super().__init__('tln_fresh_v5')
        self.args=args;self.w=World();self.builder=RuntimeObservations(self.w)
        torch.set_num_threads(2)
        self.mode='guided_flow'
        self.policy=GuidedFlowPolicy(args.model,device=args.device)
        cfg=yaml.safe_load((BUNDLE/'sim_params.yaml').read_text())
        keys=['mu','C_Sf','C_Sr','lf','lr','h','m','I','s_min','s_max','sv_min','sv_max','v_switch','a_max','v_min','v_max']
        self.params=np.array([cfg[k] for k in keys],float)
        warm_start=time.perf_counter();warm_signatures=warm_up(self.params)
        warm_duration=time.perf_counter()-warm_start
        self.builder=self.make_builder()
        self.policy.predict(np.zeros((8,541),np.float32),np.zeros(self.policy.config.get('feature_dim',43),np.float32))
        self.scan_cache={};self.state_cache={};self.last=np.zeros(2);self.last_stamp=None
        self.origin=None;self.physics=0.;self.solve_estimate=.025;self.stale=False
        self.log=Path(os.environ['TLN_LOG_PATH']).open('a',buffering=1)
        self.pub=self.create_publisher(AckermannDriveStamped,'/sensor/drive_request',1)
        self.create_subscription(LaserScan,'/scan',self.scan_cb,qos_profile_sensor_data)
        self.create_subscription(Odometry,'/localization/odom',self.odom_cb,qos_profile_sensor_data)
        self.create_subscription(PoseWithCovarianceStamped,'/initialpose',self.pose_cb,10)
        self.create_timer(.01,self.tick)
        forbidden=[name for name in ('sampled_mpcc','controller','mpcc_primary','tensorflow') if name in sys.modules]
        if forbidden:raise RuntimeError(f'Unexpected controller imports: {forbidden}')
        self.event('warmup_complete',duration_s=warm_duration,signatures=warm_signatures)
        self.event('ready',planner='sensor_map_geometric_reference',controller='guide_conditioned_rectified_flow',mode=self.mode,protected=False,pose_source='sensor',device=str(self.policy.device),
                   parameter_device=str(next(self.policy.model.parameters()).device),mpcc_loaded=False,
                   action_dt_s=.1,horizon=24,execution_steps=1,
                   architecture=self.policy.config.get('architecture'),sample_dim=self.policy.config.get('sample_dim',2),
                   history_mode=self.policy.config.get('history_mode','strict'),
                   feature_dim=self.policy.config.get('feature_dim',43),
                   observation_version=self.policy.config.get('observation_version','physical_v1'),
                   sampler={k:self.policy.config[k] for k in ('euler_steps','noise_policy','noise_seed') if k in self.policy.config})
        print(self.mode.upper()+' ONLY READY',flush=True)

    def make_builder(self):
        return GuidedRuntimeObservations(self.w,InputsWide(self.w),self.params)

    def event(self,name,**fields):
        self.log.write(json.dumps(dict(event=name,wall_time=time.time(),physics_s=self.physics,
                                     time_source='sensor_stamp_elapsed',**fields))+'\n')

    def publish(self,command):
        msg=AckermannDriveStamped();msg.header.stamp=self.get_clock().now().to_msg()
        msg.drive.steering_angle=float(command[0]);msg.drive.speed=float(command[1])
        self.pub.publish(msg);self.last=np.asarray(command).copy()

    def scan_cb(self,msg):
        stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        self.scan_cache[stamp]=np.asarray(msg.ranges)
        self.scan_cache=dict(list(self.scan_cache.items())[-20:])

    def odom_cb(self,msg):
        stamp=msg.header.stamp.sec*10**9+msg.header.stamp.nanosec
        q=msg.pose.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z))
        v=msg.twist.twist.linear.x;rate=msg.twist.twist.angular.z
        steer=float(np.clip(math.atan(.3302*rate/v),-.4189,.4189)) if abs(v)>.3 else float(self.last[0])
        self.state_cache[stamp]=np.array([msg.pose.pose.position.x,msg.pose.pose.position.y,steer,v,yaw,rate,0.])
        self.state_cache=dict(list(self.state_cache.items())[-20:])

    def pose_cb(self,msg):
        self.builder=self.make_builder();self.policy.observations.reset()
        self.last_stamp=None;self.scan_cache.clear();self.state_cache.clear()
        self.event('pose_reset_observed')

    def tick(self):
        if not Path(os.environ['TLN_ARM_FILE']).exists():self.publish(np.zeros(2));return
        common=self.scan_cache.keys()&self.state_cache.keys()
        if not common:return
        stamp=max(common);now_ns=self.get_clock().now().nanoseconds
        age=(now_ns-stamp)*1e-9
        if age<0 or age>.2:
            self.publish(np.zeros(2))
            if not self.stale:
                self.event('sensor_stop',reason='stale_pair',age_s=age)
                self.policy.observations.reset();self.builder=self.make_builder()
            self.stale=True;return
        self.stale=False
        if self.last_stamp is not None and (stamp-self.last_stamp)*1e-9<.095:return
        self.last_stamp=stamp
        if self.origin is None:self.origin=stamp
        self.physics=(stamp-self.origin)*1e-9
        start=time.perf_counter();state=self.state_cache[stamp];scan=self.scan_cache[stamp]
        row=self.builder.build(scan,state,self.last,stamp,now_ns,self.solve_estimate)
        chunk=self.policy.observe(row)
        status='history_warmup' if chunk is None else self.mode+'_only'
        command=np.zeros(2) if chunk is None else chunk[0]
        if not np.isfinite(command).all():
            self.publish(np.zeros(2));raise RuntimeError('Non-finite BC command')
        # Policy output bounds are enforced before physical-unit conversion.
        self.publish(command)
        elapsed=time.perf_counter()-start
        self.solve_estimate=.8*self.solve_estimate+.2*min(elapsed,.10)
        row.update(command=command.tolist(),mode=self.mode,latency_ms=elapsed*1000,
                   prediction=[] if chunk is None else chunk.tolist(),
                   guard={'status':status,'intervened':False,'source':self.mode,'mpcc_called':False})
        if chunk is not None and getattr(self.policy,'sample_dim',2)==4:
            row['predicted_positions_ego_m']=self.policy.last_trajectory[0].tolist()
            row['predicted_positions_frame']='measured_ego'
        row['sampling']={'euler_steps':self.policy.config['euler_steps'],
                         'noise_seed':self.policy.config['noise_seed'],
                         'representation':self.policy.config['representation'],
                         'guide_unavailable_count':self.policy.last_unavailable_count}
        if chunk is not None and not row['guide']['available']:
            row['guard']['status']='guide_unavailable_stop'
        self.event('control',**row)


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',required=True)
    p.add_argument('--policy',choices=['flow'],default='flow')
    p.add_argument('--device',choices=['cpu'],default='cpu');args=p.parse_args()
    rclpy.init();node=BCLive(args)
    try:rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        if rclpy.ok():node.publish(np.zeros(2))
        node.destroy_node()
        if rclpy.ok():rclpy.shutdown()


if __name__=='__main__':main()
