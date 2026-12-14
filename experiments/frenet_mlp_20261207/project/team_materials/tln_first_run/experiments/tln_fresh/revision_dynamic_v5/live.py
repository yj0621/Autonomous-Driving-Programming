from rclpy.executors import ExternalShutdownException
"""ROS controller with sensor-only state and LiDAR obstacle inference by default.
Sensor odometry stamps drive control; simulator state is an explicit legacy debug option.
"""
import os
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL','3');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from pathlib import Path
import sys,time,math,json,argparse
root=Path(__file__).resolve().parent;sys.path.insert(0,str(root.parent));sys.path.insert(0,str(root))
import numpy as np,rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data,QoSProfile,DurabilityPolicy
from sensor_msgs.msg import LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Point,PoseWithCovarianceStamped,PoseArray
from std_msgs.msg import String,Float64MultiArray
from ackermann_msgs.msg import AckermannDriveStamped
from visualization_msgs.msg import Marker
from world import World
from inputs import InputsWide
from sampled_mpcc import SampledMPCC
from physics import step
from controller import Controller
from mpcc_primary import MPCCPrimaryController
from sensor_gate import SensorGate
from warmup import warmup
class Live(Node):
 def __init__(self,args):
  super().__init__('tln_fresh_v5');self.args=args;self.w=World();self.state=None;self.scan=None;self.physics=0.;self.steer=0.;self.control_time=-1.;self.scan_time=0.;self.odom_time=0.;self.previous_xy=None;self.last=np.zeros(2);self.s=None;self.collision='none';self.collision_since=None;self.reset_time=time.monotonic();self.started=False;self.gate=SensorGate();self.solve_estimate=.025;self.scene_signature=None;self.pose_cache={};self.scan_cache={};self.physics_cache={};log_path=Path(os.environ.get('TLN_LOG_PATH',str(root/'results/live_v5.jsonl')));log_path.parent.mkdir(parents=True,exist_ok=True);self.log=open(log_path,'a',buffering=1)
  if args.mode in ('teacher','frenet-mlp'):self.features=94;self.clear()
  else:
   import tensorflow as tf
   tf.config.threading.set_intra_op_parallelism_threads(2);tf.config.threading.set_inter_op_parallelism_threads(1)
   requested=os.environ.get('TLN_INFERENCE_DEVICE','gpu');gpus=tf.config.list_physical_devices('GPU')
   if requested=='gpu' and not gpus:raise RuntimeError('GPU inference requested but TensorFlow has no usable GPU; refusing CPU fallback')
   for gpu in gpus:tf.config.experimental.set_memory_growth(gpu,True)
   tf.config.set_soft_device_placement(False)
   device='/GPU:0' if requested=='gpu' else '/CPU:0'
   with tf.device(device):
    self.model=tf.keras.models.load_model(root/args.model,compile=False);self.features=int(self.model.inputs[1].shape[-1])
    def predict(h,f):
     with tf.device(device):return self.model([h,f],training=False)
    self.predict=tf.function(predict,input_signature=[tf.TensorSpec((None,4,541,2),tf.float32),tf.TensorSpec((None,self.features),tf.float32)])
    probe=self.predict(tf.zeros((1,4,541,2)),tf.zeros((1,self.features)));probe.numpy()
   if requested=='gpu' and 'GPU:0' not in probe.device:raise RuntimeError('TLN warmup output is not on GPU')
   self.event('inference_device',requested=requested,output_device=probe.device,
              variable_devices=sorted(set(v.device for v in self.model.weights)),tensorflow=tf.__version__,
              gpu_details=[tf.config.experimental.get_device_details(g) for g in gpus])
   print('TLN INFERENCE DEVICE',probe.device,flush=True);self.clear()
  self.event('warmup_started');warmup_start=time.perf_counter();warmup(self.w) if args.mode!='frenet-mlp' else self.warmup_mlp();self.event('warmup_complete',duration_s=time.perf_counter()-warmup_start)
  drive_topic='/sensor/drive_request' if os.environ.get('TLN_POSE_SOURCE','sensor')=='sensor' else '/drive'
  self.pub=self.create_publisher(AckermannDriveStamped,drive_topic,1);self.pose=self.create_publisher(PoseWithCovarianceStamped,'/initialpose',10);self.debug=self.create_publisher(String,'/tln/control_debug',1);self.final_plan_pub=self.create_publisher(Marker,'/tln/mpcc/final_trajectory',1)
  self.sensor_only=os.environ.get('TLN_POSE_SOURCE','sensor')=='sensor';self.sensor_origin=None
  scan_topic=os.environ.get('TLN_SCAN_TOPIC','/scan')
  paired=scan_topic=='/localization/registered_scan' and self.sensor_only
  observation_qos=QoSProfile(depth=10) if paired else qos_profile_sensor_data
  self.create_subscription(LaserScan,scan_topic,self.lidar,observation_qos)
  self.create_subscription(Odometry,'/localization/odom' if self.sensor_only else '/car_state/odom_GT',self.odom,observation_qos)
  if not self.sensor_only:
   self.create_subscription(Float64MultiArray,'/sim/physics_state',self.clock_cb,1);self.create_subscription(Float64MultiArray,'/sim/physics_state_stamped',self.stamped_clock_cb,1);self.create_subscription(String,'/sim/collision',self.collision_cb,10);self.create_subscription(PoseArray,'/sim/obstacles',self.scene_cb,QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL))
  self.create_subscription(PoseWithCovarianceStamped,'/initialpose',self.pose_cb,10);self.create_timer(.01,self.tick);self.event('ready',mode=args.mode,model=args.model if args.mode!='teacher' else 'sampled_mpcc',protected=not args.raw,pose_source='sensor' if self.sensor_only else 'gt');print('V5 READY',args.mode,args.model,flush=True)
 def event(self,name,**fields):self.log.write(json.dumps({'wall_time':time.time(),'physics_s':self.physics,'time_source':'sensor_stamp_elapsed' if getattr(self,'sensor_only',os.environ.get('TLN_POSE_SOURCE','sensor')=='sensor') else 'simulator_physics','event':name,**fields})+'\n')
 def warmup_mlp(self):
  from frenet_mlp import FrenetMLP, connector_obstacle_clearance
  probe=FrenetMLP(self.w);state=np.r_[self.w.xy(0.),0.,0.,float(self.w.tangent(0.)),0.,0.]
  scan=np.full(1080,np.inf)
  probe.act(state,state,[],0.,np.zeros(2),scan)
  # Exercise the same connector signature before the controller can arm.
  probe.planner.reference(state, [], 0., force_connector=True)
  ref=np.array([[state[0],state[1],state[4],0.,.9,0.]])
  connector_obstacle_clearance(ref,np.array([state[4]]),self.w.signed,
                               np.asarray(self.w.mapcfg['origin'][:2]),self.w.mapcfg['resolution'],
                               np.empty((0,4)))
  probe.project_plan(state,np.zeros(2),np.empty((0,4)),np.zeros(2),np.zeros((8,2)))
 def clear(self):
  if self.args.mode=='frenet-mlp':
   from frenet_mlp import FrenetMLP
   self.inputs=InputsWide(self.w);self.controller=None;self.expert=FrenetMLP(self.w);self.last=np.zeros(2);self.s=None
   return
  if self.args.mode=='teacher':
   from frenet_mlp import FrenetMLP
   self.inputs=InputsWide(self.w);self.controller=None;self.expert=SampledMPCC(self.w)
   self.dataset_encoder=FrenetMLP(self.w);self.last=np.zeros(2);self.s=None
   return
  self.inputs=InputsWide(self.w);self.controller=MPCCPrimaryController(self.w) if self.args.mode=='mpcc-primary' else Controller(self.w,protected=not self.args.raw);self.expert=SampledMPCC(self.w);self.last=np.zeros(2);self.s=None
 def scene_cb(self,m):
  signature=tuple((round(p.position.x,3),round(p.position.y,3),round(p.orientation.z,3),round(p.orientation.w,3)) for p in m.poses)
  if self.scene_signature is not None and signature!=self.scene_signature:
   previous=self.last.copy();self.clear();self.last=previous;self.expert.previous=previous.copy()
   if self.controller is not None:self.controller.previous=previous.copy()
   self.event('scene_memory_reset')
  self.scene_signature=signature
 def stamped_clock_cb(self,m):
  if len(m.data)!=4:return
  stamp=int(m.data[2])*1000000000+int(m.data[3]);self.physics_cache[stamp]=(float(m.data[0]),float(m.data[1]));self.physics_cache=dict(list(self.physics_cache.items())[-30:])
 def clock_cb(self,m):
  if len(m.data)==2:self.physics,self.steer=map(float,m.data)
 def lidar(self,m):
  self.scan=np.asarray(m.ranges);self.scan_time=time.monotonic();stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec;self.scan_cache[stamp]=self.scan.copy();self.scan_cache=dict(list(self.scan_cache.items())[-20:])
 def odom(self,m):
  if self.sensor_only:
   stamp_s=m.header.stamp.sec+m.header.stamp.nanosec*1e-9
   if self.sensor_origin is None:self.sensor_origin=stamp_s
   self.physics=max(0.,stamp_s-self.sensor_origin)
   v=m.twist.twist.linear.x;rate=m.twist.twist.angular.z
   self.steer=float(np.clip(math.atan(.3302*rate/v),-.4189,.4189)) if abs(v)>.3 else float(self.last[0])
   stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec
   self.physics_cache[stamp]=(self.physics,self.steer);self.physics_cache=dict(list(self.physics_cache.items())[-30:])
  q=m.pose.pose.orientation;yaw=math.atan2(2*(q.w*q.z+q.x*q.y),1-2*(q.y*q.y+q.z*q.z));xy=np.array([m.pose.pose.position.x,m.pose.pose.position.y]);v=m.twist.twist.linear.x;rate=m.twist.twist.angular.z;beta=0.
  if self.previous_xy is not None and abs(v)>.5:
   delta=xy-self.previous_xy;length=np.linalg.norm(delta)
   if .002<length<.15:
    direction=math.atan2(delta[1],delta[0])-(math.pi if v<0 else 0);beta=float(np.clip((direction-yaw+math.pi)%(2*math.pi)-math.pi,-.25,.25))
  self.previous_xy=xy;self.state=np.r_[xy,self.steer,v,yaw,rate,beta];self.odom_time=time.monotonic();stamp=m.header.stamp.sec*1000000000+m.header.stamp.nanosec;self.pose_cache[stamp]=self.state.copy();self.pose_cache=dict(list(self.pose_cache.items())[-20:])
 def collision_cb(self,m):
  if m.data in ('wall','obstacle') and m.data!=self.collision:self.event('collision',kind=m.data,state=self.state.tolist() if self.state is not None else None);self.collision_since=time.monotonic()
  self.collision=m.data
 def pose_cb(self,m):self.clear();self.previous_xy=None;self.reset_time=time.monotonic();self.control_time=self.physics;self.event('pose_reset_observed')
 def publish(self,u):
  m=AckermannDriveStamped();m.header.stamp=self.get_clock().now().to_msg();m.drive.steering_angle=float(u[0]);m.drive.speed=float(u[1]);self.pub.publish(m);self.last=np.asarray(u)
 def publish_final_plan(self,plan):
  marker=Marker();marker.header.frame_id='map';marker.header.stamp=self.get_clock().now().to_msg();marker.ns='mpcc_final_trajectory';marker.id=0
  if not plan:
   marker.action=Marker.DELETE;self.final_plan_pub.publish(marker);return
  marker.type=Marker.LINE_STRIP;marker.action=Marker.ADD;marker.pose.orientation.w=1.;marker.scale.x=.055;marker.color.r=.10;marker.color.g=.90;marker.color.b=1.;marker.color.a=1.
  marker.points=[Point(x=float(state[0]),y=float(state[1]),z=.06) for state in plan]
  self.final_plan_pub.publish(marker)
 def reset(self):
  # Start on clear raceline. LiDAR endpoint proximity excludes known obstacle vicinity.
  start=0. if self.s is None else self.s+3.
  for s in np.arange(start,start+self.w.length,1.):
   xy=self.w.xy(s);yaw=float(self.w.tangent(s));candidates=xy+np.array([[-.25,0],[.43,0],[0,.15],[0,-.15]])@np.array([[np.cos(yaw),np.sin(yaw)],[-np.sin(yaw),np.cos(yaw)]])
   if np.min(self.w.clearance(candidates[:,0],candidates[:,1]))<.18:continue
   known=self.inputs.memory
   if any(np.linalg.norm(xy-b['xy'])<2. for b in known):continue
   m=PoseWithCovarianceStamped();m.header.frame_id='map';m.header.stamp=self.get_clock().now().to_msg();m.pose.pose.position.x=float(xy[0]);m.pose.pose.position.y=float(xy[1]);m.pose.pose.orientation.z=math.sin(yaw/2);m.pose.pose.orientation.w=math.cos(yaw/2);self.publish(np.zeros(2));self.pose.publish(m);self.event('reset_requested',s=float(s%self.w.length));self.reset_time=time.monotonic();return
  self.event('reset_unavailable')
 def tick(self):
  if self.state is None or self.scan is None:return
  if self.args.arm_file and not Path(self.args.arm_file).exists():self.publish(np.zeros(2));return
  now=time.monotonic();status,_=self.gate.check(now,self.scan_time,self.odom_time)
  if status=='drain_pending_callbacks':return
  if status!='fresh':self.publish(np.zeros(2));return
  if not self.started:
   self.started=True;self.publish(np.zeros(2))
   if not self.args.keep_initial_pose and not self.sensor_only:self.reset()
   return
  if now-self.reset_time<.6:self.publish(np.zeros(2));return
  if self.collision in ('wall','obstacle'):
   self.publish(np.zeros(2))
   if now-self.reset_time>1.5 and not self.args.no_reset:self.reset()
   return
  common=self.pose_cache.keys() & self.scan_cache.keys() & self.physics_cache.keys()
  if not common:return
  stamp=max(common);self.state=self.pose_cache[stamp].copy();self.scan=self.scan_cache[stamp];self.physics,self.state[2]=self.physics_cache[stamp]
  if self.physics-self.control_time<.095:return
  self.inputs.dt=.1 if self.inputs.previous_v is None else float(np.clip(self.physics-self.control_time,.05,.25));self.control_time=self.physics;t=time.perf_counter();h,f=self.inputs.push(self.scan,self.state,self.last,self.s);self.s=self.inputs.s;planned=self.state.copy();age=max(0.,(self.get_clock().now().nanoseconds-stamp)*1e-9);steps=int(np.clip(round((age+self.solve_estimate)/.01),0,15)) if self.args.latency_compensation else 0
  for _ in range(steps):planned=step(planned,float(self.last[0]),float(self.last[1]),self.expert.params)
  prepared=time.perf_counter();inference_ms=0.;previous_command=self.last.copy();teacher_record=None;solve_start_ns=self.get_clock().now().nanoseconds
  if self.args.mode=='teacher':
   u,info=self.expert.act(planned,self.scan,self.inputs.obstacles,self.s,scan_state=self.state);self.publish_final_plan(info['plan']);teacher_record={'schema_version':1,'action_dt_s':.1,'actions':info['actions'],'plan':info['plan'],'ok':info['ok'],'status':info['status'],'scan_stamp_ns':stamp,'odom_stamp_ns':stamp,'solve_start_ns':solve_start_ns,'previous_command':previous_command.tolist(),'history_reset':bool(self.inputs.memory_reset),'pose_source':'sensor' if self.sensor_only else 'gt'}
   if os.environ.get('TLN_RECORD_TRAINING_FEATURES')=='1':
    _,feature_info=self.dataset_encoder.act(planned,self.state,self.inputs.obstacles,self.s,previous_command,self.scan)
    teacher_record['training_input_normalized']=feature_info.get('training_input_normalized')
    teacher_record['training_input_raw']=feature_info.get('training_input_raw')
   detail={k:v for k,v in info.items() if k not in ('plan','reference','actions')};p=np.zeros(12)
  elif self.args.mode=='frenet-mlp':
   u,detail=self.expert.command(planned,self.state,self.inputs.obstacles,self.s,previous_command,self.scan,stamp);p=np.zeros(2)
  elif self.args.mode=='mpcc-primary':
   def predict_fallback():
    nonlocal inference_ms
    begin=time.perf_counter();prediction=self.predict(h[None].astype(np.float32),f[None]).numpy()[0];inference_ms=(time.perf_counter()-begin)*1000;return prediction
   u,detail,p,path=self.controller.act(planned,self.scan,f,predict_fallback,self.inputs.obstacles,self.s);self.publish_final_plan(path)
  else:
   self.publish_final_plan([]);p=self.predict(h[None].astype(np.float32),f[None]).numpy()[0];inferred=time.perf_counter();inference_ms=(inferred-prepared)*1000;u,detail=self.controller.act(planned,self.scan,f,p,self.inputs.obstacles,self.s)
  controlled=time.perf_counter();solve_end_ns=self.get_clock().now().nanoseconds;self.publish(u);command_stamp_ns=self.get_clock().now().nanoseconds;elapsed=time.perf_counter()-t;self.solve_estimate=.8*self.solve_estimate+.2*min(elapsed,.10);row={'state':self.state.tolist(),'planned_state':planned.tolist(),'command':u.tolist(),'prediction':p.tolist(),'guard':detail,'latency_ms':elapsed*1000,'timing_ms':{'preprocess_and_compensation':(prepared-t)*1000,'inference':inference_ms,'controller':(controlled-prepared)*1000-inference_ms},'observation_age_before_solve_ms':age*1000,'compensated_latency_steps':steps,'objects':self.inputs.obstacles,'mode':self.args.mode,'sensor_pair_stamp_ns':stamp};
  row['route_s']=float(self.s) if self.s is not None else None
  if teacher_record is not None:
   yaw=self.state[4];rotation=np.array([[np.cos(yaw),-np.sin(yaw)],[np.sin(yaw),np.cos(yaw)]]);route=(self.w.xy(self.s+np.linspace(0.,9.,16))-self.state[:2])@rotation
   teacher_record.update(solve_end_ns=solve_end_ns,command_stamp_ns=command_stamp_ns,route_local=route.tolist());row['teacher']=teacher_record
  self.event('control',scan=self.scan.tolist(),**row);m=String();m.data=json.dumps(row);self.debug.publish(m)
p=argparse.ArgumentParser();p.add_argument('--model',default='models/best_regression.keras');p.add_argument('--mode',choices=['teacher','student','mpcc-primary','frenet-mlp'],default='student');p.add_argument('--decoder',default='mixture');p.add_argument('--raw',action='store_true');p.add_argument('--no-reset',action='store_true');p.add_argument('--keep-initial-pose',action='store_true');p.add_argument('--arm-file');p.add_argument('--latency-compensation',action='store_true');args=p.parse_args();
if args.raw and args.mode=='mpcc-primary':p.error('--raw is incompatible with mpcc-primary')
rclpy.init();node=Live(args)
try:rclpy.spin(node)
except (KeyboardInterrupt,ExternalShutdownException):pass
finally:
 if rclpy.ok():node.publish(np.zeros(2))
 node.destroy_node()
 if rclpy.ok():rclpy.shutdown()
