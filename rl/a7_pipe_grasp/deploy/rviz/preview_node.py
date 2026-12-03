#!/usr/bin/env python3
"""Actual RGB-D and read-request-only arm feedback to an isolated RViz namespace."""
import argparse
from collections import deque
import importlib.util
import json
import os
from pathlib import Path
import queue
import sys
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np
# ROS Debian dependencies remain available after the camera venv's own packages.
if Path('/usr/lib/python3/dist-packages').is_dir():sys.path.append('/usr/lib/python3/dist-packages')
import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile,DurabilityPolicy
from builtin_interfaces.msg import Duration,Time
from geometry_msgs.msg import TransformStamped,PointStamped,Point
from sensor_msgs.msg import JointState,Image,CompressedImage,CameraInfo,PointCloud2,PointField
from std_msgs.msg import String,Header
from tf2_ros import TransformBroadcaster,StaticTransformBroadcaster
from visualization_msgs.msg import Marker,MarkerArray
from frames import Tree,ROLES,BASE,point_in_base,camera_distances
from rgbd import RGBD

NS='/a7_pipe_preview'


def stamp(seconds):
 ns=int(seconds*1e9);return Time(sec=ns//10**9,nanosec=ns%10**9)


def quaternion(r):
 # Stable symmetric eigensystem construction; output is ROS xyzw.
 m=np.array([[r[0,0]-r[1,1]-r[2,2],r[1,0]+r[0,1],r[2,0]+r[0,2],r[2,1]-r[1,2]],
 [r[1,0]+r[0,1],r[1,1]-r[0,0]-r[2,2],r[2,1]+r[1,2],r[0,2]-r[2,0]],
 [r[2,0]+r[0,2],r[2,1]+r[1,2],r[2,2]-r[0,0]-r[1,1],r[1,0]-r[0,1]],
 [r[2,1]-r[1,2],r[0,2]-r[2,0],r[1,0]-r[0,1],np.trace(r)]])/3
 _,vec=np.linalg.eigh(m);q=vec[:,-1]
 return q if q[3]>=0 else -q


def tf_message(parent,child,t,seconds):
 msg=TransformStamped();msg.header=Header(stamp=stamp(seconds),frame_id=parent);msg.child_frame_id=child
 msg.transform.translation.x,msg.transform.translation.y,msg.transform.translation.z=map(float,t[:3,3])
 q=quaternion(t[:3,:3])
 msg.transform.rotation.x,msg.transform.rotation.y,msg.transform.rotation.z,msg.transform.rotation.w=map(float,q)
 return msg


class Feedback:
 def __init__(self,path):
  spec=importlib.util.spec_from_file_location('a7_readonly',path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  self.read=mod.read_positions;self.ids=mod.SIDES;self.state=mod.interface_state
  self.lock=threading.Lock();self.history={'left':deque(maxlen=80),'right':deque(maxlen=80)}
  self.errors={};self.stop=threading.Event()
  self.threads=[threading.Thread(target=self.poll,args=(side,channel),daemon=True) for side,channel in [('left','can1'),('right','can0')]]
  for t in self.threads:t.start()

 def poll(self,side,channel):
  try:
   st=self.state(channel)
   if not st['up'] or st['bitrate']!=1000000:raise RuntimeError('Interface must already be UP at 1 Mbps')
   while not self.stop.is_set():
    start=time.time();readings=self.read(channel,self.ids[side],timeout=.12,protocol='a7-v1')
    end=time.time()
    with self.lock:
     if len(readings)==7:
      self.history[side].append(((start+end)/2,np.array([readings[i]['position_rad'] for i in self.ids[side]])))
      self.errors.pop(side,None)
     else:self.errors[side]='Missing motor IDs '+str([i for i in self.ids[side] if i not in readings])
    self.stop.wait(max(.01,.1-(time.time()-start)))
  except Exception as e:
   with self.lock:self.errors[side]=str(e)

 def latest(self):
  with self.lock:return {s:h[-1] for s,h in self.history.items() if h},dict(self.errors)

 def at(self,side,seconds):
  with self.lock:history=list(self.history[side])
  for (t0,q0),(t1,q1) in zip(history,history[1:]):
   if t0<=seconds<=t1:
    if t1-t0>.25:raise ValueError('Joint feedback gap exceeds 250 ms')
    # Query/response timestamps have finite uncertainty; this is display only.
    return q0+(q1-q0)*(seconds-t0)/(t1-t0)
  raise ValueError('No joint feedback bracketing the camera acquisition time')

 def close(self):
  self.stop.set()
  for t in self.threads:t.join(timeout=1)


class Preview(Node):
 def __init__(self,args):
  super().__init__('a7_pipe_readonly_preview',namespace=NS)
  self.args=args;self.tree=Tree(args.urdf);self.root=args.urdf.parent.parent
  self.output=args.output;self.output.mkdir(parents=True,exist_ok=True)
  self.log=(self.output/'points.jsonl').open('a')
  self.stop=threading.Event();self.messages=queue.Queue(maxsize=2);self.selected=tuple(args.pixel) if args.pixel else None;self.frames=0
  self.base_q=self.tree.neutral_hands();self.feedback=Feedback(args.feedback_script)
  self.tf=TransformBroadcaster(self);self.static=StaticTransformBroadcaster(self)
  self.image=self.create_publisher(CompressedImage,'color/image/compressed',2)
  self.raw_image=self.create_publisher(Image,'color/image',2)
  self.info=self.create_publisher(CameraInfo,'color/camera_info',2)
  self.markers=self.create_publisher(MarkerArray,'markers',2)
  self.point=self.create_publisher(PointStamped,'point_base',2)
  self.distances=self.create_publisher(String,'distances',2)
  self.point_optical=self.create_publisher(PointStamped,'point_optical',2)
  self.status=self.create_publisher(String,'status',2)
  self.cloud=self.create_publisher(PointCloud2,'depth_points',2)
  self.joints=self.create_publisher(JointState,'joint_states',2)
  qos=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL)
  self.description=self.create_publisher(String,'robot_description',qos)
  model=ET.parse(args.urdf)
  for mesh in model.findall('.//mesh'):
   mesh.set('filename',mesh.get('filename').replace('package://a7_o6_description/',self.root.as_uri()+'/'))
  self.description.publish(String(data=ET.tostring(model.getroot(),encoding='unicode')))
  now=time.time();fixed=[]
  for j in self.tree.joints:
   if j.kind=='fixed' or j.name.startswith('hand_'):
    fixed.append(tf_message(j.parent,j.child,self.tree.local(j,self.base_q),now))
  self.static.sendTransform(fixed)
  self.color_frame='preview_'+args.camera+'_sdk_color_optical'
  self.previous_error='';self.latest_status={};self.pending_frames=deque(maxlen=4)
  if args.gui:
   cv2.namedWindow('A7 measured RGB-D - click PIPE WALL (not hole)',cv2.WINDOW_NORMAL)
   cv2.resizeWindow('A7 measured RGB-D - click PIPE WALL (not hole)',1100,700)
   cv2.setMouseCallback('A7 measured RGB-D - click PIPE WALL (not hole)',self.click)
  self.worker=threading.Thread(target=self.camera_worker,daemon=True);self.worker.start()
  self.timer=self.create_timer(.04,self.tick)

 def click(self,event,x,y,flags,parameter):
  if event==cv2.EVENT_LBUTTONDOWN:self.selected=(x,y)
  elif event==cv2.EVENT_RBUTTONDOWN:self.selected=None

 def camera_worker(self):
  camera=None
  try:
   sys.path.insert(0,str(self.args.detector_dir))
   from detect import Detector
   model=Detector(self.args.detector_dir/'models/best_fp16.engine') if self.args.detect else None
   camera=RGBD(ROLES[self.args.camera][0])
   (self.output/'factory_extrinsics.json').write_text(json.dumps(camera.extrinsic,indent=2)+'\n')
   self.messages.put(('calibration',camera.depth_from_color))
   last=0
   while not self.stop.is_set():
    packet=camera.read()
    if time.time()-last<.16:continue
    last=time.time()
    detections=model.predict(packet[0],self.args.conf,.45)[0] if model else []
    item=('frame',(packet,detections,camera.depth_from_color))
    try:self.messages.put_nowait(item)
    except queue.Full:pass
  except Exception as e:
   self.messages.put(('error',f'{type(e).__name__}: {e}'))
  finally:
   if camera is not None:camera.close()

 def tick(self):
  now=time.time();latest,errors=self.feedback.latest();joint=JointState();joint.header.stamp=stamp(now)
  transforms=[]
  for side,(ts,values) in latest.items():
   if now-ts>.25:continue
   letter='L' if side=='left' else 'R'
   for i,value in enumerate(values,1):
    name=f'arm_{side}_{letter}{i}_Joint';joint.name.append(name);joint.position.append(float(value))
    j=next(j for j in self.tree.joints if j.name==name)
    transforms.append(tf_message(j.parent,j.child,self.tree.local(j,{name:value}),ts))
  if transforms:self.tf.sendTransform(transforms)
  if joint.name:self.joints.publish(joint)
  self.latest_status.update(arm_feedback_errors=errors,
   arm_feedback_age_s={s:round(now-ts,3) for s,(ts,_) in latest.items()},extrinsics='URDF mount + SDK optical; physical accuracy unverified',
   joint_mapping='A7 raw radians -> URDF names; physical direction/zero not yet independently checked',
   hand_rendering='neutral display only; no calibrated hand joint mapping',motion_enabled=False)
  try:kind,item=self.messages.get_nowait()
  except queue.Empty:kind=None
  if kind=='calibration':
   self.static.sendTransform(tf_message(ROLES[self.args.camera][1],self.color_frame,item,now))
  elif kind=='error':
   self.latest_status.update(camera_error=item)
   self.get_logger().error(item);self.stop.set()
  elif kind=='frame':self.pending_frames.append(item)
  delay=0. if self.args.camera=='head' else .16
  if self.pending_frames and now-self.pending_frames[0][0][3]>=delay:
   packet=self.pending_frames.popleft()
   try:self.publish_frame(*packet)
   except Exception as e:
    self.latest_status['frame_error']=str(e)
    if self.previous_error!=str(e):self.get_logger().warning(str(e));self.previous_error=str(e)
  self.status.publish(String(data=json.dumps(self.latest_status)))
  if self.args.gui:
   key=cv2.waitKey(1)&0xff
   if key in (27,ord('q')):self.stop.set()
  if self.stop.is_set():
   (self.output/'status.json').write_text(json.dumps(self.latest_status,indent=2)+'\n')
   rclpy.try_shutdown()

 def publish_frame(self,packet,detections,depth_from_color):
  from depth_coordinates import add_center_coordinates,pixel_ray
  bgr,depth,calib,ts=packet;age=time.time()-ts
  if not 0<=age<1:raise ValueError('Frame too old for live display')
  header=Header(stamp=stamp(ts),frame_id=self.color_frame)
  info=CameraInfo();info.header=header;info.width=calib['width'];info.height=calib['height']
  f,g,cx,cy=[calib[k] for k in ('fx','fy','cx','cy')]
  info.k=[f,0.,cx,0.,g,cy,0.,0.,1.];info.d=calib['distortion'];info.distortion_model='rational_polynomial'
  info.r=[1.,0.,0.,0.,1.,0.,0.,0.,1.];info.p=[f,0.,cx,0.,0.,g,cy,0.,0.,0.,1.,0.]
  self.info.publish(info)
  q=self.base_q.copy();feedback_ok=True
  try:
   for side in ('left','right'):
    # Only the wrist containing this camera is needed for its point transform.
    if self.args.camera==side+'_wrist':
     values=self.feedback.at(side,ts);letter='L' if side=='left' else 'R'
     q.update({f'arm_{side}_{letter}{i}_Joint':float(v) for i,v in enumerate(values,1)})
    else:
     # Head path is fixed; unrelated arms do not enter this transform.
     letter='L' if side=='left' else 'R'
     q.update({f'arm_{side}_{letter}{i}_Joint':0. for i in range(1,8)})
  except ValueError as e:feedback_ok=False;self.latest_status['transform_error']=str(e)
  if feedback_ok:self.latest_status.pop('transform_error',None)
  measurements=[];image=bgr.copy()
  for d in detections:
   x1,y1,x2,y2=np.rint(d['xyxy']).astype(int)
   cv2.rectangle(image,(x1,y1),(x2,y2),(0,180,255),2)
   cv2.putText(image,f"{d['class_name']} {d['confidence']:.2f}",(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,180,255),1)
   if d['class_id']!=4:continue
   result=add_center_coordinates(dict(d),bgr.shape,depth,calib,radius=3,max_spread_mm=30)
   if result['depth_status']=='valid':measurements.append(('detected bbox-center surface',result))
  if self.selected is not None:
   u,v=self.selected
   if 0<=u<image.shape[1] and 0<=v<image.shape[0]:
    # Pixel probe is deliberately a surface measurement, not pipe-center inference.
    d={'xyxy':[u-3,v-3,u+3,v+3]}
    result=add_center_coordinates(d,bgr.shape,depth,calib,radius=2,max_spread_mm=25)
    cv2.drawMarker(image,(u,v),(255,80,0),cv2.MARKER_CROSS,20,2)
    if result['depth_status']=='valid':measurements.append(('manual surface pixel (not tracked)',result))
    else:cv2.putText(image,result['depth_status'],(15,80),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
  distance_rows=[]
  for idx,(label,result) in enumerate(measurements):
   distance=camera_distances(np.asarray(result['xyz_camera_mm'],float)/1000)
   distance_rows.append({'target_index':idx+1,'source':label,'uv_px':result['center_uv_px'],**distance})
   cv2.putText(image,f"#{idx+1} CAMERA RANGE {distance['distance_camera_m']:.3f} m | Z {distance['depth_camera_z_m']:.3f} m",
    (12,110+idx*50),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,255,255),1)
  if not distance_rows:
   cv2.putText(image,'No valid target distance - click a visible pipe wall',(12,85),cv2.FONT_HERSHEY_SIMPLEX,.46,(0,180,255),1)
  distance_packet={'timestamp_unix':ts,'camera':self.args.camera,'camera_frame':self.color_frame,
   'origin':'RGB optical centre','units':'m','targets':distance_rows}
  self.distances.publish(String(data=json.dumps(distance_packet)))
  (self.output/'latest_distances.json').write_text(json.dumps(distance_packet,indent=2)+'\n')
  array=MarkerArray();rows=[]
  delete=Marker();delete.action=Marker.DELETEALL;array.markers.append(delete)
  if feedback_ok:
   for idx,(label,result) in enumerate(measurements):
    optical=np.asarray(result['xyz_camera_mm'],float)/1000
    point=point_in_base(self.tree,self.args.camera,q,depth_from_color,optical)
    row={'timestamp_unix':ts,'camera':self.args.camera,'camera_serial':ROLES[self.args.camera][0],
     'source':label,'uv_px':result['center_uv_px'],'point_color_optical_m':optical.tolist(),
     **camera_distances(optical),'point_base_m':point.tolist(),'base_frame':BASE,'physical_accuracy_verified':False,'is_pipe_center':False}
    self.log.write(json.dumps(row)+'\n');rows.append(row)
    for publisher,frame,xyz in ((self.point,BASE,point),(self.point_optical,self.color_frame,optical)):
     msg=PointStamped();msg.header=Header(stamp=stamp(ts),frame_id=frame)
     msg.point.x,msg.point.y,msg.point.z=map(float,xyz);publisher.publish(msg)
    for text in (False,True):
     m=Marker();m.header=Header(stamp=stamp(ts),frame_id=BASE);m.ns='measured_surface';m.id=idx*2+int(text)
     m.type=Marker.TEXT_VIEW_FACING if text else Marker.SPHERE;m.action=Marker.ADD
     m.pose.orientation.w=1.;m.pose.position.x,m.pose.position.y,m.pose.position.z=map(float,point)
     m.scale.x=m.scale.y=m.scale.z=.012 if not text else .022
     m.color.r=.95;m.color.g=.7;m.color.b=.1;m.color.a=1.;m.lifetime=Duration(sec=0,nanosec=800000000)
     if text:
      m.pose.position.z+=.035;m.text=f"{idx+1} surface (unverified)\n{point[0]:+.3f}, {point[1]:+.3f}, {point[2]:+.3f} m\nCamera range {row['distance_camera_m']:.3f} m | Z {row['depth_camera_z_m']:.3f} m"
     array.markers.append(m)
    camera_origin=(self.tree.to_base(ROLES[self.args.camera][1],q)@depth_from_color)[:3,3]
    line=Marker();line.header=Header(stamp=stamp(ts),frame_id=BASE);line.ns='camera_distance';line.id=idx
    line.type=Marker.LINE_LIST;line.action=Marker.ADD;line.pose.orientation.w=1.;line.scale.x=.003
    line.color.r=.1;line.color.g=1.;line.color.b=.8;line.color.a=.9;line.lifetime=Duration(sec=0,nanosec=800000000)
    line.points=[Point(x=float(v[0]),y=float(v[1]),z=float(v[2])) for v in (camera_origin,point)]
    array.markers.append(line)
    cv2.putText(image,f"BASE m: {point[0]:+.3f}, {point[1]:+.3f}, {point[2]:+.3f}",(12,135+idx*50),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,255),1)
   if self.args.cloud:self.publish_cloud(depth,calib,header,pixel_ray)
  self.log.flush();self.markers.publish(array)
  cv2.putText(image,'READ ONLY | URDF mounting, accuracy UNVERIFIED',(10,22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
  cv2.putText(image,'Click pipe WALL for pixel probe; right-click clear; Q quit',(10,45),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,255,255),1)
  if not feedback_ok:cv2.putText(image,'WAITING FOR TIMED WRIST FEEDBACK',(10,68),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,255),1)
  _,encoded=cv2.imencode('.jpg',image);self.image.publish(CompressedImage(header=header,format='jpeg',data=encoded.tobytes()))
  raw=Image();raw.header=header;raw.width=image.shape[1];raw.height=image.shape[0];raw.encoding='bgr8';raw.step=image.shape[1]*3;raw.data=image.tobytes();self.raw_image.publish(raw)
  if self.args.gui:cv2.imshow('A7 measured RGB-D - click PIPE WALL (not hole)',image)
  self.frames+=1
  self.latest_status.update(camera=self.args.camera,frames=self.frames,frame_age_s=age,
   valid_surface_points=len(rows),transform_uses_acquisition_time=self.args.camera!='head',camera_error=None)
  (self.output/'latest_points.json').write_text(json.dumps(rows,indent=2)+'\n')
  if self.frames%20==1:
   (self.output/'latest.jpg').write_bytes(encoded.tobytes())
   self.get_logger().info(f'frames={self.frames} valid_surface_points={len(rows)}')
  if self.args.frames and self.frames>=self.args.frames:self.stop.set()

 def publish_cloud(self,depth,calib,header,pixel_ray):
  # SDK D2C gives depth in RGB optical Z; undistort each sampled RGB ray.
  y,x=np.mgrid[0:depth.shape[0]:10,0:depth.shape[1]:10]
  z=depth[y,x].ravel()/1000;u=x.ravel();v=y.ravel();good=(z>.12)&(z<2.5)&np.isfinite(z)
  uv=np.c_[u[good],v[good]].astype(np.float64).reshape(-1,1,2)
  k=np.array(calib_matrix(calib))
  rays=cv2.undistortPoints(uv,k,np.asarray(calib['distortion'],float)).reshape(-1,2)
  xyz=np.c_[rays*z[good,None],z[good]].astype('<f4')
  msg=PointCloud2();msg.header=header;msg.height=1;msg.width=len(xyz);msg.is_dense=True
  msg.fields=[PointField(name=n,offset=i*4,datatype=PointField.FLOAT32,count=1) for i,n in enumerate('xyz')]
  msg.point_step=12;msg.row_step=len(xyz)*12;msg.data=xyz.tobytes();self.cloud.publish(msg)

 def close(self):
  self.stop.set();self.worker.join(timeout=3);self.feedback.close();self.log.close()
  if self.args.gui:cv2.destroyAllWindows()


def calib_matrix(c):return [[c['fx'],0,c['cx']],[0,c['fy'],c['cy']],[0,0,1]]


def main():
 p=argparse.ArgumentParser(description=__doc__)
 here=Path(__file__).resolve().parent
 default_urdf=here/'description/urdf/a7_o6_full.urdf'
 if not default_urdf.exists():default_urdf=here.parents[3]/'ros2_ws/src/a7_o6_description/urdf/a7_o6_full.urdf'
 p.add_argument('--urdf',type=Path,default=default_urdf)
 p.add_argument('--feedback-script',type=Path,default=Path.home()/'robot_stack/apps/a7_readonly/read_a7_can.py')
 p.add_argument('--detector-dir',type=Path,default=Path.home()/'robot_stack/apps/yolo11_spark_deploy')
 p.add_argument('--output',type=Path,default=here/'outputs'/time.strftime('%Y%m%d_%H%M%S'))
 p.add_argument('--camera',choices=tuple(ROLES),default='head');p.add_argument('--gui',action='store_true')
 p.add_argument('--detect',action='store_true');p.add_argument('--cloud',action='store_true')
 p.add_argument('--conf',type=float,default=.6);p.add_argument('--frames',type=int,default=0)
 p.add_argument('--pixel',type=int,nargs=2,metavar=('U','V'),help='Initial manual surface pixel for a read-only coordinate check')
 args,ros_args=p.parse_known_args()
 rclpy.init(args=ros_args);node=None
 try:
  node=Preview(args);rclpy.spin(node)
 except (KeyboardInterrupt,ExternalShutdownException):pass
 finally:
  if node:node.close();node.destroy_node()
  rclpy.try_shutdown()


if __name__=='__main__':main()
