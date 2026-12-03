"""Orbbec RGB-D input, SDK alignment and actual optical intrinsics."""
import time
import cv2
import numpy as np
import pyorbbecsdk as ob
from frames import sdk_color_transform


class RGBD:
 def __init__(self,serial):
  self.context=ob.Context();devices=self.context.query_devices()
  found=[devices.get_device_serial_number_by_index(i) for i in range(devices.get_count()) if devices.get_device_serial_number_by_index(i)==serial]
  if len(found)!=1:raise RuntimeError('Cannot uniquely find camera '+serial)
  self.device=devices.get_device_by_serial_number(serial);self.pipe=ob.Pipeline(self.device);self.config=ob.Config()
  colors=self.pipe.get_stream_profile_list(ob.OBSensorType.COLOR_SENSOR)
  depths=self.pipe.get_stream_profile_list(ob.OBSensorType.DEPTH_SENSOR)
  color=None
  for fmt in (ob.OBFormat.MJPG,ob.OBFormat.RGB,ob.OBFormat.YUYV):
   try:color=colors.get_video_stream_profile(640,480,fmt,30);break
   except Exception:pass
  if color is None:color=colors.get_default_video_stream_profile()
  depth=depths.get_video_stream_profile(0,0,ob.OBFormat.Y16,30)
  self.config.enable_stream(color);self.config.enable_stream(depth)
  self.config.set_frame_aggregate_output_mode(ob.OBFrameAggregateOutputMode.FULL_FRAME_REQUIRE)
  self.pipe.enable_frame_sync()
  self.align=ob.AlignFilter(align_to_stream=ob.OBStreamType.COLOR_STREAM)
  self.align.set_match_target_resolution(True)
  e=depth.get_extrinsic_to(color)
  self.depth_from_color=sdk_color_transform(e.rot,e.transform)
  self.extrinsic={'depth_to_color_rotation':np.array(e.rot).reshape(3,3).tolist(),
    'depth_to_color_translation_mm':np.array(e.transform).tolist(),
    'depth_from_color':self.depth_from_color.tolist()}
  self.pipe.start(self.config)

 def read(self):
  frames=self.pipe.wait_for_frames(1000)
  if not frames:raise RuntimeError('No RGB-D frames')
  color,depth=frames.get_color_frame(),frames.get_depth_frame()
  if not color or not depth:raise RuntimeError('Incomplete RGB-D pair')
  # System timestamps map device acquisition onto the host clock (microseconds).
  if not hasattr(color,'get_system_timestamp_us'):raise RuntimeError('Camera acquisition system timestamp unavailable')
  stamp=color.get_system_timestamp_us()/1e6
  if abs(time.time()-stamp)>1.:raise RuntimeError('Camera system timestamp is not wall-clock seconds')
  if abs(color.get_timestamp_us()-depth.get_timestamp_us())>50000:raise RuntimeError('RGB/depth skew exceeds 50 ms')
  aligned=self.align.process(frames)
  if not aligned:raise RuntimeError('RGB-D alignment failed')
  fs=aligned.as_frame_set();color,depth=fs.get_color_frame(),fs.get_depth_frame()
  h,w=color.get_height(),color.get_width()
  if not depth or (depth.get_height(),depth.get_width())!=(h,w) or depth.get_format()!=ob.OBFormat.Y16:raise RuntimeError('Invalid aligned depth')
  data=np.frombuffer(color.get_data(),np.uint8);fmt=color.get_format()
  if fmt==ob.OBFormat.MJPG:bgr=cv2.imdecode(data,cv2.IMREAD_COLOR)
  elif fmt==ob.OBFormat.RGB:bgr=cv2.cvtColor(data.reshape(h,w,3),cv2.COLOR_RGB2BGR)
  elif fmt==ob.OBFormat.BGR:bgr=data.reshape(h,w,3).copy()
  elif fmt==ob.OBFormat.YUYV:bgr=cv2.cvtColor(data.reshape(h,w,2),cv2.COLOR_YUV2BGR_YUY2)
  else:raise RuntimeError('Unsupported RGB format')
  if bgr is None:raise RuntimeError('Invalid RGB frame')
  profile=color.get_stream_profile().as_video_stream_profile();intr=profile.get_intrinsic();dist=profile.get_distortion()
  calib={k:float(getattr(intr,k)) for k in ('fx','fy','cx','cy')}
  calib.update(width=w,height=h,distortion_model=str(dist.model),
    distortion=[float(getattr(dist,k)) for k in ('k1','k2','p1','p2','k3','k4','k5','k6')])
  d=np.frombuffer(depth.get_data(),np.uint16).reshape(h,w).astype(np.float32)*depth.get_depth_scale()
  return bgr,d,calib,stamp

 def close(self):self.pipe.stop()
