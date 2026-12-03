"""Read RGB-D frames and intrinsics from each connected Orbbec device."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from pyorbbecsdk import Context,Pipeline,Config,OBSensorType,OBFormat

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
context=Context();devices=context.query_devices();rows=[]
for i in range(devices.get_count()):
 device=devices.get_device_by_index(i);info=device.get_device_info()
 row={'name':info.get_name(),'serial':info.get_serial_number(),'uid':info.get_uid()}
 pipe=Pipeline(device);config=Config();started=False
 try:
  profiles={}
  for key,sensor in [('color',OBSensorType.COLOR_SENSOR),('depth',OBSensorType.DEPTH_SENSOR)]:
   stream_list=pipe.get_stream_profile_list(sensor)
   profile=stream_list.get_default_video_stream_profile()
   if key=='depth' and profile.get_format()!=OBFormat.Y16:
    profile=stream_list.get_video_stream_profile(0,0,OBFormat.Y16,0)
   if key=='depth' and profile.get_format()!=OBFormat.Y16:
    raise ValueError('Uncompressed Y16 depth required')
   config.enable_stream(profile)
   intr=profile.get_intrinsic()
   profiles[key]={'width':profile.get_width(),'height':profile.get_height(),
     'format':str(profile.get_format()),'fps':profile.get_fps(),
     'intrinsics':{k:getattr(intr,k) for k in ['fx','fy','cx','cy','width','height']}}
  pipe.start(config);started=True
  deadline=time.monotonic()+6
  while time.monotonic()<deadline:
   frames=pipe.wait_for_frames(1000)
   if frames and frames.get_color_frame() and frames.get_depth_frame():break
  else:raise RuntimeError('No complete RGB-D frame within 6 seconds')
  depth=frames.get_depth_frame();color=frames.get_color_frame()
  if depth.get_format()!=OBFormat.Y16:raise ValueError('Unexpected depth payload format')
  scale=depth.get_depth_scale()
  raw=np.frombuffer(depth.get_data(),dtype=np.uint16).reshape(depth.get_height(),depth.get_width()).copy()
  np.save(a.output/(row['serial']+'_depth_raw.npy'),raw)
  (a.output/(row['serial']+'_color_raw.bin')).write_bytes(bytes(color.get_data()))
  row.update(status='rgbd_received',timestamp_unix=time.time(),profiles=profiles,
       depth_scale_mm_per_unit=float(scale),depth_nonzero_fraction=float(np.mean(raw>0)),
       alignment='raw_unaligned',camera_to_base_calibrated=False)
 except Exception as e:row.update(status='error',error=f'{type(e).__name__}: {e}')
 finally:
  if started:pipe.stop()
 rows.append(row)
 print(json.dumps(row),flush=True)
(a.output/'cameras.json').write_text(json.dumps(rows,indent=2)+'\n')
