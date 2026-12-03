"""Audit nominal URDF mounting versus actual camera factory optical calibration."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from frames import Tree,ROLES,BASE

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--urdf',type=Path,default=Path(__file__).resolve().parents[1]/'a7_o6_robot_sim/ros2_ws/src/a7_o6_description/urdf/a7_o6_full.urdf')
p.add_argument('--outputs',type=Path,default=Path(__file__).with_name('outputs'))
a=p.parse_args();tree=Tree(a.urdf);q=tree.neutral_hands()
q.update({j.name:0. for j in tree.joints if j.kind!='fixed' and j.name.startswith('arm_')})
paths={'head':'live_head','left_wrist':'test_left_wrist_timed','right_wrist':'test_right_wrist_timed'}
nominal_color={'head':'camera_head_rgb_optical',
 'left_wrist':'camera_left_wrist_camera_color_optical_frame',
 'right_wrist':'camera_right_wrist_camera_color_optical_frame'}
report={'urdf_sha256':sha256(a.urdf.read_bytes()).hexdigest(),'base_frame':BASE,
 'mount_status':'nominal URDF installation; not independently physically calibrated',
 'simulation_image_plane_offset_used':False,'cameras':{}}
for role,(serial,depth) in ROLES.items():
 factory=json.loads((a.outputs/paths[role]/'factory_extrinsics.json').read_text())
 sdk=np.array(factory['depth_from_color'])
 nominal=np.linalg.inv(tree.to_base(depth,q))@tree.to_base(nominal_color[role],q)
 delta=np.linalg.inv(nominal)@sdk
 report['cameras'][role]={'serial':serial,'depth_optical_frame':depth,'preview_color_frame':'preview_'+role+'_sdk_color_optical',
   'nominal_T_depth_color':nominal.tolist(),'factory_T_depth_color':sdk.tolist(),
   'nominal_vs_factory_translation_delta_mm':float(np.linalg.norm(delta[:3,3])*1000),
   'nominal_vs_factory_rotation_delta_deg':float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1)))),
   'uses_live_joint_feedback':role!='head'}
(a.outputs/'coordinate_audit.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
