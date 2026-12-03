"""Check optical conventions, factory extrinsic inversion and wrist kinematics."""
from pathlib import Path
import unittest
import numpy as np
from frames import Tree,ROLES,BASE,rotation,sdk_color_transform,point_in_base,camera_distances

URDF=Path(__file__).with_name('description')/'urdf/a7_o6_full.urdf'
if not URDF.exists():URDF=Path(__file__).resolve().parents[4]/'ros2_ws/src/a7_o6_description/urdf/a7_o6_full.urdf'


class Coordinates(unittest.TestCase):
 def setUp(self):
  self.tree=Tree(URDF);self.q=self.tree.neutral_hands()
  self.q.update({j.name:0. for j in self.tree.joints if j.kind!='fixed' and j.name.startswith('arm_')})

 def test_optical_axes_and_no_simulation_image_offset(self):
  expected=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
  np.testing.assert_allclose(rotation([-np.pi/2,0,-np.pi/2]),expected,atol=1e-12)
  for _,frame in ROLES.values():
   self.assertNotIn('image_frame',frame)
   self.assertTrue(np.isfinite(self.tree.to_base(frame,self.q)).all())
  np.testing.assert_allclose(self.tree.to_base('camera_head_mount',self.q)[:3,3],
       [.0725773123227,.0476821954362,.266651360794],atol=1e-12)

 def test_distance_is_slant_range_not_depth(self):
  result=camera_distances([3.,4.,12.])
  self.assertAlmostEqual(result['distance_camera_m'],13.)
  self.assertAlmostEqual(result['depth_camera_z_m'],12.)
  for bad in ([0,0,0],[0,0,-1],[float('nan'),0,1]):
   with self.assertRaises(ValueError):camera_distances(bad)

 def test_inverse_sdk_transform(self):
  r=rotation([.001,.002,-.003]);v=np.array([-23.7,.1,.2])
  t=sdk_color_transform(r,v)
  optical=np.array([.2,.3,1.])
  np.testing.assert_allclose(t[:3,:3]@(r@optical+v/1000)+t[:3,3],optical,atol=1e-12)

 def test_head_fixed_and_wrist_measured_angle(self):
  head=self.tree.to_base(ROLES['head'][1],self.q)
  wrist=self.tree.to_base(ROLES['left_wrist'][1],self.q)
  self.q['arm_left_L1_Joint']=.3
  np.testing.assert_allclose(self.tree.to_base(ROLES['head'][1],self.q),head)
  self.assertGreater(np.linalg.norm(self.tree.to_base(ROLES['left_wrist'][1],self.q)-wrist),.1)
  p=point_in_base(self.tree,'left_wrist',self.q,np.eye(4),[0,0,1])
  expected=self.tree.to_base(ROLES['left_wrist'][1],self.q)@np.array([0,0,1,1])
  np.testing.assert_allclose(p,expected[:3])
  del self.q['arm_left_L1_Joint']
  with self.assertRaises(KeyError):self.tree.to_base(ROLES['left_wrist'][1],self.q)


if __name__=='__main__':unittest.main()
