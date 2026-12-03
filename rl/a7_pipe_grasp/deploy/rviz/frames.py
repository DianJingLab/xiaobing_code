"""URDF forward kinematics for read-only camera position verification."""
from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ROLES={
 'head':('CP2C5630002S','camera_head_depth_optical'),
 'left_wrist':('AY69663001W','camera_left_wrist_camera_left_ir_optical_frame'),
 'right_wrist':('AY6966300CG','camera_right_wrist_camera_left_ir_optical_frame')}
BASE='base_base_link'


def rotation(rpy):
 r,p,y=rpy
 cx,sx=np.cos(r),np.sin(r);cy,sy=np.cos(p),np.sin(p);cz,sz=np.cos(y),np.sin(y)
 return np.array([[cz*cy,cz*sy*sx-sz*cx,cz*sy*cx+sz*sx],
 [sz*cy,sz*sy*sx+cz*cx,sz*sy*cx-cz*sx],[-sy,cy*sx,cy*cx]])


def axis_rotation(axis,q):
 a=np.array(axis,float);a/=np.linalg.norm(a)
 k=np.array([[0,-a[2],a[1]],[a[2],0,-a[0]],[-a[1],a[0],0]])
 return np.eye(3)+np.sin(q)*k+(1-np.cos(q))*(k@k)


@dataclass
class Joint:
 name:str
 parent:str
 child:str
 kind:str
 origin:np.ndarray
 axis:np.ndarray
 mimic:tuple|None


class Tree:
 def __init__(self,path):
  self.root=ET.parse(path).getroot();self.joints=[]
  for j in self.root.findall('joint'):
   o=j.find('origin');t=np.eye(4)
   if o is not None:
    t[:3,3]=np.fromstring(o.get('xyz','0 0 0'),sep=' ')
    t[:3,:3]=rotation(np.fromstring(o.get('rpy','0 0 0'),sep=' '))
   axis=j.find('axis');m=j.find('mimic')
   self.joints.append(Joint(j.get('name'),j.find('parent').get('link'),j.find('child').get('link'),j.get('type'),t,
    np.fromstring(axis.get('xyz','1 0 0'),sep=' ') if axis is not None else np.array([1.,0,0]),
    (m.get('joint'),float(m.get('multiplier','1')),float(m.get('offset','0'))) if m is not None else None))
  self.parents={j.child:j for j in self.joints}
  self.roots={l.get('name') for l in self.root.findall('link')}-set(self.parents)
  if len(self.roots)!=1:raise ValueError('URDF must have exactly one root')

 def local(self,j,q):
  t=j.origin.copy()
  if j.kind!='fixed':
   value=q[j.name] if not j.mimic else q[j.mimic[0]]*j.mimic[1]+j.mimic[2]
   if not np.isfinite(value):raise ValueError('Nonfinite joint angle')
   if j.kind in ('revolute','continuous'):t[:3,:3]=t[:3,:3]@axis_rotation(j.axis,value)
   else:raise ValueError('Unsupported joint type')
  return t

 def all(self,q):
  poses={next(iter(self.roots)):np.eye(4)};remaining=list(self.joints)
  while remaining:
   pending=[]
   for j in remaining:
    if j.parent not in poses:pending.append(j);continue
    poses[j.child]=poses[j.parent]@self.local(j,q)
   if len(pending)==len(remaining):raise ValueError('Disconnected joint graph')
   remaining=pending
  return poses

 def to_base(self,frame,q):
  all=self.all(q)
  return np.linalg.inv(all[BASE])@all[frame]

 def neutral_hands(self):
  return {j.name:0. for j in self.joints if j.kind!='fixed' and j.name.startswith('hand_') and not j.mimic}


def sdk_color_transform(rotation_depth_to_color,translation_mm):
 # The SDK maps X_color=R_color_depth X_depth+t_color_depth.
 # TF needs the inverse: T_depth_color.
 r=np.asarray(rotation_depth_to_color,float).reshape(3,3);v=np.asarray(translation_mm,float).reshape(3)/1000
 if not np.allclose(r.T@r,np.eye(3),atol=1e-4) or not np.isclose(np.linalg.det(r),1,atol=1e-4):
  raise ValueError('SDK extrinsic rotation is invalid')
 t=np.eye(4);t[:3,:3]=r.T;t[:3,3]=-r.T@v
 return t


def point_in_base(tree,role,q,depth_from_color,xyz_color_m):
 xyz=np.asarray(xyz_color_m,float)
 if xyz.shape!=(3,) or not np.isfinite(xyz).all() or xyz[2]<=0:raise ValueError('Invalid optical point')
 return (tree.to_base(ROLES[role][1],q)@depth_from_color@np.r_[xyz,1])[:3]


def camera_distances(xyz_color_m):
 """Distance to RGB optical centre, distinct from forward-axis depth Z."""
 xyz=np.asarray(xyz_color_m,float)
 if xyz.shape!=(3,) or not np.isfinite(xyz).all() or xyz[2]<=0:
  raise ValueError('Expected a finite visible point in camera optical coordinates')
 return {'distance_camera_m':float(np.linalg.norm(xyz)), 'depth_camera_z_m':float(xyz[2])}
