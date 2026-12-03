"""Calibrated pose transforms and measured probe geometry; no device I/O."""
import numpy as np


def transform(matrix):
    t=np.asarray(matrix,float)
    if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1],atol=1e-7):
        raise ValueError('Expected finite SE3 matrix')
    r=t[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
        raise ValueError('Nonrigid calibration')
    return t


def measured_geometry(T_base_camera,T_camera_pipe,T_base_palm,table_plane,initial_z,reference_palm_pipe):
    """Input: metres and column-vector transforms T_destination_source.

    Pipe dimensions follow the DN110 simulation: axial half-height 50.5 mm,
    conservative radius 60 mm. Plane normal points upward in the base frame.
    This module consumes a measured pose, never infers one from a detector box.
    """
    bp=transform(T_base_camera)@transform(T_camera_pipe)
    hp=np.linalg.inv(transform(T_base_palm))@bp
    plane=np.asarray(table_plane,float)
    if plane.shape!=(4,) or not np.isfinite(plane).all() or not np.isclose(np.linalg.norm(plane[:3]),1,atol=1e-5):
        raise ValueError('Expected unit-normal plane [nx,ny,nz,d]')
    if plane[2]<.9:raise ValueError('Table normal must point nearly upward')
    axis=bp[:3,2];cos=float(np.clip(axis@plane[:3],-1,1))
    radius=.0505*abs(cos)+.060*np.sqrt(max(0,1-cos*cos))
    ref=np.asarray(reference_palm_pipe,float)
    if ref.shape!=(3,) or not np.isfinite(ref).all() or not np.isfinite(initial_z):raise ValueError('Invalid probe reference')
    return {'pipe_position_base_m':bp[:3,3].tolist(),'pipe_position_palm_m':hp[:3,3].tolist(),
      'height_m':float(bp[2,3]-initial_z),'bottom_clearance_m':float(plane[:3]@bp[:3,3]+plane[3]-radius),
      'pipe_tilt_deg':float(np.degrees(np.arccos(cos))),
      'relative_slip_m':float(np.linalg.norm(hp[:3,3]-ref))}


class ProbeGate:
    """Read-only phase recommendation; actual motion requires a separate executor."""
    def __init__(self):self.confirmed=0

    def update(self,measurement):
        if not measurement.get('fresh') or not measurement.get('calibrated'):
            self.confirmed=0
            return 'wait_for_valid_measurements'
        if measurement['relative_slip_m']>.011 and measurement['relative_force_drop']>.65:
            self.confirmed=0
            return 'return_and_confirm_table_support'
        good=(measurement['height_m']>=.010 and measurement['bottom_clearance_m']>=.0025
              and measurement['no_table_contact_confirmed'] and measurement['bilateral_contact']
              and measurement['pipe_tilt_deg']<25 and measurement['relative_slip_m']<.023
              and measurement['height_m']>=.55*measurement['hand_rise_m'])
        self.confirmed=self.confirmed+1 if good else 0
        if self.confirmed>=3 and (measurement['commanded_probe_rise_m']>=.017 or measurement['height_m']>=.020):
            return 'probe_passed_full_lift_proposed'
        return 'continue_probe_proposed'
