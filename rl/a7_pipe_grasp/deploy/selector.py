"""Portable V5 selector. NumPy only; no ROS, CAN, or actuator access."""
import argparse
import json
from pathlib import Path
import time
import numpy as np


class Selector:
    def __init__(self, path):
        data = json.loads(Path(path).read_text())
        if data['format'] != 'dn110-v5-selector-1' or data['action_dims'] != [5, 3]:
            raise ValueError('Wrong selector format')
        self.layers = []
        for layer, shape in zip(data['layers'], ((64,18),(64,64),(8,64)), strict=True):
            w, b = np.asarray(layer['weight'],np.float32), np.asarray(layer['bias'],np.float32)
            if w.shape != shape or b.shape != (shape[0],) or not np.isfinite(w).all() or not np.isfinite(b).all():
                raise ValueError('Invalid selector weights')
            self.layers.append((w,b))

    def logits(self, obs):
        x=np.asarray(obs,np.float32)
        if x.shape != (18,) or not np.isfinite(x).all():
            raise ValueError('Expected 18 finite observations')
        for i,(w,b) in enumerate(self.layers):
            x=w@x+b
            if i<2:x=np.tanh(x)
        return x

    def predict(self, obs):
        logits=self.logits(obs)
        return np.array([np.argmax(logits[:5]),np.argmax(logits[5:])],dtype=np.int64)


def observation(sample, now=None):
    """Only calibrated measured values may populate the training schema."""
    now=time.time() if now is None else now
    missing=[name for name in ('camera_to_base','table_plane','hand_joint_mapping','tactile_force','robot_joint_mapping')
             if sample.get('calibrated',{}).get(name) is not True]
    if missing:raise ValueError('Missing calibration: '+', '.join(missing))
    age=now-float(sample['timestamp_unix'])
    if not 0<=age<=.25:raise ValueError('Stale or future observation')
    if sample.get('source') != 'hardware':raise ValueError('Expected hardware measurements')
    xy=np.asarray(sample['pipe_offset_model_xy_m'],float)
    if xy.shape!=(2,):raise ValueError('Invalid XY offset')
    attempts=sample['attempt_count']
    if type(attempts) is not int or not 0<=attempts<3:raise ValueError('Invalid attempt count')
    available={p['index']:p for p in sample['candidate_plans']}
    if len(available)!=len(sample['candidate_plans']) or any(type(i) is not int or not 0<=i<5 for i in available):
        raise ValueError('Invalid candidate indices')
    if not available:raise ValueError('No verified feasible candidates')
    features=[]
    for i in range(5):
        plan=available.get(i)
        if plan and plan.get('checked_from_current_pose') is not True:
            raise ValueError('Candidate not checked from measured robot posture')
        features.extend([float(plan is not None),float(plan['cost']) if plan else 0.])
    slip,drop,height,tilt,force=[float(sample[k]) for k in
        ('relative_slip_m','relative_force_drop','probe_peak_height_m','pipe_tilt_deg','table_force_n')]
    if slip<0 or not 0<=drop<=1 or height<0 or not 0<=tilt<=180 or force<0:
        raise ValueError('Invalid physical measurement')
    obs=np.asarray([*list(xy*15),attempts/3,slip*40,drop,height*50,tilt/30,force/12,*features],np.float32)
    if not np.isfinite(obs).all():raise ValueError('Nonfinite measurement')
    return obs,available


def shadow_decision(selector,sample,now=None):
    obs,available=observation(sample,now)
    profile,speed=map(int,selector.predict(obs))
    # Do not silently substitute a new grasp in hardware shadow output.
    if profile not in available:
        return {'status':'blocked','reason':'policy_selected_unavailable_grasp','requested_profile':profile,'motion_enabled':False}
    return {'status':'shadow_only','grasp_profile':profile,'probe_speed_mps':(.018,.028,.040)[speed],
            'motion_enabled':False,'observation':obs.tolist()}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--actor',type=Path,default=Path(__file__).with_name('actor.json'))
    p.add_argument('--sample',type=Path,required=True)
    a=p.parse_args()
    try:result=shadow_decision(Selector(a.actor),json.loads(a.sample.read_text()))
    except (ValueError,KeyError,TypeError) as e:result={'status':'blocked','reason':str(e),'motion_enabled':False}
    print(json.dumps(result,ensure_ascii=False,indent=2))
    return 0 if result['status']=='shadow_only' else 2


if __name__=='__main__':raise SystemExit(main())
