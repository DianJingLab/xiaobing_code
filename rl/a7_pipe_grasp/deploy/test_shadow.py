"""Meaningful checks for observed geometry, missing data, and actor parity schema."""
import time
import unittest
from pathlib import Path
import numpy as np
from geometry import measured_geometry,ProbeGate,transform
from selector import Selector,observation,shadow_decision


class ShadowChecks(unittest.TestCase):
    def test_pipe_clearance_and_camera_transform(self):
        bc=np.eye(4);bc[:3,3]=[.1,0,.2]
        cp=np.eye(4);cp[:3,3]=[.4,.2,.6005]
        palm=np.eye(4);palm[:3,3]=[.5,.2,.8]
        g=measured_geometry(bc,cp,palm,[0,0,1,-.75],.8005,[0,0,.0005])
        self.assertAlmostEqual(g['bottom_clearance_m'],0)
        self.assertAlmostEqual(g['relative_slip_m'],0)
        cp[2,3]+=.018
        palm[2,3]+=.018
        g=measured_geometry(bc,cp,palm,[0,0,1,-.75],.8005,[0,0,.0005])
        self.assertAlmostEqual(g['height_m'],.018)
        self.assertAlmostEqual(g['bottom_clearance_m'],.018)
        self.assertAlmostEqual(g['relative_slip_m'],0)
        with self.assertRaises(ValueError):transform(np.diag([2,1,1,1]))

    def sample(self):
        return {'source':'hardware','calibrated':dict.fromkeys(('camera_to_base','table_plane','hand_joint_mapping','tactile_force','robot_joint_mapping'),True),
        'timestamp_unix':100,'pipe_offset_model_xy_m':[.01,-.02],'attempt_count':1,
        'relative_slip_m':.005,'relative_force_drop':.1,'probe_peak_height_m':.018,
        'pipe_tilt_deg':3,'table_force_n':2.4,
        'candidate_plans':[{'index':0,'cost':.7,'checked_from_current_pose':True}]}

    def test_training_feature_order_and_unavailable_action(self):
        s=self.sample();obs,_=observation(s,100.1)
        np.testing.assert_allclose(obs[:8],[.15,-.3,1/3,.2,.1,.9,.1,.2],atol=1e-6)
        class MissingGrasp:
            def predict(self,_):return [4,0]
        self.assertEqual(shadow_decision(MissingGrasp(),s,100.1)['status'],'blocked')
        with self.assertRaises(ValueError):observation(s,101)
        s['calibrated']['tactile_force']=False
        with self.assertRaises(ValueError):observation(s,100.1)
        self.assertTrue(np.isfinite(Selector(Path(__file__).with_name('actor.json')).logits(obs)).all())

    def test_probe_requires_stability_and_tracks_slip(self):
        gate=ProbeGate();s=dict(fresh=True,calibrated=True,relative_slip_m=.002,relative_force_drop=.1,
          height_m=.018,bottom_clearance_m=.01,no_table_contact_confirmed=True,bilateral_contact=True,
          pipe_tilt_deg=2,hand_rise_m=.018,commanded_probe_rise_m=.018)
        self.assertEqual(gate.update(s),'continue_probe_proposed')
        self.assertEqual(gate.update(s),'continue_probe_proposed')
        self.assertEqual(gate.update(s),'probe_passed_full_lift_proposed')
        s.update(relative_slip_m=.02,relative_force_drop=.9)
        self.assertEqual(gate.update(s),'return_and_confirm_table_support')


if __name__=='__main__':unittest.main()
