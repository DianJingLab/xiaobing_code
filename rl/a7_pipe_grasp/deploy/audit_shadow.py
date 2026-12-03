"""Check actual sensor evidence and report why hardware inference is blocked."""
import argparse
import json
from pathlib import Path
import time
from selector import Selector,shadow_decision

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--evidence',type=Path,default=Path(__file__).with_name('evidence'))
a=p.parse_args();root=Path(__file__).resolve().parent
hand=json.loads((a.evidence/'left_o6.json').read_text())
cameras=json.loads((a.evidence/'cameras/cameras.json').read_text())
frames=[d['serial'] for d in cameras if d['status']=='rgbd_received']
latest=hand['samples'][-1]
calibration_path=root/'calibration.json'
# Calibration flags must be backed by measured calibration records. This audit
# does not create measurements or claim raw tactile counts are newtons.
sample={'source':'hardware','timestamp_unix':latest['timestamp_unix'],
        'calibrated':dict.fromkeys(('camera_to_base','table_plane','hand_joint_mapping','tactile_force','robot_joint_mapping'),False)}
try:
    result=shadow_decision(Selector(root/'actor.json'),sample)
except (ValueError,KeyError,TypeError) as e:
    result={'status':'blocked','reason':str(e),'motion_enabled':False}
result.update(left_o6_identity=hand['identity']['product_code'],left_o6_channel=hand['channel'],
    left_o6_raw=latest['angles']['raw'],left_o6_valid=latest['angles']['meta']['valid'],
    tactile_valid=latest.get('force',{}).get('meta',{}).get('valid'),
    rgbd_camera_serials=frames,calibration_file_present=calibration_path.exists(),
    timestamp_unix=time.time(),policy_input_available=False,
    note='No real-state action was inferred; calibration and measured object pose are required.')
(a.evidence/'shadow_status.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
