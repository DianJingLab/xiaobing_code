"""Query O6 identity, angles and fn tactile matrices. No motion operations."""
import argparse
from dataclasses import asdict
from enum import Enum
import json
from pathlib import Path
import time
from linkerbot_hand import DiscoveryConfig,discover_hands


def encode(x):
    if isinstance(x,Enum):return x.value
    if isinstance(x,bytes):return x.hex()
    raise TypeError(type(x).__name__)


p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--channel',default='can2')
p.add_argument('--samples',type=int,default=3)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
if not 1<=a.samples<=100:p.error('samples must be 1..100')
r=discover_hands(DiscoveryConfig(backends=('socketcan',),channels=(a.channel,),total_timeout_s=8))
found=[c for c in r.verified_candidates if c.model=='O6' and c.identity.side.value=='left']
if len(found)!=1:raise SystemExit('Expected exactly one verified left O6: '+str([(c.model,c.identity.side.value) for c in r.verified_candidates]))
h=found[0].create_hand_device()
report={'channel':a.channel,'timestamp_unix':time.time(),'motion_commands_sent':False,'samples':[]}
try:
 h.open()
 report['identity']=asdict(h.get_device_info(timeout=1))
 report['joint_names']=[j.name for j in h.get_capabilities().joints]
 report['physical_mapping_available']=all(j.physical_angle_mapping is not None for j in h.get_capabilities().joints)
 for _ in range(a.samples):
  angles=h.get_angles(timeout=1)
  row={'angles':asdict(angles),'timestamp_unix':time.time()}
  try:row['force']=asdict(h.get_force('fn',timeout=1))
  except Exception as e:row['force_error']=str(e)
  report['samples'].append(row)
  time.sleep(.1)
finally:h.close()
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(report,default=encode,indent=2)+'\n')
print(json.dumps({'identity':report['identity']['product_code'],'joint_names':report['joint_names'],
 'angles_raw':[s['angles']['raw'] for s in report['samples']],
 'tactile_valid':[s.get('force',{}).get('meta',{}).get('valid') for s in report['samples']],
 'physical_mapping_available':report['physical_mapping_available'],'saved':str(a.output)},indent=2))
