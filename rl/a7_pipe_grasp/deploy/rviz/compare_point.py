"""Compare logged measured surface points to an independently measured base point."""
import argparse
import json
from pathlib import Path
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('log',type=Path)
p.add_argument('--reference-base-m',type=float,nargs=3,required=True,metavar=('X','Y','Z'))
p.add_argument('--pixel',type=float,nargs=2,required=True,metavar=('U','V'))
p.add_argument('--last',type=int,default=30)
a=p.parse_args()
if a.last<1:p.error('last must be positive')
rows=[json.loads(line) for line in a.log.read_text().splitlines() if line.strip()]
rows=[r for r in rows if r['source'].startswith('manual') and np.allclose(r['uv_px'],a.pixel,atol=.01)][-a.last:]
if not rows:raise SystemExit('No matching manual surface point samples')
if len({r['camera'] for r in rows})!=1:raise SystemExit('Do not mix cameras')
points=np.array([r['point_base_m'] for r in rows]);reference=np.array(a.reference_base_m)
if not np.isfinite(reference).all():raise SystemExit('Reference must be finite')
error=(points-reference)*1000
report={'samples':len(rows),'camera':rows[0]['camera'],'reference_base_m':reference.tolist(),
 'measured_mean_base_m':points.mean(0).tolist(),'mean_bias_xyz_mm':error.mean(0).tolist(),
 'position_std_xyz_mm':(points.std(0)*1000).tolist(),
 'mean_distance_error_mm':float(np.linalg.norm(error,axis=1).mean()),
 'note':'Repeatability is not accuracy. Reference must identify the same physical surface point, not the pipe centre.'}
print(json.dumps(report,indent=2))
