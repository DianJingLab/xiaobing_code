"""Export the exact trained V5 actor; check logits and discrete action parity."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from selector import Selector

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('checkpoint',type=Path)
p.add_argument('--output',type=Path,default=Path(__file__).with_name('actor.json'))
a=p.parse_args()
torch.set_num_threads(1)
model=PPO.load(a.checkpoint,device='cpu')
assert model.observation_space.shape==(18,)
assert model.action_space.nvec.tolist()==[5,3]
layers=[]
for layer in (*model.policy.mlp_extractor.policy_net,model.policy.action_net):
 if isinstance(layer,torch.nn.Linear):layers.append({'weight':layer.weight.detach().numpy().tolist(),'bias':layer.bias.detach().numpy().tolist()})
 else:assert isinstance(layer,torch.nn.Tanh)
data={'format':'dn110-v5-selector-1','action_dims':[5,3],'checkpoint_sha256':sha256(a.checkpoint.read_bytes()).hexdigest(),'layers':layers}
a.output.write_text(json.dumps(data,separators=(',',':'))+'\n')
actor=Selector(a.output)
obs=np.random.default_rng(412).normal(0,2,(2000,18)).astype(np.float32)
with torch.no_grad():
 features=model.policy.extract_features(torch.as_tensor(obs))
 latent=model.policy.mlp_extractor.forward_actor(features)
 expected=model.policy.action_net(latent).numpy()
actual=np.array([actor.logits(x) for x in obs])
error=float(np.max(np.abs(expected-actual)))
actions=np.array([actor.predict(x) for x in obs])
reference=model.predict(obs,deterministic=True)[0]
assert error<1e-5,error
assert np.array_equal(actions,reference)
report={'samples':len(obs),'max_logits_absolute_error':error,'actions_identical':True,'checkpoint_sha256':data['checkpoint_sha256'],'actor_sha256':sha256(a.output.read_bytes()).hexdigest()}
a.output.with_name('actor_parity.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
