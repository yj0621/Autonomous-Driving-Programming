"""One conditional flow sample per observation; no planner or sample averaging."""
import numpy as np
import torch
from .rectified_flow import RectifiedFlow, fixed_latent
from .schema import HORIZON, DT, LOW, HIGH, denormalize
from .observations import ObservationEncoder
from .train import device_for
from .action_representation import decode_actions, DELTA_SCALE


class FlowPolicy:
    def __init__(self, checkpoint, device='cpu'):
        self.device = device_for(device)
        saved = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.config = c = saved['config']
        if c['architecture'] not in ('rectified_flow_v1','rectified_flow_joint_state_v1','rectified_flow_joint_state_low_speed_v1'):
            raise ValueError('Not a rectified-flow checkpoint')
        if (c['horizon'] != HORIZON or c['action_dt_s'] != DT or
                not np.allclose(c['action_low'], LOW) or not np.allclose(c['action_high'], HIGH)):
            raise ValueError('Checkpoint action contract mismatch')
        if c['noise_policy'] != 'fixed_gaussian' or not isinstance(c['euler_steps'], int) or c['euler_steps'] < 1:
            raise ValueError('Unsupported sampler contract')
        self.representation=c.get('action_representation','absolute_v1')
        if self.representation not in ('absolute_v1','steering_delta_v1'):
            raise ValueError('Unknown action representation')
        if self.representation=='steering_delta_v1' and c.get('steering_delta_scale')!=DELTA_SCALE:
            raise ValueError('Steering delta scale mismatch')
        self.feature_dim=c.get('feature_dim',43)
        if self.feature_dim not in (43,99):raise ValueError('Unsupported observation dimension')
        self.sample_dim=c.get('sample_dim',2)
        adapter=c.get('low_speed_adapter',False)
        if adapter != (c['architecture']=='rectified_flow_joint_state_low_speed_v1'):
            raise ValueError('Adapter architecture contract mismatch')
        if adapter and c.get('adapter_speed_gate_mps')!=[.3,.5]:
            raise ValueError('Adapter speed gate mismatch')
        if self.sample_dim != (2 if c['architecture']=='rectified_flow_v1' else 4):raise ValueError('Sample dimension contract mismatch')
        if self.sample_dim==4 and (c.get('trajectory_scale_m')!=10. or self.representation!='absolute_v1'):raise ValueError('Joint trajectory contract mismatch')
        self.model = RectifiedFlow(c['width'], c['depth'], self.feature_dim, self.sample_dim, low_speed_adapter=adapter).to(self.device).eval()
        self.model.load_state_dict(saved['state_dict'])
        # CPU RNG yields the same latent on CPU/GPU. Reuse it across replans to
        # avoid injecting independent left/right mode draws at every control tick.
        self.noise = fixed_latent(self.sample_dim,c['noise_seed']).to(self.device)
        self.observations = ObservationEncoder(c['history_mode'],perception=self.feature_dim==99)

    @torch.inference_mode()
    def predict(self, scan, features, noise=None, steps=None):
        scan = torch.as_tensor(np.asarray(scan), dtype=torch.float32, device=self.device)
        features = torch.as_tensor(np.asarray(features), dtype=torch.float32, device=self.device)
        if scan.ndim == 2:
            scan = scan.unsqueeze(0); features = features.unsqueeze(0)
        if features.shape[-1]!=self.feature_dim:raise ValueError('Observation feature dimension mismatch')
        latent = self.noise.expand(len(scan),-1,-1) if noise is None else torch.as_tensor(noise,dtype=torch.float32,device=self.device)
        output = self.model.sample(scan, features, latent, self.config['euler_steps'] if steps is None else steps)
        if not torch.isfinite(output).all():
            raise RuntimeError('Non-finite flow output')
        if self.sample_dim==4:
            self.last_trajectory=output[:,:,2:].cpu().numpy()*self.config['trajectory_scale_m']
            output=output[:,:,:2]
        self.last_clipped_fraction = float((output.abs()>1).float().mean())
        canonical=decode_actions(output,features) if self.representation=='steering_delta_v1' else output.clamp(-1,1)
        return denormalize(canonical.cpu().numpy())

    def observe(self, row):
        encoded = self.observations.push(row)
        return None if encoded is None else self.predict(*encoded)[0]
