"""Conditional rectified flow: Gaussian actions -> demonstrated action chunks."""
import math
import torch
from torch import nn
from .model import ChunkBC
from .schema import HORIZON


class AdaLNBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 3*width))
        self.mlp = nn.Sequential(nn.Linear(width, 2*width), nn.SiLU(), nn.Linear(2*width, width))
        nn.init.zeros_(self.modulation[-1].weight)
        nn.init.zeros_(self.modulation[-1].bias)

    def forward(self, x, condition):
        shift, scale, gate = self.modulation(condition).chunk(3, dim=-1)
        return x + gate*self.mlp(self.norm(x)*(1+scale)+shift)


class RectifiedFlow(nn.Module):
    def __init__(self, width=256, depth=4, feature_dim=43, sample_dim=2, low_speed_adapter=False):
        super().__init__()
        if sample_dim not in (2, 4):raise ValueError('Sample dimension must be 2 or 4')
        self.sample_dim = sample_dim
        backbone = ChunkBC()
        self.scan_encoder = backbone.scan_encoder
        self.state_encoder = backbone.state_encoder if feature_dim == 43 else nn.Sequential(nn.Linear(feature_dim,64),nn.ReLU())
        self.condition = nn.Sequential(nn.Linear(192+64, width), nn.SiLU(), nn.Linear(width, width))
        self.action_in = nn.Linear(HORIZON*sample_dim, width)
        self.blocks = nn.ModuleList([AdaLNBlock(width) for _ in range(depth)])
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, HORIZON*sample_dim))
        self.register_buffer('frequencies', torch.exp(-math.log(10000)*torch.arange(32)/31))
        self.low_speed_adapter = None
        if low_speed_adapter:
            if sample_dim != 4:
                raise ValueError('Low-speed adapter requires joint flow')
            self.low_speed_adapter = nn.Sequential(
                nn.Linear(HORIZON*sample_dim+192+64,128), nn.SiLU(),
                nn.Linear(128,HORIZON*sample_dim))
            nn.init.zeros_(self.low_speed_adapter[-1].weight)
            nn.init.zeros_(self.low_speed_adapter[-1].bias)

    def freeze_base_for_adapter(self):
        if self.low_speed_adapter is None:
            raise ValueError('No low-speed adapter to train')
        self.requires_grad_(False)
        self.low_speed_adapter.requires_grad_(True)

    def encode(self, scan, features):
        observation = torch.cat([self.scan_encoder(scan), self.state_encoder(features)], dim=-1)
        if self.low_speed_adapter is not None:
            observation = torch.cat([observation, features[:,:1]*3.8],dim=-1)
        return observation

    def velocity(self, actions, t, observation):
        speed = observation[:,-1:] if self.low_speed_adapter is not None else None
        observation = observation[:,:192]
        phase = t.reshape(-1, 1)*self.frequencies[None]*1000
        condition = self.condition(torch.cat([observation, phase.sin(), phase.cos()], dim=-1))
        x = self.action_in(actions.flatten(1))
        for block in self.blocks:
            x = block(x, condition)
        velocity = self.output(x).reshape(-1, HORIZON, self.sample_dim)
        if self.low_speed_adapter is not None:
            # A single vector field with a local residual, not controller selection.
            # Above 0.5 m/s the frozen field is preserved for the same observation.
            gate = ((.5-speed.abs())/.2).clamp(0,1)
            residual = self.low_speed_adapter(torch.cat(
                [actions.flatten(1),observation,phase.sin(),phase.cos()],dim=-1))
            velocity = velocity + (gate*residual).reshape_as(velocity)
        return velocity

    def forward(self, actions, t, scan, features):
        return self.velocity(actions, t, self.encode(scan, features))

    def sample(self, scan, features, noise, steps=4):
        if not isinstance(steps, int) or steps < 1:
            raise ValueError('Euler steps must be a positive integer')
        observation = self.encode(scan, features)
        x = noise.clone()
        for k in range(steps):
            t = x.new_full((len(x),), k/steps)
            x = x+self.velocity(x, t, observation)/steps
        return x  # Clip only at the actuator interface, never intermediate flow states.


def flow_pair(target, noise, t):
    tau = t[:, None, None]
    return (1-tau)*noise+tau*target, target-noise


def fixed_latent(sample_dim=2, seed=42):
    """Keep the original action latent when adding trajectory channels."""
    if sample_dim not in (2,4):raise ValueError('Unsupported sample dimension')
    actions=torch.randn((1,HORIZON,2),generator=torch.Generator().manual_seed(seed))
    if sample_dim==2:return actions
    positions=torch.randn((1,HORIZON,2),generator=torch.Generator().manual_seed(seed+1))
    return torch.cat((actions,positions),dim=-1)


def expand_action_checkpoint(weights):
    """Initialize joint flow without changing its action velocity field."""
    result={key:value.clone() for key,value in weights.items()}
    indices=(torch.arange(HORIZON,device=weights['action_in.weight'].device)[:,None]*4+torch.arange(2,device=weights['action_in.weight'].device)[None]).flatten()
    old=weights['action_in.weight'];expanded=old.new_zeros((old.shape[0],HORIZON*4));expanded[:,indices]=old;result['action_in.weight']=expanded
    old=weights['output.1.weight'];expanded=old.new_zeros((HORIZON*4,old.shape[1]));expanded[indices]=old;result['output.1.weight']=expanded
    old=weights['output.1.bias'];expanded=old.new_zeros(HORIZON*4);expanded[indices]=old;result['output.1.bias']=expanded
    return result
