import numpy as np
import pytest
torch=pytest.importorskip('torch')
from learning.flow_policy.rectified_flow import RectifiedFlow,flow_pair
from learning.flow_policy.flow_infer import FlowPolicy
from learning.flow_policy.schema import LOW,HIGH,HORIZON,DT


def test_flow_pair_endpoints_and_velocity():
    target=torch.randn(2,24,2);noise=torch.randn_like(target)
    a,v=flow_pair(target,noise,torch.tensor([0.,1.]))
    torch.testing.assert_close(a[0],noise[0]);torch.testing.assert_close(a[1],target[1])
    torch.testing.assert_close(v,target-noise)


def test_euler_constant_field_and_no_input_mutation():
    class Constant:
        encode=lambda self,s,f: None
        velocity=lambda self,x,t,o: torch.ones_like(x)*2
    noise=torch.randn(3,24,2);original=noise.clone()
    for steps in (1,2,4,8):
        result=RectifiedFlow.sample(Constant(),None,None,noise,steps)
        torch.testing.assert_close(result,noise+2)
    torch.testing.assert_close(noise,original)


def test_velocity_gradients_and_checkpoint_sampling(tmp_path):
    torch.set_num_threads(2);torch.manual_seed(7)
    model=RectifiedFlow();scan=torch.randn(2,8,541);features=torch.randn(2,43)
    noise=torch.randn(2,24,2);target=torch.randn_like(noise);t=torch.rand(2)
    x,v=flow_pair(target,noise,t)
    loss=(model(x,t,scan,features)-v).square().mean();loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert model.output[-1].weight.grad.abs().sum()>0
    path=tmp_path/'flow.pt'
    config=dict(architecture='rectified_flow_v1',width=256,depth=4,horizon=HORIZON,action_dt_s=DT,
                action_low=LOW.tolist(),action_high=HIGH.tolist(),history_mode='repeat_initial',
                noise_policy='fixed_gaussian',noise_seed=42,euler_steps=4)
    torch.save(dict(config=config,state_dict=model.state_dict()),path)
    a=FlowPolicy(path);b=FlowPolicy(path)
    first=a.predict(scan.numpy(),features.numpy())
    np.testing.assert_array_equal(first,b.predict(scan.numpy(),features.numpy()))
    np.testing.assert_allclose(first[:1],a.predict(scan[:1].numpy(),features[:1].numpy()),atol=1e-6)
    assert np.all(first>=LOW) and np.all(first<=HIGH)
    assert not np.allclose(first,a.predict(scan.numpy(),features.numpy(),noise=np.zeros((2,24,2))))


def test_perception_extension_can_preserve_original_policy_exactly():
    torch.set_num_threads(2);torch.manual_seed(12)
    old=RectifiedFlow().eval();new=RectifiedFlow(feature_dim=99).eval()
    weights=old.state_dict();expanded=torch.zeros(64,99);expanded[:,:43]=weights['state_encoder.0.weight']
    weights['state_encoder.0.weight']=expanded;new.load_state_dict(weights)
    scan=torch.randn(2,8,541);features=torch.randn(2,43);extra=torch.randn(2,56);noise=torch.randn(2,24,2)
    with torch.no_grad():
        a=old.sample(scan,features,noise,2);b=new.sample(scan,torch.cat([features,extra],1),noise,2)
    torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
