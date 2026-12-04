import pytest

torch = pytest.importorskip('torch')
from learning.flow_policy.action_representation import encode_actions, decode_actions


def test_roundtrip_with_turns_and_nonzero_previous_command():
    features = torch.zeros(2, 99)
    features[:, 3] = torch.tensor([.8, -.8])
    residual = torch.zeros(2, 24, 2)
    residual[:, :8, 0] = .7
    residual[:, 8:, 0] = -.6
    residual[:, :, 1] = .3
    canonical = decode_actions(residual, features)
    reconstructed = decode_actions(encode_actions(canonical, features), features)
    torch.testing.assert_close(reconstructed, canonical, atol=1e-6, rtol=0)
    assert canonical.abs().max() <= 1
    torch.testing.assert_close(canonical[:, :, 1], residual[:, :, 1])


def test_reject_unrepresentable_teacher_jump():
    features = torch.zeros(1, 99)
    actions = torch.zeros(1, 24, 2)
    actions[:, 0, 0] = 1
    with pytest.raises(ValueError, match='increment'):
        encode_actions(actions, features)


def test_first_increment_gradient_and_actual_previous_command():
    actions = torch.zeros(2, 24, 2, requires_grad=True)
    features = torch.zeros(2, 99)
    features[:, 3] = torch.tensor([.2, -.2])
    decoded = decode_actions(actions, features)
    torch.testing.assert_close(decoded[:, 0, 0], features[:, 3])
    decoded[:, 0, 0].sum().backward()
    assert torch.all(actions.grad[:, 0, 0] > 0)
    assert torch.count_nonzero(actions.grad[:, 1:, 0]) == 0
