import torch

from glo import simulation


def test_random_excitation_per_trial_period():
    torch.manual_seed(0)
    P = torch.tensor([50.0, 80.0])
    e = simulation.random_excitation(P, 2, 4000, 0.0, 1)
    for b in range(2):
        idx = torch.nonzero(e[b]).flatten().float()
        assert abs(torch.diff(idx).median().item() - P[b].item()) <= 1
