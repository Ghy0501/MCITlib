# SPDX-License-Identifier: Apache-2.0
"""Compare pre-reduction DGG to the serial microbatch rule using real collectives."""
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
from mcitlib.methods._dgg.core import GradientGuidance  # noqa: E402 (optional runtime checked above)
from mcitlib.methods._dgg.distributed import DistributedGuidance  # noqa: E402


def _worker(rank, world, rendezvous):
    from torch import distributed as dist

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=world)
    try:
        module = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
        weight = module.weight
        with torch.no_grad():
            weight.copy_(torch.tensor([[1.0, -0.5]]))
        anchor = {"weight": torch.zeros_like(weight)}
        single = torch.nn.Parameter(weight.detach().clone())
        reference = GradientGuidance(anchor, 0.4)
        rng = np.random.RandomState(31)
        np.random.seed(31 if rank == 0 else 763)
        optimizer = SimpleNamespace(backward=lambda loss: loss.backward())
        original = optimizer.backward
        engine = SimpleNamespace(module=module, optimizer=optimizer, world_size=world)
        distributed = DistributedGuidance(engine, GradientGuidance(anchor, 0.4))
        vectors = torch.tensor([[10., -4.], [-12., 10.], [0., 0.], [.1, .3]], dtype=weight.dtype)
        with distributed.install():
            for _ in range(4):
                expected = torch.zeros_like(weight)
                for vector in vectors:
                    single.grad = vector.view_as(single).clone() / len(vectors)
                    reference.apply([("weight", single)], rng=rng)
                    expected.add_(single.grad)
                weight.grad = None
                for vector in vectors[rank::world]:
                    optimizer.backward(module(vector).sum() / (len(vectors) // world))
                dist.all_reduce(weight.grad)
                weight.grad.div_(world)
                torch.testing.assert_close(weight.grad, expected, atol=1e-13, rtol=1e-13)
                with torch.no_grad():
                    single.add_(expected, alpha=-0.03)
                    weight.add_(weight.grad, alpha=-0.03)
        assert optimizer.backward is original
        evidence = distributed.evidence()
        assert evidence["backward_calls"] == 16
        assert evidence["bernoulli_successes"] == np.random.RandomState(31).binomial(1, .4, 16).sum()
        assert evidence["gradient_tensors_seen"] == evidence["bernoulli_successes"]
        assert evidence["gradient_tensors_modified"] > 0
        assert len(evidence["by_rank"]) == world
        weight.grad = None
        module(torch.ones(2, dtype=weight.dtype)).sum().backward()
        torch.testing.assert_close(weight.grad, torch.ones_like(weight))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world", [2, 4])
def test_distributed_microbatch_guidance(tmp_path, world):
    if not torch.distributed.is_gloo_available():
        pytest.skip("Gloo is unavailable")
    torch.multiprocessing.spawn(_worker, args=(world, (tmp_path / "rendezvous").as_uri()), nprocs=world)
