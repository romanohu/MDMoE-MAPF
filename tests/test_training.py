import pytest
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch_geometric.data import Data

from moe_mapf.models import ExpertMoEPlanner, ReCATPlanner
from moe_mapf.online_expert import QualityImprovementExpert
from moe_mapf.supervised_training import build_amp, compute_loss, train_one_epoch


@pytest.fixture
def router(tmp_path):
    torch.manual_seed(42)
    paths = []
    for index in range(2):
        expert = ReCATPlanner(
            obs_radius=2,
            dim_hidden=8,
            heads=2,
            encoder_channels=8,
            encoder_dilations=(1,),
            encoder_group_norm_groups=4,
            processor_rounds=1,
        )
        path = tmp_path / f"expert_{index}.pt"
        expert.save(path)
        paths.append(str(path))
    return ExpertMoEPlanner(
        expert_config={},
        expert_model_paths=paths,
        expert_model_type="recat",
        freeze_experts=True,
        router_dim_hidden=8,
        router_num_layers=1,
    )


@pytest.fixture
def batch():
    torch.manual_seed(123)
    return Data(
        x=torch.randn(4, 4, 5, 5),
        edge_index=torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]]),
        edge_attr=torch.zeros(4, 3),
        y=torch.tensor([0, 1, 2, 3]),
        loss_mask=torch.tensor([True, False, True, True]),
    )


def router_config():
    return OmegaConf.create(
        {"mode": {"name": "router", "aux_loss": {"router_z": 0.0, "entropy": 0.0}}}
    )


def test_router_without_regularization_uses_masked_cross_entropy(router, batch):
    logits, loss, _ = compute_loss(router_config(), router, batch)
    expected = F.cross_entropy(logits[batch.loss_mask], batch.y[batch.loss_mask])
    torch.testing.assert_close(loss, expected)


def test_router_epoch_updates_router_and_keeps_experts_frozen(router, batch):
    cfg = router_config()
    before = {name: value.clone() for name, value in router.state_dict().items()}
    optimizer = torch.optim.AdamW(
        [parameter for parameter in router.parameters() if parameter.requires_grad],
        lr=0.01,
    )
    metrics = train_one_epoch(
        cfg=cfg,
        model=router,
        dataloader_train=[batch],
        optimizer=optimizer,
        amp=build_amp(cfg, "cpu"),
    )
    after = router.state_dict()
    for name, value in before.items():
        if name.startswith("experts."):
            torch.testing.assert_close(after[name], value, rtol=0, atol=0)
    assert any(
        not torch.equal(after[name], before[name])
        for name in before
        if name.startswith("router.")
    )
    assert torch.isfinite(torch.tensor(metrics["loss/train"]))
    assert 0 <= metrics["acc/train"] <= 1
    assert 0 <= metrics["router/usage_max"] <= 1


def test_quality_improvement_latches_and_resets_its_instance_budget():
    expert = QualityImprovementExpert(max_instances=2)
    assert not expert.begin_round(None)
    assert not expert.begin_round(0.79)
    assert expert.begin_round(0.8)
    assert expert.snapshots_for(40, 40) == []
    expected = [(16, 53), (32, 40), (48, 26), (64, 13)]
    assert expert.snapshots_for(80, 40) == expected
    assert expert.snapshots_for(80, 40) == expected
    assert not expert.wants_reference_solve()
    assert not expert.begin_round(0.1)
    assert expert.active
    assert expert.wants_reference_solve()
