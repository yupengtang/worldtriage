"""Check the exact historical-checkpoint exception and unused-head guarantee."""

import pytest
import torch

from worldtriage.protocol.cross_encoder import UnavailableDiagnosticHead, load_target_checkpoint
from worldtriage.models.core import Config
from worldtriage.models.sync_baseline import SyncBaseline


def tiny_target():
    return SyncBaseline(Config(D=32, H=32, Z=8, tdim=8, horizons=(1,), stochastic=False)).eval()


def historical_state(model):
    return {key: value for key, value in model.state_dict().items() if not key.startswith('iv_head.')}


def test_absent_unused_diagnostic_is_guarded_and_predictions_work():
    model = tiny_target()
    audit = load_target_checkpoint(model, historical_state(model))
    assert len(audit['missing_keys']) == 4
    assert isinstance(model.iv_head, UnavailableDiagnosticHead)
    batch = {'t': torch.tensor([[0.25, 0.75, 1.25, 1.75]]),
             'mod': torch.tensor([[0, 1, 0, 1]]), 'mask': torch.ones(1, 4, dtype=torch.bool),
             'corrupted': torch.zeros(1, 4, dtype=torch.bool),
             'emb_video': torch.zeros(1, 4, 1024), 'emb_audio': torch.zeros(1, 4, 768),
             'emb_text': torch.zeros(1, 4, 384), 'act_t': torch.zeros(1, 2),
             'act_verb': torch.full((1, 2), -1), 'act_noun': torch.full((1, 2), -1),
             'act_mask': torch.zeros(1, 2, dtype=torch.bool), 'window_end': torch.tensor([2.])}
    with torch.no_grad():
        belief, _ = model.filter(batch)
        outputs = model.rollout_predict(belief, batch)
    assert outputs['cproj_video'].shape == (1, 1, 128)
    assert torch.isfinite(outputs['cproj_video']).all()
    with pytest.raises(RuntimeError, match='no trained iv_head'):
        model.iv_head(torch.zeros(1, 1))


def test_other_missing_parameter_is_rejected():
    model = tiny_target()
    state = historical_state(model)
    del state['to_h.weight']
    with pytest.raises(RuntimeError, match='Unsafe target checkpoint mismatch'):
        load_target_checkpoint(model, state)


def test_unexpected_parameter_is_rejected():
    model = tiny_target()
    state = historical_state(model)
    state['unexpected.weight'] = torch.zeros(1)
    with pytest.raises(RuntimeError, match='Unsafe target checkpoint mismatch'):
        load_target_checkpoint(model, state)
