from types import SimpleNamespace

import pytest
import torch

import evaluate_brier as module


def options(tmp_path):
    base = tmp_path / 'base.pth'
    torch.save({'model': {}}, base)
    state = dict(method=module.METHOD, args=dict(policy_arch='mlp', seed=42, max_new_tokens=100),
                 base_sha256=module.fingerprint(base), policy={})
    policy = tmp_path / 'policy.pth'
    torch.save(state, policy)
    return SimpleNamespace(base=base, policy=policy, threshold=.045,
                           output_dir=tmp_path/'evaluation', limit=2), state


def test_routes_raw_v2_sigmoid_and_freezes_translator(monkeypatch, tmp_path):
    args, _ = options(tmp_path)
    class Model:
        mt5_model = SimpleNamespace(config=SimpleNamespace(d_model=768))
        def to(self, device): return self
        def eval(self): return self
        def requires_grad_(self, enabled):
            assert not enabled
            return self
    class Policy:
        def __init__(self, width): assert width == 768
        def to(self, device): return self
        def load_state_dict(self, weights, strict): assert weights == {} and strict
    monkeypatch.setattr(module, 'Uni_Sign', lambda config: Model())
    monkeypatch.setattr(module, 'BrierCorrelationPolicy', Policy)
    monkeypatch.setattr(module, 'load_unisign_checkpoint', lambda *args, **kwargs: None)
    monkeypatch.setattr(module, 'read_records', lambda path: [])
    def evaluate(model, policy, config, device, output, limit):
        assert config.policy_supervision == 'brier_gain_corr'
        assert config.policy_features == 'decoder' and config.eval_split == 'test'
        assert config.finetune == str(args.base) and config.threshold == .045
        assert output == args.output_dir and limit == 2
        return dict(ne=0, early_eos_samples=0, truncated_samples=0)
    monkeypatch.setattr(module, 'evaluate', evaluate)
    assert module.main(args)['ne'] == 0


def test_rejects_wrong_method_and_base_before_model_load(tmp_path):
    args, state = options(tmp_path)
    state['method'] = 'different policy'
    torch.save(state, args.policy)
    with pytest.raises(ValueError, match='V2 MLP'): module.main(args)
    state['method'] = module.METHOD
    state['base_sha256'] = 'wrong fingerprint'
    torch.save(state, args.policy)
    with pytest.raises(ValueError, match='fingerprints'): module.main(args)


@pytest.mark.parametrize('threshold,limit', [(float('nan'),0),(-.1,0),(1.1,0),(.5,-1)])
def test_invalid_threshold_and_limit(tmp_path, threshold, limit):
    args, _ = options(tmp_path)
    args.threshold, args.limit = threshold, limit
    with pytest.raises(ValueError, match='threshold'): module.main(args)
