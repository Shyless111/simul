from types import SimpleNamespace

import pytest
import torch

import regret_readiness as module


def test_external_epoch5_evaluation_routes_checkpoint_and_gpu(monkeypatch, tmp_path):
    from script import run_readiness_brier_gain as runner
    requested = []
    monkeypatch.setattr(runner, 'wait_gpu', requested.append)
    def launch(command, directory, name, env):
        assert requested == [6]
        assert env['CUDA_VISIBLE_DEVICES'] == '6'
        assert command[command.index('--policy-checkpoint')+1] == str(tmp_path/'epoch5.pth')
        assert command[command.index('--eval-split')+1] == 'test'
        assert command[command.index('--test-limit')+1] == '0'
        assert command[command.index('--read-stride')+1] == '10'
        assert name == 'test_epoch5_threshold0.05'
        raise RuntimeError('validated launch')
    monkeypatch.setattr(runner, 'launch', launch)
    with pytest.raises(RuntimeError, match='validated launch'):
        runner.evaluate_point(tmp_path, tmp_path/'base.pth', 5, .05, 'test', False,
                              gpu=6, policy_checkpoint=tmp_path/'epoch5.pth')


def test_user_example_and_same_argmax_nonzero_gain():
    prefix = torch.tensor([[[.30, .50, .20], [.76, .14, .10]]]).log()
    full = torch.tensor([[[.80, .10, .10], [.80, .10, .10]]]).log()
    gain, candidate, teacher = module.reference_brier_gain(prefix, full, torch.zeros(1,2,dtype=torch.long))
    assert gain.tolist()[0] == pytest.approx([.72, .0272], abs=2e-7)
    assert candidate.tolist() == [[1,0]] and teacher.tolist() == [[0,0]]


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_dense_full_vocabulary_equivalence_detached_and_reference_matters(dtype):
    torch.manual_seed(42)
    prefix = torch.randn(2,4,101,dtype=dtype,requires_grad=True)
    full = torch.randn_like(prefix,requires_grad=True)
    reference = torch.randint(0,101,(2,4))
    gain, _, _ = module.reference_brier_gain(prefix,full,reference)
    onehot = torch.nn.functional.one_hot(reference,101).float()
    expected = ((prefix.float().softmax(-1)-onehot).square().sum(-1)
                -(full.float().softmax(-1)-onehot).square().sum(-1))
    assert gain.dtype == torch.float32 and not gain.requires_grad
    assert torch.allclose(gain,expected,atol=2e-7)
    changed, _, _ = module.reference_brier_gain(prefix,full,(reference+1)%101)
    assert not torch.allclose(changed,gain)
    prediction = torch.zeros_like(gain,requires_grad=True)
    module.policy_loss(prediction,gain,SimpleNamespace(policy_supervision='brier_gain')).backward()
    assert prefix.grad is full.grad is None
    assert torch.allclose(prediction.grad,-2*gain/gain.numel())


def test_signed_extremes_zero_and_invalid_alignment():
    prefix = torch.tensor([[[1000.,-1000.],[-1000.,1000.]]])
    full = -prefix
    gain, _, _ = module.reference_brier_gain(prefix,full,torch.zeros(1,2,dtype=torch.long))
    assert gain.tolist() == [[-2.,2.]]
    zero, _, _ = module.reference_brier_gain(prefix,prefix,torch.zeros(1,2,dtype=torch.long))
    assert torch.equal(zero,torch.zeros_like(zero))
    with pytest.raises(ValueError,match='aligned'):
        module.reference_brier_gain(prefix,full[:,:1],torch.zeros(1,2,dtype=torch.long))


def test_linear_head_signed_gradient_checkpoint(tmp_path):
    gate = module.ReadinessGate(8,'decoder')
    gate.method = module.GAIN_METHODS['brier_gain']
    args = SimpleNamespace(policy_supervision='brier_gain',history_mode='reference')
    x, y = torch.randn(4,8), torch.tensor([-1.,0.,.5,1.])
    module.policy_loss(gate(x),y,args).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gate.parameters())
    assert any(p.grad.abs().sum()>0 for p in gate.parameters())
    path = tmp_path/'policy.pth'
    module.save_policy(path,gate,args,'base_hash',1,{})
    state = torch.load(path)
    assert state['method'] == module.GAIN_METHODS['brier_gain'] != module.RISK_METHOD
    clone = module.ReadinessGate(8,'decoder')
    clone.load_state_dict(state['policy'],strict=True)
    assert torch.equal(clone(x),gate(x))


@pytest.mark.parametrize('split', ['dev','test'])
def test_evaluation_uses_requested_split(monkeypatch,tmp_path,split):
    requests = []
    def loader(args,selected,limit):
        requests.append((selected,limit))
        return [({}, {'gt_sentence':['参考']})], None
    monkeypatch.setattr(module,'loader',loader)
    monkeypatch.setattr(module,'stream',lambda *args: {'prediction':'输出'})
    monkeypatch.setattr(module,'score_record',lambda record,reference: dict(record,reference=reference))
    monkeypatch.setattr(module,'summarize',lambda records,args: {'bleu4':0.})
    args = SimpleNamespace(eval_split=split,policy_supervision='brier_gain',threshold=.1,read_stride=10,fps=30.)
    gate = SimpleNamespace(eval=lambda:None,method=module.GAIN_METHODS['brier_gain'])
    summary = module.evaluate(None,gate,args,'cpu',tmp_path/split,limit=2)
    assert requests == [(split,2)] and summary['eval_split'] == split


def test_brier_stream_multiple_writes_same_chunk_and_final_override(monkeypatch):
    model = SimpleNamespace(mt5_model=SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=0),
        get_input_embeddings=lambda:None), mt5_tokenizer=SimpleNamespace(eos_token_id=1))
    monkeypatch.setattr(module,'encoder_context',lambda model,raw,end,device:end)
    def decode(model,end,ids):
        candidate = 4 if ids.shape[1]<3 else 1
        logits = torch.zeros(1,ids.shape[1],8)
        logits[0,-1,candidate] = 10
        return torch.zeros(1,ids.shape[1],8),logits
    monkeypatch.setattr(module,'decode_state',decode)
    monkeypatch.setattr(module,'observed_features',lambda hidden,*args:hidden)
    monkeypatch.setattr(module,'decode_text',lambda tokenizer,ids:''.join(map(str,ids)))
    gate = lambda hidden: torch.full(hidden.shape[:2],-.25)
    gate.feature_mode = 'decoder'
    args = SimpleNamespace(policy_supervision='brier_gain',read_stride=10,max_new_tokens=100,fps=30.,threshold=-.25)
    result = module.stream(model,gate,{'src_length_batch':[25],'name_batch':['sample']},args,'cpu')
    assert [s['frames'] for s in result['steps'] if s['action']=='WRITE'] == [10,10]
    assert result['prediction']=='44' and result['eos_frame']==25
    args.threshold = -1.
    result = module.stream(model,gate,{'src_length_batch':[25],'name_batch':['sample']},args,'cpu')
    assert [s['frames'] for s in result['steps'] if s['action']=='WRITE'] == [25,25]
