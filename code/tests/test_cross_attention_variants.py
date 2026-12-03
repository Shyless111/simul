from types import SimpleNamespace

import pytest
import torch

import brier_policy_v2 as v2
import regret_readiness as shared
from reina_policy import ReinaPolicy, MSE_CROSS_METHOD, reina_loss


@pytest.mark.parametrize('time_encoding', [False, True])
def test_v1_cross_keeps_labels_history_and_only_prefix_memory(monkeypatch,time_encoding):
    class Tokenizer:
        pad_token_id=0
        eos_token_id=1
        def __call__(self,text,**kwargs):
            return {'input_ids':torch.tensor([[3,4,5,1,0]])}
    model=SimpleNamespace(mt5_tokenizer=Tokenizer(),mt5_model=SimpleNamespace(
        _shift_right=lambda x:torch.tensor([[0,3,4,5,1]]),get_input_embeddings=lambda:None))
    def context(model,raw,end,device):
        return dict(end=end,encoder_outputs=SimpleNamespace(last_hidden_state=torch.full((1,3,8),float(end))),
                    attention_mask=torch.tensor([[1,1,0]]))
    hidden=torch.arange(40.).reshape(1,5,8)
    prefix=torch.zeros(1,5,7)
    prefix[0,0,3]=5; prefix[0,1,1]=5; prefix[0,2,5]=5
    histories=[]
    def decode(model,ctx,ids):
        histories.append(ids.clone())
        return hidden,prefix if ctx['end']==20 else -prefix
    monkeypatch.setattr(shared,'encoder_context',context)
    monkeypatch.setattr(shared,'decode_state',decode)
    args=SimpleNamespace(policy_supervision='brier_gain',history_mode='reference',min_prefix_frames=20,
        read_stride=10,fps=30.,time_encoding=time_encoding,policy_arch='transformer')
    rng=SimpleNamespace(choice=lambda ends:20)
    previous=shared.training_example(model,{'src_length_batch':[315]},'text',rng,args,'cpu','decoder')
    args.policy_arch='cross_attention'
    features,labels,details=shared.training_example(model,{'src_length_batch':[315]},'text',rng,args,'cpu','decoder')
    assert torch.equal(features['decoder'],previous[0]) and torch.equal(labels,previous[1])
    assert torch.equal(details['valid_mask'],previous[2]['valid_mask'])
    assert details['valid_mask'].tolist()==[[True,False,True,False,False]]
    assert torch.equal(features['memory'],torch.full((1,3,8),20.))
    assert features['memory_valid'].tolist()==[[True,True,False]]
    assert all(torch.equal(h,histories[0]) for h in histories)
    assert all(not t.requires_grad for t in features.values()) and not labels.requires_grad
    policy=shared.make_policy(8,SimpleNamespace(policy_arch='cross_attention',time_encoding=time_encoding))
    assert policy.method==(shared.BRIER_CROSS_TIME_METHOD if time_encoding else shared.BRIER_CROSS_METHOD)
    scores=shared.valid_policy_scores(policy,features,details)
    assert scores.shape==labels.shape


def test_v2_cross_masks_loss_without_removing_history_and_batches_memory(tmp_path):
    torch.manual_seed(42)
    policy=v2.BrierCrossAttentionCorrelationPolicy(8).eval()
    first=dict(decoder=torch.randn(1,4,8),memory=torch.randn(1,3,8),memory_valid=torch.tensor([[True,True,False]]))
    second=dict(decoder=torch.randn(1,2,8),memory=torch.randn(1,5,8),memory_valid=torch.ones(1,5,dtype=torch.bool))
    mask=torch.tensor([[True,False,True,False]])
    a=v2.prepare_example((first,torch.tensor([-.7,.4]),{'valid_mask':mask}))
    b=v2.prepare_example((second,torch.tensor([.2,.8]),{'valid_mask':torch.ones(1,2,dtype=torch.bool)}))
    assert len(a)==5 and torch.equal(a[0],first['decoder'][0]) and torch.equal(a[2],mask[0])
    args=SimpleNamespace(lambda_reg=.05,bn_epsilon=1e-5)
    loss,stats=v2.batch_loss(policy,[a,b],args,'cpu')
    q=torch.cat([policy(first)[mask],policy(second).flatten()])
    expected=v2.correlation_loss(q,torch.tensor([-.7,.4,.2,.8]),torch.ones(4,dtype=torch.bool))[0]
    assert torch.allclose(loss,expected,atol=1e-7) and stats['valid_tokens']==4
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    assert policy.decoder.multihead_attn.in_proj_weight.grad.abs().sum()>0
    path=tmp_path/'v2_cross.pth'
    shared.save_policy(path,policy,SimpleNamespace(policy_arch='cross_attention'),'base',1,stats)
    state=torch.load(path)
    assert state['method']==v2.CROSS_METHOD
    clone=v2.BrierCrossAttentionCorrelationPolicy(8).eval()
    clone.load_state_dict(state['policy'],strict=True)
    assert torch.equal(policy(first),clone(first))


def test_shared_cross_head_preserves_reina_state_and_real_mse_output():
    raw=shared.CrossAttentionReadinessGate(8).eval()
    policy=ReinaPolicy(8,'mse','cross_attention').eval()
    policy.load_state_dict(raw.state_dict(),strict=True)
    assert policy.method==MSE_CROSS_METHOD
    x=dict(decoder=torch.randn(1,3,8),memory=torch.randn(1,5,8),memory_valid=torch.ones(1,5,dtype=torch.bool))
    assert torch.equal(policy(x),raw(x))
    with torch.no_grad():
        policy.head[-1].weight.zero_(); policy.head[-1].bias.fill_(-2.)
    assert torch.equal(policy(x),torch.full((1,3),-2.))
    gain=torch.tensor([[-1.,0.,1.]],requires_grad=True)
    loss,stats=reina_loss(policy.read_logits(x),gain,torch.ones(1,3,dtype=torch.bool),objective='mse')
    assert torch.allclose(loss,torch.tensor(14./3)) and 'monotonic_loss' not in stats
    loss.backward()
    assert gain.grad is None
