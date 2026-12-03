import csv
import io
from types import SimpleNamespace

import pytest
import torch

import brier_policy_v2 as v2
import regret_readiness as shared


def test_masked_population_normalization_exact_objective_and_gradient():
    q = torch.tensor([[.2,.8,float('nan')],[.5,.6,.7]],requires_grad=True)
    gain = torch.tensor([[-.5,1.,float('nan')],[.2,-.1,.4]],requires_grad=True)
    valid = torch.tensor([[True,True,False],[True,True,True]])
    loss,stats = v2.correlation_loss(q,gain,valid,lambda_reg=.13,epsilon=1e-5)
    values = gain.detach()[valid]
    z = (values-values.mean())/(values.var(unbiased=False)+1e-5).sqrt()
    expected = -(q[valid]*z).mean()+.13*q[valid].square().mean()
    assert torch.equal(loss,expected)
    assert stats['gain_mean'] == pytest.approx(float(values.mean()))
    assert stats['gain_std'] == pytest.approx(float(values.std(unbiased=False)))
    assert stats['total_loss'] == pytest.approx(stats['corr_loss']+.13*stats['reg_loss'])
    loss.backward()
    assert gain.grad is None and q.grad[0,2] == 0
    assert torch.allclose(q.grad[valid],(-z+.26*q.detach()[valid])/5)
    assert stats['valid_tokens'] == 5


@pytest.mark.parametrize('values', [[-.7], [.4,.4,.4], [0.,1e-10,-1e-10]])
def test_singleton_constant_and_low_variance(values):
    gains = torch.tensor(values)
    q = torch.full_like(gains,.5,requires_grad=True)
    loss,stats = v2.correlation_loss(q,gains,torch.ones_like(gains,dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(q.grad).all()
    assert stats['low_variance_batch']
    if len(set(values)) == 1:
        assert stats['corr_loss'] == 0 and loss.item() == pytest.approx(.05*.25)


def test_invalid_empty_and_nonfinite_positions_fail():
    with pytest.raises(ValueError):
        v2.correlation_loss(torch.zeros(2),torch.zeros(2),torch.zeros(2,dtype=torch.bool))
    for epsilon,weight in [(0,.05),(1e-5,-1),(float('nan'),.05)]:
        with pytest.raises(ValueError):
            v2.correlation_loss(torch.ones(2)*.5,torch.ones(2),torch.ones(2,dtype=torch.bool),weight,epsilon)
    with pytest.raises(ValueError):
        v2.correlation_loss(torch.ones(2)*.5,torch.tensor([0.,float('nan')]),torch.ones(2,dtype=torch.bool))


def test_valid_tokens_pooled_across_videos_not_mean_of_video_losses():
    class Gate:
        def __call__(self,x):
            return x[:,0]
    examples=[(torch.tensor([[.1]]),torch.tensor([-.8])),
              (torch.tensor([[.2],[.7],[.9]]),torch.tensor([0.,.2,.6]))]
    args=SimpleNamespace(lambda_reg=.05,bn_epsilon=1e-5)
    loss,stats=v2.batch_loss(Gate(),examples,args,'cpu')
    q,gains=torch.tensor([.1,.2,.7,.9]),torch.tensor([-.8,0.,.2,.6])
    expected=v2.correlation_loss(q,gains,torch.ones(4,dtype=torch.bool))[0]
    assert torch.equal(loss,expected) and stats['valid_tokens']==4


def test_same_v1_parameters_sigmoid_only_and_checkpoint_roundtrip(tmp_path):
    v1=shared.ReadinessGate(768,'decoder')
    policy=v2.BrierCorrelationPolicy(768)
    policy.load_state_dict(v1.state_dict(),strict=True)
    assert sum(p.numel() for p in policy.parameters())==98561
    features=shared.observed_features(torch.randn(1,3,768),None,None,10,30.,'decoder')
    assert torch.equal(policy(features),v1(features).sigmoid())
    assert ((policy(features)>0)&(policy(features)<1)).all()
    # Inference has no batch statistics: adding other positions leaves a position's score unchanged.
    assert torch.allclose(policy(features[:,:1]),policy(features)[:,:1],atol=1e-7)
    assert not list(policy.buffers())
    path=tmp_path/'epoch1_policy.pth'
    shared.save_policy(path,policy,SimpleNamespace(inference_supervision='brier_gain_corr'),'hash',1,{})
    state=torch.load(path)
    assert state['method']==v2.METHOD and state['method']!=shared.GAIN_METHODS['brier_gain']
    clone=v2.BrierCorrelationPolicy(768); clone.load_state_dict(state['policy'],strict=True)
    assert torch.equal(clone(features),policy(features))


def test_correlation_updates_only_policy_and_preserves_negative_label():
    features=torch.randn(4,8)
    gains=torch.tensor([-.8,-.1,.3,.9],requires_grad=True)
    policy=v2.BrierCorrelationPolicy(8)
    before=[p.detach().clone() for p in policy.parameters()]
    optimizer=torch.optim.AdamW(policy.parameters(),lr=1e-4)
    loss,stats=v2.correlation_loss(policy(features),gains,torch.ones(4,dtype=torch.bool))
    loss.backward(); optimizer.step()
    assert gains.grad is None
    assert stats['gain_mean']==pytest.approx(float(gains.mean()))
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    assert any(not torch.equal(a,b) for a,b in zip(before,policy.parameters()))


def test_v2_stream_raw_sigmoid_no_double_sigmoid_multiple_writes_and_eos(monkeypatch):
    model=SimpleNamespace(mt5_model=SimpleNamespace(config=SimpleNamespace(decoder_start_token_id=0),
        get_input_embeddings=lambda:None),mt5_tokenizer=SimpleNamespace(eos_token_id=1))
    encoded=[]
    def encode(model,raw,end,device):
        encoded.append(end); return end
    monkeypatch.setattr(shared,'encoder_context',encode)
    def decode(model,end,ids):
        logits=torch.zeros(1,ids.shape[1],8)
        logits[0,-1,4 if ids.shape[1]<3 else 1]=10
        return torch.full((1,ids.shape[1],8),float(end)),logits
    monkeypatch.setattr(shared,'decode_state',decode)
    monkeypatch.setattr(shared,'observed_features',lambda hidden,*args:hidden)
    monkeypatch.setattr(shared,'decode_text',lambda tok,ids:''.join(map(str,ids)))
    class Gate:
        feature_mode='decoder'
        def __call__(self,hidden):
            assert hidden[0,0,0]!=25, 'final must bypass policy'
            return torch.where(hidden[...,0]==10,.6,.25)
    args=SimpleNamespace(policy_supervision='brier_gain_corr',read_stride=10,
        max_new_tokens=100,fps=30.,threshold=.25)
    result=shared.stream(model,Gate(),dict(src_length_batch=[25],name_batch=['x']),args,'cpu')
    assert encoded==[10,20,25]
    assert result['steps'][0]['action']=='READ'
    assert [s['frames'] for s in result['steps'] if s['action']=='WRITE']==[20,20]
    assert result['steps'][-2]['action']=='READ' and result['steps'][-2]['candidate']==1
    assert result['eos_frame']==25 and result['prediction']=='44'


def test_epoch_evaluation_only_requests_test_and_every_alpha(monkeypatch,tmp_path):
    calls=[]
    records=[dict(name=str(i),steps=[dict(forced=True,candidate=1)],) for i in range(2)]
    def evaluate(model,policy,args,device,output,limit):
        calls.append((args.eval_split,args.threshold,args.policy_supervision,limit))
        return dict(method=v2.METHOD,eval_split='test',ne=0,early_eos_samples=0,
            truncated_samples=0,bleu4=1.,al_ms=100.,character_al_ms=120.)
    monkeypatch.setattr(v2,'evaluate',evaluate)
    monkeypatch.setattr(v2,'read_records',lambda path:records)
    monkeypatch.setattr(v2,'validate_record',lambda record,reference:None)
    monkeypatch.setattr(v2,'summarize',lambda records,args:dict(ne=0,bleu4=1.,al_ms=100.,character_al_ms=120.))
    args=SimpleNamespace(smoke=True,alphas=[.25,.75],policy_supervision='brier_gain')
    rows=[]; handle=io.StringIO()
    writer=csv.DictWriter(handle,fieldnames=['epoch','split','alpha','samples','bleu4','token_al_ms','character_al_ms','ne'])
    v2.evaluate_epoch(None,SimpleNamespace(eval=lambda:None,method=v2.METHOD),args,'cpu',tmp_path,1,rows,writer,handle)
    assert calls==[('test',.25,'brier_gain_corr',2),('test',.75,'brier_gain_corr',2)]
    assert len(rows)==2 and (tmp_path/'epoch1_evaluation_COMPLETE').exists()
    assert args.policy_supervision=='brier_gain'


def test_transformer_full_history_padding_masked_normalization_gradient_and_roundtrip(tmp_path):
    torch.manual_seed(42)
    policy=v2.BrierTransformerCorrelationPolicy(768).eval()
    assert len(policy.encoder.layers)==2
    layer=policy.encoder.layers[0]
    assert layer.self_attn.embed_dim==512 and layer.self_attn.num_heads==4
    assert layer.linear1.out_features==2048
    x=torch.randn(1,4,768)
    valid=torch.tensor([[True,False,True,False]])
    item=(x,torch.tensor([-.7,.4]),{'valid_mask':valid})
    a=v2.prepare_example(item)
    b=v2.prepare_example((x[:,:2],torch.tensor([.2,.8]),{'valid_mask':torch.ones(1,2,dtype=torch.bool)}))
    assert torch.equal(a[0],x[0]) and torch.equal(a[2],valid[0])
    assert torch.equal(a[1][a[2]],item[1])
    args=SimpleNamespace(lambda_reg=.05,bn_epsilon=1e-5)
    loss,stats=v2.batch_loss(policy,[a,b],args,'cpu')
    q=torch.cat([policy(x)[valid],policy(x[:,:2]).flatten()])
    gains=torch.tensor([-.7,.4,.2,.8])
    expected=v2.correlation_loss(q,gains,torch.ones(4,dtype=torch.bool))[0]
    assert torch.allclose(loss,expected,atol=1e-7) and stats['valid_tokens']==4
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
    assert any(p.grad.abs().sum()>0 for p in policy.parameters())
    changed=x.clone(); changed[:,2:]+=100
    with torch.no_grad():
        assert torch.allclose(policy(x)[:,:2],policy(changed)[:,:2],atol=1e-6)
        assert torch.allclose(policy(x)[:,:2],policy(x[:,:2]),atol=1e-6)
        assert ((policy(x)>0)&(policy(x)<1)).all()
    path=tmp_path/'policy.pth'
    shared.save_policy(path,policy,SimpleNamespace(policy_arch='transformer'),'base',1,{})
    state=torch.load(path)
    assert state['method']==v2.TRANSFORMER_METHOD and state['method']!=v2.METHOD
    clone=v2.BrierTransformerCorrelationPolicy(768).eval()
    clone.load_state_dict(state['policy'],strict=True)
    assert torch.equal(clone(x),policy(x))


def test_prepare_mlp_preserves_original_features_and_labels():
    x,y=torch.randn(3,8),torch.tensor([-.5,0.,.5])
    a,b=v2.prepare_example((x,y,{}))
    assert torch.equal(a,x) and torch.equal(b,y)


def test_explicit_output_keeps_batch_comparisons_separate(tmp_path):
    args=SimpleNamespace(policy_arch='transformer',smoke=False,output_dir='')
    original=v2.output_root(args)
    assert original==v2.PROJECT/'out/csl_daily_brier_policy_v2_20261121_transformer'
    args.output_dir=str(tmp_path/'batch64')
    separate=v2.output_root(args)
    assert separate!=original and separate==tmp_path/'batch64'
    separate.mkdir(exist_ok=False)
    with pytest.raises(FileExistsError):
        separate.mkdir(exist_ok=False)


def test_transformer_batch64_normalizes_all_valid_tokens_together():
    torch.manual_seed(42)
    policy=v2.BrierTransformerCorrelationPolicy(768).eval()
    examples=[]
    for index in range(64):
        length=2+index%4
        hidden=torch.randn(length,768)
        valid=torch.arange(length)%2==0
        gains=torch.linspace(-.3,.3,length)+index/64
        examples.append((hidden,gains,valid))
    args=SimpleNamespace(lambda_reg=.05,bn_epsilon=1e-5)
    loss,stats=v2.batch_loss(policy,examples,args,'cpu')
    hidden,gains,valid=[torch.nn.utils.rnn.pad_sequence(list(values),batch_first=True)
                       for values in zip(*examples)]
    expected,expected_stats=v2.correlation_loss(policy(hidden),gains,valid)
    assert torch.equal(loss,expected)
    assert stats==expected_stats and stats['valid_tokens']==sum(int(e[2].sum()) for e in examples)
    # Accumulating four separately normalized batches is not normalization over 64 videos.
    separate=torch.stack([v2.batch_loss(policy,examples[start:start+16],args,'cpu')[0]
                          for start in range(0,64,16)]).mean()
    assert not torch.allclose(loss,separate,atol=1e-5)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in policy.parameters())
