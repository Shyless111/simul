"""REINA equations 5--6 on a frozen Uni-Sign pose translator."""
import argparse
import copy
import json
import math
import random
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

import utils
from adaptive_read_write import encoder_context, fingerprint, loader
from divergence_policy import decode_state
from future_context import load_unisign_checkpoint
from models import Uni_Sign
from regret_readiness import (evaluate, observed_features, save_policy, reference_brier_gain,
                             ReadinessGate, CrossAttentionReadinessGate, encoder_policy_features)


METHOD = 'REINA-UniSign-pose-matched-greedy-v1'
MSE_METHOD = 'REINA-UniSign-logprob-gain-MSE-v1'
MSE_CROSS_METHOD = 'REINA-UniSign-logprob-gain-MSE-CrossAttention-v1'
BRIER_METHOD = 'REINA-UniSign-BrierGain-Correlation-Monotonic-Greedy-v1'
BRIER_MLP_METHOD = 'REINA-UniSign-BrierGain-Correlation-Monotonic-MLP-Greedy-v1'
BRIER_CROSS_METHOD = 'REINA-UniSign-BrierGain-Correlation-Monotonic-CrossAttention-Greedy-v1'


@torch.no_grad()
def reference_gain(prefix_logits, full_logits, target):
    if prefix_logits.shape != full_logits.shape or prefix_logits.shape[:2] != target.shape:
        raise ValueError('REINA needs aligned reference tokens, histories and vocabulary')
    prefix = prefix_logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    full = full_logits.float().log_softmax(-1).gather(-1, target.unsqueeze(-1)).squeeze(-1)
    return full-prefix


def reina_loss(read_scores, gain, valid, epsilon=.5, l2_weight=.05, *, objective='covariance'):
    if (read_scores.shape != gain.shape or valid.shape != gain.shape or gain.ndim != 2
            or valid.dtype != torch.bool or not valid.any() or not valid[:,0].all()
            or ((~valid[:,:-1]) & valid[:,1:]).any()):
        raise ValueError('REINA requires nonempty right-padded token sequences')
    values = gain.detach()[valid].float()
    if not torch.isfinite(values).all() or not torch.isfinite(read_scores[valid]).all():
        raise ValueError('Nonfinite REINA scores or reference gains')
    if objective == 'mse':
        loss = F.mse_loss(read_scores[valid].float(), values)
        return loss, dict(policy_loss=float(loss.detach()),
            predicted_gain_mean=float(read_scores[valid].detach().mean()),
            gain_mean=float(values.mean()), gain_std=float(values.std(unbiased=False)))
    if objective not in ('covariance', 'brier_covariance'):
        raise ValueError('Unknown REINA objective')
    # Batch normalization across real tokens, without learned affine parameters or running stats.
    normalized = (values-values.mean()) / (values.var(unbiased=False)+1e-5).sqrt()
    q = read_scores.sigmoid()
    policy = -(q[valid]*normalized).mean()
    previous = torch.cat([torch.zeros_like(q[:,:1]),q[:,:-1].cummax(-1).values],-1)
    monotonic = (previous-q-epsilon).relu()[valid].mean()
    regularization = q[valid].square().mean()
    loss = policy+monotonic+l2_weight*regularization
    return loss, dict(policy_loss=float(policy.detach()), monotonic_loss=float(monotonic.detach()),
        regularization=float(regularization.detach()), read_mean=float(q[valid].detach().mean()),
        gain_mean=float(values.mean()), gain_std=float(values.std(unbiased=False)))


class ReinaPolicy(CrossAttentionReadinessGate):
    feature_mode = 'decoder'
    method = METHOD

    def __init__(self, input_width, objective='covariance', policy_arch='transformer'):
        if (policy_arch not in ('transformer', 'mlp', 'cross_attention')
                or (policy_arch == 'mlp' and objective != 'brier_covariance')
                or (policy_arch == 'cross_attention' and objective not in ('mse', 'brier_covariance'))):
            raise ValueError('Unsupported architecture and REINA objective combination')
        if policy_arch == 'cross_attention':
            super().__init__(input_width)
        else:
            nn.Module.__init__(self)
        self.policy_arch = policy_arch
        self.objective = objective
        self.method = MSE_METHOD if objective == 'mse' else METHOD
        if objective == 'brier_covariance':
            self.method = BRIER_METHOD
        if policy_arch == 'mlp':
            self.method = BRIER_MLP_METHOD
            self.mlp = ReadinessGate(input_width, 'decoder')
            return
        if policy_arch == 'cross_attention':
            self.method = MSE_CROSS_METHOD if objective == 'mse' else BRIER_CROSS_METHOD
            return
        self.projection = nn.Linear(input_width,512)
        layer = nn.TransformerEncoderLayer(512,4,2048,dropout=.1,batch_first=True)
        self.encoder = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.output = nn.Linear(512,1)

    def read_logits(self, features, valid=None):
        if self.policy_arch == 'cross_attention':
            return super().forward(features, valid)
        if self.policy_arch == 'mlp':
            return self.mlp(features)
        length = features.shape[1]
        causal = torch.ones(length,length,device=features.device,dtype=torch.bool).triu(1)
        hidden = self.encoder(self.projection(features.float()),mask=causal,
                              src_key_padding_mask=None if valid is None else ~valid)
        return self.output(hidden).squeeze(-1)

    def forward(self, features):
        if self.objective == 'mse':
            return self.read_logits(features)
        if self.objective == 'brier_covariance':
            # Brier's shared risk interface consumes READ scores directly, not WRITE logits.
            return self.read_logits(features).sigmoid()
        # Shared streaming decoder expects WRITE logits; REINA predicts READ logits.
        return -self.read_logits(features)


@torch.no_grad()
def training_example(model,raw,text,rng,args,device):
    total = int(raw['src_length_batch'][0])
    endpoints = list(range(args.min_prefix_frames,total,args.read_stride))
    if not endpoints:
        return None
    end = rng.choice(endpoints)
    target = model.mt5_tokenizer(text,return_tensors='pt')['input_ids'].to(device)
    ids = model.mt5_model._shift_right(target)
    prefix = encoder_context(model,raw,end,device)
    hidden, prefix_logits = decode_state(model,prefix,ids)
    _, full_logits = decode_state(model,encoder_context(model,raw,total,device),ids)
    if args.objective == 'brier_covariance':
        gain, _, _ = reference_brier_gain(prefix_logits,full_logits,target)
    else:
        gain = reference_gain(prefix_logits,full_logits,target)
    valid = target.ne(model.mt5_tokenizer.pad_token_id)
    features = observed_features(hidden,prefix_logits,None,end,args.fps,'decoder')
    if getattr(args, 'policy_arch', '') == 'cross_attention':
        inputs = encoder_policy_features(features, prefix)
        return (features[valid].cpu(), gain[valid].cpu(),
                inputs['memory'][0].cpu(), inputs['memory_valid'][0].cpu())
    return features[valid].cpu(),gain[valid].cpu()


def policy_batch(examples,device):
    features = pad_sequence([e[0] for e in examples],batch_first=True).to(device)
    gain = pad_sequence([e[1] for e in examples],batch_first=True).to(device)
    lengths = torch.tensor([len(e[1]) for e in examples],device=device)
    valid = torch.arange(gain.shape[1],device=device)[None,:] < lengths[:,None]
    if len(examples[0]) == 4:
        features = dict(decoder=features,
                        memory=pad_sequence([e[2] for e in examples],batch_first=True).to(device),
                        memory_valid=pad_sequence([e[3] for e in examples],batch_first=True).to(device))
    return features,gain,valid


def lr_at_step(step,peak,warmup):
    return peak*min(step/warmup,math.sqrt(warmup/step))


def verify(model,policy,data,args,device,output):
    examples=[]
    for raw,target in data:
        example=training_example(model,raw,target['gt_sentence'][0],random.Random(42),args,device)
        if example is not None:
            examples.append(example)
        if len(examples)==2:
            break
    if not examples:
        raise ValueError('No usable REINA training prefix')
    end=min(args.read_stride,int(raw['src_length_batch'][0])-1)
    changed=copy.deepcopy(raw)
    changed['raw_keypoints'][end:]+=1000
    changed['raw_scores'][end:]*=0
    a=encoder_context(model,raw,end,device)['encoder_outputs'].last_hidden_state
    b=encoder_context(model,changed,end,device)['encoder_outputs'].last_hidden_state
    assert torch.equal(a,b)
    features,gain,valid=policy_batch(examples,device)
    scores=policy.read_logits(features,valid)
    loss,_=reina_loss(scores,gain,valid,objective=args.objective)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.parameters())
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())
    policy.zero_grad(set_to_none=True)
    policy.eval()
    with torch.no_grad():
        if policy.policy_arch == 'cross_attention':
            first={k:v[:1] for k,v in features.items()}
            short=dict(first,decoder=first['decoder'][:,:1])
            before=policy(short)
            full=policy(first)[:,:1]
        else:
            before=policy(features[:1,:1])
            full=policy(features[:1])[:,:1]
        assert torch.allclose(before,full,atol=2e-5,rtol=1e-5)
        clone=ReinaPolicy(model.mt5_model.config.d_model,args.objective,policy.policy_arch).to(device).eval()
        clone.load_state_dict(policy.state_dict(),strict=True)
        assert torch.equal(policy(features),clone(features))
    (output/'verification.json').write_text(json.dumps(dict(raw_prefix_invariance=True,
        translator_frozen_no_grad=True,policy_gradient=True,policy_state_roundtrip=True,
        causal_policy=True,reference_gain_detached=not gain.requires_grad),indent=2))


def main(args, epoch_callback=None):
    checkpoint = torch.load(args.policy_checkpoint,map_location='cpu') if args.policy_checkpoint else None
    if checkpoint is not None:
        args.objective = checkpoint['args'].get('objective','covariance')
        args.policy_arch = checkpoint['args'].get('policy_arch','transformer')
    if (args.dataset!='CSL_Daily' or args.rgb_support or args.future_mask_count or args.distill_weight
            or args.max_length!=100000 or args.read_stride!=10 or args.fps!=30.
            or args.epochs<1 or args.policy_batch_size<1 or args.warmup_steps<1
            or args.lr<=0 or args.max_new_tokens<1 or args.train_limit<0 or args.test_limit<0
            or not math.isfinite(args.threshold)
            or (args.objective!='mse' and not 0<=args.threshold<=1)
            or args.min_prefix_frames<10 or args.min_prefix_frames%10):
        raise ValueError('Requires full-frame pose READ10 and valid REINA settings')
    args.policy_supervision=('reina_logprob_gain_mse' if args.objective=='mse'
                             else 'reference-logprob-gain-covariance')
    if args.objective == 'brier_covariance':
        args.policy_supervision = 'brier_gain_corr'
    output=Path(args.output_dir)
    output.mkdir(parents=True,exist_ok=False)
    utils.set_seed(args.seed)
    device=torch.device('cuda',0)
    model=Uni_Sign(args).to(device).eval().requires_grad_(False)
    base_hash=fingerprint(args.finetune)
    state=torch.load(args.finetune,map_location='cpu')
    load_unisign_checkpoint(model,state['model'],initialize_future_mask=True)
    del state
    policy=ReinaPolicy(model.mt5_model.config.d_model,args.objective,args.policy_arch).to(device)
    if args.policy_checkpoint:
        state=checkpoint
        if state['method']!=policy.method or state['base_sha256']!=base_hash:
            raise ValueError('REINA policy/translator mismatch')
        policy.load_state_dict(state['policy'],strict=True)
    (output/'args.json').write_text(json.dumps(vars(args),indent=2))
    (output/'translator.json').write_text(json.dumps(dict(checkpoint=args.finetune,sha256=base_hash,
        frozen=True,trainable_policy_parameters=sum(p.numel() for p in policy.parameters())),indent=2))
    if args.mode=='eval':
        if not args.policy_checkpoint:
            raise ValueError('REINA evaluation requires a policy checkpoint')
        torch.cuda.reset_peak_memory_stats(device)
        evaluate(model,policy,args,device,output/'test',args.test_limit)
        summary_path=output/'test/summary.json'
        summary=json.loads(summary_path.read_text())
        direct_read = args.objective in ('mse', 'brier_covariance')
        summary.update(read_threshold=args.threshold if direct_read else 1-args.threshold,
            write_threshold=None if direct_read else args.threshold,
            policy_supervision=args.policy_supervision,
            peak_allocated_mib=torch.cuda.max_memory_allocated(device)/1024**2,
            peak_reserved_mib=torch.cuda.max_memory_reserved(device)/1024**2)
        summary_path.write_text(json.dumps(summary,indent=2))
        return
    data,_=loader(args,'train',args.train_limit)
    if args.verify:
        verify(model,policy,data,args,device,output)
    optimizer=torch.optim.AdamW(policy.parameters(),lr=args.lr,weight_decay=1e-4)
    step=0
    for epoch in range(1,args.epochs+1):
        policy.train()
        pending=[]
        totals=dict(examples=0,skipped=0,positions=0,updates=0,loss_sum=0.)
        for index,(raw,target) in enumerate(data):
            example=training_example(model,raw,target['gt_sentence'][0],
                random.Random(args.seed+epoch*1000003+index),args,device)
            if example is None:
                totals['skipped']+=1
            else:
                pending.append(example)
                totals['examples']+=1
            if pending and (len(pending)==args.policy_batch_size or index+1==len(data)):
                features,gain,valid=policy_batch(pending,device)
                optimizer.zero_grad(set_to_none=True)
                loss,details=reina_loss(policy.read_logits(features,valid),gain,valid,objective=args.objective)
                if not torch.isfinite(loss):
                    raise RuntimeError('Nonfinite REINA loss')
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(),10.,error_if_nonfinite=True)
                step+=1
                lr=lr_at_step(step,args.lr,args.warmup_steps)
                for group in optimizer.param_groups:
                    group['lr']=lr
                optimizer.step()
                assert all(p.grad is None for p in model.parameters())
                n=int(valid.sum())
                totals['positions']+=n; totals['updates']+=1
                totals['loss_sum']+=float(loss)*n
                for key,value in details.items():
                    totals[key+'_sum']=totals.get(key+'_sum',0.)+value*n
                if totals['updates']%10==0:
                    print(json.dumps(dict(epoch=epoch,video=index+1,total=len(data),step=step,
                        loss=float(loss),lr=lr,**details)),flush=True)
                pending=[]
        if not totals['positions']:
            raise RuntimeError('No usable REINA supervision')
        totals.update(epoch=epoch,step=step,loss=totals['loss_sum']/totals['positions'])
        for key in details:
            totals[key]=totals[key+'_sum']/totals['positions']
        policy.eval()
        save_policy(output/f'epoch{epoch}_policy.pth',policy,args,base_hash,epoch,totals)
        save_policy(output/'last_policy.pth',policy,args,base_hash,epoch,totals)
        with (output/'train.jsonl').open('a') as handle:
            handle.write(json.dumps(totals)+'\n')
        print(json.dumps(totals),flush=True)
        if epoch_callback is not None:
            epoch_callback(epoch)
    assert fingerprint(args.finetune)==base_hash
    print('REINA_TRAIN_COMPLETE',flush=True)


def get_parser():
    parser=argparse.ArgumentParser(parents=[utils.get_args_parser()])
    parser.set_defaults(dataset='CSL_Daily',task='SLT',max_length=100000,batch_size=1,
        future_aware=True,future_mask_count=0,epochs=5,lr=1e-4)
    parser.add_argument('--mode',choices=['train','eval'],default='train')
    parser.add_argument('--objective',choices=['covariance','mse','brier_covariance'],default='covariance')
    parser.add_argument('--policy-arch',choices=['transformer','mlp','cross_attention'],default='transformer')
    parser.add_argument('--read-stride',type=int,default=10)
    parser.add_argument('--min-prefix-frames',type=int,default=20)
    parser.add_argument('--threshold',type=float,default=.5,help='WRITE threshold = 1 - paper READ alpha')
    parser.add_argument('--fps',type=float,default=30.)
    parser.add_argument('--max-new-tokens',type=int,default=100)
    parser.add_argument('--train-limit',type=int,default=0)
    parser.add_argument('--test-limit',type=int,default=0)
    parser.add_argument('--policy-checkpoint',default='')
    parser.add_argument('--policy-batch-size',type=int,default=16)
    parser.add_argument('--warmup-steps',type=int,default=500)
    parser.add_argument('--verify',action='store_true')
    return parser


if __name__=='__main__':
    main(get_parser().parse_args())
