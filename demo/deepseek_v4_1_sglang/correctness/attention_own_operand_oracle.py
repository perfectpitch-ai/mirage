"""CPU-only L0 attention own-operand oracle for captured first-step tensors.
Online64 is a numerical diagnostic, not a bit-exact tensor-core emulator.
"""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
import argparse,ast,json,math
from pathlib import Path
from functools import lru_cache
import torch

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--local',required=True,type=Path)
    ap.add_argument('--stock',required=True,type=Path)
    ap.add_argument('--checkpoint',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    args=ap.parse_args();torch.set_num_threads(1)
    tree=ast.parse((args.checkpoint/'inference/model.py').read_text())
    ns=dict(torch=torch,math=math,lru_cache=lru_cache)
    nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('apply_rotary_emb','precompute_freqs_cis')]
    assert len(nodes)==2
    exec(compile(ast.Module(body=nodes,type_ignores=[]),'<originalrope>','exec'),ns)
    c=json.loads((args.checkpoint/'inference/config.json').read_text())
    f=ns['precompute_freqs_cis'](64,27994,0,c['rope_theta'],c['rope_factor'],c['beta_fast'],c['beta_slow'])[27993:27994]
    report=[]
    for rank in range(8):
        s=torch.load(args.stock/f'p27993_rank{rank}.pt',weights_only=True,map_location='cpu')
        l=torch.load(args.local/f'p27993_rank{rank}.pt',weights_only=True,map_location='cpu')
        assert s['position']==l['position']==27993 and s['input_token']==l['input_token']==361
        buf=l['attn0_buffers'];parts=buf['wq_b_part'].view(torch.float32).reshape(-1,8,4096)[:,0]
        q=parts[0].clone()
        for z in parts[1:]:q+=z
        q=q.bfloat16().reshape(1,1,8,512);ns['apply_rotary_emb'](q[...,-64:],f);q=q[0,0].float()
        raw=l['attn0_cache'].reshape(-1,528)
        val=raw[:,:512].contiguous().view(torch.float8_e4m3fn).float()
        scale=raw[:,512:].contiguous().view(torch.float8_e8m0fnu).float()
        kv=(val.reshape(-1,16,32)*scale[:,:,None]).reshape(-1,512)
        rows=(27993-torch.arange(127,-1,-1))%128;k=kv[rows]
        assert torch.isfinite(k).all() and torch.isfinite(q).all()
        logits=q@k.t()*(512**-.5);sink=l['attn0_sink'].float().reshape(-1)
        probs=torch.softmax(torch.cat((logits,sink[:,None]),1),1);o=probs[:,:-1]@k
        num=torch.zeros(8,512);den=torch.zeros(8);m=torch.full((8,),-float('inf'))
        for a in (0,64):
            scores=logits[:,a:a+64];mn=torch.maximum(m,scores.amax(1));cor=torch.exp(m-mn)
            p=torch.exp(scores-mn[:,None]);num=num*cor[:,None]+p.bfloat16().float()@k[a:a+64]
            den=den*cor+p.sum(1);m=mn
        den+=torch.exp(sink-m);online=num/den[:,None]
        def inverse(v):
            v=v.bfloat16().reshape(1,1,8,512);ns['apply_rotary_emb'](v[...,-64:],f,True)
            return v.flatten().float()
        actual=buf['o_q'][:8*8*512*2].view(torch.bfloat16).reshape(8,8,512)[0].flatten().float()
        assert torch.isfinite(actual).all()
        exact=inverse(o);approx=inverse(online);sq=s['actual_q'].reshape(-1,512)[:8].float()
        rec=dict(rank=rank,Qall_rel=float((q-sq).norm()/sq.norm()),
                 own_attention_math_rel=float((actual-exact).norm()/exact.norm()),
                 own_attention_online64_rel=float((actual-approx).norm()/approx.norm()))
        report.append(rec);print(json.dumps(rec),flush=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main()
