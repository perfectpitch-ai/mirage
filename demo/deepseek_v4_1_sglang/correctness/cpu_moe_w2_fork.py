"""CPU-only W2 output-tile oracle from actual routed-expert activations."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1'
import argparse,json
from pathlib import Path
import torch
from safetensors import safe_open

torch.set_num_threads(1);torch.set_grad_enabled(False)
p=argparse.ArgumentParser();p.add_argument('directory');p.add_argument('--row',type=int,default=0);p.add_argument('--rank',type=int,default=4);p.add_argument('--expert',type=int,default=30);a=p.parse_args()
root=Path(a.directory);f=next(root.glob(f'*row{a.row}_rank{a.rank}.pt'));d=torch.load(f,weights_only=True,map_location='cpu')
ck=Path('/opt/dlami/nvme/saboxu/models/DeepSeek-V4.1-Flash-1017');idx=json.loads((ck/'model.safetensors.index.json').read_text())['weight_map'];layer=d['layer']
key=f'layers.{layer}.ffn.experts.{a.expert}.w2'
with safe_open(str(ck/idx[key+'.weight']),framework='pt',device='cpu') as h:w=h.get_tensor(key+'.weight').view(torch.uint8)
with safe_open(str(ck/idx[key+'.scale']),framework='pt',device='cpu') as h:sf=h.get_tensor(key+'.scale').float()
I=w.shape[1]*2//8;IP=384
print('weight_shape',w.shape,'localI',I,'layer',layer,'expert',a.expert)
w=w[:,a.rank*I//2:(a.rank+1)*I//2];sf=sf[:,a.rank*I//32:(a.rank+1)*I//32]
code=torch.stack((w&15,w>>4),-1).reshape(w.shape[0],-1).long()
lut=torch.tensor([0,.5,1,1.5,2,3,4,6]);values=lut[code&7]*torch.where(code&8!=0,-1.,1.)
weights=(values.reshape(-1,I//32,32)*sf[:,:,None]).reshape(-1,I)
for side,token in [('batch',a.row),('serial',0)]:
 s=d[side];pairs=s['buf_pairs'].view(torch.int64).reshape(8,6);ids=(pairs>>32).long();live=sorted(set(ids.flatten().tolist()));slot=live.index(a.expert)
 hq=s['buf_swiglu_moe_experts.h_q'].reshape(-1,8,IP)[slot,token].contiguous().view(torch.float8_e4m3fn).float()
 hs=s['buf_swiglu_moe_experts.h_q_scales'].reshape(-1,3,512)[slot]
 scales=torch.tensor([int(hs[k//4,token*16+k%4]) for k in range(12)],dtype=torch.uint8).view(torch.float8_e8m0fnu).float()
 x=(hq.reshape(-1,32)*scales[:,None]).reshape(-1)[:I]
 k=int((ids[token]==a.expert).nonzero()[0]);word=pairs[token,k].reshape(1).view(torch.int32);weight=word[0].view(torch.float32).item()
 expected=(weights@x)*weight
 actual=s['buf_routed_rows'].view(torch.float32).reshape(8,6,5120)[token,k]
 err=actual-expected
 print(side,'slot',slot,'routeweight',weight,'input_finite',bool(torch.isfinite(x).all()),'rel',float(err.norm()/expected.norm()),'max',float(err.abs().max()))
 for t in (0,1,2,39):
  sl=slice(128*t,128*(t+1));v=actual[sl];r=expected[sl]
  print('tile',t,'rel',float((v-r).norm()/r.norm()),'actual[:8]',v[:8].tolist(),'expected[:8]',r[:8].tolist())
 if side=='batch':batch=actual; oracle=expected
 else:print('batch vs serialoracle_tile1',float((batch[128:256]-expected[128:256]).norm()/expected[128:256].norm()))
