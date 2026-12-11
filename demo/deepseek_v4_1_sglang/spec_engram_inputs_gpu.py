"""Exact GPU-resident sharded Engram lookup prototype; opt-in, CPUoracleavailable.
Reuse stock peer mapping/gather and hash implementation instead of changing the
hash/quantization formula. Startup loads only this rank's table shard in chunks.
No futuretokenassumptions; token historiesremain the actual suppliedprefix.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import numpy as np
import torch
import torch.distributed as dist


class GpuSpecEngramInputs:
    def __init__(self,checkpoint,tokenizer,device,group):
        from sglang.srt.layers.engram import EngramLayout,EngramHasher,_PeerShards
        from spec_engram_inputs import SpecEngramInputs
        self.device=torch.device(device);self.checkpoint=Path(checkpoint)
        cfg=json.loads((self.checkpoint/'config.json').read_text());cfg=cfg.get('text_config',cfg)
        self.layout=EngramLayout.from_config(SimpleNamespace(**cfg));assert self.layout is not None
        self.hasher=EngramHasher(self.layout,tokenizer,int(cfg['engram_pad_token_id']),int(cfg['engram_compressed_vocab_size'])).to(self.device)
        rank=dist.get_rank(group);world=dist.get_world_size(group)
        cpu_group=dist.new_group(backend='gloo')
        adapter=SimpleNamespace(cpu_group=cpu_group,rank_in_group=rank,world_size=world)
        index=json.loads((self.checkpoint/'model.safetensors.index.json').read_text())['weight_map'];self.tables={};self.maps=[]
        for layer_index,layer in enumerate(self.layout.layer_ids):
            count=int(self.layout.num_embeddings[layer_index]);start=count*rank//world;end=count*(rank+1)//world
            shard=_PeerShards(end-start,self.layout.head_dim,adapter)
            dst_w,dst_s=shard.views()
            for suffix,dst in (('weight',dst_w),('scale',dst_s)):
                key=f'layers.{layer}.engram.embed.{suffix}';path=self.checkpoint/index[key]
                with path.open('rb') as f:
                    n=int.from_bytes(f.read(8),'little');assert 0<n<16*1024*1024;header=json.loads(f.read(n))
                meta=header[key];rows,cols=meta['shape'];offset,last=meta['data_offsets'];assert rows==count and last-offset==rows*cols
                expected='F8_E4M3' if suffix=='weight' else 'F8_E8M0';assert meta['dtype']==expected
                mapped=np.memmap(path,dtype=np.uint8,mode='r',offset=8+n+offset,shape=(rows,cols));self.maps.append(mapped)
                chunk=max(1,(128<<20)//cols)
                raw=dst.view(torch.uint8)
                for first in range(start,end,chunk):
                    stop=min(end,first+chunk)
                    # CPUbatchcopybounded,lifetimematerializedbeforeasyncDMA.
                    host=torch.from_numpy(np.array(mapped[first:stop],copy=True))
                    raw[first-start:stop-start].copy_(host.to(self.device))
            torch.cuda.synchronize(self.device);shard.connect(start,'harness_engram_L%d'%layer);self.tables[layer]=shard
        self._cpu_oracle_class=SpecEngramInputs
        self._cpu_oracle=None

    def hashes_for(self,prefix_ids,current_ids):
        n=self.layout.max_ngram_size
        # Onlyn-1predecessorsaresemantic;explicitstartupblockedmaskpreserved.
        prefix=list(prefix_ids[-(n-1):]) if n>1 else []
        current=[int(v) for v in current_ids];full=prefix+current
        tokens=torch.zeros((len(current),n),dtype=torch.int64)
        blocked=torch.ones_like(tokens,dtype=torch.bool)
        for row in range(len(current)):
            pos=len(prefix)+row
            for offset in range(n):
                if pos>=offset:tokens[row,offset]=int(full[pos-offset]);blocked[row,offset]=False
        hashes,_=self.hasher.hash_windows(tokens.to(self.device),blocked.to(self.device))
        return hashes

    def rows_for(self,prefix_ids,current_ids):
        hashes=self.hashes_for(prefix_ids,current_ids);result={}
        for i,layer in enumerate(self.layout.layer_ids):
            result[int(layer)-1]=self.tables[layer].lookup(hashes[:,i].contiguous()).reshape(len(current_ids),-1)
        return result

    def assert_fixture(self,prefix_ids,current_id,fixtures):
        got=self.rows_for(prefix_ids,[current_id]);report={}
        for host,path in fixtures.items():
            ref=torch.from_numpy(np.fromfile(path,dtype=np.float32)).bfloat16().flatten()
            row=got[int(host)][0].cpu().flatten();report[int(host)]=dict(equal=torch.equal(row,ref),max_abs=float((row.float()-ref.float()).abs().max()))
        assert all(x['equal'] for x in report.values()),report
        return report
