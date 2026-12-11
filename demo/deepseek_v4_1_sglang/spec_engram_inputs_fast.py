"""Batch CPU Engram-row dequantization; exact byte-to-BF16 baseline arithmetic.
The baseline scalar gather remains the oracle. No table-width, hash, precision,
actual-history or rejected-token semantics change.
"""
from collections import OrderedDict
import json
import numpy as np
import torch
from spec_engram_inputs import SpecEngramInputs


class BatchedSpecEngramInputs(SpecEngramInputs):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.byte_tables = {}
        headers = {}
        for layer in self.layout.layer_ids:
            for suffix in ('weight','scale'):
                key=f'layers.{layer}.engram.embed.{suffix}'
                path=self.checkpoint/self.weight_map[key]
                if path not in headers:
                    with path.open('rb') as f:
                        size=int.from_bytes(f.read(8),'little')
                        assert 0<size<16*1024*1024
                        headers[path]=(size,json.loads(f.read(size)))
                size,header=headers[path];meta=header[key]
                expected='F8_E4M3' if suffix=='weight' else 'F8_E8M0'
                assert meta['dtype']==expected and len(meta['shape'])==2
                shape=tuple(meta['shape']);begin,end=meta['data_offsets']
                assert end-begin==shape[0]*shape[1]
                self.byte_tables[(layer,suffix)]=np.memmap(path,dtype=np.uint8,mode='r',offset=8+size+begin,shape=shape)

    def rows_for(self,prefix_ids,current_ids):
        hashes=self.hashes_for(prefix_ids,current_ids)
        out={}
        for layer_index,layer in enumerate(self.layout.layer_ids):
            indices=hashes[:,layer_index].reshape(-1).tolist()
            missing=list(dict.fromkeys(int(i) for i in indices if (int(layer),int(i)) not in self.cache))
            if missing:
                index=np.asarray(missing,dtype=np.int64)
                # Fancy indexing copies just the requested tiny rows; the giant
                # read-only map is virtual address space, not a resident tensor.
                raw=torch.from_numpy(self.byte_tables[(layer,'weight')][index])
                scales=torch.from_numpy(self.byte_tables[(layer,'scale')][index])
                dim=self.layout.head_dim
                value=(raw.view(torch.float8_e4m3fn).float().reshape(len(missing),dim//32,32)*scales.view(torch.float8_e8m0fnu).float().reshape(len(missing),dim//32,1)).reshape(len(missing),dim).bfloat16()
                # Clones avoid a cache row retaining the whole batch allocation.
                for i,row in zip(missing,value):
                    self.cache[(int(layer),i)]=row.clone()
            gathered=[]
            for i in indices:
                key=(int(layer),int(i));gathered.append(self.cache[key]);self.cache.move_to_end(key)
            width=(self.layout.max_ngram_size-1)*self.layout.n_heads*self.layout.head_dim
            data=torch.stack(gathered).reshape(hashes.shape[0],width) if gathered else torch.empty((0,width),dtype=torch.bfloat16)
            out[int(layer)-1]=data.to(self.device)
            while len(self.cache)>self.max_cache_rows:self.cache.popitem(last=False)
        return out
