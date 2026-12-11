"""Exact integer-only verify position/window/length metadata in one launch.
Only used for the validated physicalT6 graph, shared ring128, candidate staging
128+t. It does not touch KV values, compressor state or acceptance semantics.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _tables(POS,WINDOW,LENGTH_PTR,RATIOS,LIMITS,P,N:tl.constexpr,NL:tl.constexpr,W:tl.constexpr=128):
    prog=tl.program_id(0)
    if prog==0:
        i=tl.arange(0,1024)
        row=i//W;depth=i%W
        pos=P+row
        cache_row=tl.where(depth<=row,W+row-depth,(pos-depth)%W)
        tl.store(WINDOW+N+i,cache_row,mask=i<N*W)
        t=tl.arange(0,8)
        tl.store(POS+t,P+t,mask=t<N)
        tl.store(WINDOW+t,W+t,mask=t<N)
    else:
        j=prog-1
        if j<NL:
            ptr=tl.load(LENGTH_PTR+j).to(tl.pointer_type(tl.int32))
            ratio=tl.load(RATIOS+j)
            limit=tl.load(LIMITS+j)
            t=tl.arange(0,8)
            length=tl.minimum(tl.maximum((P+t+1)//ratio,0),limit)
            tl.store(ptr+t,length,mask=t<N)


class VerifyTables:
    def __init__(self,layers,positions,table_buffer,device):
        self.positions=positions;self.window=table_buffer
        n=positions.numel();assert n==6
        assert table_buffer.dtype==torch.int32 and table_buffer.numel()==n*(128+1)
        self.n=n;unique={}
        for layer in layers:
            value=layer.w.get('compress_lengths')
            if value is None:continue
            assert value.dtype==torch.int32 and value.is_contiguous() and value.numel()==n
            limit=min(layer.w['compress_idx'].shape[1],layer.w['compress_cache'].shape[1])
            item=(value,int(layer.ratio),int(limit))
            if value.data_ptr() in unique:
                assert unique[value.data_ptr()][1:]==item[1:]
            unique[value.data_ptr()]=item
        self.values=list(unique.values())
        self.pointers=torch.tensor(list(unique),dtype=torch.int64,device=device)
        self.ratios=torch.tensor([v[1] for v in self.values],dtype=torch.int32,device=device)
        self.limits=torch.tensor([v[2] for v in self.values],dtype=torch.int32,device=device)

    def __call__(self,p):
        _tables[(1+len(self.values),)](self.positions,self.window,self.pointers,self.ratios,self.limits,int(p),self.n,len(self.values))

    def run_dev(self,pos_tensor):
        """Same tables, with P read from a device scalar (graph-capturable)."""
        _tables_dev[(1+len(self.values),)](self.positions,self.window,self.pointers,self.ratios,self.limits,pos_tensor,self.n,len(self.values))


@triton.jit
def _tables_dev(POS,WINDOW,LENGTH_PTR,RATIOS,LIMITS,PP,N:tl.constexpr,NL:tl.constexpr,W:tl.constexpr=128):
    prog=tl.program_id(0)
    P=tl.load(PP)
    if prog==0:
        i=tl.arange(0,1024)
        row=i//W;depth=i%W
        pos=P+row
        cache_row=tl.where(depth<=row,W+row-depth,(pos-depth)%W)
        tl.store(WINDOW+N+i,cache_row,mask=i<N*W)
        t=tl.arange(0,8)
        tl.store(POS+t,P+t,mask=t<N)
        tl.store(WINDOW+t,W+t,mask=t<N)
    else:
        j=prog-1
        if j<NL:
            ptr=tl.load(LENGTH_PTR+j).to(tl.pointer_type(tl.int32))
            ratio=tl.load(RATIOS+j)
            limit=tl.load(LIMITS+j)
            t=tl.arange(0,8)
            length=tl.minimum(tl.maximum((P+t+1)//ratio,0),limit)
            tl.store(ptr+t,length,mask=t<N)
