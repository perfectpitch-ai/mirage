// Experimental staged native-arithmetic reference for the FlashMLA bridge.
// It deliberately keeps the native 64-key online softmax and warp MMA ordering.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>
using B = __nv_bfloat16;
constexpr int H=8, D=512, W=128;
__device__ __forceinline__ uint32_t pair(const B* x, int stride) {
  return uint32_t(__bfloat16_as_ushort(x[0])) | (uint32_t(__bfloat16_as_ushort(x[stride]))<<16);
}
__device__ __forceinline__ void mma(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
}
__global__ void qk(const B* q, const B* kv, const int* valid, float* scores, float scale, int splits) {
  int t=blockIdx.y/splits, s=blockIdx.y%splits;
  q += t*64*D; kv += t*splits*W*D; valid += t*splits*W; scores += t*splits*H*W;
  int lane=threadIdx.x, h=lane/4, k=2*(lane%4), j=blockIdx.x*8;
  float acc[4]={};
  for(int x=0;x<D;x+=16) {
    auto a=q+h*D+x+k, b=kv+(s*W+j+h)*D+x+k;
    mma(acc,pair(a,1),0,pair(a+8,1),0,pair(b,1),pair(b+8,1));
  }
  auto dst=scores+(s*H+h)*W+j+k;
  dst[0]=valid[s*W+j+k]>=0? __fmul_rn(acc[0],scale):-CUDART_INF_F;
  dst[1]=valid[s*W+j+k+1]>=0? __fmul_rn(acc[1],scale):-CUDART_INF_F;
}
__global__ void probabilities(const float* scores, B* p, float4* stats, int splits) {
  int t=blockIdx.y/splits, s=blockIdx.y%splits;
  scores += t*splits*H*W; p += t*splits*H*W; stats += t*splits*H;
  int h=blockIdx.x,lane=threadIdx.x,blk=(lane%16)/8;
  int base=blk*64+((lane/4)%2)*32+(lane%4)*2;
  float mr=-1e30f;
  for(int i=0;i<s;++i) {
    float v=-CUDART_INF_F;
    for(int j=lane;j<W;j+=32) v=fmaxf(v,scores[(i*H+h)*W+j]);
    for(int d=16;d>0;d/=2) v=fmaxf(v,__shfl_xor_sync(0xffffffffu,v,d));
    mr=fmaxf(mr,v);
  }
  auto src=scores+(s*H+h)*W+base;
  auto dst=p+(s*H+h)*W+base;
  float x[8], m=-CUDART_INF_F;
  for(int i=0;i<8;++i) { x[i]=src[(i%4)*8+i/4]; m=fmaxf(m,x[i]); }
  for(int d=1;d<=4;d*=2) m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,d));
  float other=__shfl_xor_sync(0xffffffffu,m,8);
  float mx0=blk?other:m, mx1=blk?m:other;
  float m0=fmaxf(mr,mx0), m1=fmaxf(m0,mx1);
  float den=0.f;
  for(int i=0;i<8;++i) {
    float val=expf(__fsub_rn(x[i],blk?m1:m0));
    den=__fadd_rn(den,val);
    if(lane<16) dst[(i%4)*8+i/4]=__float2bfloat16_rn(val);
  }
  for(int d=4;d>0;d/=2) den=__fadd_rn(den,__shfl_xor_sync(0xffffffffu,den,d));
  float den1=__shfl_xor_sync(0xffffffffu,den,8);
  if(lane==0) stats[s*H+h]=make_float4(mx0,mx1,den,den1);
}
__global__ void pv(const B* p, const B* kv, const float4* stats, float* partial, int splits) {
  int t=blockIdx.y/splits, s=blockIdx.y%splits;
  p += t*splits*H*W; kv += t*splits*W*D; stats += t*splits*H; partial += t*splits*H*D;
  int lane=threadIdx.x,h=lane/4,k=2*(lane%4),j=blockIdx.x*8;
  float m=-1e30f;
  for(int i=0;i<s;++i) {auto st=stats[i*H+h]; m=fmaxf(m,fmaxf(st.x,st.y));}
  auto st=stats[s*H+h]; float m0=fmaxf(m,st.x),m1=fmaxf(m0,st.y);
  float acc[4]={};
  for(int x=0;x<W;x+=16) {
    if(x==64) {float f=expf(__fsub_rn(m0,m1)); acc[0]=__fmul_rn(acc[0],f); acc[1]=__fmul_rn(acc[1],f);}
    auto a=p+(s*H+h)*W+x+k, b=kv+(s*W+x+k)*D+j+h;
    mma(acc,pair(a,1),0,pair(a+8,1),0,pair(b,D),pair(b+8*D,D));
  }
  auto out=partial+(s*H+h)*D+j+k; out[0]=acc[0]; out[1]=acc[1];
}
__global__ void combine(const float* partial, const float4* stats, const float* sink, B* out, int splits) {
  int t=blockIdx.y,h=blockIdx.x;
  partial += t*splits*H*D; stats += t*splits*H; out += t*H*D;
  for(int d=threadIdx.x;d<D;d+=blockDim.x) {
    float m=-1e30f,sum=0.f,x=0.f;
    for(int s=0;s<splits;++s) {
      auto st=stats[s*H+h]; float m0=fmaxf(m,st.x),m1=fmaxf(m0,st.y);
      float f0=expf(__fsub_rn(m,m0)),f1=expf(__fsub_rn(m0,m1));
      sum=__fmaf_rn(__fmaf_rn(sum,f0,st.z),f1,st.w);
      const float y=partial[(s*H+h)*D+d];
      x=s==0?y:__fadd_rn(__fmul_rn(__fmul_rn(x,f0),f1),y);
      m=m1;
    }
    out[h*D+d]=__float2bfloat16_rn(__fdiv_rn(x,__fadd_rn(sum,expf(__fsub_rn(sink[h],m)))));
  }
}
extern "C" int dsv41_native_oq(const B* q, const B* kv, const int* valid,
    const float* sink, float* score, B* p, float4* stat, float* partial, B* out,
    float scale, int rows, int splits, cudaStream_t stream) {
  qk<<<dim3(16,rows*splits),32,0,stream>>>(q,kv,valid,score,scale,splits);
  probabilities<<<dim3(H,rows*splits),32,0,stream>>>(score,p,stat,splits);
  pv<<<dim3(64,rows*splits),32,0,stream>>>(p,kv,stat,partial,splits);
  combine<<<dim3(H,rows),128,0,stream>>>(partial,stat,sink,out,splits);
  return cudaGetLastError();
}
