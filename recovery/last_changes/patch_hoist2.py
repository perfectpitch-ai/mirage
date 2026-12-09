#!/usr/bin/env python3
"""SWIGLU_FRONT_HOIST=2: also build the route record inside the x_q wait.

With NPAIR=6 every routing pair is polled by lanes 0..5 of warp 2, and the
record body is executed by threads < NPAIR -- the same six lanes. So the whole
poll + record can run under a __syncwarp() instead of the CTA barrier, entirely
inside the wait for x_q, leaving only the scale TMA and the closing barrier
after it. Default (0/1) path unchanged.
"""
P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
src = open(P).read()
assert "SWIGLU_FRONT_HOIST >= 2" not in src, "already patched"

def rep(old, new, n=1):
    global src
    c = src.count(old)
    assert c == n, (c, old[:70])
    src = src.replace(old, new)

# 1) parameterise build_route_record: an offset thread id, and no CTA barrier
rep("""template <class RES>
__device__ __forceinline__ void build_route_record(int group) {
  int const thr = threadIdx.x;""",
"""template <class RES, int THR_BASE = -1, bool SYNC = true>
__device__ __forceinline__ void build_route_record(int group) {
  int const thr = THR_BASE < 0 ? (int)threadIdx.x : (int)threadIdx.x - THR_BASE;""")

rep("""      RES::tok()[row] = token;
      RES::wt()[row] = RES::wsel()[thr];
      RES::kk()[row] = thr % RES::K;
    }
  }
  __syncthreads();
}""",
"""      RES::tok()[row] = token;
      RES::wt()[row] = RES::wsel()[thr];
      RES::kk()[row] = thr % RES::K;
    }
  }
  if constexpr (SYNC) {
    __syncthreads();
  } else {
    __syncwarp();
  }
}""")

# 2) the poll branch: build the record there when every pair fits one warp
rep("""      unsigned long long const *pairs = buf_at<unsigned long long const>(g, PAIRS::buf);
      for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
        swiglu_moe::poll_route_pair<RES>(pairs, i);
      }
    }
    __syncthreads();
    asm volatile("fence.proxy.async.global;" ::: "memory");
    if constexpr (RES::MEGA_ROUTE) {
      swiglu_moe::build_route_record<RES>(-1);
    } else {
      build_table<RES>();
    }
    if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
""",
"""      unsigned long long const *pairs = buf_at<unsigned long long const>(g, PAIRS::buf);
      for (int i = threadIdx.x - 64; i < RES::NPAIR; i += 128) {
        swiglu_moe::poll_route_pair<RES>(pairs, i);
      }
#if SWIGLU_FRONT_HOIST >= 2
      // NPAIR <= 32 puts every pair and the record's six threads in warp 2, so the
      // record is built here, inside the wait, under a warp barrier instead of the
      // CTA's; the CTA barrier below publishes it.
      if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
        __syncwarp();
        swiglu_moe::build_route_record<RES, 64, false>(-1);
      }
#endif
    }
    __syncthreads();
    asm volatile("fence.proxy.async.global;" ::: "memory");
#if SWIGLU_FRONT_HOIST >= 2
    if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
      if (threadIdx.x == 0) hmk[0] = gtime(); // record built inside the wait
    } else
#endif
    {
      if constexpr (RES::MEGA_ROUTE) {
        swiglu_moe::build_route_record<RES>(-1);
      } else {
        build_table<RES>();
      }
      if (threadIdx.x == 0) hmk[0] = gtime(); // record built (under the scale TMA)
    }
""")

open(P, "w").write(src)
print("patched hoist2 ok")
