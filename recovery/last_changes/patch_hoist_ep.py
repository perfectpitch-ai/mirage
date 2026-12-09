#!/usr/bin/env python3
"""Teach SWIGLU_FRONT_HOIST the balanced-EP path (the shipped configuration).

The shipped build compiles with -DDSV41_MOE_BALANCED_EP=1, where the entry builds
the record for this rank's group and publishes zeros for the three remote rows.
That work is x_q-independent except for the record's pair data, so it joins the
hoist: warp 2 polls, builds the group's record and the pair_of_id_rank order
inside the x_q wait; the remote-row zeros run after the barrier that publishes
them (they need every thread, as in the serial path).
"""
P = "/opt/dlami/nvme/saboxu/mirage_old/include/mirage/static_megakernel/tasks/swiglu_moe_experts.cuh"
src = open(P).read()
assert '#error "SWIGLU_FRONT_HOIST does not cover DSV41_MOE_BALANCED_EP"' in src

def rep(old, new, n=1):
    global src
    c = src.count(old)
    assert c == n, (c, old[:80])
    src = src.replace(old, new)

# 1) the #error becomes the real thing
rep('''#else // SWIGLU_FRONT_HOIST
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
#error "SWIGLU_FRONT_HOIST does not cover DSV41_MOE_BALANCED_EP"
#endif
''',
'''#else // SWIGLU_FRONT_HOIST
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
  static_assert(GPUS == 8 && RES::NPAIR == 6 && RES::K == 6 && RES::I == 576,
                "balanced EP expects B=1, TP8 world, TP4 expert weights and top-6 routing");
#endif
''')

# 2) group / pair_of_id_rank live where both branches can see them
rep('''    constexpr int KT_LAT = RES::KT_LAT, OFF_ZQ_SF = swiglu_moe::Smem<RES>::OFF_ZQ_SF;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __syncthreads();
    if (threadIdx.x == 0) ring_reinit(false, RES::MEGA_GEMM2_PIPE ? 2 : 1);
''',
'''    constexpr int KT_LAT = RES::KT_LAT, OFF_ZQ_SF = swiglu_moe::Smem<RES>::OFF_ZQ_SF;
    int const warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
    int const group = g.rank / 4; // Deal ascending expert IDs to alternating groups
    __shared__ int pair_of_id_rank[RES::K];
#else
    int const group = -1; // the whole plan
#endif
    __syncthreads();
    if (threadIdx.x == 0) ring_reinit(false, RES::MEGA_GEMM2_PIPE ? 2 : 1);
''')

# 3) the warp-2 branch builds the record (and the balanced pair order)
rep('''      if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
        __syncwarp();
        swiglu_moe::build_route_record<RES, 64, false>(-1);
      }
''',
'''      if constexpr (RES::MEGA_ROUTE && RES::NPAIR <= 32) {
        __syncwarp();
        swiglu_moe::build_route_record<RES, 64, false>(group);
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
        if (lane < RES::K) { // the same six lanes; their sel() is already visible
          int const k = lane;
          int ordinal = 0;
#pragma unroll
          for (int j = 0; j < RES::K; ++j) ordinal += RES::sel()[j] < RES::sel()[k];
          pair_of_id_rank[ordinal] = k;
        }
        __syncwarp();
#endif
      }
''')

# 4) the fallback path (hoist 1, or NPAIR > 32) uses the group and fills the order too
rep('''      if constexpr (RES::MEGA_ROUTE) {
        swiglu_moe::build_route_record<RES>(-1);
      } else {
        build_table<RES>();
      }
''',
'''      if constexpr (RES::MEGA_ROUTE) {
        swiglu_moe::build_route_record<RES>(group);
      } else {
        build_table<RES>();
      }
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
      if constexpr (RES::MEGA_ROUTE) {
        if (threadIdx.x < RES::K) {
          int const k = threadIdx.x;
          int ordinal = 0;
#pragma unroll
          for (int j = 0; j < RES::K; ++j) ordinal += RES::sel()[j] < RES::sel()[k];
          pair_of_id_rank[ordinal] = k;
        }
        __syncthreads();
      }
#endif
''')

# 5) the remote-row zeros, exactly as the serial path, after the barrier that
#    publishes pair_of_id_rank
rep('''    }
    mbar_wait(rt.misc0, 0);
''',
'''    }
#if defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP
    // Publish zeros for the three remote rows on every replay, as the serial
    // path does: after the record, by every thread, with its own barrier.
    auto *const rows = reinterpret_cast<float4 *>(buf_at<float>(g, SELF::buf));
    constexpr int VEC = RES::LAT / 4;
    for (int i = tk.x * blockDim.x + threadIdx.x; i < 3 * VEC;
         i += (int)gridDim.x * blockDim.x) {
      int const ordinal = 2 * (i / VEC) + (group ^ 1);
      int const k = RES::MEGA_ROUTE ? pair_of_id_rank[ordinal] : ordinal;
      rows[k * VEC + i % VEC] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    __syncthreads();
#endif
    mbar_wait(rt.misc0, 0);
''')

open(P, "w").write(src)
print("patched hoist balanced-EP ok")
