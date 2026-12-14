// Private, default-off MoE W2 publication protocol. No data-sentinel inference.
#pragma once
#if defined(DSV41_MOE_READY_SEND) && DSV41_MOE_READY_SEND
#if !defined(STATIC_NO_START_BARRIER) || !defined(STATIC_RESET_IN_KERNEL)
#error "MoE ready-send requires the audited NBAR serving/reset path"
#endif
#if defined(MOE_ROWS_POLL) || (defined(DSV41_MOE_BALANCED_EP) && DSV41_MOE_BALANCED_EP) || (defined(STATIC_SWIGLU_NOP) && STATIC_SWIGLU_NOP) || (defined(DSV41_MOE_MEGA_ROUTE) && DSV41_MOE_MEGA_ROUTE)
#error "MoE ready-send: unsupported row polling, balanced EP, NOP or Mega route"
#endif
#if !defined(SWIGLU_FRONT_WARP) || SWIGLU_FRONT_WARP != 1
#error "MoE ready-send requires the duplicate-checked FRONT_WARP routing path"
#endif
namespace static_mk {
// Ledger: named barrier 3 is exclusive to W2's warps 2..5 (128 arrivals).
// Barrier 0 remains CTA-wide, barrier 1 remains W13 staging. Neither loaders
// nor issuers arrive at 3. Each W2 item reaches it exactly once, even nt==0.
// All 128 scalar global stores happen-before the leader's release. The
// token warp's acquire of ALL K flags followed by syncwarp transfers visibility
// to the 32 readers. Flags never publish data ownership or permit overwrite:
// launch completion and same-stream reset/replay ordering supply that edge.
__device__ __forceinline__ void moe_ready_publish(uint32_t *p, uint32_t epoch) {
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(epoch) : "memory");
}
__device__ __forceinline__ uint32_t moe_ready_acquire(uint32_t const *p) {
  uint32_t v;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
  return v;
}
__device__ __forceinline__ uint32_t moe_ready_epoch(uint32_t const *p) {
  uint32_t epoch;
  asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(epoch) : "l"(p) : "memory");
  // zero is reset/unpublished. Refuse wrap rather than alias a reset epoch.
  if (epoch == 0) asm volatile("trap;");
  return epoch;
}
} // namespace static_mk
#endif
