
## 13.ar.223.  The ceiling: with ALL expert MMA removed the step is 1638.6 us -- so 1500 is not reachable by any optimisation of the MoE compute

This prices the whole expert node at once instead of term by term. `STATIC_SWIGLU_NOP=1`
skips every expert MMA (and therefore every expert output; its dump is
intentionally non-exact) while leaving the launch structure, the fronts, the queue,
the epilogues and the LM head in place. `SWIGLU_FRONT_HOIST=0` is set alongside it
because the two are mutually exclusive by construction (13.ar.220).

| arm | median us | min | p90 | tok/s |
| --- | --- | --- | --- | --- |
| shipped default | 1937.2 | 1931.1 | 1942.8 | 516 |
| `STATIC_SWIGLU_NOP=1` | **1638.6** | 1634.3 | 1642.5 | **610** |
| shipped default (again) | 1937.1 | 1931.3 | 1939.5 | 516 |

**The expert MMA is worth 298.6 us of the step** -- 7.5 us a layer -- and the two
baselines around it are identical to 0.1 us.

The consequence is the point of the entry. Even with the expert compute made free,
the step is 1638.6 us, i.e. **138 us above 1.5 ms**. Everything that could still be
cut from here is attention (822 us of span, 20.5 us a layer) and the non-expert
parts of the MoE launch, and 13.ar.210-218 measured every attention component
individually span-neutral (NOLOAD, NOPV, NOMERGE, NOQK, NOSOFTMAX, NO_PF_CK, the
whole-layer L2 residency of 13.ar.191). The 10.6-14.4 us mean attention floor of
13.ar.208/209 is a lower bound that no arm has approached.

So the target is excluded by measurement, not by opinion: at B=1, in a two-launch
per layer chain, with the tensor core taking N in 8s (13.ar.189), there is no path
to 1.5 ms from 1933.5. It needs more tokens per step (speculative decode), a
different partition of the layer, or a re-scoped objective. The shipped defaults
(13.ar.222) stand at 1933.5-1937.3 us / 516-517 tok/s, -45 us from 13.ar.201's
1980.4, bit-exact.
