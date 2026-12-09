
## 13.ar.221.  The four flags together: 1978.5 -> 1935.1 us (-43.4), 517 tok/s, bit-exact, with both baselines identical

The four arms of 13.ar.219/220 are independent -- two epilogue load chains, one host
side table fill, one MoE front hoist -- and none touches another's data. Measured as
one configuration, with a baseline on each side of it in the same session:

| arm | median us | min | p90 | tok/s | dump |
| --- | --- | --- | --- | --- | --- |
| def | 1978.5 | 1963.8 | 1988.7 | 505 | 7769/7769 |
| **combo**: `SWIGLU_FRONT_HOIST=2 -DHCP_BATCH -DGT_BATCH_SPLIT=1` + `DSV41_E2E_HP_TABLES_HOST=1` | **1935.1** | 1931.3 | 1937.3 | **517** | 7769/7769 |
| def (again) | 1978.5 | 1970.2 | 1986.7 | 505 | 7769/7769 |

-43.4 us, and the two baselines are identical to 0.0 us, so this is not drift. The
sum of the individually measured deltas is -58.5 (-18.3 + -10.2 + -32.1 + the
overlap already inside the hoist), so the combination is mildly sub-additive --
expected, since the hoist's front and the two load chains touch the same launch
tails -- but the direction and the size hold.

**Nothing shipped to the default.** Each piece is a default-0 flag; flipping them is
a separate decision that needs its own gated run, and this entry records the
measurement, not a default change.
