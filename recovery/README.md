# recovery/ — the 2026-12-08 DS41 verify session, preserved off the board

The working board (`16.113.109.178`, repo `/opt/dlami/nvme/saboxu/mirage_old`) went unreachable
(SSH timeouts, 100% packet loss) during the DS41 verify work, with commits that had never been
pushed. This directory carries everything that existed on the machine that did the work, so the
knowledge survives a lost instance.

**It is not a merge target.** The files under `board_snapshot/` are reference copies of that
board's working tree at the end of the session, taken from the machine that ran it; the branch
this directory lives on (`mega_dspark`, cut from `ds41_mega`) is otherwise at 13.ar.216/217 and
does not contain the board's 13.ar.217..247 history. Treat this directory as documentation + a
patch source, not as the repository's real layout.

## What was done (the state this snapshot captures)

- **Correctness gate: restored to 5/8 exact + 3 golden ties, deterministic twice.**
  The "2/8 -> 4/8 regression" was a fixture mistake: the gate scripts did not pass `INPUTS`, so
  `run_e2e40.sh`'s default `/tmp/dec_ref2` applied, and that fixture has only `step1` of the Engram
  rows -- the loader logged `rows 1..7 stay zero` and the gate measured zero rows, not the code.
  With `INPUTS=/tmp/dec_ref10` (8 steps) the gate reads rows 0,1,2,3,5 exact (343, 6333, 294, 270,
  344) and rows 4,6,7 at golden rank 2 with golden top1-top2 gaps 0.125/0.125/0.000 (ties inside
  bf16 noise). `e2e_decode.py::_eg_rows` now makes a T>1 run with a partial fixture a hard error
  (`DSV41_E2E_ALLOW_PARTIAL_EG=1` bypasses).
- **Deadlock: found and fixed.** The chain did not survive a *second execution* (the uncaptured
  warm-up pass in `capture_graph`, i.e. before any graph). Watchdogs (`STATIC_CNT_WAIT_DEBUG`,
  `DSV41_MBAR_DEBUG`) showed the swiglu W2 act loader spinning on `CHQ[last slot] == MT13`
  (`[cwTAG 5]`, `holds 0 wants 5`) in the tail CTAs while it held a stage-ring buffer; the W13
  epilogue that produces the missing adds drains through the same ring. The fix
  (`SWIGLU_CHQ_PREWAIT`, default 1) hoists the wait to the top of `load_w2_job`, before the stage
  is acquired. After it: the second execution completes, the graph captures/replays, and the run
  exits clean. First usable replay step: **3566.7 us at 8 tokens**; the gate above is unchanged.
- **Two traps worth keeping:** a caller-exported `DSV41_STATIC_FLAGS` is overwritten by
  `run_e2e40.sh:123` (only `EXTRA=` reaches nvcc -- an invalid `-include` flag still built), and
  `/tmp/reset.sh` pattern-kills every `e2e_decode`/`torchrun`/`run_e2e40` on a shared box (it also
  killed the invoking shell); clean up by your own run tag only.

## The board commits this session (history only on the board)

| commit | what |
|---|---|
| `1d239cd8` | `dsv41_static_layer.py`: every T>1 build appends `-DSA_VERIFY_CAUSAL=1` |
| `059a91a2` | findings 13.ar.243 (the flag chase that turned out to be the fixture) |
| `0fa52406` | 13.ar.244: fixture root cause; partial Engram fixture is a hard error |
| `1baceb92` | 13.ar.245: the three traps (EXTRA, reset.sh, gate never replayed) |
| `df84fd56` | 13.ar.246: deadlock localised (swiglu W2 -> W13 handshake, tail CTAs) |
| `ccd6e047` | 13.ar.247: the fix (`SWIGLU_CHQ_PREWAIT`) + periodic watchdog prints |

Everything before `1d239cd8` (13.ar.217..243, the megakernel/perf line) was already local-only on
the board as well and is **not** in this directory.

## After the snapshot

- Recover the board (new public IP?) and push its history. `mega_dspark` is now **this recovery
  commit on top of `639642a`**, so the board's line (based on `639642a`) is one commit behind the
  branch: rebase it over the recovery commit and then push, so the history stays linear:
  `cd mirage_old && git fetch origin && git rebase origin/mega_dspark && git push origin HEAD:mega_dspark`
  (the recovery commit only adds files under `recovery/`, so the rebase is conflict-free).
- Then re-run the gate (recipe in `FINDINGS_2026-12-08.md`) and continue the perf line: the
  derive-cost measurement (6 tokens with `DSV41_ENGRAM=0` vs on), then the fused derive
  (`drafts/eg_fuse.py`, which replaces ~2*T*13 torch graph nodes per site with one launch).
