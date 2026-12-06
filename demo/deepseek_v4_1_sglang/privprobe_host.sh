#!/bin/bash
# (13.ar.162) HOSTPROBE: is the step's interval device time inside the one graph replay, or host time the device waits
# out inside the timed bracket? The 8-layer step measures 618.6 us while its 16 launches span 363.0 us, and the 40-layer
# step (2052.2) is device-bound by construction if the 8-layer point is host-limited. The probe (pin162, untracked copy)
# records the host wall time of step() next to its event interval and, after every dump, times four back-to-back replays
# of the same graph on their own. Reading: host ~ event step => HOST-LIMITED (host cuts move the number);
# replay alone ~ event step => DEVICE-BOUND (the extra time is in the graph). Diagnostic only; no shared file edited.
# The 40-layer arm still dumps logits.bin before its timed loop, so it is gated exactly.
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/privhostprobe.log
P='bin/python -u e2e_decode[.]py'
P2='e2e_decode_pin162[.]py'
POTH='e2e_decode_pin[.]py'
P141='e2e_decode_pin141[.]py'   # the other session's priv2 line; POTH matches only pin.py, so name it
SAT='gpu_saturate[.]py'
DRV='run_e2e40[.]sh'
DRV2='run_e2e40_priv2[.]sh'
util_all() { nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | tr '\n' ' '; }
busy_gpu() { local u; u=$(util_all); set -- $u; for x in "$@"; do [ "${x:-100}" -gt 10 ] && return 0; done; return 1; }
busy_proc() {
  pgrep -f "$P" >/dev/null || pgrep -f "$P2" >/dev/null || pgrep -f "$POTH" >/dev/null \
    || pgrep -f "$P141" >/dev/null || pgrep -f "$SAT" >/dev/null || pgrep -f "$DRV" >/dev/null \
    || pgrep -f "$DRV2" >/dev/null
}
ok() { ! busy_proc && ! busy_gpu; }
say() { echo "$*" | tee -a "$LOG"; }

PINC=/opt/dlami/nvme/saboxu/mirage_priv2/include/mirage/static_megakernel
CORE=$PINC/core.cuh
SA=$PINC/tasks/sparse_attn.cuh
EG=$PINC/tasks/engram_gate.cuh
WC=bc1dbea3c084c4e84b60c45a73dad648
WS=7cb4b3e04695910438721db0de734aac
WE=add710aaca5c1d4a2cfa0438b695bbb2
mirror_ok() {
  local MC MS ME
  MC=$(md5sum "$CORE" | cut -d' ' -f1); MS=$(md5sum "$SA" | cut -d' ' -f1); ME=$(md5sum "$EG" | cut -d' ' -f1)
  say "mirror core $MC sparse $MS engram $ME"
  [ "$MC" = "$WC" ] && [ "$MS" = "$WS" ] && [ "$ME" = "$WE" ] && say "mirror md5 OK" \
    || { say MIRROR_WRONG; return 1; }
  grep -q "DSV41_E2E_HOSTPROBE" e2e_decode_pin162.py && say "pin162 has the probe" || { say PROBE_MISSING; return 1; }
  grep -q "e2e_decode_pin162[.]py" run_e2e40_priv162.sh && say "launcher points at pin162" \
    || { say LAUNCHER_WRONG; return 1; }
}
wait_quiet() {
  local attempt i j clean
  for attempt in $(seq 1 6); do
    say "== wait attempt $attempt at $(date -u +%H:%M:%S) util [$(util_all)]"
    for i in $(seq 1 480); do
      if ok; then
        j=0; clean=1
        while [ $j -lt 30 ]; do
          sleep 5; j=$((j+1))
          if ! ok; then clean=0; break; fi
        done
        if [ $clean -eq 1 ]; then say "quiet150 at $(date -u +%H:%M:%S)"; return 0; fi
        say "restart wait at $(date -u +%H:%M:%S) util [$(util_all)]"
      fi
      sleep 10
    done
  done
  say WAIT_TIMEOUT; return 1
}
run_arm() { # $1 tag, $2 LAYERS, $3 REPS
  local TAGNAME=$1 LAYERS=$2 REPSN=$3
  local OUT=/tmp/$1.out MYRUN rc_done=0 i j D SRCS NFA NCACHED
  say "=== arm $TAGNAME layers=$LAYERS reps=$REPSN HOSTPROBE=1 at $(date -u +%H:%M:%S) ==="
  mirror_ok || return 1
  bash wait_window.sh | tee -a "$LOG" || { say WAITWIN_FAIL; return 1; }
  sleep 3
  ok || { say ABORT_RECHECK; return 1; }
  say "--- compute apps before ---"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tee -a "$LOG"
  DSV41_E2E_HOSTPROBE=1 EXTRA="" JOBS=8 \
    TAG=$TAGNAME LAYERS=$LAYERS REPS=$REPSN nohup bash run_e2e40_priv162.sh > "$OUT" 2>&1 &
  MYRUN=$!
  say "LAUNCHED $MYRUN at $(date -u +%H:%M:%S)"
  for i in $(seq 1 900); do
    if grep -q '^rc=' "$OUT" 2>/dev/null; then rc_done=1; break; fi
    if pgrep -f "$P" >/dev/null || pgrep -f "$P141" >/dev/null || pgrep -f "$POTH" >/dev/null \
       || pgrep -f "$SAT" >/dev/null || pgrep -f "$DRV" >/dev/null || pgrep -f "$DRV2" >/dev/null; then
      say "OTHER_SESSION_STARTED_HERE at $(date -u +%H:%M:%S)"
      pkill -f "$P2"
      for j in $(seq 1 20); do
        pgrep -f "$P2" >/dev/null || kill -0 $MYRUN 2>/dev/null || break
        sleep 3
      done
      pgrep -f "$P2" >/dev/null && pkill -9 -f "$P2"
      kill -0 $MYRUN 2>/dev/null && kill -9 $MYRUN 2>/dev/null
      break
    fi
    sleep 3
  done
  if [ $rc_done -eq 1 ]; then
    for j in $(seq 1 20); do
      kill -0 $MYRUN 2>/dev/null || break
      sleep 1
    done
    kill -0 $MYRUN 2>/dev/null && kill $MYRUN 2>/dev/null
  fi

  D0=""
  say "--- build proof $TAGNAME ---"
  D0=$(grep -oE "/opt/dlami/nvme/saboxu/runs/e2e40_${TAGNAME}\.[A-Za-z0-9]+" "$OUT" | head -1)
  SRCS="$OUT"; [ -n "$D0" ] && [ -f "$D0/run.log" ] && SRCS="$OUT $D0/run.log"
  NFA=$(cat $SRCS | grep -c "building the layer" || true)
  NCACHED=$(cat $SRCS | grep -c "the layer from the build cache" || true)
  say "built_layers=$NFA cached_layers=$NCACHED"
  if [ $rc_done -ne 1 ]; then
    say "--- aborted $TAGNAME; output tail ---"
    tail -4 "$OUT" | tee -a "$LOG"
    sleep 30
    return 1
  fi
  say "---OUT---"
  cat "$OUT" | tee -a "$LOG"
  say "--- hostprobe lines $TAGNAME (from run.log) ---"
  D=$(grep -oE "/opt/dlami/nvme/saboxu/runs/e2e40_${TAGNAME}\.[A-Za-z0-9]+" "$OUT" | head -1)
  [ -n "$D" ] && [ -f "$D/run.log" ] && grep -E "median step|mean step|hostprobe" "$D/run.log" | tail -8 | tee -a "$LOG"
  say "--- compute apps after ---"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tee -a "$LOG"
  if [ -n "$D" ] && [ -f "$D/dump/logits.bin" ]; then
    say "--- gate $TAGNAME ---"
    /opt/dlami/nvme/saboxu/venvs/sglang/bin/python cmp_logits_final.py "$D/dump/logits.bin" 2>&1 | tee -a "$LOG"
    say "landed $TAGNAME dir $D"
    return 0
  fi
  say "landed $TAGNAME dir $D (partial run: no head, no logits gate)"
  return 0
}

A=0; B=0
for attempt in $(seq 1 10); do
  [ $A -eq 1 ] && [ $B -eq 1 ] && break
  if [ $A -eq 0 ]; then wait_quiet && run_arm hp8 8 8 && A=1; fi
  [ $A -eq 1 ] || continue
  if [ $B -eq 0 ]; then wait_quiet && run_arm hp40 40 8 && B=1; fi
done
say "A=$A B=$B at $(date -u +%H:%M:%S)"
