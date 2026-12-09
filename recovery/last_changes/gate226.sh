#!/bin/bash
# gate225: one consolidated round on a free box, paired around a recorded baseline.
#   def    -- shipped default (anchor; 13.ar.201 recorded 1980.4)
#   hf2    -- SWIGLU_FRONT_HOIST=2 (MoE front: reinit/poll/record inside the x_q wait)
#   hcb    -- HCP_BATCH (hc_post_combine's Q part loads in flight)
#   gtb    -- GT_BATCH_SPLIT=1 (wo_a's split-K part loads in flight)
#   hcbgtb -- both
#   hp     -- DSV41_E2E_HP_TABLES_HOST=1 (recorded -18.4)
#   def2   -- default again (drift anchor)
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/gate226.log
: > $LOG
G=/opt/dlami/nvme/saboxu/runs/e2e40_c0.h7Yz4v

co(){ nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; }

# training gone -> then at most 10 min for the GPUs to be otherwise clean; a
# process holding <=1.5 GiB (the idle inference server) is tolerated and logged
waitfree(){
  local i a
  for i in $(seq 1 360); do
    pgrep -f happa.v9_training_parallel >/dev/null 2>&1 || break
    sleep 10
  done
  if pgrep -f happa.v9_training_parallel >/dev/null 2>&1; then echo "waitfree: training still up after 1 h" >> $LOG; return 1; fi
  for i in $(seq 1 60); do
    a=$(co | awk -F, '$2+0 > 1500')
    [ -z "$a" ] && { echo "waitfree: clear at $(date +%H:%M:%S) (small: $(co | awk -F, '$2+0 <= 1500' | tr '\n' ' '))" >> $LOG; return 0; }
    sleep 10
  done
  a=$(co | awk -F, '$2+0 > 1500')
  echo "waitfree: ABORT, co-tenant present: $a" >> $LOG
  return 1
}

arm(){
  local NAME=$1; shift
  waitfree || { echo "ARM $NAME SKIPPED" >> $LOG; return 1; }
  echo "== ARM $NAME at $(date +%H:%M:%S)" >> $LOG
  env -u NODRY LAYERS=40 REPS=12 WARMUP=1 SPANS=1 TAG=gate226_$NAME "$@" ./run_e2e40.sh > /tmp/gate226_$NAME.out 2>&1
  local D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_gate226_$NAME.* 2>/dev/null | head -1)
  if [ -z "$D" ]; then echo "ARM $NAME FAILED (no run dir)" >> $LOG; grep -iE "error:|Assertion|ValueError|Traceback" /tmp/gate226_$NAME.out | head -3 >> $LOG; return 1; fi
  echo "RUN=$D" >> $LOG
  grep -oE "median step [0-9.]+ us = [0-9.]+ ms \(min [0-9.]+, p10 [0-9.]+, p90 [0-9.]+\).*" "$D/run.log" | tail -1 >> $LOG
  grep -oE "relRMS [0-9.]+|scale [0-9.]+|argmax [0-9]+/[0-9]+|sha256 [0-9a-f]{16}|[0-9]+ nodes" "$D/run.log" | tail -6 | tr '\n' ' ' >> $LOG; echo >> $LOG
  if [ -d "$G/dump" ] && [ -d "$D/dump" ]; then
    echo "     dump diff vs golden: $(diff -rq $G/dump $D/dump 2>/dev/null | wc -l) of $(ls $G/dump | wc -l)" >> $LOG
  fi
  echo "     nvcc flags: $(grep -m1 -oE 'building the layer:.*' "$D/run.log" | grep -oE '\-D[A-Z0-9_]+(=[0-9]+)?' | sort -u | tr '\n' ' ')" >> $LOG
  grep -m1 -q "\[swigluph\]" "$D/run.log" && echo "     swigluph lines: $(grep -c '\[swigluph\]' "$D/run.log")" >> $LOG
  echo >> $LOG
}

for i in $(seq 1 3600); do pgrep -f "bash /tmp/gate225.sh" >/dev/null || break; sleep 10; done
echo "gate226: gate225 gone at $(date +%H:%M:%S)" >> $LOG
arm def3
arm hf1 EXTRA="-DSWIGLU_FRONT_HOIST=1"
arm hf2 EXTRA="-DSWIGLU_FRONT_HOIST=2"
arm hf2m EXTRA="-DSWIGLU_FRONT_HOIST=2 -DSTATIC_SWIGLU_PHASE=2"
arm def4
echo GATE226DONE >> $LOG
