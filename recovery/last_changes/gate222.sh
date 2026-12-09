#!/bin/bash
# gate221: queues behind gate220 (waits for it to exit), then measures the front-hoist arm:
#   def3 -- default baseline (first pair)
#   hf   -- SWIGLU_FRONT_HOIST=1 (normal build: honest step; dump must be 7769/7769)
#   hfm  -- SWIGLU_FRONT_HOIST=1 + STATIC_SWIGLU_PHASE=2 (marks: printf-inflated step, dump is the gate;
#           the swigluph lines must show wait_xq up / table+switch down with mma and total not worse)
#   def4 -- default baseline (second pair, drift anchor)
set -u
cd /opt/dlami/nvme/saboxu/mirage_old/demo/deepseek_v4_1_sglang
LOG=/tmp/gate222.log
: > $LOG
G=/opt/dlami/nvme/saboxu/runs/e2e40_c0.h7Yz4v
SRV=1732839

co(){ nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader; }

# do not race gate220's arms
for i in $(seq 1 4320); do
  pgrep -f "bash /tmp/gate221.sh" >/dev/null 2>&1 || break
  sleep 10
done
echo "gate222: gate221 gone at $(date +%H:%M:%S)" >> $LOG

waitfree(){
  local i a
  for i in $(seq 1 3600); do
    pgrep -f happa.v9_training_parallel >/dev/null 2>&1 || break
    sleep 10
  done
  if pgrep -f happa.v9_training_parallel >/dev/null 2>&1; then echo "waitfree: training still up after 10 h" >> $LOG; return 1; fi
  echo "waitfree: training gone at $(date +%H:%M:%S)" >> $LOG
  for i in $(seq 1 120); do
    a=$(co | grep -v "^$SRV," || true)
    [ -z "$a" ] && { echo "waitfree: clear at $(date +%H:%M:%S) (server: $(co | grep "^$SRV," || echo none))" >> $LOG; return 0; }
    sleep 10
  done
  a=$(co | grep -v "^$SRV," || true)
  echo "waitfree: ABORT, co-tenant present: $a" >> $LOG
  return 1
}

arm(){
  local NAME=$1; shift
  waitfree || { echo "ARM $NAME SKIPPED" >> $LOG; return 1; }
  echo "== ARM $NAME at $(date +%H:%M:%S)" >> $LOG
  rm -rf /tmp/cache222_$NAME
  env -u NODRY LAYERS=40 REPS=12 WARMUP=1 SPANS=1 TAG=gate222_$NAME MIRAGE_STATIC_BUILD_CACHE=/tmp/cache222_$NAME "$@" ./run_e2e40.sh > /tmp/gate221_$NAME.out 2>&1
  local D=$(ls -dt /opt/dlami/nvme/saboxu/runs/e2e40_gate222_$NAME.* 2>/dev/null | head -1)
  if [ -z "$D" ]; then echo "ARM $NAME FAILED (no run dir)" >> $LOG; grep -iE "error:|Assertion|ValueError|Traceback" /tmp/gate221_$NAME.out | head -3 >> $LOG; return 1; fi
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

arm def5
arm hf1 EXTRA="-DSWIGLU_FRONT_HOIST=1"
arm hf2 EXTRA="-DSWIGLU_FRONT_HOIST=2"
arm hf2m EXTRA="-DSWIGLU_FRONT_HOIST=2 -DSTATIC_SWIGLU_PHASE=2"
arm def6
echo GATE222DONE >> $LOG
