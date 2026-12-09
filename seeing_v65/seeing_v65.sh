#!/bin/bash
# v65 (2026-12-09/10): seeing walker. Owner: "it should continuously walk round without bumping into things",
# inside the walking brain itself (separate test brain first). Started by after_v64.sh as soon as v64 (stairs) ends.
# Brain = best walker + 16 distance-sensor inputs (train_seeing_wander.py); exported ONNX takes [1, 77].
# Steps: grow the start checkpoint (grow_inputs.py) -> blind baseline in the room test -> smoke (train + export)
# -> train in 1500-round chunks until ~05:30, room-testing the newest save after each chunk -> final tests + videos.
# Output (only if it passes): ~/microduck_rl/policies/my_walk_seeing_v1.onnx. Nothing existing is overwritten.
cd ~/microduck_rl
PROJ="/mnt/d/AI/Claude/MicroDuck Training"; OUT=~/overnight; LOG=$OUT/overnight.log; TMP=$OUT/seeing65; mkdir -p $TMP
echo $$ > $OUT/seeing_v65.pid
END=$(date -d "${1:-2026-12-10 07:00}" +%s)
log(){ echo "$(date '+%F %T') $*" | tee -a $LOG; }
export MUJOCO_GL=egl
TW="$PROJ/custom_tasks/train_seeing_wander.py"; GROW="$PROJ/custom_tasks/grow_inputs.py"; POL=$HOME/microduck_rl/policies
TASK=Mjlab-Wander-MicroDuck
export WALK_ROUGH=0 WALK_BACK_FRAC=0.25 WALK_SLOW_FRAC=0.1 WALK_TURN_FRAC=0.2 WALK_TRACK_STD2=0.03 WALK_SLOWBACK_W=1.5
export WALK_KL=0.005 WALK_SAVE=100 WALK_TURN_PROG_W=1.0 WALK_FWD_PROG_W=1.0
# EXPORT <checkpoint.pt> <out.onnx>: 77-input ONNX of the seeing task (normalizer baked in).
EXPORT(){ .venv/bin/python -c "import sys; sys.path.insert(0, '$PROJ/custom_tasks'); import train_seeing_wander; from mjlab_microduck.export import main; sys.argv = ['export', '$TASK', '--checkpoint-file', '$1', '--onnx-file', '$2']; main()"; }
ROOM(){ .venv/bin/python "$TW" --eval "$@" 2>&1 | grep -E "^WANDER|^video|Error|error" | tail -3; }
log "=== v65: seeing walker (distance sensor in the walking brain) ==="

# 1) start checkpoint: stairs winner if v64 exported one, else bumpy_v1
SRCCK=$(grep -h "my_walk_aio_stairs_v1 exported from" $LOG | tail -1 | grep -oE 'from [^ ]+\.pt' | cut -d' ' -f2)
START=my_walk_aio_stairs_v1
if [ -z "$SRCCK" ]; then SRCCK=$(grep -h "my_walk_aio_bumpy_v1 exported from" $LOG | tail -1 | grep -oE 'from [^ ]+\.pt' | cut -d' ' -f2); START=my_walk_aio_bumpy_v1; fi
[ -z "$SRCCK" ] && { log "v65: no start checkpoint found"; exit 1; }
BASE=logs/rsl_rl/velocity/2026-12-09_00-00-00_seeing_base; mkdir -p $BASE
N0=$(basename $SRCCK | grep -oE '[0-9]+')
.venv/bin/python "$GROW" $SRCCK $BASE/model_$N0.pt 16 >> $LOG 2>&1 || { log "v65: grow failed"; exit 1; }
log "v65: start = $START ($SRCCK), grown to 77 inputs in $BASE"

# 2) blind baselines in the same rooms (61-input brain, sensor ignored)
log "v65 baseline field(seed 2): $(ROOM $POL/$START.onnx blind_$START --room field --seed 2 --ducks 64 --secs 120 --video 30)"
log "v65 baseline apartment: $(ROOM $POL/$START.onnx blind_$START --room apartment --ducks 64 --secs 120 --video 30)"

# 3) smoke: 3 rounds + export of the smoke save
timeout 900 .venv/bin/python "$TW" $TASK --env.scene.num-envs 64 --agent.max_iterations 3 --agent.logger tensorboard \
  --agent.resume True --agent.load-run $(basename $BASE) --agent.load-checkpoint model_$N0.pt > $OUT/smoke_v65.txt 2>&1
if grep -q Traceback $OUT/smoke_v65.txt || ! grep -q "Time elapsed" $OUT/smoke_v65.txt; then log "v65 smoke FAILED"; tail -15 $OUT/smoke_v65.txt >> $LOG; exit 1; fi
log "v65 smoke OK"

# 4) train in chunks, room-test the newest save after each chunk
SRC=$BASE; CK=model_$N0.pt; : > $TMP/scores.txt; i=0
while true; do
  left=$(( END - $(date +%s) - 5400 )); [ $left -lt 1800 ] && break
  i=$((i+1)); log "v65 chunk $i: 1500 rounds from $SRC/$CK (cap $((left/60)) min)"
  timeout $left .venv/bin/python "$TW" $TASK --env.scene.num-envs 4096 --agent.max_iterations 1500 --agent.logger tensorboard \
    --agent.resume True --agent.load-run $(basename $SRC) --agent.load-checkpoint $CK > $OUT/train_seeing65_$i.txt 2>&1
  grep -q Traceback $OUT/train_seeing65_$i.txt && { log "v65 chunk $i training error:"; tail -8 $OUT/train_seeing65_$i.txt >> $LOG; break; }
  RUN=$(ls -d logs/rsl_rl/velocity/2*/ | sort | tail -1); RUN=${RUN%/}
  M=$(ls $RUN | grep -oE 'model_[0-9]+' | sed 's/model_//' | sort -n | tail -1)
  [ -z "$M" ] && { log "v65 chunk $i: no save"; break; }
  O=$TMP/c${i}_$M.onnx; EXPORT $RUN/model_$M.pt $O > $TMP/exp_$i.txt 2>&1 || { log "v65 export failed"; tail -5 $TMP/exp_$i.txt >> $LOG; break; }
  F=$(ROOM $O seeing_c$i --room field --seed 2 --ducks 64 --secs 120 --video 0)
  P=$(ROOM $O seeing_c$i --room open --ducks 32 --secs 30 --video 0)
  log "v65 chunk $i model_$M field: $F"; log "v65 chunk $i model_$M open floor: $P"
  echo "ck=$RUN/model_$M.pt onnx=$O | $F | $P" >> $TMP/scores.txt
  SRC=$RUN; CK=model_$M.pt
done

# 5) pick: fell <= 3/64 in the room, open-floor forward speed >= 0.12 and 0 falls; fewest bumps per duck-minute
BEST=$(python3 - "$TMP/scores.txt" <<'PY'
import re, sys
best = None
for line in open(sys.argv[1]):
    parts = line.rstrip("\n").split("WANDER")   # [ck/onnx, room test, open-floor test]
    if len(parts) < 3: continue
    bpm = re.search(r"\(([0-9.]+) per duck-minute", parts[1]); f = re.search(r"fell (\d+)/", parts[1])
    g = re.search(r"fell (\d+)/", parts[2]); v = re.search(r"forward speed median ([-0-9.]+)", parts[2])
    if not (bpm and f and g and v): continue
    if int(f.group(1)) <= 3 and int(g.group(1)) == 0 and float(v.group(1)) >= 0.12:
        if best is None or float(bpm.group(1)) < best[0]: best = (float(bpm.group(1)), line.strip())
print(best[1] if best else "")
PY
)
if [ -n "$BEST" ]; then
  ck=$(echo "$BEST" | grep -oE 'ck=[^ ]+' | cut -d= -f2); on=$(echo "$BEST" | grep -oE 'onnx=[^ ]+' | cut -d= -f2)
  log "v65 best: $BEST"
  if [ -e $POL/my_walk_seeing_v1.onnx ]; then log "my_walk_seeing_v1 exists: not overwritten"; else cp $on $POL/my_walk_seeing_v1.onnx && log "my_walk_seeing_v1 saved from $ck (77 inputs: NOT loadable by the stock duck software)"; fi
  log "v65 final field (new layout, video): $(ROOM $on seeing_v1 --room field --seed 3 --ducks 64 --secs 180 --video 40)"
  log "v65 final apartment (video): $(ROOM $on seeing_v1 --room apartment --ducks 64 --secs 180 --video 40)"
  log "v65 final blind on same field seed 3: $(ROOM $POL/$START.onnx blind_$START --room field --seed 3 --ducks 64 --secs 180 --video 40)"
else
  log "v65: no save passed (see $TMP/scores.txt)"
fi
log "=== v65 done ==="
rm -f $OUT/seeing_v65.pid
