#!/bin/bash
# One top-up pass for the multi-seed no-tax replication. Idempotent: resubmit any
# incomplete target that is not already queued/running, up to the gb 3-job submit limit.
# Targets: sdf & joint, seeds 1 & 2 (seed 0 = the existing shp_v2_sdf1 / joint_nvf_v1).
# Run: bash resubmit_seeds.sh   (bash, NOT zsh — needs word-splitting)
cd /scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl
BASE=/scratch/09030/shngt/3d_joint_rep/hybrid-gen/crossdecode_reimpl/output
LIMIT=3
TARGETS=("sdf 1" "sdf 2" "joint 1" "joint 2")

outdir(){ [ "$1" = sdf ] && echo "$BASE/shp_v2_sdf_s$2" || echo "$BASE/joint_nvf_s$2"; }
maxep(){ ls -1v "$1"/checkpoint-*.pth 2>/dev/null | tail -1 | sed -E 's/.*checkpoint-([0-9]+)\.pth/\1/' ; }

NJOBS=$(squeue -u shngt -h -p gb 2>/dev/null | grep -c .)
echo "=== $(date '+%F %T')  gb jobs in queue: $NJOBS/$LIMIT ==="
for t in "${TARGETS[@]}"; do
  set -- $t; MODE=$1; SEED=$2; NAME="v2${MODE}_s${SEED}"; OUT=$(outdir $MODE $SEED)
  EP=$(maxep "$OUT"); EP=${EP:-0}
  if [ "$EP" -ge 999 ]; then echo "  $NAME  DONE (ep $EP)"; continue; fi
  if squeue -u shngt -h -n "$NAME" 2>/dev/null | grep -q .; then
    echo "  $NAME  in queue (ep $EP)"; continue; fi
  if [ "$NJOBS" -ge "$LIMIT" ]; then echo "  $NAME  waiting-for-slot (ep $EP)"; continue; fi
  JID=$(sbatch -J "$NAME" --export=ALL,SEED=$SEED,MODE=$MODE submit_v2seed_gb.sh 2>&1 | grep -oE '[0-9]+$')
  if [ -n "$JID" ]; then echo "  $NAME  RESUBMITTED job $JID (from ep $EP)"; NJOBS=$((NJOBS+1));
  else echo "  $NAME  submit FAILED (ep $EP)"; fi
done
# summary: how many of each arm have reached ep1000 (incl. seed-0 baselines)
done_sdf=0; done_jnt=0
[ "$(maxep $BASE/shp_v2_sdf1)" -ge 999 ] 2>/dev/null && done_sdf=$((done_sdf+1))
[ "$(maxep $BASE/joint_nvf_v1)" -ge 999 ] 2>/dev/null && done_jnt=$((done_jnt+1))
for s in 1 2; do
  [ "$(maxep $BASE/shp_v2_sdf_s$s)" -ge 999 ] 2>/dev/null && done_sdf=$((done_sdf+1))
  [ "$(maxep $BASE/joint_nvf_s$s)" -ge 999 ] 2>/dev/null && done_jnt=$((done_jnt+1))
done
echo "=== converged: sdf $done_sdf/3  joint $done_jnt/3 ==="
