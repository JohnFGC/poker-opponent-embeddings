#!/bin/bash
# Run a job as 2 parallel workers (the 2nd starts 30 s later); optionally stop this notebook instance afterwards.
#   nohup bash src/launch_job.sh s2 "python -u src/run_s2.py --n_bots 57" > launch_s2.log 2>&1 &
#   nohup bash src/launch_job.sh s2 "python -u src/run_s2.py --n_bots 57" --stop > launch_s2.log 2>&1 &    (overnight)
# Logs: <tag>_w0.log, <tag>_w1.log; a summary is written to <tag>_summary.txt (the command plus --summary).
TAG=$1; CMD=$2; STOP=$3
cd "$(dirname "$0")/.."          # repo root (this script lives in src/)
export NTHREADS=1
echo "start $(date): $CMD"
timeout 4h $CMD > ${TAG}_w0.log 2>&1 &
P0=$!
sleep ${DELAY:-30}
timeout 4h $CMD > ${TAG}_w1.log 2>&1 &
P1=$!
wait $P0; E0=$?
wait $P1; E1=$?
echo "workers finished $(date), exit codes: $E0 $E1"
${CMD/python -u/python} --summary > ${TAG}_summary.txt 2>&1
if [ "$STOP" = "--stop" ]; then
  META=${META:-/opt/ml/metadata/resource-metadata.json}
  ARN=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['ResourceArn'])" "$META")
  NAME=${ARN##*/}; REGION=$(echo "$ARN" | cut -d: -f4)
  echo "stopping instance $NAME"
  aws sagemaker stop-notebook-instance --notebook-instance-name "$NAME" --region "$REGION"
  echo "stop exit code: $?"
fi