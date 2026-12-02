#!/bin/bash
# bash launch_s1.sh --check                      -> verify instance name/region/credentials (stops nothing)
# nohup bash launch_s1.sh > launch_s1.log 2>&1 & -> run S1 with 2 workers, then stop this notebook instance
cd "$(dirname "$0")"
META=${META:-/opt/ml/metadata/resource-metadata.json}
ARN=$(python -c "import json,sys;print(json.load(open(sys.argv[1]))['ResourceArn'])" "$META")
NAME=${ARN##*/}
REGION=$(echo "$ARN" | cut -d: -f4)
if [ "$1" = "--check" ]; then
  echo "instance=$NAME region=$REGION"
  aws sagemaker describe-notebook-instance --notebook-instance-name "$NAME" --region "$REGION" --query NotebookInstanceStatus --output text
  echo "describe exit code: $?"
  exit 0
fi
mkdir -p s1_runs
export NTHREADS=1
echo "start $(date)"
timeout 4h python -u run_s1.py > s1_w0.log 2>&1 &
P0=$!
sleep 30
timeout 4h python -u run_s1.py > s1_w1.log 2>&1 &
P1=$!
wait $P0; E0=$?
wait $P1; E1=$?
echo "workers finished $(date), exit codes: $E0 $E1"
python run_s1.py --summary > s1_summary.txt 2>&1
echo "stopping instance $NAME"
aws sagemaker stop-notebook-instance --notebook-instance-name "$NAME" --region "$REGION"
echo "stop exit code: $?"
