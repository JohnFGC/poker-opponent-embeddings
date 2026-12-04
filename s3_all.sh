#!/bin/bash
# S3 for the three encoders (hidden sizes given as arguments, 1 layer each) + the stats baseline, equal trial budget.
#   bash s3_all.sh 16 16 16      -> GRU hidden 16, LSTM hidden 16, Transformer hidden 16 (default)
#   bash s3_all.sh 12 8 16       -> GRU 12, LSTM 8, Transformer 16
# Extra run_s3.py options via EXTRA, e.g.  EXTRA="--batch --trials 16" nohup bash launch_job.sh s3 "bash s3_all.sh 8 12 8" ...
# Run through launch_job.sh (two workers); finished trials are skipped, so re-running resumes.
cd "$(dirname "$0")"
for a in "$@"; do
  if [ "$a" = "--summary" ]; then python run_s3.py --summary; exit 0; fi
done
GH=${1:-16}; LH=${2:-16}; TH=${3:-16}
python -u run_s3.py --arch gru  --hid $GH --layers 1 --n_bots 57 --steps 4000 --every 200 $EXTRA
python -u run_s3.py --arch lstm --hid $LH --layers 1 --n_bots 57 --steps 4000 --every 200 $EXTRA
python -u run_s3.py --arch tf   --hid $TH --layers 1 --n_bots 57 --steps 4000 --every 200 $EXTRA
