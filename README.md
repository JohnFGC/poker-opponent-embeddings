# Learning Opponent Style Embeddings from Poker Action Histories (CS230 final project)

Given an opponent's `K` most recent **preflop** decisions in heads-up no-limit hold'em (the situation it faced and the action it
took), an encoder (GRU / LSTM / Transformer) produces an embedding and a small head predicts the opponent's next action
(fold, call, four raise sizes, all-in) in a later situation. Models are trained on logs of 57 ACPC competition bots (2009-2017)
and scored on 8 **teams never seen in training**. Baselines: a state-only model and hand-crafted action frequencies.

**Headline result (test teams, K=25, NLL):** state-only 1.443, hand-crafted stats 0.933, GRU 0.927, LSTM 0.921, Transformer 0.934
(accuracy 48% -> about 63%). The four history models are statistically tied; held-out loss keeps falling as the number of
distinct training bots grows, while doubling the matches per bot gave no measurable gain. See `report/main.tex`.

## Repository layout
```
README.md  requirements.txt  splits_stageA.json  traindev.json     <- frozen split files stay in the root (scripts read them there)
src/         all code (flat folder; the modules import each other)
  data           stage_a_loader.py (download + parse + team split), freeze_ev.py, collect_more.py
  model          pipeline.py (features, sampler, Net with all architectures, training loop)
  experiments    run_s1.py (data scale), run_s2.py / run_s2b.py (capacity), run_s3.py + s3_all.sh (hyperparameters),
                 run_final.py (final models, validation-only mode and the one-time test evaluation), team_oracle.py
  launchers      launch_job.sh (runs a job as 2 workers; --stop stops a SageMaker instance afterwards)
  analysis       analyze_s1.py, analyze_s2.py, analyze_s2b.py, analyze_s3.py, compare_s3_data.py, make_tables.py,
                 verify_tables.py, plot_final.py, plot_s3_curves.py
  tools          patch_mem.py (features as uint8: same numbers, 4x less memory; used for the doubled-data runs)
results/     per-run JSON of every study (s1_runs, s2_runs, s2b_runs, s3_runs, final_runs), final_results.json, milestone runs
tables/      CSV summaries (s1_table.csv, s2b_table.csv, s3_table.csv, ...)
figures/     PDFs and PNGs of all plots          logs/  analysis, evaluation and run logs
report/      LaTeX source of the final report and its four figures
exp_more/    results of the doubled-data experiment (its code is recreated by `src/collect_more.py`)
milestone/   the milestone code (2016 only)       legacy/  earlier exploratory code and notebooks (not used by the final pipeline)
```
**Working directory vs. stored results.** While experiments run, the scripts read and write the *repository root*
(`s1_runs/`, `final_results.json`, `s1_table.csv`, `cache_stageA/`, ...). The committed repository stores finished outputs under
`results/`, `tables/`, `figures/`, `logs/`. To re-run an analysis script on stored results, copy the folder back first
(for example `cp -r results/s1_runs . && python src/analyze_s1.py`). Large caches (`cache_stageA/`, `*.pkl`, `*.pt`) are not committed.

## Setup
```bash
pip install -r requirements.txt     # Python 3.10, CPU is enough
```
Data is not stored in the repo: files are read one by one from the public Zenodo archive
(`https://zenodo.org/records/17136841`, CC BY 4.0) with `remotezip`; about 350 MB are downloaded and cached in `cache_stageA/`.
**Run every command from the repository root** (`python src/<script>.py`). Long jobs use two worker processes (about 1 GB each;
close other kernels on a 4 GB machine). Tested on an AWS SageMaker ml.t3.medium (2 vCPU, 4 GB, CPU only).

## Reproducing everything from scratch (times on 2 vCPU)
```bash
# 1. Milestone data and frozen validation set (downloads 83 files of 2016, ~85 MB; creates raw2016.pkl, ev_2016.pt, old_seqs_2016.pkl)
python src/freeze_ev.py                                          # ~3 min

# 2. All years: list files, check formats, parse, choose and freeze the team split
python src/stage_a_loader.py listing                             # ~5 min (reads the zip index once)
python src/stage_a_loader.py build --stage B                     # ~20 min, downloads ~300 files, caches parsed data
python src/stage_a_loader.py search --n 300                      # ranks candidate test-team draws (seconds)
python src/stage_a_loader.py build --stage B --seed 53 --freeze  # writes splits_stageA.json (our choice: seed 53)

# 3. Freeze train-dev matches and the team-balanced test set, then smoke-test all models
python src/run_s1.py --prepare                                   # ~3 min, writes traindev.json and test_set.pt
python src/run_s1.py --smoke                                     # ~5 min

# 4. Studies: bash src/launch_job.sh <tag> "<command>" [--stop], then the matching analysis script
bash src/launch_job.sh s1  "python -u src/run_s1.py"                                   # ~105 min -> python src/analyze_s1.py
bash src/launch_job.sh s2  "python -u src/run_s2.py --n_bots 57 --steps 4000 --every 200"   # ~60 min -> python src/analyze_s2.py
bash src/launch_job.sh s2b "python -u src/run_s2b.py"                                  # ~25 min -> python src/analyze_s2b.py
EXTRA="--batch --trials 16" bash src/launch_job.sh s3 "bash src/s3_all.sh 12 16 12"    # ~45 min -> python src/analyze_s3.py

# 5. Final models: validation first, then the single test-set evaluation
bash src/launch_job.sh final "python -u src/run_final.py"        # ~30 min
python src/run_final.py --val_only                               # validation only (never loads the test set)
python src/run_final.py --evaluate                               # scores the test set ONCE; writes final_results.json
python src/plot_final.py                                         # redraws the figure from final_results.json (no re-scoring)

# 6. Optional: doubled matches per bot (repeat steps 4-5 inside exp_more/, running its own copy of the scripts)
python src/collect_more.py && python src/patch_mem.py exp_more/src/pipeline.py
cd exp_more && EXTRA="--batch --trials 16" bash src/launch_job.sh s3 "bash src/s3_all.sh 12 16 12"; ...
python src/compare_s3_data.py ../s3_table.csv s3_table.csv       # run inside exp_more/ after its S3 analysis
python src/make_tables.py --headline old                         # LaTeX rows for the report tables (from the root)
python src/verify_tables.py report/main.tex                      # checks the typed tables against the results
```
`launch_job.sh` runs the command as two workers that share work through lock files, so a crashed run can simply be relaunched
(finished runs are skipped; `python src/<script>.py --reclaim` removes stale locks).

## Design notes
- **Unit = (year, bot); split = whole teams.** Validation teams: HITCZ, Hugh, Nyx (as in the milestone). Test teams were drawn with a
  seed chosen among 300 candidates using split statistics only.
- **Test discipline.** `test_set.pt` (3,200 decisions, 400 per test team) is read only by `run_final.py --evaluate`. All choices
  (size, hyperparameters, data version) were made on validation; the rule for adopting the doubled data was fixed in advance.
- **Features** (`pipeline.build`): 12-dim one-hot state (role, raises so far, size faced) and 7 actions; history token = 19 dims.
- **Frozen files:** `ev_2016.pt`, `test_set.pt`, `splits_stageA.json`, `traindev.json` must not change between runs.
- `legacy/launch_s1.sh` is the original S1 launcher; it stops the SageMaker instance when done (use `src/launch_job.sh` instead).

## Report figures and tables
Figures: `s1_scale.pdf` (analyze_s1.py), `final_test_no_state.pdf` and `final_test_with_state.pdf` (plot_final.py from `final_results.json`), `s3_search.pdf` (analyze_s3.py).
Tables are typed from the logs; `src/verify_tables.py` re-derives each one from `results/final_results.json`, `tables/s1_table.csv`,
`tables/s2b_table.csv`, `exp_more/final_results.json` and the split files.