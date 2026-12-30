#!/bin/bash
# shellcheck disable=SC2016,SC2317
# PVReg experiments: every command, one per experiment, in the order to run them.
#
# COPY ONE COMMAND AT A TIME into a shell on the cluster. Running or sourcing this
# file submits nothing. Above each command:
#   EXPERIMENT   what it runs
#   COMPARES TO  the number or run to hold it against
#   NEEDS        what must have finished first
#   RESULTS      where the output is, relative to the checkout; {a,b} means one
#                folder per value
#
# Task names in commands and folders: ego_umaze and ego_medium are the paper's
# first-person (egocentric) mazes, umaze and medium the top-down ones.
#
# Sections: 0 setup, 1 smoke test, 2 paper reproduction, 3 PVReg tuning,
#           4 PVReg on every paper task, 5 gap-10 ablation, 6 result tables
#
# Success rates are "final_eval/success_rate" in each planning run's logs.json, between
# 0 and 1; section 6 prints them as percentages. The W&B project is "pvreg" in your
# default entity. Slurm logs are in outputs/slurm/. Time limits are loose guesses.
# Every training command uses seeds 0 1 2; the paper used six (training.seed=0,1,2,3,4,5
# in the training command and +train_seed=0,1,2,3,4,5 in the planning command).
# A training command submitted again resumes from its last checkpoint.

echo "pvreg_experiments.sh is a list of commands to copy one at a time; nothing was submitted." >&2
# shellcheck disable=SC2317
return 1 2>/dev/null || exit 1

# ==============================================================================
# 0. SETUP
# ==============================================================================

# On the laptop, from the repo root: copy the working tree into the checkout on the cluster.
# It overwrites files of the same name there, so check that checkout's git status first.
# Replace <torch> and <netid>.
# rsync -av --exclude .venv --exclude .git --exclude outputs --exclude env.sh ./ <torch>:/scratch/<netid>/svreg-agent/

# On the cluster, in every new shell. env.sh needs
# SBATCH_ACCOUNT, SBATCH_PARTITION, DATASET_DIR and WANDB_API_KEY set.
cd "/scratch/$USER/svreg-agent" && source env.sh

# Once, after the first submitted job has built the venv: PushT's data (2.3 GB) into
# $DATASET_DIR/pusht_noise. Every other dataset streams from the Hub.
bin/ja data fetch pusht_noise --repo jepa-agent/pusht_dinowm_noise

# ==============================================================================
# 1. SMOKE TEST (200 steps each)
# Checks that jobs run, fit in memory and log. Success rates after 200 steps mean nothing.
# Smoke runs have their own folder, outputs/smoke/, so the real runs never resume from them.
# ==============================================================================

# ------------------------------------------------------------------------------
# EXPERIMENT  PVReg on first-person U-maze, gap 3 (inside the training window)
# COMPARES TO it/s of smoke run ego_umaze_svreg
# NEEDS       nothing
# RESULTS     outputs/smoke/ego_umaze_pvreg/
#               metrics.steps.jsonl           per-step diagnostics, peak GPU memory
#             W&B: diag/* panels; it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.max_steps=200 hydra.run.dir=outputs/smoke/ego_umaze_pvreg \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    wandb.name=smoke/ego_umaze_pvreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  PVReg on first-person U-maze, gap 10 (loads the extra far frame)
# COMPARES TO it/s of smoke run ego_umaze_pvreg; expect it slower, one more frame per window
# NEEDS       nothing
# RESULTS     outputs/smoke/ego_umaze_pvreg_gap10/
#               metrics.steps.jsonl           per-step diagnostics, peak GPU memory
#             W&B: diag/* panels; it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.max_steps=200 hydra.run.dir=outputs/smoke/ego_umaze_pvreg_gap10 \
    model.objective.losses.pvreg.gap=10 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    wandb.name=smoke/ego_umaze_pvreg_gap10 wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  PVReg on first-person U-maze, gap 3, diagnostics off
# COMPARES TO it/s of smoke run ego_umaze_pvreg: the cost of the diagnostics
# NEEDS       nothing
# RESULTS     outputs/smoke/ego_umaze_pvreg_nodiag/
#               no metrics.steps.jsonl or diag/* panels: diagnostics are off
#             it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.max_steps=200 hydra.run.dir=outputs/smoke/ego_umaze_pvreg_nodiag \
    training.diagnostics.every=0 training.diagnostics.grad_terms_every=0 \
    training.diagnostics.spectrum_every=0 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    wandb.name=smoke/ego_umaze_pvreg_nodiag wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  SVReg on first-person U-maze, the baseline for speed and logging
# COMPARES TO it/s of smoke run ego_umaze_pvreg
# NEEDS       nothing
# RESULTS     outputs/smoke/ego_umaze_svreg/
#               metrics.steps.jsonl           per-step diagnostics, peak GPU memory
#             W&B: diag/* panels; it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/svreg_hard \
    training.max_steps=200 hydra.run.dir=outputs/smoke/ego_umaze_svreg \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    wandb.name=smoke/ego_umaze_svreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  PVReg on top-down U-maze; its checkpoint tests the planning fix below
# COMPARES TO nothing; it only has to finish
# NEEDS       nothing
# RESULTS     outputs/smoke/umaze_pvreg/
#               metrics.steps.jsonl           per-step diagnostics, peak GPU memory
#             W&B: diag/* panels; it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/pvreg \
    training.max_steps=200 hydra.run.dir=outputs/smoke/umaze_pvreg \
    wandb.name=smoke/umaze_pvreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  PVReg on Cube at batch 64, the largest memory use of any task
# COMPARES TO the GPU's memory: diag/gpu_peak_gib in metrics.steps.jsonl
# NEEDS       nothing
# RESULTS     outputs/smoke/cube_pvreg/
#               metrics.steps.jsonl           per-step diagnostics, peak GPU memory
#             W&B: diag/* panels; it/s: outputs/slurm/
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/pvreg \
    training.max_steps=200 hydra.run.dir=outputs/smoke/cube_pvreg \
    wandb.name=smoke/cube_pvreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan the ego_umaze_pvreg smoke checkpoint: first-person U-maze
#             2 replans, planning seed 100
# COMPARES TO nothing; it only has to finish
# NEEDS       smoke run ego_umaze_pvreg
# RESULTS     outputs/smoke/ego_umaze_pvreg/plan_ego_umaze_hard/seed100/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    seed=100 max_replans=2 \
    "+run=$PWD/outputs/smoke/ego_umaze_pvreg" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    wandb.name=smoke/plan_ego_umaze_pvreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan the umaze_pvreg smoke checkpoint: top-down U-maze, reading the paper's public collection
#             2 replans, planning seed 100
# COMPARES TO nothing; it only has to finish
# NEEDS       smoke run umaze_pvreg
# RESULTS     outputs/smoke/umaze_pvreg/plan_umaze/seed100/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --gres=gpu:1 -t 1:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    seed=100 max_replans=2 \
    "+run=$PWD/outputs/smoke/umaze_pvreg" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    wandb.name=smoke/plan_umaze_pvreg wandb.mode=online wandb.entity=null wandb.project=pvreg

# ==============================================================================
# 2. PAPER REPRODUCTION
# Every setting of the paper's tables that this repo can train. Each training command is
# followed by the planning command for its checkpoints. Check first-person U-maze SVReg
# (hard goals) against the paper before trusting any PVReg comparison.
# ==============================================================================

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on first-person U-maze, the setting for hard goals
#             lambda 10, encoder lr 5e-4, 10k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 90.4 +/- 1.6 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/svreg_hard/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/svreg_hard \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/svreg_hard/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on first-person U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 90.4 +/- 1.6 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_umaze/svreg_hard/seed{0,1,2}/plan_ego_umaze_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/svreg_hard/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/svreg_hard/seed${train_seed}/plan_ego_umaze_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on first-person U-maze, the setting for easy goals
#             lambda 10, encoder lr 1e-4, 10k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 98.2 +/- 0.8 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/svreg_easy \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on first-person U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 98.2 +/- 0.8 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_umaze/svreg_easy/seed{0,1,2}/plan_ego_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/svreg_easy/seed${train_seed}/plan_ego_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on first-person U-maze, the setting for hard goals
#             lambda 10, encoder lr 5e-4, 10k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 95.6 +/- 1.4 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/slow_svreg_hard/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/slow_svreg_hard \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/slow_svreg_hard/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on first-person U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 95.6 +/- 1.4 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_umaze/slow_svreg_hard/seed{0,1,2}/plan_ego_umaze_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/slow_svreg_hard/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/slow_svreg_hard/seed${train_seed}/plan_ego_umaze_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on first-person U-maze, the setting for easy goals
#             lambda 10, encoder lr 1e-4, 10k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 99.7 +/- 0.6 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/slow_svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/slow_svreg_easy \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/slow_svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on first-person U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 99.7 +/- 0.6 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_umaze/slow_svreg_easy/seed{0,1,2}/plan_ego_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/slow_svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=paper/ego_umaze/slow_svreg_easy/seed${train_seed}/plan_ego_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on first-person Medium maze, the setting for hard goals
#             lambda 10, encoder lr 5e-4, 20k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 75.3 +/- 5.5 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/svreg_hard/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/svreg_hard \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/svreg_hard/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on first-person Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 75.3 +/- 5.5 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_medium/svreg_hard/seed{0,1,2}/plan_ego_medium_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/svreg_hard/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/svreg_hard/seed${train_seed}/plan_ego_medium_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on first-person Medium maze, the setting for easy goals
#             lambda 10, encoder lr 1e-4, 20k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 97.0 +/- 0.7 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/svreg_easy \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on first-person Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 97.0 +/- 0.7 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_medium/svreg_easy/seed{0,1,2}/plan_ego_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/svreg_easy/seed${train_seed}/plan_ego_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on first-person Medium maze, the setting for hard goals
#             lambda 10, encoder lr 5e-4, 20k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 92.9 +/- 3.2 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/slow_svreg_hard/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/slow_svreg_hard \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/slow_svreg_hard/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on first-person Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 92.9 +/- 3.2 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_medium/slow_svreg_hard/seed{0,1,2}/plan_ego_medium_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/slow_svreg_hard/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/slow_svreg_hard/seed${train_seed}/plan_ego_medium_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on first-person Medium maze, the setting for easy goals
#             lambda 10, encoder lr 1e-4, 20k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 99.4 +/- 0.5 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/slow_svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/slow_svreg_easy \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/slow_svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on first-person Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 99.4 +/- 0.5 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_medium/slow_svreg_easy/seed{0,1,2}/plan_ego_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/slow_svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=paper/ego_medium/slow_svreg_easy/seed${train_seed}/plan_ego_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on top-down U-maze, the setting for hard goals
#             lambda 100, encoder lr 1e-4, 10k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 96.4 +/- 1.3 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/umaze/svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on top-down U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 96.4 +/- 1.3 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/svreg/seed{0,1,2}/plan_umaze/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=paper/umaze/svreg/seed${train_seed}/plan_umaze/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on top-down U-maze, the setting for easy goals
#             lambda 10, encoder lr 5e-4, 10k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 99.7 +/- 0.4 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/svreg_easy \
    training.seed=0,1,2 \
    'wandb.name=paper/umaze/svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on top-down U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 99.7 +/- 0.4 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/svreg_easy/seed{0,1,2}/plan_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=paper/umaze/svreg_easy/seed${train_seed}/plan_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on top-down U-maze, the setting for hard and easy goals
#             lambda 100, encoder lr 1e-4, 10k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 98.7 +/- 0.7 % success, hard goals, after planning
#             paper: 99.7 +/- 0.4 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/slow_svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/slow_svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/umaze/slow_svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on top-down U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 98.7 +/- 0.7 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/slow_svreg/seed{0,1,2}/plan_umaze/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=paper/umaze/slow_svreg/seed${train_seed}/plan_umaze/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on top-down U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 99.7 +/- 0.4 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/slow_svreg/seed{0,1,2}/plan_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=paper/umaze/slow_svreg/seed${train_seed}/plan_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train VICReg on top-down U-maze, the setting for hard goals
#             lambda 1, encoder lr 1e-3, 10k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 94.3 +/- 2.3 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/vicreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/vicreg \
    training.seed=0,1,2 \
    'wandb.name=paper/umaze/vicreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with VICReg on top-down U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 94.3 +/- 2.3 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/vicreg/seed{0,1,2}/plan_umaze/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/vicreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=paper/umaze/vicreg/seed${train_seed}/plan_umaze/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on top-down Medium maze, the setting for hard goals
#             lambda 30, encoder lr 1e-4, 20k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 81.3 +/- 2.3 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/medium/svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on top-down Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 81.3 +/- 2.3 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/svreg/seed{0,1,2}/plan_medium/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=paper/medium/svreg/seed${train_seed}/plan_medium/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on top-down Medium maze, the setting for easy goals
#             lambda 100, encoder lr 1e-4, 20k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 98.0 +/- 1.3 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/svreg_easy \
    training.seed=0,1,2 \
    'wandb.name=paper/medium/svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on top-down Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 98.0 +/- 1.3 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/svreg_easy/seed{0,1,2}/plan_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=paper/medium/svreg_easy/seed${train_seed}/plan_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on top-down Medium maze, the setting for hard goals
#             lambda 10, encoder lr 1e-3, 20k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 84.7 +/- 2.7 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/slow_svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/slow_svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/medium/slow_svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on top-down Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 84.7 +/- 2.7 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/slow_svreg/seed{0,1,2}/plan_medium/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=paper/medium/slow_svreg/seed${train_seed}/plan_medium/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on top-down Medium maze, the setting for easy goals
#             lambda 10, encoder lr 1e-5, 20k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 97.9 +/- 0.8 % success, easy goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/slow_svreg_easy/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/slow_svreg_easy \
    training.seed=0,1,2 \
    'wandb.name=paper/medium/slow_svreg_easy/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on top-down Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 97.9 +/- 0.8 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/slow_svreg_easy/seed{0,1,2}/plan_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/slow_svreg_easy/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=paper/medium/slow_svreg_easy/seed${train_seed}/plan_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train VICReg on top-down Medium maze, the setting for hard goals
#             lambda 0.1, encoder lr 1e-4, 20k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 77.2 +/- 2.3 % success, hard goals, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/vicreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/vicreg \
    training.seed=0,1,2 \
    'wandb.name=paper/medium/vicreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with VICReg on top-down Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 77.2 +/- 2.3 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/vicreg/seed{0,1,2}/plan_medium/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/vicreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=paper/medium/vicreg/seed${train_seed}/plan_medium/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on PushT
#             lambda 100, encoder lr 1e-4, 50k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 75.0 +/- 8.6 % success, after planning
# NEEDS       smoke test passed
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/pusht/svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on PushT
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 75.0 +/- 8.6 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/pusht/svreg/seed{0,1,2}/plan_pusht/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/pusht/svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_pusht/seed${seed}' \
    'wandb.name=paper/pusht/svreg/seed${train_seed}/plan_pusht/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on PushT
#             lambda 100, encoder lr 1e-4, 50k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 87.3 +/- 3.8 % success, after planning
# NEEDS       smoke test passed
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/slow_svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/slow_svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/pusht/slow_svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on PushT
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 87.3 +/- 3.8 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/pusht/slow_svreg/seed{0,1,2}/plan_pusht/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/pusht/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_pusht/seed${seed}' \
    'wandb.name=paper/pusht/slow_svreg/seed${train_seed}/plan_pusht/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train VICReg on PushT
#             lambda 1, encoder lr 1e-5, 50k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 55.0 +/- 3.6 % success, after planning
# NEEDS       smoke test passed
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/vicreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/vicreg \
    training.seed=0,1,2 \
    'wandb.name=paper/pusht/vicreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with VICReg on PushT
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 55.0 +/- 3.6 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/pusht/vicreg/seed{0,1,2}/plan_pusht/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/pusht/vicreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_pusht/seed${seed}' \
    'wandb.name=paper/pusht/vicreg/seed${train_seed}/plan_pusht/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on Cube
#             lambda 10, encoder lr 1e-4, 50k, batch 64 steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 76.9 +/- 8.8 % success, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/cube/svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/cube/svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on Cube
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 76.9 +/- 8.8 % on all goals, 62.9 +/- 13.1 % on goals of at least 4 cm (section 6)
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/cube/svreg/seed{0,1,2}/plan_cube/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_cube \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/cube/svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_cube/seed${seed}' \
    'wandb.name=paper/cube/svreg/seed${train_seed}/plan_cube/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on Cube
#             lambda 30, encoder lr 1e-4, 50k, batch 64 steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 89.1 +/- 1.6 % success, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/cube/slow_svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/slow_svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/cube/slow_svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on Cube
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 89.1 +/- 1.6 % on all goals, 81.9 +/- 2.5 % on goals of at least 4 cm (section 6)
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/cube/slow_svreg/seed{0,1,2}/plan_cube/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_cube \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/cube/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_cube/seed${seed}' \
    'wandb.name=paper/cube/slow_svreg/seed${train_seed}/plan_cube/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train SVReg on Reacher
#             lambda 100, encoder lr 1e-4, 50k steps
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 98.7 +/- 0.9 % success, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/reacher/svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/reacher/svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/reacher/svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with SVReg on Reacher
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 98.7 +/- 0.9 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/reacher/svreg/seed{0,1,2}/plan_reacher/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_reacher \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/reacher/svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_reacher/seed${seed}' \
    'wandb.name=paper/reacher/svreg/seed${train_seed}/plan_reacher/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train Slow SVReg on Reacher
#             lambda 1, encoder lr 1e-5, 50k steps, slow weight 1/lambda, gated predictor
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO paper: 99.6 +/- 0.4 % success, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/reacher/slow_svreg/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/reacher/slow_svreg \
    training.seed=0,1,2 \
    'wandb.name=paper/reacher/slow_svreg/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with Slow SVReg on Reacher
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO paper: 99.6 +/- 0.4 % success
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/reacher/slow_svreg/seed{0,1,2}/plan_reacher/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_reacher \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/reacher/slow_svreg/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_reacher/seed${seed}' \
    'wandb.name=paper/reacher/slow_svreg/seed${train_seed}/plan_reacher/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ==============================================================================
# 3. PVREG TUNING: which encoder lr, lambda and gap work best
# 12 settings per task: encoder lr {1e-4, 5e-4} x lambda {1, 10, 100} x gap {1, 3}, one
# training seed. Run the pilot (first-person U-maze) first and narrow the lists for the
# other tasks if it rules values out.
#
# Settings are chosen on tasks kept apart from the test tasks (planning seeds 100-102):
# planning seed 7, as in the paper, or, on the top-down mazes, whose public task files
# cover only seeds 100-102, a benchmark task file that shares no start with them.
# The paper tuned over 5 encoder lrs with 3 to 6 training seeds, so a PVReg shortfall
# may partly be tuning.
# ==============================================================================

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on first-person U-maze (PILOT)
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 10k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on first-person U-maze, hard goals, to pick a setting
#             planning seed 7 (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_ego_umaze_hard/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_ego_umaze_hard' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on first-person Medium maze
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 20k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on first-person Medium maze, hard goals, to pick a setting
#             planning seed 7 (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_ego_medium_hard/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_ego_medium_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_ego_medium_hard' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on top-down U-maze
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 10k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    'wandb.name=pvreg/umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on top-down U-maze, hard goals, to pick a setting
#             benchmark hard goals, one task file (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_umaze/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/umaze/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    task_spec_path=hf://jepa-agent/ja-benchmark@d36521df9517656b000f198463a91740f72444eb/umaze/leveled_eval/hard/seeds/task_spec_s100.npz \
    'wandb.name=pvreg/umaze/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_umaze' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on top-down Medium maze
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 20k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
# RESULTS     outputs/svreg/paper/medium/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    'wandb.name=pvreg/medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on top-down Medium maze, hard goals, to pick a setting
#             benchmark hard goals, one task file (12 jobs)
#             (these goals are farther than the paper's: 5.2 against 3.8 maze units on average)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/medium/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_medium/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/medium/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    task_spec_path=hf://jepa-agent/ja-benchmark@d36521df9517656b000f198463a91740f72444eb/medmaze/leveled_eval/hard/seeds/task_spec_s100.npz \
    'wandb.name=pvreg/medium/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_medium' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on PushT
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 50k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    'wandb.name=pvreg/pusht/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on PushT, to pick a setting
#             planning seed 7 (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_pusht/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/pusht/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_pusht/seed${seed}' \
    'wandb.name=pvreg/pusht/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_pusht' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on Cube
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 50k, batch 64 steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
# RESULTS     outputs/svreg/paper/cube/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    'wandb.name=pvreg/cube/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on Cube, to pick a setting
#             planning seed 7 (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/cube/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_cube/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_cube \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/cube/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_cube/seed${seed}' \
    'wandb.name=pvreg/cube/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_cube' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train the PVReg grid on Reacher
#             encoder lr 1e-4 5e-4, lambda 1 10 100, gap 1 3, 50k steps
#             training seed 0 (12 jobs)
# COMPARES TO each other, after planning
# NEEDS       the pilot's results
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/reacher/pvreg \
    training.encoder_lr=0.0001,0.0005 \
    model.objective.losses.pvreg.weight=1,10,100 \
    model.objective.losses.pvreg.gap=1,3 \
    training.seed=0 \
    'wandb.name=pvreg/reacher/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with the PVReg grid on Reacher, to pick a setting
#             planning seed 7 (12 jobs)
# COMPARES TO each other: the best lr, lambda and gap go into section 4
# NEEDS       the training command above
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr{0.0001,0.0005}_lam{1,10,100}_gap{1,3}/seed0/tune_plan_reacher/seed7/logs.json
#             table: section 6
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_reacher \
    +lr=0.0001,0.0005 +lam=1,10,100 +gap=1,3 \
    seed=7 \
    "+run=$PWD/outputs/svreg/paper/reacher/pvreg/lr\${lr}_lam\${lam}_gap\${gap}/seed0" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/tune_plan_reacher/seed${seed}' \
    'wandb.name=pvreg/reacher/lr${lr}_lam${lam}_gap${gap}/seed0/tune_plan_reacher' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ==============================================================================
# 4. PVREG ON EVERY PAPER TASK
# Data, batches, encoder, predictor and optimizer are those of the task's SVReg run; only
# the regularizer, its lambda and possibly the encoder lr differ. The commands carry each task's
# starting setting: SVReg's encoder lr, lambda 10, gap 3.
# ==============================================================================

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on first-person U-maze
#             encoder lr 0.0005, lambda 10, gap 3, 10k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on first-person U-maze (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.encoder_lr=0.0005 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on first-person U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/ego_umaze/svreg_hard runs; paper 90.4 +/- 1.6 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/plan_ego_umaze_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr0.0005_lam10_gap3/seed${train_seed}/plan_ego_umaze_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on first-person U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/ego_umaze/svreg_easy runs; paper 98.2 +/- 0.8 %
#             (PVReg is tuned on hard goals only; the paper tuned easy goals separately)
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/plan_ego_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr0.0005_lam10_gap3/seed${train_seed}/plan_ego_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on first-person Medium maze
#             encoder lr 0.0005, lambda 10, gap 3, 20k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on first-person Medium maze (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/pvreg \
    training.encoder_lr=0.0005 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on first-person Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/ego_medium/svreg_hard runs; paper 75.3 +/- 5.5 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/plan_ego_medium_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr0.0005_lam10_gap3/seed${train_seed}/plan_ego_medium_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on first-person Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/ego_medium/svreg_easy runs; paper 97.0 +/- 0.7 %
#             (PVReg is tuned on hard goals only; the paper tuned easy goals separately)
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap3/seed{0,1,2}/plan_ego_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_easy/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr0.0005_lam10_gap3/seed${train_seed}/plan_ego_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on top-down U-maze
#             encoder lr 0.0001, lambda 10, gap 3, 10k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on top-down U-maze (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on top-down U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/umaze/svreg runs; paper 96.4 +/- 1.3 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_umaze/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=pvreg/umaze/lr0.0001_lam10_gap3/seed${train_seed}/plan_umaze/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on top-down U-maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/umaze/svreg_easy runs; paper 99.7 +/- 0.4 %
#             (PVReg is tuned on hard goals only; the paper tuned easy goals separately)
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_umaze_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=pvreg/umaze/lr0.0001_lam10_gap3/seed${train_seed}/plan_umaze_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on top-down Medium maze
#             encoder lr 0.0001, lambda 10, gap 3, 20k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on top-down Medium maze (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on top-down Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/medium/svreg runs; paper 81.3 +/- 2.3 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_medium/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=pvreg/medium/lr0.0001_lam10_gap3/seed${train_seed}/plan_medium/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on top-down Medium maze, easy goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/medium/svreg_easy runs; paper 98.0 +/- 1.3 %
#             (PVReg is tuned on hard goals only; the paper tuned easy goals separately)
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_medium_easy/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium_easy \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium_easy/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=pvreg/medium/lr0.0001_lam10_gap3/seed${train_seed}/plan_medium_easy/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on PushT
#             encoder lr 0.0001, lambda 10, gap 3, 50k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on PushT (section 2), after planning
# NEEDS       smoke test passed
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/pusht/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on PushT
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/pusht/svreg runs; paper 75.0 +/- 8.6 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_pusht/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_pusht/seed${seed}' \
    'wandb.name=pvreg/pusht/lr0.0001_lam10_gap3/seed${train_seed}/plan_pusht/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on Cube
#             encoder lr 0.0001, lambda 10, gap 3, 50k, batch 64 steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on Cube (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/cube/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on Cube
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/cube/svreg runs; paper 76.9 +/- 8.8 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_cube/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_cube \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_cube/seed${seed}' \
    'wandb.name=pvreg/cube/lr0.0001_lam10_gap3/seed${train_seed}/plan_cube/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on Reacher
#             encoder lr 0.0001, lambda 10, gap 3, 50k steps
#             (if section 3 finds a better setting, change it here and in the planning commands)
#             training seeds 0 1 2 (3 jobs; if section 3 already trained seed 0, that job ends at once)
# COMPARES TO SVReg on Reacher (section 2), after planning
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/reacher/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=3 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/reacher/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with PVReg on Reacher
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO SVReg: your outputs/svreg/paper/reacher/svreg runs; paper 98.7 +/- 0.9 %
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap3/seed{0,1,2}/plan_reacher/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_reacher \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap3/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_reacher/seed${seed}' \
    'wandb.name=pvreg/reacher/lr0.0001_lam10_gap3/seed${train_seed}/plan_reacher/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ==============================================================================
# 5. GAP-10 ABLATION
# Not a like-for-like comparison with SVReg: a 10-frame gap needs longer windows, so windows
# near the end of an episode drop out. Settings are those of section 4.
# ==============================================================================

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on first-person U-maze, gap 10 ABLATION
#             encoder lr 0.0005, lambda 10, gap 10, 10k steps
#             about 0.1 % of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_umaze/pvreg \
    training.encoder_lr=0.0005 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on first-person U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap10/seed{0,1,2}/plan_ego_umaze_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_umaze_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_umaze/pvreg/lr0.0005_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_umaze_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_umaze_unique@331e082a8c586ca137235b9283aad45b2c95ac12 \
    'wandb.name=pvreg/ego_umaze/lr0.0005_lam10_gap10/seed${train_seed}/plan_ego_umaze_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on first-person Medium maze, gap 10 ABLATION
#             encoder lr 0.0005, lambda 10, gap 10, 20k steps
#             about 0.1 % of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/ego_medium/pvreg \
    training.encoder_lr=0.0005 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on first-person Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap10/seed{0,1,2}/plan_ego_medium_hard/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_ego_medium_hard \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/ego_medium/pvreg/lr0.0005_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_ego_medium_hard/seed${seed}' \
    dataset.data_path=hf://jepa-agent/point_maze_ego_medium_unique@bd27bb63707e96b3d9d3899aa4f9e53dc39f2023 \
    'wandb.name=pvreg/ego_medium/lr0.0005_lam10_gap10/seed${train_seed}/plan_ego_medium_hard/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on top-down U-maze, gap 10 ABLATION
#             encoder lr 0.0001, lambda 10, gap 10, 10k steps
#             about 0.1 % of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/umaze/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/umaze/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on top-down U-maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/plan_umaze/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_umaze \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/umaze/pvreg/lr0.0001_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_umaze/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_umaze_5k@0cd03cef8392c09344b862541e2fdd88d7400e35 \
    'wandb.name=pvreg/umaze/lr0.0001_lam10_gap10/seed${train_seed}/plan_umaze/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on top-down Medium maze, gap 10 ABLATION
#             encoder lr 0.0001, lambda 10, gap 10, 20k steps
#             about 0.1 % of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/train.py --config-name=paper/medium/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/medium/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on top-down Medium maze, hard goals
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/plan_medium/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_medium \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/medium/pvreg/lr0.0001_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_medium/seed${seed}' \
    dataset._target_=jepa_agent.data.envs.point_maze.load_point_maze_packed_planning \
    dataset.data_path=hf://jepa-agent/svreg_point_maze_medium_20k@3d273d3b63c964c2bdc6d91c479b9d7adf08a32d \
    'wandb.name=pvreg/medium/lr0.0001_lam10_gap10/seed${train_seed}/plan_medium/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on PushT, gap 10 ABLATION
#             encoder lr 0.0001, lambda 10, gap 10, 50k steps
#             about a third of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
#             PushT data fetched (section 0)
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/pusht/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/pusht/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on PushT
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/plan_pusht/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_pusht \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/pusht/pvreg/lr0.0001_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_pusht/seed${seed}' \
    'wandb.name=pvreg/pusht/lr0.0001_lam10_gap10/seed${train_seed}/plan_pusht/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on Cube, gap 10 ABLATION
#             encoder lr 0.0001, lambda 10, gap 10, 50k, batch 64 steps
#             about a fifth of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/cube/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/cube/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on Cube
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/plan_cube/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_cube \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/cube/pvreg/lr0.0001_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_cube/seed${seed}' \
    'wandb.name=pvreg/cube/lr0.0001_lam10_gap10/seed${train_seed}/plan_cube/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Train PVReg on Reacher, gap 10 ABLATION
#             encoder lr 0.0001, lambda 10, gap 10, 50k steps
#             about 0.1 % of the training windows are lost to the longer span
#             training seeds 0 1 2 (3 jobs)
# COMPARES TO section 4's PVReg run on the same task
# NEEDS       smoke test passed
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/
#               checkpoints/model_latest.pt   final model
#               metrics.train.jsonl           running-mean losses
#               metrics.steps.jsonl           per-step diagnostics
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 12:00:00 -- \
    python projects/svreg/train.py --config-name=paper/reacher/pvreg \
    training.encoder_lr=0.0001 \
    model.objective.losses.pvreg.weight=10 \
    model.objective.losses.pvreg.gap=10 \
    training.seed=0,1,2 \
    'wandb.name=pvreg/reacher/lr${training.encoder_lr}_lam${model.objective.losses.pvreg.weight}_gap${model.objective.losses.pvreg.gap}/seed${training.seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ------------------------------------------------------------------------------
# EXPERIMENT  Plan with gap-10 PVReg on Reacher
#             each training seed on planning seeds 100 101 102 (9 jobs)
# COMPARES TO section 4's planning result on the same task
# NEEDS       the training command above for this task
# RESULTS     outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap10/seed{0,1,2}/plan_reacher/seed{100,101,102}/logs.json
# ------------------------------------------------------------------------------
bin/ja submit --sweep --gres=gpu:1 -t 4:00:00 -- \
    python projects/svreg/plan.py --config-name=paper/plan_reacher \
    +train_seed=0,1,2 \
    seed=100,101,102 \
    "+run=$PWD/outputs/svreg/paper/reacher/pvreg/lr0.0001_lam10_gap10/seed\${train_seed}" \
    'ckpt_path=${run}/checkpoints/model_latest.pt' \
    'hydra.run.dir=${run}/plan_reacher/seed${seed}' \
    'wandb.name=pvreg/reacher/lr0.0001_lam10_gap10/seed${train_seed}/plan_reacher/seed${seed}' \
    wandb.mode=online wandb.entity=null wandb.project=pvreg

# ==============================================================================
# 6. RESULT TABLES
# Run these on the login node once the planning jobs are done. They only read files.
# ==============================================================================

# Every setting in sections 2, 4 and 5: mean +/- s.d. over training seeds, in percent.
python3 projects/svreg/summarize_results.py outputs/svreg/paper

# The PVReg grids of section 3, best setting first, on the tuning tasks.
python3 projects/svreg/summarize_results.py outputs/svreg/paper --tune

# Cube: success on goals that move the cube at least 4 cm, per planning run. Needs the
# container's numpy, so it is a job; the table is in its log under outputs/slurm/.
bin/ja submit --gres=gpu:1 -t 0:10:00 -- bash -c \
    'python projects/svreg/svreg_cube.py $(dirname $(find outputs/svreg/paper/cube -path "*/plan_cube/*/logs.json"))'
