#!/usr/bin/env bash
# train_smolvla.sh with chunk_size = n_action_steps = 100 (re-plan every 100 steps instead of 50).
#   ./vla_lab/train_smolvla_chunk100.sh --output_dir "$HOME/vla_lab_runs/smolvla_chunk100"
# Every argument is passed to lerobot-train and overrides the defaults below, e.g. --steps=300 for a
# short test. chunk 100 needs ~7.5 GB of PyTorch memory at batch 16, so the cap is MAX_VRAM_GB (default 12 GB; the course limit is 16 GB).
set -euo pipefail
RBY_PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET_ROOT="${VLA_DATASET_ROOT:-${RBY1_DATASETS_ROOT:-$HOME/datasets}/vla_lab/merged/RBY1-T1-T10-Oracle}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"   # smolvla_base and SmolVLM2 come from the local HF cache
exec "$RBY_PROJECT_DIR/run_python.sh" "$RBY_PROJECT_DIR/vla_lab/scripts/train_smolvla.py" --max-vram-gb "${MAX_VRAM_GB:-12.0}" -- \
    --policy.path=lerobot/smolvla_base \
    --policy.device=cuda \
    --policy.push_to_hub=false \
    --policy.chunk_size=100 \
    --policy.n_action_steps=100 \
    --policy.scheduler_decay_steps=25000 \
    --dataset.repo_id=local/RBY1-T1-T10-Oracle \
    --dataset.root="$DATASET_ROOT" \
    --rename_map='{"observation.images.front": "observation.images.camera1", "observation.images.left": "observation.images.camera2", "observation.images.right": "observation.images.camera3"}' \
    --batch_size=16 \
    --steps=25000 \
    --save_freq=5000 \
    --log_freq=100 \
    --num_workers=4 \
    --seed=1000 \
    --wandb.enable=false \
    "$@"
