#!/usr/bin/env bash
# Cutlery arrangement experiment, one step per call:
#
#   bash my_scripts/run.sh check                         is this machine usable? (changes nothing)
#   bash my_scripts/run.sh setup                         install both environments, run the tests
#   bash my_scripts/run.sh pilot [attempts]              compare the demonstration scripts, nothing recorded
#   bash my_scripts/run.sh recheck <tag> [attempts]      the centered script again, same start positions as the pilot
#   bash my_scripts/run.sh record <name> <default|aligned> <attempts> <seed>
#   bash my_scripts/run.sh verify <name>                 coverage report and figures
#   bash my_scripts/run.sh train  <name> <steps>         ACT
#   bash my_scripts/run.sh eval   <name> <rounds> <seed>
#   bash my_scripts/run.sh frames  <name> <rounds> <seed>    pictures of the policy at work, for the report
#   bash my_scripts/run.sh compare <name> <seed>         success inside / outside the dataset's coverage
#   bash my_scripts/run.sh upload <name>                 dataset and policy to the Hugging Face Hub
#   bash my_scripts/run.sh pack                          small zip of logs and figures (no videos, no weights)
#
# Run long steps inside tmux, so that a dropped SSH connection does not stop them.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

EVAL_FILE=eval/cutlery_arrangement_eval.py
SPECS=(my_specs/object_pose.ttl my_specs/image_augmentation.ttl my_specs/object_property.ttl)
NUM_ENVS="${NUM_ENVS:-1}"
BATCH="${BATCH:-16}"
mkdir -p logs results
export PATH="$HOME/.local/bin:$PATH"

die() { echo "STOP: $*" >&2; exit 1; }
need() { [ "$1" -ge "$2" ] || die "missing arguments; see the list at the top of my_scripts/run.sh"; }
need_user() { [ -n "${HF_USER:-}" ] || die "set your Hugging Face user name first: export HF_USER=<name>"; }
fresh() { [ ! -e "$1" ] || die "$1 already exists. Use another name; earlier results are never overwritten."; }
rotate() { [ ! -e "$1" ] || mv "$1" "$1.$(date +%m%d_%H%M%S).old"; }  # log of an earlier try
sim() { ( set +eu; source scripts/sim_env.sh >/dev/null || exit 1; set -eu -o pipefail; "$@" ); }
task_id() {
    case "$1" in
        default) echo HCIS-CutleryArrangement-SingleArm-v0 ;;
        aligned) echo HCIS-CutleryArrangement-Aligned-SingleArm-v0 ;;
        *) die "conditions must be 'default' or 'aligned', got '$1'" ;;
    esac
}

step="${1:-help}"; shift || true
case "$step" in
check)
    ok=1
    echo "== GPU"; nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader || ok=0
    driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 || true)"
    case "$driver" in 580.*) ;; *) echo "  !! driver ${driver:-missing}: the course needs 580.x"; ok=0 ;; esac
    free_gb="$(df -BG --output=avail . | tail -n1 | tr -dc 0-9)"
    echo "== Free disk: ${free_gb} GB"
    if [ "$free_gb" -lt 60 ]; then echo "  !! below 60 GB (environments about 48 GB, plus data and checkpoints)"; ok=0; fi
    if [ -n "${CONDA_DEFAULT_ENV:-}" ]; then echo "  !! conda environment '$CONDA_DEFAULT_ENV' is active: run 'conda deactivate' first"; ok=0; fi
    for tool in git tmux ffmpeg cmake gcc g++ make zip; do command -v "$tool" >/dev/null || { echo "  !! missing: $tool"; ok=0; }; done
    [ "$ok" = 1 ] && echo "READY" || { echo "NOT READY: fix the lines marked !!"; exit 1; }
    ;;
setup)
    [ -z "${CONDA_DEFAULT_ENV:-}" ] || die "run 'conda deactivate' first (active: $CONDA_DEFAULT_ENV)"
    command -v uv >/dev/null || die "uv is missing: curl -LsSf https://astral.sh/uv/install.sh | sh"
    { make install-gen && make install-sim && PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --extra dev pytest -q tests/test_cutlery_state_machine.py; } 2>&1 | tee logs/setup.log
    echo "SETUP DONE"
    ;;
pilot)
    n="${1:-20}"
    # Same seed, so 'default script' and 'centered script' get the same aligned start positions.
    for run in default:default aligned:default aligned:centered; do
        cond="${run%%:*}"; script="${run##*:}"; log="logs/pilot_${cond}_${script}_n${n}.log"
        task="$(task_id "$cond")"; rotate "$log"
        start=$(date +%s)
        sim python scripts/datagen/generate.py --task "$task" --cutlery_script "$script" \
            --num_demos "$n" --num_envs "$NUM_ENVS" --seed 100 --device cuda --enable_cameras --headless 2>&1 | tee "$log"
        echo "WALL_SECONDS $(( $(date +%s) - start ))" >> "$log"
    done
    uv run python my_scripts/summarize_demos.py logs/pilot_*_n"${n}".log | tee "results/pilot_n${n}.txt"
    ;;
recheck)
    need $# 1; tag=$1; n="${2:-20}"; log="logs/pilot_aligned_centered_${tag}_n${n}.log"; rotate "$log"
    start=$(date +%s)
    sim python scripts/datagen/generate.py --task "$(task_id aligned)" --cutlery_script centered \
        --num_demos "$n" --num_envs "$NUM_ENVS" --seed 100 --device cuda --enable_cameras --headless 2>&1 | tee "$log"
    echo "WALL_SECONDS $(( $(date +%s) - start ))" >> "$log"
    uv run python my_scripts/summarize_demos.py logs/pilot_*_n"${n}".log | tee "results/pilot_n${n}_${tag}.txt"
    ;;
record)
    need $# 4; need_user; name=$1; cond=$2; n=$3; seed=$4
    task="$(task_id "$cond")"
    fresh "datasets/$HF_USER/$name"; rotate "logs/record_$name.log"
    start=$(date +%s)
    sim python scripts/datagen/generate.py --task "$task" --num_demos "$n" --num_envs "$NUM_ENVS" --seed "$seed" \
        --device cuda --enable_cameras --headless --record --use_lerobot_recorder \
        --lerobot_dataset_repo_id "$HF_USER/$name" 2>&1 | tee "logs/record_$name.log"
    echo "WALL_SECONDS $(( $(date +%s) - start ))" >> "logs/record_$name.log"
    uv run python my_scripts/summarize_demos.py "logs/record_$name.log" | tee "results/record_$name.txt"
    ;;
verify)
    need $# 1; need_user; name=$1
    fresh "results/coverage_$name"
    uv run python scripts/store.py ingest --dataset "datasets/$HF_USER/$name"
    # A non-zero exit here means 'coverage not met', which is a result, not an error.
    uv run python scripts/store.py verify --store "stores/$name" --spec "${SPECS[@]}" 2>&1 | tee "logs/verify_$name.log" || true
    # verify replaces its figures on every run, so keep this round's copy.
    cp -r "stores/$name/figures" "results/coverage_$name"
    ;;
train)
    need $# 2; need_user; name=$1; steps=$2
    fresh "outputs/train/act_$name"; rotate "logs/train_$name.log"
    uv run lerobot-train --dataset.repo_id="$HF_USER/$name" --dataset.root="datasets/$HF_USER/$name" \
        --policy.type=act --policy.device=cuda --policy.chunk_size=100 --policy.n_action_steps=100 \
        --policy.push_to_hub=false --batch_size="$BATCH" --steps="$steps" --seed=1000 \
        --output_dir="outputs/train/act_$name" --job_name="act_$name" --wandb.enable="${WANDB:-false}" 2>&1 | tee "logs/train_$name.log"
    ;;
eval)
    need $# 3; name=$1; rounds=$2; seed=$3
    ckpt="outputs/train/act_$name/checkpoints/last/pretrained_model"
    [ -d "$ckpt" ] || die "no checkpoint at $ckpt"
    out="logs/rollout_${name}_seed${seed}.jsonl"; fresh "$out"
    mkdir -p outputs/rollout; marker="$(mktemp)"
    sim python scripts/rollout.py --task="$EVAL_FILE" --policy_type=lerobot-act --policy_checkpoint_path="$ckpt" \
        --device=cuda --enable_cameras --headless --eval_rounds="$rounds" --seed="$seed" --num_envs="$NUM_ENVS" 2>&1 | tee "logs/rollout_${name}_seed${seed}.log"
    new="$(find outputs/rollout -name '*.jsonl' -newer "$marker" | sort | tail -n1)"; rm -f "$marker"
    [ -n "$new" ] || die "rollout wrote no log"
    cp "$new" "$out"; echo "Saved $out"
    ;;
frames)
    need $# 3; name=$1; rounds=$2; seed=$3
    ckpt="outputs/train/act_$name/checkpoints/last/pretrained_model"
    [ -d "$ckpt" ] || die "no checkpoint at $ckpt"
    export FRAMES_DIR="results/frames_$name"; fresh "$FRAMES_DIR"
    sim python my_scripts/rollout_frames.py --task="$EVAL_FILE" --policy_type=lerobot-act --policy_checkpoint_path="$ckpt" \
        --device=cuda --enable_cameras --headless --eval_rounds="$rounds" --seed="$seed" --num_envs=1 2>&1 | tee "logs/frames_${name}.log"
    echo "Pictures: $(find "$FRAMES_DIR" -name '*.jpg' | wc -l) in $FRAMES_DIR"
    ;;
compare)
    need $# 2; name=$1; seed=$2; log="logs/rollout_${name}_seed${seed}.jsonl"
    [ -f "$log" ] || die "no $log; run eval first"
    fresh "results/compare_${name}_seed${seed}"
    uv run python scripts/store.py compare --store "stores/$name" --spec "${SPECS[@]}" --rollout-log "$log" 2>&1 | tee "logs/compare_${name}_seed${seed}.log" || true
    cp -r "stores/$name/figures" "results/compare_${name}_seed${seed}"
    ;;
upload)
    need $# 1; need_user; name=$1
    uv run hf upload "$HF_USER/$name" "datasets/$HF_USER/$name" --repo-type dataset
    uv run hf upload "$HF_USER/act_$name" "outputs/train/act_$name/checkpoints/last/pretrained_model" --repo-type model
    ;;
pack)
    out="cutlery_results_$(date +%m%d_%H%M).zip"
    zip -qr "$out" logs results my_specs; ls -lh "$out"
    ;;
*) sed -n 2,17p my_scripts/run.sh ;;
esac
