#!/usr/bin/env bash
# Host-side entry for the custom put_block_back_long event/skill pilot only.
# Example: bash docker/sam2act/eval-event-skills-cloud.sh --start-episode 0 --eval-episodes 12
set -euo pipefail
if [[ "${1:-}" == "--help" ]]; then
  printf '%s\n' 'Usage: bash docker/sam2act/eval-event-skills-cloud.sh [eval.py options]' 'Default: final v2 model, validation episode8 (K=3), one episode, 25 decisions.' 'Example: --start-episode 0 --eval-episodes 12'
  exit 0
fi
task_container="${SAM2ACT_CONTAINER:-sam2act}"
task_model="${SAM2ACT_EVENT_MODEL:-long_event_skills_20261128_v2_gt}"
task_stamp="$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)_${BASHPID}"
task_output="/workspace/docker/sam2act/long-event-skills-20261128/manual_${task_stamp}"
docker exec -i -e OMP_NUM_THREADS=4 -e LP_NUM_THREADS=2 "$task_container" bash -lc '
  set -euo pipefail
  task_model="$1"; task_output="$2"; shift 2
  cd /workspace/sam2act/sam2act
  python -c '\''import json,sys; from pathlib import Path; p=Path("runs")/sys.argv[1]/"full_episode_config.json"; c=json.loads(p.read_text()); assert c["action_skills"]==["move_to_center","press_down","approach_or_release","return_block"], "This entry requires the final pure-down skill labels, not the retained v1 prototype"'\'' "$task_model"
  exec xvfb-run -a python /workspace/docker/sam2act/eval-event-skills.py \
    --event-root "runs/$task_model/event_bundle" \
    --observer-name observer_vision --controller learned \
    --event-output "$task_output/events" \
    --model-folder "runs/$task_model" --model-name model_plus_last.pth \
    --eval-datafolder ./data_memory/val --data-source memorybench \
    --tasks put_block_back_long --start-episode 8 --eval-episodes 1 \
    --episode-length 25 --device 0 --headless \
    --log-name "event_skills/manual_${task_output##*/}" \
    --trace-decisions --trace-dir "$task_output/val_traces" "$@"
' _ "$task_model" "$task_output" "$@"
docker exec "$task_container" /opt/venvs/sam2act/bin/python /workspace/docker/sam2act/summarize-event-skills.py --audit "$task_output"
printf 'Saved results: %s/event_summary.json\n' "$task_output"
