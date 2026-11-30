# Reproduction scope

## Evaluate the frozen candidate

Required local layout inside the container:

```text
/workspace/sam2act/sam2act/
  runs/long_event_skills_20261128_v2_gt/
    model_plus_last.pth
    exp_cfg_plus.yaml
    mvt_cfg_plus.yaml
    full_episode_config.json
    event_pipeline.json
    event_bundle/observer_vision/model.pt
    event_bundle/skill_selector.pt
  runs/long_paired_actions_20261127_gt/    adapted baseline model + configs
  data_memory/val/put_block_back_long/all_variations/episodes/episode0..11
  mvt/sam2_train/checkpoints/sam2.1_hiera_base_plus.pt
```

Inside the working container, this direct command does not assume the host launcher's particular virtualenv path:

```bash
cd /workspace/sam2act/sam2act
xvfb-run -a python /workspace/docker/sam2act/eval-event-skills.py \
  --event-root runs/long_event_skills_20261128_v2_gt/event_bundle \
  --observer-name observer_vision --controller learned \
  --event-output /workspace/outputs/memcountact_smoke/events \
  --model-folder runs/long_event_skills_20261128_v2_gt \
  --model-name model_plus_last.pth \
  --eval-datafolder ./data_memory/val --data-source memorybench \
  --tasks put_block_back_long --start-episode 8 --eval-episodes 1 \
  --episode-length 25 --device 0 --headless \
  --log-name memcountact/smoke \
  --trace-decisions --trace-dir /workspace/outputs/memcountact_smoke/val_traces
```

Use a new `--event-output` for each run: the script deliberately refuses to overwrite an existing event directory. To evaluate all 12 development-validation examples, change `--start-episode 0 --eval-episodes 12`. These are not the separate 75 test reset fixtures used in the README table.

## Repeat the paired 75-reset experiment

The published [protocol](../results/protocol.json) predetermines 75 seeds, K values and original regions. Timing conditions reuse fixture IDs 0–11. Model hashes and scoring rules are recorded with the results.

The historical runner expects the following directories in addition to model files:

- `/workspace/docker/sam2act/long-event-skills-20261128/observer_vision/model.pt`
- `/workspace/docker/sam2act/long-event-skills-20261128/skill_selector.pt`
- `/workspace/docker/sam2act/long-event-expansion-20261130/fixtures/`

Copy the released candidate's observer and selector into the first two locations. Restore the 75 `.pkl` reset fixtures from the evaluation package, along with the original protocol and hash evidence. The runner is an archived experiment driver with frozen-path/hash checks, not a generic benchmark command. The checks must not be bypassed to mix old and new results.

For a new audit run, use a new output root in a copy of `run-event-expansion.py`, keep the exact published reset schedule and candidate/baseline weights, and let it write a new protocol with the checksums of the actually installed scripts. Do not overwrite the archived result folders. Full protocol execution performs 198 robot rollouts and can take substantial time. RRT planning uses wall-time limits; identical seeds and initial poses do not guarantee bit-identical trajectories.

## Train the added modules

Read [the recorded stages](../results/reproduction.json). Important distinctions:

1. The **starting adapted checkpoint** was previously trained on this task, including corrective supervision. It is a required artifact for reproducing these new-module experiments. The 96 standard demonstrations alone do not reproduce its complete training history from official weights.
2. The event dataset contains 96 complete demonstrations, 32 per K. Whole-episode partitions are 60 fitting, 12 calibration and 24 held-out episodes for the selected observer. Held-out event perception is distinct from autonomous robot task success.
3. The skill action stages use the 96 standard demonstrations with complete causal episodes, balanced button samples, and ground-truth spatial-memory writes. Only the added translation decoders are optimized; inherited model parameters are frozen.
4. The final candidate has two action stages: a retained first-stage checkpoint, followed by a button-only revision with separate pure-down and approach/release supervision. The exact step counts and flags are in the recorded protocol.

The scripts `prepare-event-skills.py`, `train-event-observer.py`, `train-skill-selector.py` and `train-event-skill-actions.py` preserve the historical implementation. `compact-long-batches.py` originally obtained three CLIP instruction embeddings from a derived replay; the publication copy supports a separately exported `language_cache.npz` before that legacy fallback. The helper verifies that each demonstration's language matches the cache. This avoids requiring the large replay solely for language embeddings.

Example event-data preparation after restoring the 96 demonstrations and portable manifest:

```bash
cd /workspace/sam2act/sam2act
python /workspace/docker/sam2act/prepare-event-skills.py \
  --manifest /workspace/docker/sam2act/long-data96-k123-20261124/manifest96.json \
  --output /workspace/docker/sam2act/long-event-skills-20261128
```

The dense cache is derived data and may take several GB. Keep raw demonstrations and their physical event traces as the source of truth. The model package will also include the language cache used by the final action trainer. Exact end-to-end retraining of all earlier baseline revisions requires the earlier corrective data, initialization weights and protocols; those are outside this initial compact release.

## Audit evidence and interpretation

The published CSV has one row per controller rollout. `true_count` and success are scored from task state, while `estimated_count` comes from the visual event pipeline. In the adapted baseline this event estimate is passive instrumentation, so a correct observer count does not imply the baseline's action policy used it.

The new controller changes perception/state tracking, skill choice and translation decoders together. Component ablations, additional seeds/scenes, unseen K values, and real-robot evaluation are still needed to support broader algorithmic claims.
