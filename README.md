# MemCountAct

**Memory, event counting, and skill-conditioned actions for repeated robotic manipulation.**

[中文说明](README.zh-CN.md) · [Installation](docs/INSTALL.md) · [Reproduction](docs/REPRODUCTION.md) · [Models & datasets](docs/HUGGINGFACE.md)

MemCountAct is an undergraduate research project investigating a practical question: **how can a robot remember where an object came from, press a button exactly K times, and then put the object back?**

Built on **SAM2Act+**, the project combines spatial memory with a visual event observer, an explicit cycle counter, a learned skill selector, and skill-specific action decoders. The current study uses a custom MemoryBench/RLBench task, `put_block_back_long`, with K ∈ {1, 2, 3}.

## Demo

[![K=3 execution preview](assets/figures/k3-preview.gif)](assets/videos/countact-k3.mp4)

**[Watch K=3 success](assets/videos/countact-k3.mp4)** · [Adapted baseline on the same reset](assets/videos/baseline-k3.mp4) · [With pauses](assets/videos/countact-k3-pause.mp4) · [With slower motion](assets/videos/countact-k3-slow.mp4)

The videos show front/wrist views; the policy and event observer use the original four RGB-D cameras. Physical counts shown in the video are scoring annotations, not policy inputs.

The animated preview is an excerpt; the linked MP4 contains the full episode. [Predicted/physical count comparison](assets/figures/example-k3-counts.png).

## Task

1. Remember the block's original region and move it to the center.
2. Complete exactly the number of press–release cycles requested by the language instruction.
3. Return the block to its original region and release it.

A held button is not counted repeatedly. A complete press followed by release counts once. Extra presses fail the task. Returning to a region does not require matching the original pose exactly.

The task has 12 variations: three requested counts × four original regions. Button positions are sampled during resets. Its implementation and scene are in the [source overlay](overlay/sam2act/libs/RLBench/rlbench).

## Method

```mermaid
flowchart LR
    O[Four RGB-D observations] --> M[SAM2Act+ spatial memory]
    O --> V[Visual button observer: CNN + GRU]
    V --> E[Debounced press-release events]
    E --> C[Persistent integer count]
    C --> S[Learned high-level skill selector]
    K[Target K from instruction] --> S
    M --> A[Skill-specific action decoders]
    S --> A
    A --> R[Robot action and next observation]
```

- **Spatial memory:** the inherited SAM2Act+ memory supports remembering the block's origin. This experiment uses 24 memory slots at policy decision times; these are not 24 raw video frames.
- **Event perception:** a causal CNN–GRU estimates button state from RGB-D observations. A debounced released → pressed → released transition increments an explicit counter. Integer accumulation is a programmed prior, not learned arithmetic.
- **Skill selection:** a small MLP chooses `MoveCenter`, `PressOnce`, or `Return` using estimated state, completed count, instruction target, and remaining count K−c. The learned selection is not replaced by an `if c == K` return rule.
- **Action generation:** separate coarse/fine translation heatmap decoders specialize in move, press-down, approach/release, and return actions. The inherited rotation and gripper heads are retained.
- **Disclosed control priors:** approach → down → release order within a button cycle, open-gripper gating, and debouncing are programmed. Button coordinates, original block coordinates, and joint trajectories are not supplied as ground-truth control commands.

Ground-truth task state supplies training labels and evaluation scores. The event observer does not consume simulator counts, task stages, button displacement, or object poses. Training retains the inherited ground-truth spatial-memory write targets; deployment uses the original prediction-based write path. The event counter is a separate state, not a new SAM2 memory-write mechanism.

## Results

Fixed checkpoints were compared on **75 new paired reset fixtures**, with 25 per K. Both controllers received the same additional event-observation calls; the adapted baseline did not use those event estimates to choose actions.

| Normal execution | Adapted baseline | MemCountAct |
|---|---:|---:|
| K=1 | 25/25 | 25/25 |
| K=2 | 11/25 | 25/25 |
| K=3 | 6/25 | 25/25 |
| **Overall** | **42/75 (56%)** | **75/75 (100%)** |
| Pauses, reused 12-reset subset | 6/12 | 12/12 |
| Slower motion, reused 12-reset subset | 6/12 | 12/12 |

![Success by target count](assets/figures/success-by-k.png)

There were 198 robot rollouts in total: 150 normal + 24 paused + 24 slowed. Timing tests reuse 12 of the 75 resets and are not additional independent starting states. All 198 final videos were decoded during the local audit.

**Scope:** the baseline is this project's adapted SAM2Act+ checkpoint, not an untouched official model. These results concern one custom task, the existing four original regions, and sampled button positions. They do not establish general superiority over SAM2Act+, K>3 generalization, real-robot performance, or reliability under new task geometry/occlusion. The comparison changes a bundle of components; separate component ablations remain future work. Even 75/75 does not imply guaranteed future success.

[Per-episode results](results/episodes.csv) · [Analysis](results/analysis.json) · [Frozen protocol](results/protocol.json) · [Final audit](results/final_audit.json)

## Getting started

This repository is a **small source extension**, containing a patch against a pinned upstream commit and an overlay of new modules. It does not duplicate upstream's simulator assets, checkpoints, or training data.

```bash
git clone https://github.com/xuan-shen-a/MemCountAct.git
cd MemCountAct
python3 scripts/bootstrap_upstream.py --workspace ./workdir
```

The bootstrap fetches SAM2Act at `d7afda530762728dd1e429ab2f049805d97be630`, applies the patch, copies the new files and experiment scripts, and verifies source checksums. It refuses to overwrite an existing source tree. Then follow [Installation](docs/INSTALL.md).

The recorded environment uses Python 3.10, CUDA 11.8, PyTorch 2.5.1+cu118 and CoppeliaSim 4.1.0. The reported experiment ran on an RTX 3080 Ti (12 GB). Rebuild CUDA extensions for your GPU as needed.

After installing dependencies and restoring the model/data bundle into the documented paths, bind `workdir` to `/workspace` in a GPU-enabled container named `sam2act`. On the Docker host:

```bash
bash workdir/docker/sam2act/eval-event-skills-cloud.sh \
  --start-episode 8 \
  --eval-episodes 1
```

The default is one validation K=3 episode, using the final event/skill controller. Running upstream `eval.py` alone does **not** activate this custom controller. Details and the full 75-reset comparison are in [Reproduction](docs/REPRODUCTION.md).

## Training and assets

The new event/action stages use **96 standard demonstrations**, 32 per K, containing 37,461 saved observations and 192 physical cycles. Event-observer fitting, calibration and held-out evaluation use separate whole episodes (60/12/24). Skill action adaptation freezes inherited model parameters and trains the added translation decoders. See the [recorded training protocol](results/reproduction.json).

The adapted starting checkpoint already includes earlier task adaptation and corrective supervision. Training the new modules from it is different from reproducing the entire historical adaptation from official weights. Required starting artifacts and this distinction are documented in [Reproduction](docs/REPRODUCTION.md).

**Hugging Face status: not uploaded yet.** Planned separate model and dataset repositories will contain checkpoints/configurations, standard demonstrations, reset fixtures, and optional complete traces/videos. This README does not link to unpublished assets. [Upload and restoration instructions](docs/HUGGINGFACE.md) are provided now.

## Repository layout

```text
patches/                  Changes to pinned upstream source
overlay/                  New event, skill, memory utilities and custom task/scene
docker/sam2act/            Training, evaluation and audit entry points
scripts/                  Source bootstrap and artifact packaging/upload helpers
configs/                  Final model configuration, without weights
metadata/                 Demonstration metadata and source checksums
results/                  Aggregate and per-episode evaluation evidence
assets/                   Four representative videos and result figures
environment/              Recorded package versions
docs/                     Installation, reproduction and Hugging Face guidance
LICENSES/                 Preserved component license notices
```

## Acknowledgments and rights

This work builds on [SAM2Act / SAM2Act+](https://github.com/sam2act/sam2act), [RVT / RVT-2](https://github.com/NVlabs/RVT), [SAM 2](https://github.com/facebookresearch/sam2), [RLBench](https://github.com/stepjam/RLBench), [PyRep](https://github.com/stepjam/PyRep), [PerAct](https://github.com/peract/peract), YARR and Point Renderer. Their authors retain credit for the underlying systems.

The project name identifies this extension and does not imply official endorsement. See [third-party notices](THIRD_PARTY_NOTICES.md) for licensing scope. A blanket MIT license is not assigned to upstream-derived code or assets. Please cite the relevant upstream papers when using their methods.
