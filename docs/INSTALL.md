# Installation and workspace layout

## Recorded environment

The experiment used Python 3.10, CUDA Toolkit 11.8, PyTorch 2.5.1+cu118, torchvision 0.20.1+cu118, torchaudio 2.5.1+cu118, CoppeliaSim 4.1.0 rev.1, and an NVIDIA RTX 3080 Ti (12 GB). This is the project's tested environment, not an unchanged official SAM2Act installation.

`environment/pip-snapshot.txt` records installed package versions with local wheel/editable paths removed. It is evidence, not an automatic universal installer. In particular, PyRep, RLBench, YARR, Point Renderer and the main package require local editable/source builds; PyTorch3D is a separate source build. Fresh installation on another GPU has not been validated as part of this publication task.

## Reconstruct source

From this repository:

```bash
python3 scripts/bootstrap_upstream.py --workspace ./workdir
```

This creates:

```text
workdir/
  sam2act/                  pinned upstream repository + patch + overlay
    sam2act/                Python package / working directory for eval.py
  docker/sam2act/            experiment entry points
```

Bind **workdir**, not the release repository root, to `/workspace`. Retain those internal paths because the frozen experiment scripts use them. Do not run the bootstrap over the existing research workspace.

## Existing working Docker environment

For the original researcher, the already working `sam2act` container and `/workspace` layout can continue to be used. Publication preparation does not replace that container or its source. Source reconstruction is mainly for a separate clean workspace and other users.

For a new machine, start with a CUDA 11.8 development environment with Python 3.10 and follow [upstream's installation instructions](https://github.com/sam2act/sam2act#environment-setup), substituting the recorded PyTorch versions below. Install the project's pinned PyRep/RLBench copies rather than updating them to unrelated latest releases. A Docker image merely containing CUDA is not a completed SAM2Act installation.

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
  --index-url https://download.pytorch.org/whl/cu118
```

Use the [official CoppeliaSim 4.1 Ubuntu 20.04 archive](https://downloads.coppeliarobotics.com/V4_1_0/CoppeliaSim_Player_V4_1_0_Ubuntu20_04.tar.xz), extracted to `/workspace/CoppeliaSim`. Do not replace it with a newer simulator just to match the host OS. Configure the container shell:

```bash
export COPPELIASIM_ROOT=/workspace/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT:${LD_LIBRARY_PATH:-}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT"
```

Install required dependencies according to the upstream guide and the environment snapshot, then editable packages:

```bash
cd /workspace/sam2act
python -m pip install -e .
python -m pip install -e sam2act/libs/PyRep
python -m pip install -e sam2act/libs/RLBench
python -m pip install -e sam2act/libs/YARR
python -m pip install -e sam2act/libs/peract_colab
python -m pip install -e sam2act/libs/point-renderer
```

Point Renderer and other CUDA extensions must match the current PyTorch/CUDA/GPU architecture. Do not reuse compiled binaries from an unrelated GPU environment. The entry script assumes the active Python is selected by the container's login shell; its final summary command uses `/opt/venvs/sam2act/bin/python`. For another virtualenv location, invoke the Python evaluator directly as shown in REPRODUCTION.md, or update that one summary command.

The model config loads `./mvt/sam2_train/checkpoints/sam2.1_hiera_base_plus.pt`. Fetch that foundation checkpoint from the official SAM 2 source linked by upstream. It is not provided in GitHub or republished as a project-owned weight.

## Graphics and checks

Docker requires NVIDIA GPU support and graphics libraries. `nvidia-smi` alone does not prove that RLBench cameras can render. `xvfb-run` provides a virtual display; verify actual RGB-D output and the OpenGL renderer before long evaluation. Remote desktop GUI display/authentication is a separate configuration.

Within the container, after activating the environment:

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python /workspace/docker/sam2act/test-event-counting.py
python -m pip check
```

Restore the model/data assets as described in HUGGINGFACE.md, then perform a single K=3 validation episode before the full evaluation.
