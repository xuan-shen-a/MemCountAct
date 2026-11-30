---
language:
  - en
tags:
  - robotics
  - rlbench
  - memorybench
  - imitation-learning
  - event-counting
---

# Put Block Back Long

Custom MemoryBench/RLBench task: move a block to the center, complete exactly K press–release cycles, and return the block to its original region. K∈{1,2,3}; four original regions; sampled button positions.

Release parts, when uploaded:

- `train/`: 96 standard expert demonstrations (32 per K), in complete-episode tar shards, with raw RLBench observations, images and physical event annotations.
- `val/`: 12 independent development-validation demonstrations.
- `evaluation/`: 75 paired reset fixtures, the frozen evaluation protocol, final event/decision traces and representative/full rollout videos. Timing conditions reuse 12 normal reset fixtures. Reset fixtures are not expert training trajectories.

Observer fitting/calibration/held-out partitions are whole episodes from the 96 standard demonstrations: 60/12/24. They are distinct from the separate development-validation examples and autonomous reset-set evaluations.

The standard demonstrations alone do not reproduce the historical adapted baseline, which also used earlier corrective supervision. See source documentation for exact scope, checksums, extraction paths, camera inputs, scoring and limitations: https://github.com/xuan-shen-a/MemCountAct

Data are generated in simulation, not real-robot recordings. RLBench, MemoryBench, CoppeliaSim scene assets, robot models and other inherited assets retain their original provenance and applicable terms. No blanket third-party license is reassigned by this card. The simulator distribution is not bundled.
