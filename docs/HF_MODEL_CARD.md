---
language:
  - en
tags:
  - robotics
  - imitation-learning
  - memory
  - event-counting
  - rlbench
---

# MemCountAct model bundle

Research checkpoints for the custom `put_block_back_long` task, K=1/2/3. Built on SAM2Act+; this is not an official SAM2Act release.

`candidate/` contains the final action checkpoint, matching configs, visual observer and learned skill selector. `baseline/` contains the adapted comparison policy. `language_cache.npz`, when included, stores the three instruction embeddings used by the action trainer. Check `SHA256SUMS` before restoring files.

The candidate must run through the custom event/skill evaluator. Upstream `eval.py` alone does not implement the controller. Source, methods, results, provenance and restoration paths: https://github.com/xuan-shen-a/MemCountAct

Reported results: 75/75 on the published normal reset set, versus adapted baseline 42/75. Timing tests reuse 12 of those resets. Scope is one simulated task and K≤3; no real-robot, unseen-task or K>3 claim is made.

Inherited SAM2Act+/SAM2/RVT components retain their authorship and applicable terms. No blanket permissive license is asserted for inherited weights. See the source repository's third-party notices. The foundation SAM 2 checkpoint is downloaded separately from its official source.
