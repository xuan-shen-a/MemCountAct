# Attribution and licensing scope

MemCountAct is an extension of SAM2Act+ and its dependencies. It is not an independently implemented replacement for those projects.

- Upstream source: https://github.com/sam2act/sam2act
- Pinned revision: `d7afda530762728dd1e429ab2f049805d97be630`
- The patch preserves existing copyright headers; new files are supplied separately in `overlay/`.
- The pinned upstream root has no tracked top-level LICENSE file, although some source headers refer to the NVIDIA Source Code License. Absence of a top-level file is not a permission grant. This release does not claim that upstream-derived material is MIT licensed, or resolve the scope of upstream's referenced license.
- Copies of the existing PyRep, RLBench, YARR, PerAct, and Point Renderer notices are preserved in `LICENSES/`. Consult those notices and the respective upstream repositories for their terms. This list is not a substitute for examining dependencies installed separately.
- SAM 2, SAM2Act pretrained weights, CLIP, PyTorch3D, and other downloaded dependencies retain their respective authorship and terms. The relevant repositories/model cards govern those assets.
- CoppeliaSim is not included. Download it directly from Coppelia Robotics and follow its applicable terms.

No single blanket license is applied to the entire assembled project. Availability of this research snapshot should not be interpreted as granting rights to all third-party code, models, or simulator assets. Separate model/dataset releases must retain provenance and applicable notices; do not assign an invented permissive license to inherited material.

Upstream methods to acknowledge: SAM2Act/SAM2Act+, RVT/RVT-2, SAM 2, RLBench, PyRep, PerAct, YARR, and Point Renderer. See the linked upstream projects in the main README for papers and citation details.
