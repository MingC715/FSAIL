# Simulation dependencies and source notices

The installation scripts target Linux x86-64, Python 3.8.13, PyTorch 2.0.1 with CUDA 11.7, PyTorch3D 0.7.7 and CoppeliaSim 4.1.0. The installer retrieves PyTorch3D from the official conda channel using build `py38_cu117_pyt201`. Its SHA-256 is `b8d2fb14dbe5454878e54fd05127ff4dbe8f0492cbd13f0cf83830ffad3e7bc5`. [PyTorch3D conda channel](https://anaconda.org/pytorch3d/pytorch3d)

The upstream SAM-E checkout at commit `1b1048470564dab4d436821ece869cc1bf63cf95` supplies the RLBench 1.2.0, PyRep, YARR, PerAct and PerAct Colab forks. The installer checks the dependency sources, tokenizer assets and benchmark scenes against the [runtime manifest](runtime_files.json). For the RLBench task module and the YARR sequence replay buffer, it also accepts the versions from this pinned checkout. [Pinned SAM-E dependencies](https://github.com/pipixiaqishi1/SAM-E/tree/1b1048470564dab4d436821ece869cc1bf63cf95/samE/libs)

The installer verifies YARR's original requirements and builds its wheel with Hydra 1.0.0 and `opencv-python-headless` 4.10.0.84 for headless simulation. The environment uses OmegaConf 2.1.2. [Fixed YARR source](https://github.com/pipixiaqishi1/SAM-E/tree/1b1048470564dab4d436821ece869cc1bf63cf95/samE/libs/YARR)

Install CoppeliaSim 4.1.0 and follow the simulator and RLBench terms for the distribution you use. The PyRep README describes the required library and Qt environment settings. [PyRep](https://github.com/stepjam/PyRep) · [RLBench](https://github.com/stepjam/RLBench)

CLIP obtains the pretrained RN50 encoder from its upstream distribution on first use, or reads the local file specified by `FSAIL_CLIP_RN50`. The upstream RN50 file has SHA-256 `afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b6762`. The CLIP Python loader and tokenizer are bundled. During installation, the tokenizer vocabulary is copied from the verified PerAct checkout into the temporary CLIP build directory. [OpenAI CLIP](https://github.com/openai/CLIP) · [CLIP license](CLIP/LICENSE)

## Bundled adaptations

The `samE/` modules include code adapted from the pinned SAM-E revision. That revision has no top-level license file. Public redistribution of the adapted SAM-E source requires confirmation of the applicable permission from its rights holders. [Pinned SAM-E source](https://github.com/pipixiaqishi1/SAM-E/tree/1b1048470564dab4d436821ece869cc1bf63cf95)

- The replay loader, augmentation, attention and action-selection helpers in `samE/` include PerAct adaptations. PerAct ships an Apache 2.0 license and separate terms for its ARM components. The external `peract_colab` package supplies the LAMB optimizer. [PerAct license](PerAct-LICENSE) · [Pinned PerAct source and notices](https://github.com/pipixiaqishi1/SAM-E/tree/1b1048470564dab4d436821ece869cc1bf63cf95/samE/libs/peract)
- `samE/mvt/aug_utils.py` and `samE/utils/dataset.py` explicitly credit ARM. Imperial College London's agreement restricts third-party access and transfer of its software, including derivatives. Public redistribution of these portions requires separate written permission under clauses 2 and 3. [ARM agreement](ARM-LICENSE)
- The attention helpers cite lucidrains' Perceiver implementation, and the learning-rate scheduler adapts Ildoo Kim's gradual warmup scheduler. Both upstream projects use the MIT license. [Perceiver license](perceiver-pytorch-LICENSE) · [Warmup scheduler license](pytorch-gradual-warmup-lr-LICENSE)
- The bundled Segment Anything sources adapt the image grid and positional embeddings for SAM-E. [Segment Anything](https://github.com/facebookresearch/segment-anything) · [ViT-B checkpoint](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) · [Bundled license](../samE/mvt/segment_anything/LICENSE)
