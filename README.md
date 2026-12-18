<div align="center">

# Few-Shot Vision-Language Action-Incremental Learning (FSAIL)

Mingchen Song<sup>1,2,3</sup>, Xiang Deng<sup>1,5</sup>, Guoqiang Zhong<sup>3</sup>, Qi Lv<sup>1</sup>, Jia Wan<sup>1</sup>, Yinchuan Li<sup>4</sup>, Dongmei Jiang<sup>2</sup>, Weili Guan<sup>1,5</sup><br>
<sup>1</sup> Harbin Institute of Technology (Shenzhen) &nbsp; <sup>2</sup> Peng Cheng Laboratory<br>
<sup>3</sup> Ocean University of China &nbsp; <sup>4</sup> Noah’s Ark Lab, Huawei Technologies Co., Ltd.<br>
<sup>5</sup> Shenzhen Loop Area Institute

<a href="#environment">Installation</a> &nbsp;·&nbsp;
<a href="#rlbench-data">RLBench</a> &nbsp;·&nbsp;
<a href="#training-guide">Training</a> &nbsp;·&nbsp;
<a href="#evaluation-guide">Evaluation</a> &nbsp;·&nbsp;
<a href="#libero-data">LIBERO</a> &nbsp;·&nbsp;
<a href="#manuscript-citation">BibTeX</a>

</div>

## 📖 Introduction

**Few-Shot Vision-Language Action-Incremental Learning (FSAIL)** asks how a robot can learn new manipulation tasks from a few demonstrations while retaining earlier skills. For example, after learning to close a box, a robot should still be able to reach a target and perform its original tasks.

**TOPIC** extends a shared SAM-E policy with a library of task-specific prompts and action heads. Each new task adds an entry to the library. At test time, the observation and instruction determine which prompt to use.

[![TOPIC architecture. A shared vision-language policy processes observations and instructions. Each task contributes a prompt and an action head to a task library.](docs/images/topic-framework.png)](docs/images/topic-framework.png)

### How TOPIC works

**Task-Specific Prompts (TSP)** precede the language and visual tokens in joint attention. The policy averages the refined prompt tokens and adds the resulting vector to each visual token before predicting actions (Eqs. 2–6).

The **Continuous Evolution Strategy (CES)** uses cosine similarities between refined prompt representations to weight earlier task heads. The [CES update](topic/ces.py) combines their weighted mean with the new task head and the base head (Eqs. 8–10). The [task library](topic/task_library.py) keeps each task's learned prompt, refined representation and individual head.

**Prompt selection** uses the observation and instruction at inference time. The [router](topic/r2_model.py) pools and normalizes language and visual features separately, combines them into a query and selects the refined prompt representation with the highest cosine similarity. The corresponding learned prompt enters joint attention. All tasks in the current incremental session share one CES-updated action head (Eq. 11).

### What you can run

| Benchmark | Supported workflow | Start here |
| --- | --- | --- |
| RLBench | Train a SAM-E base policy, add tasks with TOPIC and evaluate each session | [RLBench workflow](#rlbench-data) |
| LIBERO-Spatial and LIBERO-Object | Build and validate demonstration splits for each suite | [LIBERO tools](#libero-data) |

<a name="environment"></a>

## ⚙️ Environment setup

Run the commands in Bash from the repository root on Linux x86-64. The installer uses Python 3.8.13, PyTorch 2.0.1 with CUDA 11.7, PyTorch3D 0.7.7 and CoppeliaSim 4.1.0. See the [dependency versions and notices](third_party/README.md) for the upstream sources.

### Prerequisites

Install Conda, Python 3, Git, curl, a C/C++ build toolchain, GLX/OpenGL, Qt/XCB and Xvfb. Run `nvidia-smi` to confirm that the driver detects your GPU. The setup script creates the Conda environment non-interactively. If Conda asks you to review channel terms, do so in an interactive shell before running the installer. You can select another compatible channel with `FSAIL_CONDA_CHANNEL`.

Download **CoppeliaSim V4.1.0** for Ubuntu 20.04 from the [official previous versions page](https://www.coppeliarobotics.com/previousVersions). Choose the edition covered by your license, extract the archive and set `COPPELIASIM_ROOT` to the directory containing `libcoppeliaSim.so`.

### Install once

Choose a directory outside this repository for `FSAIL_WORK`. It will hold the environment, the pinned SAM-E dependencies and the outputs of your runs. The installer needs a new environment path. If you already have the pinned PyTorch3D package, set `FSAIL_PYTORCH3D_PACKAGE` to its absolute path before installation. Keep the data, pretrained weights and run outputs outside the checkout.

```bash
export FSAIL_WORK=/path/to/fsail-work
export COPPELIASIM_ROOT=/path/to/extracted/CoppeliaSim
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT" QT_QPA_PLATFORM=xcb
mkdir -p "$FSAIL_WORK"

git clone --filter=blob:none --no-checkout https://github.com/pipixiaqishi1/SAM-E.git "$FSAIL_WORK/SAM-E"
git -C "$FSAIL_WORK/SAM-E" sparse-checkout init --cone
git -C "$FSAIL_WORK/SAM-E" sparse-checkout set samE/libs/PyRep samE/libs/RLBench samE/libs/YARR samE/libs/peract samE/libs/peract_colab
git -C "$FSAIL_WORK/SAM-E" checkout 1b1048470564dab4d436821ece869cc1bf63cf95

bash scripts/setup_linux.sh "$FSAIL_WORK/env" "$FSAIL_WORK/SAM-E"
```

The [installer](scripts/setup_linux.sh) verifies the SAM-E sources and scenes, then [installs the robotics packages](scripts/install_robotics.sh). Keep `$FSAIL_WORK/SAM-E` in place because PyRep and RLBench load code directly from this checkout.

<a name="activate"></a>

### Activate the environment

The installer puts a writable copy of CoppeliaSim in the conda environment. In each new shell, set `FSAIL_WORK` to the same directory, return to the repository root and run the following block.

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "$FSAIL_WORK/env"
export COPPELIASIM_ROOT="$CONDA_PREFIX/share/fsail/CoppeliaSim"
export LD_LIBRARY_PATH="$COPPELIASIM_ROOT${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export QT_QPA_PLATFORM_PLUGIN_PATH="$COPPELIASIM_ROOT" QT_QPA_PLATFORM=xcb
export FSAIL_ROBOTICS_LIBS="$FSAIL_WORK/SAM-E/samE/libs"
export PYTHONPATH="$PWD:$PWD/topic${PYTHONPATH:+:$PYTHONPATH}"
```

The [CLIP loader](samE/utils/clip_weights.py) downloads RN50 on first use. For offline replay preparation and evaluation, set `FSAIL_CLIP_RN50` to the absolute path of your local RN50 file.

### Pretrained image encoder

For a new Base10 policy, download Meta's [Segment Anything ViT-B weights](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth) from the [official model list](https://github.com/facebookresearch/segment-anything#model-checkpoints). Store the file outside the repository.

```bash
mkdir -p "$FSAIL_WORK/weights"
export FSAIL_SAM_CHECKPOINT="$FSAIL_WORK/weights/sam_vit_b_01ec64.pth"
curl -fL --retry 3 https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth \
  -o "$FSAIL_SAM_CHECKPOINT"
echo "ec2df62732614e57411cdcf32a23ffdf28910380d03139ee0f4fcbe91eb8c912  $FSAIL_SAM_CHECKPOINT" | sha256sum -c -
```

If the file is already available locally, set `FSAIL_SAM_CHECKPOINT` to its path or pass it with `--sam-checkpoint`. The loader adapts the positional grids to the policy's image resolution before attaching LoRA. Resuming a complete policy restores its encoder directly.

### Check the installation

Check the active environment, the pinned robotics files and the PyTorch3D extension before preparing data.

```bash
python -m pip check
python scripts/check_runtime_sources.py "$FSAIL_ROBOTICS_LIBS"
python - <<'PY'
import torch
import pytorch3d._C

print("PyTorch", torch.__version__, "CUDA build", torch.version.cuda)
print("GPU available", torch.cuda.is_available())
PY
```

On a GPU machine, expect PyTorch `2.0.1+cu117`, CUDA build `11.7` and `GPU available True`. If the last line reports `False`, check the active Conda environment and `CUDA_VISIBLE_DEVICES`.

Run the unit tests to check the task library, prompt selection, CES, session order and evaluation metrics.

```bash
python -m unittest discover -s tests -v
```

On a headless machine, use this command to start Xvfb and import the simulator bindings. It prints the temporary display number.

```bash
python scripts/with_display.py python -c 'import os, pyrep, rlbench; print(os.environ["DISPLAY"])'
```

<a name="rlbench-data"></a>

## 🗃️ RLBench data and protocol

### Task sequence

The default sequence starts with ten base tasks (Base10). Each later session adds one task. In the 1-shot and 5-shot settings, the shot count refers to the demonstrations available for each **new** task.

| Session | Task introduced | Tasks evaluated |
| --- | --- | --- |
| S0 | [Base10](protocol/rlbench.json) | 10 |
| S1 | Reach Target | 11 |
| S2 | Close Box | 12 |
| S3 | Open Window | 13 |
| S4 | Turn Oven On | 14 |
| S5 | Slide Cabinet Open | 15 |

For example, at S2 the evaluator tests Close Box, Reach Target and all ten base tasks. Open Window enters the evaluation at S3. The [protocol](protocol/rlbench.json) lists the task identifiers, alternative task orders and camera views.

### Prepare the demonstrations

- **Base10.** Download the train and test splits for the ten tasks listed in the [default protocol](protocol/rlbench.json) from [PerAct](https://github.com/peract/peract#download). The [SAM-E data instructions](https://github.com/pipixiaqishi1/SAM-E/blob/1b1048470564dab4d436821ece869cc1bf63cf95/README.md) use the same dataset.
- **Incremental tasks.** The five tasks introduced in S1–S5 fall outside the [standard PerAct task list](https://github.com/peract/peract#data-generation). Use existing RLBench demonstrations for these tasks or [generate both splits](#generate-incremental-data) with the pinned simulator and task definitions.

Number episodes from zero within each split.

| Task group | Tasks | Training episodes per task |
| --- | --- | --- |
| Base10 | 10 | 100 |
| Incremental | 5 | 1 or 5 |

The checker covers both shot settings. Prepare `episode0` through `episode4` for each new task. The 1-shot run uses `episode0`, and the 5-shot run uses all five. Both use the same test episodes.

Set `BASE_DATA` and `INCREMENTAL_DATA` to the directories that contain `train/` and `test/`. If all 15 tasks share one directory tree, set both variables to the same root.

```bash
export BASE_DATA=/path/to/rlbench-base
export INCREMENTAL_DATA=/path/to/rlbench-incremental
```

```text
<data-root>/
├── train/
│   └── <task>/all_variations/episodes/
│       ├── episode0/
│       └── ...
└── test/
    └── <task>/all_variations/episodes/
        ├── episode0/
        └── ...
```

For example, look for `$INCREMENTAL_DATA/train/reach_target/all_variations/episodes/episode0/`. Each episode contains `low_dim_obs.pkl`, `variation_descriptions.pkl` and `variation_number.pkl` alongside the camera frames. Use 128 × 128 RGB and depth images from `front`, `left_shoulder`, `right_shoulder` and `wrist`.

<a name="generate-incremental-data"></a>

### Generate the five incremental tasks

Skip this step if you already have both splits. For a new dataset, point `INCREMENTAL_DATA` at an empty directory separate from `BASE_DATA`. Set `TRAIN_DATA_SEED` and `TEST_DATA_SEED` to distinct nonnegative integers in your shell. Use the same generated splits for both shot settings.

Run the [generator](scripts/generate_rlbench.py) from the repository root with the environment active.

```bash
GENERATOR="${FSAIL_ROBOTICS_LIBS:?Activate the environment}/RLBench/tools/dataset_generator.py"
generate_incremental_split() {
  python scripts/with_display.py \
    python -m scripts.generate_rlbench "$GENERATOR" \
    --tasks=reach_target,close_box,open_window,turn_oven_on,slide_cabinet_open \
    --save_path="${INCREMENTAL_DATA:?Set INCREMENTAL_DATA}/$1" \
    --episodes_per_task="$2" --image_size=128,128 --all_variations
}

if [[ "${TRAIN_DATA_SEED:?Set TRAIN_DATA_SEED}" == "${TEST_DATA_SEED:?Set TEST_DATA_SEED}" ]]; then
  echo "Choose distinct seeds for training and testing." >&2
else
  RLBENCH_DATASET_SEED="$TRAIN_DATA_SEED" generate_incremental_split train 5 &&
    RLBENCH_DATASET_SEED="$TEST_DATA_SEED" generate_incremental_split test 25
fi
```

RLBench may retry motion planning, particularly for `slide_cabinet_open`. Check both splits after generation. If a task is incomplete, regenerate that task in a fresh directory with `--tasks` set to its name, then verify the episode sequence before building replay buffers.

### Verify the splits

Run the [data checker](scripts/check_rlbench_data.py) before building replay buffers. It checks the required episode indices, hashes the three metadata files and looks for the first RGB and depth frame from each camera.

```bash
python scripts/check_rlbench_data.py --base-data "$BASE_DATA" \
  --incremental-data "$INCREMENTAL_DATA" --output "$FSAIL_WORK/data.json"
```

In `data.json`, compare `total_available` with `used` for each split. The `identical_train_test_metadata` list should be empty for every task. If it contains hashes, check the matching episodes for accidental reuse across splits.

You can also [prepare replay buffers](topic/prepare_replay_r2.py) in advance and [validate them](topic/finalize_replay_r2.py) before starting a run. Replay caches are tied to the source episodes and preprocessing settings. When switching datasets or using an older cache without source metadata, choose a new `REPLAY` directory or rebuild the affected tasks with `topic/prepare_replay_r2.py --refresh`.

<a name="training-guide"></a>

## 🏋️ Training

### Base policy and task library

Train the [standard SAM-E policy](samE/train.py) on Base10 with LoRA in the SAM image encoder. The next stage freezes the shared SAM-E backbone, including its LoRA adapters, and fits a prompt and action head for each base task. Incremental learning updates only the new prompt and action head. Keep `CFG` set to the same directory throughout.

Choose an empty output directory for each `base-library`, `train` and `evaluate` invocation. These commands stop if the directory contains files. After an interrupted run, use a new output path for that stage and update the corresponding paths in later commands. You can reuse completed earlier stages and matching replay buffers.

Choose a nonnegative integer for `TRAIN_SEED` in your shell. Use the same value to train the base policy, build the task library and run both incremental branches.

```bash
CFG=configs/sam_10task
REPLAY="$FSAIL_WORK/replay"
```

```bash
python -m samE.train \
  --sam-checkpoint "${FSAIL_SAM_CHECKPOINT:?Set FSAIL_SAM_CHECKPOINT}" \
  --seed "${TRAIN_SEED:?Set TRAIN_SEED}" \
  --data-folder "$BASE_DATA" --replay-root "$REPLAY" \
  --exp_cfg_path "$CFG/exp_cfg.yaml" --mvt_cfg_path "$CFG/mvt_cfg.yaml" \
  --log-dir "$FSAIL_WORK/stage1"
```

To start from an existing Base10 policy, set `CFG` and `REPLAY` as above, skip the training command and set `BASE_CKPT` to its path. Build the task library once for both shot settings. Use the merged `base_task_library.pth` containing all ten base tasks in protocol order.

```bash
BASE_CKPT="${BASE_CKPT:-$FSAIL_WORK/stage1/sam_10task/model_last.pth}"
python scripts/rlbench.py base-library --base-checkpoint "$BASE_CKPT" \
  --seed "${TRAIN_SEED:?Set TRAIN_SEED}" \
  --config "$CFG" --data "$BASE_DATA" --replay "$REPLAY" \
  --output "$FSAIL_WORK/base-library"
```

### Incremental learning

Set `STEPS` to a positive integer in your shell. It controls the number of optimizer updates for **each** new task, independent of the demonstration count. A small value is useful for checking the workflow. For a comparison at a fixed training budget, use the same value for both shot settings. Both TOPIC runs start from the same base policy and task library.

```bash
for shot in 1 5; do
  python scripts/rlbench.py train --method topic --shot "$shot" \
    --seed "${TRAIN_SEED:?Set TRAIN_SEED}" \
    --steps "${STEPS:?Set STEPS to a positive integer}" --config "$CFG" \
    --base-checkpoint "$BASE_CKPT" --base-library "$FSAIL_WORK/base-library/base_task_library.pth" \
    --data "$INCREMENTAL_DATA" --replay "$REPLAY" --output "$FSAIL_WORK/core-${shot}shot"
done
```

For the TSP ablation, use `--method tsp`. For the SAM-E baseline, use `--method sam_e` and omit `--base-library`. Use a separate output directory for each method and shot count.

[Training options](scripts/rlbench.py) · [Prompt-based trainer](samE/train_prompt.py) · [Baseline configuration](configs/sam_10task)

<a name="evaluation-guide"></a>

## 🧪 Evaluation

### Evaluate the 1-shot and 5-shot policies

Each incremental training run produces a local `stream.json` that pairs each session with its policy and task library. The [evaluation launcher](scripts/rlbench.py) reads these pairs in order and runs the [RLBench evaluator](topic/eval_r2.py) on held-out episodes for every task seen so far. Both branches use the same test splits.

With a standard Base10 policy, S0 evaluates the shared checkpoint directly. SAM-E continues without prompts throughout the stream. From S1 onward, TOPIC selects prompts from the current task library and uses one CES-updated head for all seen tasks. The launcher reads the method from `stream.json`. The TSP-only ablation (`--method tsp`) uses the head paired with each prompt.

Set `EVAL_SEEDS` to a space-separated list of distinct nonnegative integers. Use the same list for both branches. The [protocol](protocol/rlbench.json) specifies the number of independent evaluations.

```bash
read -r -a eval_seeds <<< "${EVAL_SEEDS:?Set EVAL_SEEDS}"
for shot in 1 5; do
  python scripts/with_display.py python scripts/rlbench.py evaluate \
    --seeds "${eval_seeds[@]}" \
    --stream "$FSAIL_WORK/core-${shot}shot/stream.json" --config "$CFG" \
    --base-test "$BASE_DATA/test" --incremental-test "$INCREMENTAL_DATA/test" \
    --output "$FSAIL_WORK/eval-${shot}shot"
done
```

Keep the run directories in place during evaluation. Each `stream.json` stores absolute paths to the checkpoints and task libraries. When evaluation finishes, read `summary.json` in the corresponding evaluation directory.

For a separate Base10 evaluation, pass the same `--seeds` list to [evaluate_base.py](scripts/evaluate_base.py) and [summarize_base.py](scripts/summarize_base.py).

For the optional `--peract_official` mode in `samE.eval` or `samE.eval_prompt`, pass the original PerAct YAML with `--exp_cfg_path` or keep `config.yaml` two directories above `--peract_model_dir`. SAM-E and TOPIC use only the files in `CFG`.

### Reading the metrics

The evaluator computes each metric separately for each evaluation seed. It reports the mean and, for multiple evaluations, both `sample_sd` (denominator *n* − 1) and `population_sd` (denominator *n*). For the overall score it first averages the session scores within each evaluation.

| Metric | Interpretation |
| --- | --- |
| Session success | Mean success rate across all tasks seen by the end of that session. |
| Average success | Mean of the session success rates, giving each session equal weight. |
| Signed negative backward transfer (NBT) | For each task, subtract each later success rate from its first rate and average the differences. Then average over tasks with at least one later evaluation. |

A positive NBT indicates a decline in success on earlier tasks, while a negative value indicates improvement. For Reach Target, the reference is its S1 success rate. The evaluator compares it with the rates at S2 through S5. Slide Cabinet Open first appears at S5, so it counts toward session success but has no later evaluation for NBT. The real-world comparison of skill retention in Figure 9 of the paper is illustrative.

[Metric definitions](topic/summarize_continual.py)

<a name="libero-data"></a>

## 📦 LIBERO split tools

The [Spatial](protocol/libero_spatial.json) and [Object](protocol/libero_object.json) protocols define the task order and shot count. The [split builder](topic/make_libero_fsail_stream.py) keeps the complete first task and samples demonstrations for each later task.

Set `LIBERO_SOURCE` to the directory containing the suite’s ten `*_demo.hdf5` files and choose a local integer for `LIBERO_SEED`. Use a new destination directory and manifest path for each split.

```bash
SUITE=libero_spatial
SPLIT="$FSAIL_WORK/$SUITE"
MANIFEST="$FSAIL_WORK/$SUITE.json"
python topic/make_libero_fsail_stream.py \
  --protocol "protocol/$SUITE.json" \
  --source-root "${LIBERO_SOURCE:?Set LIBERO_SOURCE}" --destination-root "$SPLIT" \
  --seed "${LIBERO_SEED:?Set LIBERO_SEED}" \
  --output-manifest "$MANIFEST"

python topic/validate_libero_fewshot_payload.py \
  --manifest "$MANIFEST" --dataset-root "$SPLIT"
```

For LIBERO-Object, set `SUITE=libero_object` and point `LIBERO_SOURCE` to the matching directory. The [validator](topic/validate_libero_fewshot_payload.py) checks the generated files against the local manifest, including hashes, selected demonstrations and sample totals. The [baseline metric reader](topic/summarize_libero_official.py) handles outputs from the official LIBERO baselines.

## 🗂️ Project structure

```text
samE/          SAM-E policies, base trainers and RLBench data loading
topic/         Task prompts, task libraries, CES, evaluators and LIBERO split tools
scripts/       Installation, replay checks, training orchestration and rollout evaluation
configs/       Experiment and network settings for base and incremental training
protocol/      Task orders, shot counts, evaluation settings and LIBERO suite definitions
third_party/   Pinned dependencies and component license notices
tests/         Tests for task routing, CES, session scheduling and metrics
SHA256SUMS     File hashes for the release
```

## 🙏 Acknowledgements

The RLBench pipeline uses SAM-E, PyRep, PerAct, CLIP and Segment Anything. The LIBERO split tools use its task suites and demonstration format. [SAM-E](https://github.com/pipixiaqishi1/SAM-E) · [RLBench](https://github.com/stepjam/RLBench) · [PerAct](https://github.com/peract/peract) · [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) · [Component notices](third_party/README.md)

<a name="manuscript-citation"></a>

## 📚 Citation

```bibtex
@misc{song_fsail,
  title  = {Few-Shot Vision-Language Action-Incremental Learning},
  author = {Song, Mingchen and Deng, Xiang and Zhong, Guoqiang and Lv, Qi and
            Wan, Jia and Li, Yinchuan and Jiang, Dongmei and Guan, Weili}
}
```
