import argparse
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

from samE.models.peract_official import PreprocessAgent2


def initial_weights(resume, log_dir, use_sam, sam_checkpoint):
    """A full policy restore takes precedence over image-encoder initialization."""
    last = Path(log_dir) / "model_last.pth"
    policy = resume or (str(last) if last.is_file() else None)
    if policy or not use_sam:
        return policy, None
    if not sam_checkpoint:
        raise ValueError("Fresh SAM-E training requires --sam-checkpoint or FSAIL_SAM_CHECKPOINT")
    path = Path(sam_checkpoint).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"SAM ViT-B checkpoint not found: {path}")
    return None, str(path.resolve())


def get_pc_img_feat(obs, pcd, bounds=None):
    """Concatenate the camera point clouds and rescale their RGB features to [0, 1]."""
    bs = obs[0][0].shape[0]
    pc = torch.cat([p.permute(0, 2, 3, 1).reshape(bs, -1, 3) for p in pcd], 1)
    _img_feat = [o[0] for o in obs]
    img_dim = _img_feat[0].shape[1]
    img_feat = torch.cat([p.permute(0, 2, 3, 1).reshape(bs, -1, img_dim) for p in _img_feat], 1)

    img_feat = (img_feat + 1) / 2

    return pc, img_feat


def move_pc_in_bound(pc, img_feat, bounds, no_op=False):
    """Crop each point cloud and its aligned features to the scene bounds."""
    if no_op:
        return pc, img_feat

    x_min, y_min, z_min, x_max, y_max, z_max = bounds
    inv_pnt = (
        (pc[:, :, 0] < x_min)
        | (pc[:, :, 0] > x_max)
        | (pc[:, :, 1] < y_min)
        | (pc[:, :, 1] > y_max)
        | (pc[:, :, 2] < z_min)
        | (pc[:, :, 2] > z_max)
        | torch.isnan(pc[:, :, 0])
        | torch.isnan(pc[:, :, 1])
        | torch.isnan(pc[:, :, 2])
    )

    pc = [pc[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    img_feat = [img_feat[i, ~_inv_pnt] for i, _inv_pnt in enumerate(inv_pnt)]
    return pc, img_feat


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def configure_prompt_trainability(model, *, train_translation=True):
    """Enable the task prompt and the action heads used by this training mode."""
    network = getattr(model, "module", model)
    network.requires_grad_(False)
    network.mvt1.mutimodel_prompt.requires_grad_(True)
    network.mvt1.feat_fc.requires_grad_(True)
    if train_translation:
        network.mvt1.trans_decoder.requires_grad_(True)


def completed_eval_tasks(log_dir, model_index):
    """Return task names with a recorded evaluation scalar for this model step."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator, SCALARS

    events = EventAccumulator(log_dir, size_guidance={SCALARS: 0}, purge_orphaned_data=False)
    events.Reload()
    return {
        tag[len("eval_") :]
        for tag in events.Tags()[SCALARS]
        if tag.startswith("eval_") and any(event.step == model_index for event in events.Scalars(tag))
    }


class TensorboardManager:
    def __init__(self, path):
        self.writer = SummaryWriter(path)

    def update(self, split, step, vals):
        for k, v in vals.items():
            if "image" in k:
                for i, x in enumerate(v):
                    self.writer.add_image(f"{split}_{step}", x, i)
            elif "hist" in k:
                if isinstance(v, list):
                    self.writer.add_histogram(k, v, step)
                elif isinstance(v, dict):
                    hist_id = {}
                    for i, idx in enumerate(sorted(v.keys())):
                        self.writer.add_histogram(f"{split}_{k}_{step}", v[idx], i)
                        hist_id[i] = idx
                    self.writer.add_text(f"{split}_{k}_{step}_id", f"{hist_id}")
                else:
                    assert False
            else:
                self.writer.add_scalar("%s_%s" % (split, k), v, step)

    def close(self):
        self.writer.flush()
        self.writer.close()


def short_name(cfg_opts):
    SHORT_FORMS = {
        "peract": "PA",
        "sample_distribution_mode": "SDM",
        "optimizer_type": "OPT",
        "lr_cos_dec": "LCD",
        "num_workers": "NW",
        "True": "T",
        "False": "F",
        "pe_fix": "pf",
        "transform_augmentation_rpy": "tar",
        "lambda_weight_l2": "l2",
        "resume": "RES",
        "inp_pre_pro": "IPP",
        "inp_pre_con": "IPC",
        "cvx_up": "CU",
        "stage_two": "ST",
        "feat_ver": "FV",
        "lamb": "L",
        "img_size": "IS",
        "img_patch_size": "IPS",
        "rlbench": "RLB",
        "move_pc_in_bound": "MPIB",
        "rend": "R",
        "xops": "X",
        "warmup_steps": "WS",
        "epochs": "E",
        "amp": "A",
    }

    if "resume" in cfg_opts:
        cfg_opts = cfg_opts.split(" ")
        res_idx = cfg_opts.index("resume")
        cfg_opts.pop(res_idx + 1)
        cfg_opts = " ".join(cfg_opts)

    cfg_opts = cfg_opts.replace(" ", "_")
    cfg_opts = cfg_opts.replace("/", "_")
    cfg_opts = cfg_opts.replace("[", "")
    cfg_opts = cfg_opts.replace("]", "")
    cfg_opts = cfg_opts.replace("..", "")
    for a, b in SHORT_FORMS.items():
        cfg_opts = cfg_opts.replace(a, b)

    return cfg_opts


def get_num_feat(cfg):
    num_feat = cfg.num_rotation_classes * 3
    num_feat += 4
    return num_feat


def get_eval_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=[
            "put_item_in_drawer",
            "reach_and_drag",
            "turn_tap",
            "slide_block_to_color_target",
            "open_drawer",
            "put_money_in_safe",
            "push_buttons",
            "close_jar",
            "place_wine_at_rack_location",
            "sweep_to_dustpan_of_size",
            "close_box",
        ],
    )
    parser.add_argument("--model-folder", type=str, default=None)
    parser.add_argument("--eval-datafolder", type=str, default="./data/val/")
    parser.add_argument(
        "--start-episode",
        type=int,
        default=0,
        help="start to evaluate from which episode",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=10,
        help="how many episodes to be evaluated for each task",
    )
    parser.add_argument(
        "--episode-length",
        type=int,
        default=25,
        help="maximum control steps allowed for each episode",
    )
    display = parser.add_mutually_exclusive_group()
    display.add_argument("--headless", action="store_true", default=True)
    display.add_argument("--show-gui", dest="headless", action="store_false")
    parser.add_argument("--ground-truth", action="store_true", default=False)
    parser.add_argument("--exp_cfg_path", type=str, default=None)
    parser.add_argument("--mvt_cfg_path", type=str, default=None)
    parser.add_argument("--peract_official", action="store_true")
    parser.add_argument(
        "--peract_model_dir",
        type=str,
        default=None,
        help="Local PerAct weights directory when using --peract_official.",
    )
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--log-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    frame = parser.add_mutually_exclusive_group()
    frame.add_argument(
        "--use-input-place-with-mean",
        action="store_true",
        default=True,
        help="Use the point-cloud frame specified by the training configuration.",
    )
    frame.add_argument(
        "--force-place-with-mean",
        dest="use_input_place_with_mean",
        action="store_false",
        help="Center the point cloud on its observed mean.",
    )
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--skip", action="store_true")

    return parser


RLBENCH_TASKS = [
    "put_item_in_drawer",
    "reach_and_drag",
    "turn_tap",
    "slide_block_to_color_target",
    "open_drawer",
    "put_groceries_in_cupboard",
    "place_shape_in_shape_sorter",
    "put_money_in_safe",
    "push_buttons",
    "close_jar",
    "stack_blocks",
    "place_cups",
    "place_wine_at_rack_location",
    "light_bulb_in",
    "sweep_to_dustpan_of_size",
    "insert_onto_square_peg",
    "meat_off_grill",
    "stack_cups",
]


def _load_complete_policy(model, state):
    if state and all(key.startswith("module.") for key in state):
        consume_prefix_in_state_dict_if_present(state, "module.")
    expected = model.state_dict()
    if state.keys() != expected.keys() and hasattr(model, "mvt1"):
        if {f"mvt1.{key}" for key in state} == expected.keys():
            model = model.mvt1
            expected = model.state_dict()
    missing = expected.keys() - state.keys()
    unexpected = state.keys() - expected.keys()
    if missing or unexpected:
        raise RuntimeError(
            f"Incomplete policy for resume: {len(missing)} missing keys {sorted(missing)[:5]}, "
            f"{len(unexpected)} unexpected keys {sorted(unexpected)[:5]}"
        )
    for key, target in expected.items():
        if torch.is_tensor(target) and (
            not torch.is_tensor(state[key]) or state[key].shape != target.shape
        ):
            raise RuntimeError(f"Checkpoint tensor does not match model shape for {key}")
    model.load_state_dict(state, strict=True)


def load_agent(agent_path, agent=None, only_epoch=False, *, strict_model=False):
    if isinstance(agent, PreprocessAgent2):
        assert not only_epoch
        agent._pose_agent.load_weights(agent_path)
        return 0

    checkpoint = torch.load(agent_path, map_location="cpu")
    epoch = checkpoint["epoch"]

    if not only_epoch:
        if hasattr(agent, "_q"):
            model = agent._q
        elif hasattr(agent, "_network"):
            model = agent._network
        optimizer = agent._optimizer
        lr_sched = agent._lr_sched

        if isinstance(model, DDP):
            model = model.module
        if strict_model:
            _load_complete_policy(model, checkpoint["model_state"])
        else:
            try:
                model.load_state_dict(checkpoint["model_state"])
            except RuntimeError:
                try:
                    print("Trying checkpoint weights in mvt1.")
                    model.mvt1.load_state_dict(checkpoint["model_state"])
                except RuntimeError:
                    print("Loading matching policy weights with strict=False.")
                    model.load_state_dict(checkpoint["model_state"], strict=False)

        graph = getattr(getattr(model, "mvt1", None), "task_prompt", None)
        if isinstance(graph, dict) and checkpoint.get("graph"):
            graph.update(checkpoint["graph"])

        if "optimizer_state" in checkpoint:
            optimizer.load_state_dict(checkpoint["optimizer_state"])

        else:
            print("Checkpoint has no optimizer state. Keeping the current optimizer.")

        if "lr_sched_state" in checkpoint:
            lr_sched.load_state_dict(checkpoint["lr_sched_state"])
        else:
            print("Checkpoint has no learning-rate scheduler state. Keeping the current scheduler.")

    return epoch


def load_agent_model(agent_path, agent=None, only_epoch=False):
    if isinstance(agent, PreprocessAgent2):
        assert not only_epoch
        agent._pose_agent.load_weights(agent_path)
        return 0

    checkpoint = torch.load(agent_path, map_location="cpu")
    epoch = checkpoint["epoch"]

    if not only_epoch:
        if hasattr(agent, "_q"):
            model = agent._q
        elif hasattr(agent, "_network"):
            model = agent._network

        if isinstance(model, DDP):
            model = model.module
        try:
            model.load_state_dict(checkpoint["model_state"])
        except RuntimeError:
            try:
                print("Trying checkpoint weights in mvt1.")
                model.mvt1.load_state_dict(checkpoint["model_state"])
            except RuntimeError:
                print("Loading matching policy weights with strict=False.")
                model.load_state_dict(checkpoint["model_state"], strict=False)

    return epoch
