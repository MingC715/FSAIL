from pathlib import Path

from omegaconf import OmegaConf

from samE.models.peract_official import create_agent_our
from peract_colab.arm.utils import stack_on_channel

CAMERAS = ["front", "left_shoulder", "right_shoulder", "wrist"]
SCENE_BOUNDS = [
    -0.3,
    -0.5,
    0.6,
    0.7,
    0.5,
    1.6,
]  # Bounds are ordered as xmin, ymin, zmin, xmax, ymax, zmax.
IMAGE_SIZE = 128
VOXEL_SIZES = [100]
LOW_DIM_SIZE = 4  # Gripper state, finger-joint positions and episode time.

DATA_FOLDER = "data"
EPISODE_FOLDER = "episode%d"
VARIATION_DESCRIPTIONS_PKL = "variation_descriptions.pkl"
DEMO_AUGMENTATION_EVERY_N = 10
ROTATION_RESOLUTION = 5  # Degrees per rotation bin.
NUM_LATENTS = 512


def _norm_rgb(x):
    return (x.float() / 255.0) * 2.0 - 1.0


def _preprocess_inputs(replay_sample, cameras):
    obs, pcds = [], []
    for n in cameras:
        rgb = stack_on_channel(replay_sample["%s_rgb" % n])
        pcd = stack_on_channel(replay_sample["%s_point_cloud" % n])

        rgb = _norm_rgb(rgb)

        obs.append([rgb, pcd])
        pcds.append(pcd)
    return obs, pcds


def _preprocess_inputs_ck(act_idx, replay_sample, cameras):
    obs, pcds = [], []
    for n in cameras:
        rgb = stack_on_channel(replay_sample["%s_rgb_ck" % n][:, act_idx : act_idx + 1])
        pcd = stack_on_channel(replay_sample["%s_point_cloud_ck" % n][:, act_idx : act_idx + 1])

        rgb = _norm_rgb(rgb)

        obs.append([rgb, pcd])
        pcds.append(pcd)
    return obs, pcds


def load_peract_for_eval(model_dir, device, config_path=None):
    config = Path(config_path) if config_path else Path(model_dir).resolve().parent.parent / "config.yaml"
    if not config.is_file():
        raise FileNotFoundError(f"PerAct configuration missing at {config}. Pass --exp_cfg_path.")
    agent = get_official_peract(config, False, device, bs=1)
    agent.load_weights(model_dir)
    agent.eval()
    return agent


def get_official_peract(
    cfg_path,
    training,
    device,
    bs,
):
    """Construct a PerAct agent from its configuration."""
    with open(cfg_path, "r") as f:
        cfg = OmegaConf.load(f)

    cfg.replay.batch_size = bs
    agent = create_agent_our(cfg)
    agent.build(training=training, device=device)

    return agent
