import os
import yaml
import torch


from samE.utils.rollouts import evaluate_tasks


import samE.mvt.config as default_mvt_cfg
import samE.models.samE_agent_tu as samE_agent
import samE.config as default_exp_cfg

from samE.mvt.mvtc_sam_tu import MVTC_Sam
from samE.utils.peract_utils import (
    CAMERAS,
    SCENE_BOUNDS,
    IMAGE_SIZE,
    get_official_peract,
)
from samE.utils.rvt_utils import (
    TensorboardManager,
    completed_eval_tasks,
    _load_complete_policy,
    get_eval_parser,
    RLBENCH_TASKS,
)

import setproctitle


def get_model_size(model):
    param_size = 0
    trainable_param_size = 0
    param_num = 0
    trainable_para_num = 0
    for param in model.parameters():
        param_num += param.nelement()
        param_size += param.nelement() * param.element_size()
        trainable_para_num += param.nelement() if param.requires_grad else 0
        trainable_param_size += param.nelement() * param.element_size() if param.requires_grad else 0

    print(f"{model.__class__.__name__}'s parameter size: {param_size / 1024 / 1024}MB")
    print(
        f"{model.__class__.__name__}'s trainable parameter size: {trainable_param_size / 1024 / 1024}MB"
    )

    print(f"{model.__class__.__name__}'s parameter num: {param_num / 1000 / 1000}M")
    print(f"{model.__class__.__name__}'s trainable parameter num: {trainable_para_num / 1000 / 1000}M")


def load_agent(
    model_path=None,
    peract_official=False,
    peract_model_dir=None,
    exp_cfg_path=None,
    mvt_cfg_path=None,
    eval_log_dir="",
    device=0,
    use_input_place_with_mean=True,
    network_factory=None,
):
    device = f"cuda:{device}"

    if not (peract_official):
        assert model_path is not None

        model_folder = os.path.join(os.path.dirname(model_path))

        exp_cfg = default_exp_cfg.get_cfg_defaults()
        if exp_cfg_path is not None:
            exp_cfg.merge_from_file(exp_cfg_path)
        else:
            exp_cfg.merge_from_file(os.path.join(model_folder, "exp_cfg.yaml"))

        if not use_input_place_with_mean:
            exp_cfg.rvt.place_with_mean = True

        exp_cfg.freeze()
        ACTION_HORIZON = exp_cfg.ah

        if exp_cfg.agent == "our":
            mvt_cfg = default_mvt_cfg.get_cfg_defaults()
            if mvt_cfg_path is not None:
                mvt_cfg.merge_from_file(mvt_cfg_path)
            else:
                mvt_cfg.merge_from_file(os.path.join(model_folder, "mvt_cfg.yaml"))

            mvt_cfg.freeze()

            checkpoint = torch.load(model_path, map_location="cpu")
            options = dict(action_horizon=ACTION_HORIZON, renderer_device=device, **mvt_cfg)
            if network_factory is None:
                samE = MVTC_Sam(**options)
            else:
                samE = network_factory(checkpoint, **options)
            get_model_size(samE)
            agent = samE_agent.samEAgent(
                network=samE.to(device),
                action_horizon=ACTION_HORIZON,
                image_resolution=[IMAGE_SIZE, IMAGE_SIZE],
                add_lang=mvt_cfg.add_lang,
                scene_bounds=SCENE_BOUNDS,
                cameras=CAMERAS,
                log_dir=f"{eval_log_dir}/eval_run",
                **exp_cfg.peract,
                **exp_cfg.rvt,
            )
        else:
            raise NotImplementedError

        agent.build(training=False, device=device)
        _load_complete_policy(samE, checkpoint.get("model_state", checkpoint))
        agent.library_sha256 = (checkpoint.get("library") or {}).get("sha256")
        agent.eval()

    elif peract_official:
        try:
            model_folder = os.path.join(os.path.abspath(peract_model_dir), "..", "..")
            train_cfg_path = os.path.join(model_folder, "config.yaml")
            agent = get_official_peract(train_cfg_path, False, device, bs=1)
        except FileNotFoundError:
            train_cfg_path = os.path.join(
                os.path.dirname(default_exp_cfg.__file__), "..", "configs", "peract_official_config.yaml"
            )
            if not os.path.isfile(train_cfg_path):
                raise FileNotFoundError(
                    "PerAct needs config.yaml in the experiment directory or configs/peract_official_config.yaml"
                )
            agent = get_official_peract(train_cfg_path, False, device, bs=1)
        agent.load_weights(peract_model_dir)
        agent.eval()

    return agent


@torch.no_grad()
def eval(
    agent,
    tasks,
    eval_datafolder,
    start_episode=0,
    eval_episodes=25,
    episode_length=25,
    replay_ground_truth=False,
    device=0,
    headless=False,
    logging=True,
    log_dir=None,
    verbose=True,
    save_video=False,
    record_enabled=False,
    on_episode=None,
):
    return evaluate_tasks(
        agent,
        tasks,
        eval_datafolder,
        cameras=CAMERAS,
        uses_clip=isinstance(agent, samE_agent.samEAgent),
        start_episode=start_episode,
        eval_episodes=eval_episodes,
        episode_length=episode_length,
        replay_ground_truth=replay_ground_truth,
        device=device,
        headless=headless,
        logging=logging,
        log_dir=log_dir,
        verbose=verbose,
        save_video=save_video,
        record_enabled=record_enabled,
        on_episode=on_episode,
    )


def get_model_index(filename):
    """Return the numeric checkpoint index from its filename, or None if it has no index."""
    if len(filename) >= 9 and filename[-4:] == ".pth":
        try:
            index = int(filename[:-4].split("_")[-1])
        except ValueError:
            index = None
    else:
        index = None
    return index


def _eval(args):

    model_paths = []
    if not (args.peract_official):
        assert args.model_name is not None
        model_paths.append(os.path.join(args.model_folder, args.model_name))
    else:
        model_paths.append(None)

    tb = TensorboardManager(args.eval_log_dir)
    for model_path in model_paths:
        tasks_to_eval = list(RLBENCH_TASKS if args.tasks == ["all"] else args.tasks)

        if args.peract_official:
            model_idx = 0
        else:
            model_idx = get_model_index(model_path)
            if model_idx is None:
                model_idx = 0

        if args.skip:
            completed = completed_eval_tasks(args.eval_log_dir, model_idx)
            tasks_to_eval = [task for task in tasks_to_eval if task not in completed]

            if len(tasks_to_eval) == 0:
                print(f"Skipping model_idx={model_idx} for args.tasks={args.tasks}")
                continue

        if not (args.peract_official):
            agent = load_agent(
                model_path=model_path,
                exp_cfg_path=args.exp_cfg_path,
                mvt_cfg_path=args.mvt_cfg_path,
                eval_log_dir=args.eval_log_dir,
                device=args.device,
                use_input_place_with_mean=args.use_input_place_with_mean,
            )

            agent_eval_log_dir = os.path.join(
                args.eval_log_dir, os.path.basename(model_path).split(".")[0]
            )
        else:
            agent = load_agent(
                peract_official=args.peract_official,
                peract_model_dir=args.peract_model_dir,
                device=args.device,
                use_input_place_with_mean=args.use_input_place_with_mean,
            )
            agent_eval_log_dir = os.path.join(args.eval_log_dir, "final")

        os.makedirs(agent_eval_log_dir, exist_ok=True)
        scores = eval(
            agent=agent,
            tasks=tasks_to_eval,
            eval_datafolder=args.eval_datafolder,
            start_episode=args.start_episode,
            eval_episodes=args.eval_episodes,
            episode_length=args.episode_length,
            replay_ground_truth=args.ground_truth,
            device=args.device,
            headless=args.headless,
            logging=True,
            log_dir=agent_eval_log_dir,
            verbose=True,
            save_video=args.save_video,
            record_enabled=False,
        )
        if len(scores) != len(tasks_to_eval):
            raise RuntimeError("Expected one score per evaluated task.")
        task_scores = dict(zip(tasks_to_eval, scores))
        print(f"Mean success: {sum(scores) / len(scores):.2f}%")
        tb.update("eval", model_idx, task_scores)
        tb.writer.flush()

    tb.close()


if __name__ == "__main__":
    setproctitle.setproctitle("fsail")
    parser = get_eval_parser()

    args = parser.parse_args()
    if args.peract_official and not args.peract_model_dir:
        parser.error("--peract_official requires --peract_model_dir")
    if not args.peract_official and not (args.model_folder and args.model_name):
        parser.error("Specify --model-folder and --model-name")
    torch.cuda.set_per_process_memory_fraction(0.6, args.device)

    if args.log_name is None:
        args.log_name = "none"

    if not (args.peract_official):
        args.eval_log_dir = os.path.join(args.model_folder, "eval", args.log_name)
    else:
        args.eval_log_dir = os.path.join(args.peract_model_dir, "eval", args.log_name)

    os.makedirs(args.eval_log_dir, exist_ok=True)

    with open(os.path.join(args.eval_log_dir, "eval_config.yaml"), "w") as fp:
        yaml.dump(args.__dict__, fp)

    _eval(args)
