import os
import time
import tqdm
import random
import yaml
import argparse

from collections import defaultdict
from contextlib import redirect_stdout

import torch
import torch.multiprocessing as mp
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

import samE.config as exp_cfg_mod
import samE.models.samE_agent_tu as samE_agent
import samE.utils.ddp_utils as ddp_utils
import samE.mvt.config as mvt_cfg_mod

from samE.mvt.mvtc_sam_tu import MVTC_Sam
from samE.models.samE_agent_tu import print_loss_log
from samE.utils.get_dataset import get_dataset_sequence
from samE.utils.rvt_utils import (
    configure_prompt_trainability as count_and_unfreeze_param,
    TensorboardManager,
    short_name,
    get_num_feat,
    initial_weights,
    load_agent,
    RLBENCH_TASKS,
)
from samE.utils.peract_utils import (
    CAMERAS,
    SCENE_BOUNDS,
    IMAGE_SIZE,
    DATA_FOLDER,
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


def train(agent, dataset, training_iterations, rank=0):
    agent.train()
    log = defaultdict(list)

    data_iter = iter(dataset)
    iter_command = range(training_iterations)

    for iteration in tqdm.tqdm(iter_command, disable=(rank != 0), position=0, leave=True):
        raw_batch = next(data_iter)
        batch = {k: v.to(agent._device) for k, v in raw_batch.items() if type(v) == torch.Tensor}
        batch["tasks"] = raw_batch["tasks"]
        batch["lang_goal"] = raw_batch["lang_goal"]
        update_args = {
            "step": iteration,
        }
        update_args.update(
            {
                "replay_sample": batch,
                "backprop": True,
                "reset_log": (iteration == 0),
                "eval_log": False,
            }
        )
        return_out, task_prompt = agent.update(**update_args)

        if iteration % 100 == 0 and rank == 0:
            print(return_out["ah_log"])

    if rank == 0:
        log = print_loss_log(agent)
    return log


def save_agent(agent, path, epoch):
    model = agent._network
    optimizer = agent._optimizer
    lr_sched = agent._lr_sched

    if isinstance(model, DDP):
        model_state = model.module.state_dict()
    else:
        model_state = model.state_dict()

    torch.save(
        {
            "epoch": epoch,
            "model_state": model_state,
            "optimizer_state": optimizer.state_dict(),
            "lr_sched_state": lr_sched.state_dict(),
        },
        path,
    )


def get_tasks(exp_cfg):
    parsed_tasks = exp_cfg.tasks.split(",")
    if parsed_tasks[0] == "all":
        tasks = RLBENCH_TASKS
    else:
        tasks = parsed_tasks
    return tasks


def get_logdir(cmd_args, exp_cfg):
    log_dir = os.path.join(cmd_args.log_dir, exp_cfg.exp_id)
    os.makedirs(log_dir, exist_ok=True)
    return log_dir


def dump_log(exp_cfg, mvt_cfg, cmd_args, log_dir):
    with open(f"{log_dir}/exp_cfg.yaml", "w") as yaml_file:
        with redirect_stdout(yaml_file):
            print(exp_cfg.dump())

    with open(f"{log_dir}/mvt_cfg.yaml", "w") as yaml_file:
        with redirect_stdout(yaml_file):
            print(mvt_cfg.dump())

    args = cmd_args.__dict__
    with open(f"{log_dir}/args.yaml", "w") as yaml_file:
        yaml.dump(args, yaml_file)


def experiment(rank, cmd_args, devices, port):
    import numpy as np

    limits = np.iinfo(np.uint32)
    if not limits.min <= cmd_args.seed <= limits.max:
        raise ValueError("--seed is outside the NumPy seed range")
    rank_seed = (cmd_args.seed + rank) & limits.max
    random.seed(rank_seed)
    np.random.seed(rank_seed)
    torch.manual_seed(rank_seed)
    device = devices[rank]
    device = f"cuda:{device}"
    ddp = len(devices) > 1
    ddp_utils.setup(rank, world_size=len(devices), port=port)
    exp_cfg = exp_cfg_mod.get_cfg_defaults()

    if cmd_args.exp_cfg_path != "":
        exp_cfg.merge_from_file(cmd_args.exp_cfg_path)
    if cmd_args.exp_cfg_opts != "":
        exp_cfg.merge_from_list(cmd_args.exp_cfg_opts.split(" "))

    if ddp:
        print(f"Running DDP on rank {rank}.")

    old_exp_cfg_peract_lr = exp_cfg.peract.lr
    old_exp_cfg_exp_id = exp_cfg.exp_id

    exp_cfg.peract.lr *= len(devices) * exp_cfg.bs
    if cmd_args.exp_cfg_opts != "":
        exp_cfg.exp_id += f"_{short_name(cmd_args.exp_cfg_opts)}"
    if cmd_args.mvt_cfg_opts != "":
        exp_cfg.exp_id += f"_{short_name(cmd_args.mvt_cfg_opts)}"

    exp_cfg.freeze()

    BATCH_SIZE_TRAIN = exp_cfg.bs
    NUM_TRAIN = cmd_args.demos
    ACTION_HORIZON = exp_cfg.ah
    # The epoch budget is measured in samples across all GPUs.
    TRAINING_ITERATIONS = cmd_args.steps_per_epoch or int(10000 // (exp_cfg.bs * len(devices) / 16))
    EPOCHS = exp_cfg.epochs
    TRAIN_REPLAY_STORAGE_DIR = os.path.join(cmd_args.replay_root, f"{NUM_TRAIN}shot")
    log_dir = get_logdir(cmd_args, exp_cfg)
    mvt_cfg = mvt_cfg_mod.get_cfg_defaults()
    if cmd_args.mvt_cfg_path != "":
        mvt_cfg.merge_from_file(cmd_args.mvt_cfg_path)
    if cmd_args.mvt_cfg_opts != "":
        mvt_cfg.merge_from_list(cmd_args.mvt_cfg_opts.split(" "))

    mvt_cfg.feat_dim = get_num_feat(exp_cfg.peract)
    mvt_cfg.freeze()

    agent_path, sam_checkpoint = initial_weights(
        exp_cfg.resume, log_dir, mvt_cfg.ifSAM, getattr(cmd_args, "sam_checkpoint", None)
    )
    tasks = get_tasks(exp_cfg)
    print("Training on {} tasks: {}".format(len(tasks), tasks))

    if_chunk = True
    t_start = time.time()
    if ddp and rank != 0:
        dist.barrier()
    train_dataset, _ = get_dataset_sequence(
        tasks,
        BATCH_SIZE_TRAIN,
        None,
        TRAIN_REPLAY_STORAGE_DIR,
        None,
        cmd_args.data_folder,
        NUM_TRAIN,
        None,
        cmd_args.refresh_replay and rank == 0,
        device,
        num_workers=exp_cfg.num_workers,
        only_train=True,
        sample_distribution_mode=exp_cfg.sample_distribution_mode,
        if_chunk=if_chunk,
        horizon=ACTION_HORIZON,
    )
    if ddp and rank == 0:
        dist.barrier()
    t_end = time.time()
    print("Created Dataset. Time Cost: {} minutes".format((t_end - t_start) / 60.0))

    if exp_cfg.agent == "our":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        samE = MVTC_Sam(
            action_horizon=ACTION_HORIZON,
            renderer_device=device,
            sam_checkpoint=sam_checkpoint,
            **mvt_cfg,
        ).to(device)
        if not cmd_args.base_multitask:
            count_and_unfreeze_param(samE)
        get_model_size(samE)
        if ddp:
            samE = DDP(samE, device_ids=[device], find_unused_parameters=True)

        agent = samE_agent.samEAgent(
            network=samE,
            action_horizon=ACTION_HORIZON,
            image_resolution=[IMAGE_SIZE, IMAGE_SIZE],
            add_lang=mvt_cfg.add_lang,
            scene_bounds=SCENE_BOUNDS,
            cameras=CAMERAS,
            log_dir=f"{log_dir}/image_save",
            cos_dec_max_step=EPOCHS * TRAINING_ITERATIONS,
            **exp_cfg.peract,
            **exp_cfg.rvt,
        )
        agent.build(training=True, device=device)

    else:
        assert False, "Incorrect agent"

    start_epoch = 0
    end_epoch = EPOCHS
    if agent_path:
        epoch = load_agent(agent_path, agent, strict_model=True)
        print(f"Resuming policy from {agent_path}, epoch {epoch}")
        start_epoch = epoch + 1

    dist.barrier()

    if rank == 0:
        temp1 = exp_cfg.peract.lr
        temp2 = exp_cfg.exp_id
        exp_cfg.defrost()
        exp_cfg.peract.lr = old_exp_cfg_peract_lr
        exp_cfg.exp_id = old_exp_cfg_exp_id
        dump_log(exp_cfg, mvt_cfg, cmd_args, log_dir)
        exp_cfg.peract.lr = temp1
        exp_cfg.exp_id = temp2
        exp_cfg.freeze()
        tb = TensorboardManager(log_dir)

    print("Start training ...", flush=True)
    for i in range(start_epoch, end_epoch):
        print(f"Rank [{rank}], Epoch [{i}]: Training on train dataset")
        out = train(agent, train_dataset, TRAINING_ITERATIONS, rank)

        if rank == 0:
            tb.update("train", i, out)

        if rank == 0:
            save_agent(agent, f"{log_dir}/model_{i}.pth", i)
            save_agent(agent, f"{log_dir}/model_last.pth", i)

    if rank == 0:
        tb.close()
        print("[Finish]")


if __name__ == "__main__":
    setproctitle.setproctitle("fsail")
    parser = argparse.ArgumentParser()
    parser.set_defaults(entry=lambda cmd_args: parser.print_help())

    parser.add_argument(
        "--base-multitask",
        action="store_true",
        help="Stage 1: retain the backbone constructor's trainable parameters during multitask pretraining",
    )
    parser.add_argument("--data-folder", default=DATA_FOLDER, help="RLBench directory containing train/")
    parser.add_argument(
        "--replay-root", default="replay/base", help="Replay cache, separated by demonstration count"
    )
    parser.add_argument("--demos", type=int, default=100, help="Demonstrations per base task")
    parser.add_argument(
        "--steps-per-epoch", type=int, help="Optional override for a short training check"
    )
    parser.add_argument(
        "--sam-checkpoint",
        default=os.environ.get("FSAIL_SAM_CHECKPOINT"),
        help="Official SAM ViT-B weights for a new base policy",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--refresh_replay", action="store_true", default=False)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--mvt_cfg_path", type=str, default="")
    parser.add_argument("--exp_cfg_path", type=str, default="")

    parser.add_argument("--mvt_cfg_opts", type=str, default="")
    parser.add_argument("--exp_cfg_opts", type=str, default="")

    parser.add_argument("--log-dir", type=str, default="runs")

    cmd_args = parser.parse_args()
    if cmd_args.demos < 1 or (cmd_args.steps_per_epoch is not None and cmd_args.steps_per_epoch < 1):
        parser.error("demonstration and step counts must be positive")
    del cmd_args.entry

    devices = cmd_args.device.split(",")
    devices = [int(x) for x in devices]
    port = (random.randint(0, 3000) % 3000) + 27000

    mp.spawn(experiment, args=(cmd_args, devices, port), nprocs=len(devices), join=True)
