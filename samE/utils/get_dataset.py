import os
from samE.utils.replay_paths import replay_folder, replay_source
import torch
from samE.utils.clip_weights import load_rn50

from samE.utils.dataset import create_replay, fill_replay, fill_replay_sequence, create_replay_sequence
from samE.utils.peract_utils import (
    CAMERAS,
    SCENE_BOUNDS,
    EPISODE_FOLDER,
    VARIATION_DESCRIPTIONS_PKL,
    DEMO_AUGMENTATION_EVERY_N,
    ROTATION_RESOLUTION,
    VOXEL_SIZES,
)
from yarr.replay_buffer.wrappers.pytorch_replay_buffer import PyTorchReplayBuffer


def _cache(root, task, refresh, episodes, count, if_chunk, horizon=None):
    source = replay_source(
        episodes, count, cameras=CAMERAS, chunked=if_chunk, horizon=horizon,
        bounds=SCENE_BOUNDS, voxel_sizes=VOXEL_SIZES, rotation_resolution=ROTATION_RESOLUTION,
        augmentation_stride=DEMO_AUGMENTATION_EVERY_N,
    )
    return replay_folder(root, task, refresh, source=source)


def get_dataset(
    tasks,
    BATCH_SIZE_TRAIN,
    BATCH_SIZE_TEST,
    TRAIN_REPLAY_STORAGE_DIR,
    TEST_REPLAY_STORAGE_DIR,
    DATA_FOLDER,
    NUM_TRAIN,
    NUM_VAL,
    refresh_replay,
    device,
    num_workers,
    only_train,
    sample_distribution_mode="transition_uniform",
    if_chunk=False,
):

    train_replay_buffer = create_replay(
        batch_size=BATCH_SIZE_TRAIN,
        timesteps=1,
        disk_saving=True,
        cameras=CAMERAS,
        voxel_sizes=VOXEL_SIZES,
        if_chunk=if_chunk,
    )
    if not only_train:
        test_replay_buffer = create_replay(
            batch_size=BATCH_SIZE_TEST,
            timesteps=1,
            disk_saving=True,
            cameras=CAMERAS,
            voxel_sizes=VOXEL_SIZES,
            if_chunk=if_chunk,
        )

    clip_model = None

    for task in tasks:
        EPISODES_FOLDER_TRAIN = f"train/{task}/all_variations/episodes"
        EPISODES_FOLDER_VAL = f"val/{task}/all_variations/episodes"
        data_path_train = os.path.join(DATA_FOLDER, EPISODES_FOLDER_TRAIN)
        data_path_val = os.path.join(DATA_FOLDER, EPISODES_FOLDER_VAL)

        with _cache(
            TRAIN_REPLAY_STORAGE_DIR, task, refresh_replay, data_path_train, NUM_TRAIN, if_chunk
        ) as folder:
            if clip_model is None and not os.path.exists(folder):
                clip_model, _ = load_rn50(device="cpu")
                clip_model = clip_model.to(device).eval()
            fill_replay(
                replay=train_replay_buffer,
                task=task,
                task_replay_storage_folder=folder,
                start_idx=0,
                num_demos=NUM_TRAIN,
                demo_augmentation=True,
                demo_augmentation_every_n=DEMO_AUGMENTATION_EVERY_N,
                cameras=CAMERAS,
                rlbench_scene_bounds=SCENE_BOUNDS,
                voxel_sizes=VOXEL_SIZES,
                rotation_resolution=ROTATION_RESOLUTION,
                crop_augmentation=False,
                data_path=data_path_train,
                episode_folder=EPISODE_FOLDER,
                variation_desriptions_pkl=VARIATION_DESCRIPTIONS_PKL,
                clip_model=clip_model,
                device=device,
            )

        if not only_train:
            with _cache(
                TEST_REPLAY_STORAGE_DIR, task, refresh_replay, data_path_val, NUM_VAL, if_chunk
            ) as folder:
                if clip_model is None and not os.path.exists(folder):
                    clip_model, _ = load_rn50(device="cpu")
                    clip_model = clip_model.to(device).eval()
                fill_replay(
                    replay=test_replay_buffer,
                    task=task,
                    task_replay_storage_folder=folder,
                    start_idx=0,
                    num_demos=NUM_VAL,
                    demo_augmentation=True,
                    demo_augmentation_every_n=DEMO_AUGMENTATION_EVERY_N,
                    cameras=CAMERAS,
                    rlbench_scene_bounds=SCENE_BOUNDS,
                    voxel_sizes=VOXEL_SIZES,
                    rotation_resolution=ROTATION_RESOLUTION,
                    crop_augmentation=False,
                    data_path=data_path_val,
                    episode_folder=EPISODE_FOLDER,
                    variation_desriptions_pkl=VARIATION_DESCRIPTIONS_PKL,
                    clip_model=clip_model,
                    device=device,
                )

    del clip_model
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()

    train_wrapped_replay = PyTorchReplayBuffer(
        train_replay_buffer,
        sample_mode="random",
        num_workers=num_workers,
        sample_distribution_mode=sample_distribution_mode,
    )
    train_dataset = train_wrapped_replay.dataset()

    if only_train:
        test_dataset = None
    else:
        test_wrapped_replay = PyTorchReplayBuffer(
            test_replay_buffer,
            sample_mode="enumerate",
            num_workers=num_workers,
        )
        test_dataset = test_wrapped_replay.dataset()
    return train_dataset, test_dataset


def get_dataset_sequence(
    tasks,
    BATCH_SIZE_TRAIN,
    BATCH_SIZE_TEST,
    TRAIN_REPLAY_STORAGE_DIR,
    TEST_REPLAY_STORAGE_DIR,
    DATA_FOLDER,
    NUM_TRAIN,
    NUM_VAL,
    refresh_replay,
    device,
    num_workers,
    only_train,
    sample_distribution_mode="transition_uniform",
    if_chunk=False,
    horizon=3,
):

    train_replay_buffer = create_replay_sequence(
        batch_size=BATCH_SIZE_TRAIN,
        timesteps=1,
        disk_saving=True,
        cameras=CAMERAS,
        voxel_sizes=VOXEL_SIZES,
        if_chunk=if_chunk,
        horizon=horizon,
    )
    if not only_train:
        test_replay_buffer = create_replay_sequence(
            batch_size=BATCH_SIZE_TEST,
            timesteps=1,
            disk_saving=True,
            cameras=CAMERAS,
            voxel_sizes=VOXEL_SIZES,
            if_chunk=if_chunk,
            horizon=horizon,
        )

    clip_model = None

    for task in tasks:
        EPISODES_FOLDER_TRAIN = f"train/{task}/all_variations/episodes"
        EPISODES_FOLDER_VAL = f"val/{task}/all_variations/episodes"
        data_path_train = os.path.join(DATA_FOLDER, EPISODES_FOLDER_TRAIN)
        data_path_val = os.path.join(DATA_FOLDER, EPISODES_FOLDER_VAL)

        with _cache(
            TRAIN_REPLAY_STORAGE_DIR, task, refresh_replay, data_path_train, NUM_TRAIN, if_chunk, horizon
        ) as folder:
            if clip_model is None and not os.path.exists(folder):
                clip_model, _ = load_rn50(device="cpu")
                clip_model = clip_model.to(device).eval()
            fill_replay_sequence(
                replay=train_replay_buffer,
                task=task,
                task_replay_storage_folder=folder,
                start_idx=0,
                num_demos=NUM_TRAIN,
                demo_augmentation=True,
                demo_augmentation_every_n=DEMO_AUGMENTATION_EVERY_N,
                cameras=CAMERAS,
                rlbench_scene_bounds=SCENE_BOUNDS,
                voxel_sizes=VOXEL_SIZES,
                rotation_resolution=ROTATION_RESOLUTION,
                crop_augmentation=False,
                data_path=data_path_train,
                episode_folder=EPISODE_FOLDER,
                variation_desriptions_pkl=VARIATION_DESCRIPTIONS_PKL,
                clip_model=clip_model,
                device=device,
            )

        if not only_train:
            with _cache(
                TEST_REPLAY_STORAGE_DIR, task, refresh_replay, data_path_val, NUM_VAL, if_chunk, horizon
            ) as folder:
                if clip_model is None and not os.path.exists(folder):
                    clip_model, _ = load_rn50(device="cpu")
                    clip_model = clip_model.to(device).eval()
                fill_replay_sequence(
                    replay=test_replay_buffer,
                    task=task,
                    task_replay_storage_folder=folder,
                    start_idx=0,
                    num_demos=NUM_VAL,
                    demo_augmentation=True,
                    demo_augmentation_every_n=DEMO_AUGMENTATION_EVERY_N,
                    cameras=CAMERAS,
                    rlbench_scene_bounds=SCENE_BOUNDS,
                    voxel_sizes=VOXEL_SIZES,
                    rotation_resolution=ROTATION_RESOLUTION,
                    crop_augmentation=False,
                    data_path=data_path_val,
                    episode_folder=EPISODE_FOLDER,
                    variation_desriptions_pkl=VARIATION_DESCRIPTIONS_PKL,
                    clip_model=clip_model,
                    device=device,
                )

    del clip_model
    if torch.device(device).type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.empty_cache()
    train_wrapped_replay = PyTorchReplayBuffer(
        train_replay_buffer,
        sample_mode="random",
        num_workers=num_workers,
        sample_distribution_mode=sample_distribution_mode,
    )
    train_dataset = train_wrapped_replay.dataset()

    if only_train:
        test_dataset = None
    else:
        test_wrapped_replay = PyTorchReplayBuffer(
            test_replay_buffer,
            sample_mode="enumerate",
            num_workers=num_workers,
        )
        test_dataset = test_wrapped_replay.dataset()
    return train_dataset, test_dataset
