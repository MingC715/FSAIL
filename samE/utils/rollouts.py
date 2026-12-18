"""RLBench evaluation shared by the SAM-E policies."""

import csv
from contextlib import ExitStack
from multiprocessing import Value
from pathlib import Path
from statistics import mean

from pyrep.objects.dummy import Dummy
from pyrep.objects.vision_sensor import VisionSensor
from rlbench.action_modes.action_mode import MoveArmThenGripper
from rlbench.action_modes.gripper_action_modes import Discrete
from rlbench.backend import task as rlbench_task
from rlbench.backend.utils import task_file_to_task_class
from yarr.agents.agent import VideoSummary
from yarr.utils.rollout_generator import RolloutGenerator_sequence
from yarr.utils.video_utils import CircleCameraMotion, TaskRecorder

from samE.libs.peract.helpers import utils
from samE.utils.custom_rlbench_env import CustomMultiTaskRLBenchEnv2
from samE.utils.peract_utils import IMAGE_SIZE
from samE.utils.rlbench_planning import EndEffectorPoseViaPlanning2
from samE.utils.rvt_utils import RLBENCH_TASKS


def save_video_summary(summary, output):
    import imageio.v2 as imageio

    frames = summary.value.transpose(0, 2, 3, 1)
    # PerAct appends ten solid-color frames to mark the outcome.
    if len(frames) > 10:
        frames = frames[:-10]
    imageio.mimwrite(output, frames, fps=25, macro_block_size=1)


def create_recorder(env):
    placeholder = Dummy("cam_cinematic_placeholder")
    camera = VisionSensor.create([1280, 720])
    camera.set_pose(placeholder.get_pose())
    camera.set_parent(placeholder)
    motion = CircleCameraMotion(camera, Dummy("cam_cinematic_base"), 0)
    recorder = TaskRecorder(env, motion, fps=30)
    env.env._action_mode.arm_action_mode.set_callable_each_step(recorder.take_snap)
    return recorder


def append_metrics(directory, task, rewards, lengths, forward_counts):
    path = directory / "eval_results.csv"
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(
                ["task", "success rate", "length", "total_transitions", "total_agent_forward_counts"]
            )
        writer.writerow([task, mean(rewards), mean(lengths), sum(lengths), sum(forward_counts)])


def evaluate_tasks(
    agent,
    tasks,
    eval_datafolder,
    *,
    cameras,
    uses_clip,
    start_episode,
    eval_episodes,
    episode_length,
    replay_ground_truth,
    device,
    headless,
    logging,
    log_dir,
    verbose,
    save_video,
    record_enabled,
    on_episode,
):
    if not tasks or eval_episodes < 1 or episode_length < 1 or start_episode < 0:
        raise ValueError(
            "Provide tasks, positive episode counts and lengths, and a nonnegative start index."
        )
    if list(tasks) == ["all"]:
        tasks = RLBENCH_TASKS
    available = {
        path.stem for path in Path(rlbench_task.TASKS_PATH).glob("*.py") if path.stem != "__init__"
    }
    unknown = set(tasks) - available
    if unknown:
        raise ValueError(f"Unknown RLBench tasks: {sorted(unknown)}")
    directory = Path(log_dir) if log_dir is not None else None
    if logging or record_enabled or save_video:
        if directory is None:
            raise ValueError("A log directory is required for metrics or video.")
        directory.mkdir(parents=True, exist_ok=True)
    if record_enabled or save_video:
        videos = directory / "videos"
        videos.mkdir(exist_ok=True)

    env = CustomMultiTaskRLBenchEnv2(
        task_classes=[task_file_to_task_class(task) for task in tasks],
        observation_config=utils.create_obs_config(cameras, [IMAGE_SIZE, IMAGE_SIZE], method_name=""),
        action_mode=MoveArmThenGripper(EndEffectorPoseViaPlanning2(), Discrete()),
        dataset_root=eval_datafolder,
        episode_length=episode_length,
        headless=headless,
        swap_task_every=eval_episodes,
        include_lang_goal_in_obs=True,
        time_in_state=True,
        record_every_n=1 if save_video else -1,
    )
    env.eval = True
    rollout = RolloutGenerator_sequence(f"cuda:{device}")
    step_signal = Value("i", -1)
    scores = []
    with ExitStack() as cleanup:
        agent.eval()
        cleanup.callback(agent.train)
        if uses_clip:
            agent.load_clip()
            cleanup.callback(agent._network.free_mem)
            cleanup.callback(agent.unload_clip)
        env.launch()
        cleanup.callback(env.shutdown)
        recorder = create_recorder(env) if record_enabled else None
        for task_id, task in enumerate(tasks):
            rewards, lengths, forward_counts = [], [], []
            video_counts = {"success": 0, "fail": 0}
            for episode in range(start_episode, start_episode + eval_episodes):
                if recorder:
                    recorder._cam_motion.save_pose()
                steps = rollout.generator(
                    step_signal=step_signal,
                    env=env,
                    agent=agent,
                    episode_length=episode_length,
                    timesteps=1,
                    eval=True,
                    eval_demo_seed=episode,
                    record_enabled=record_enabled,
                    replay_ground_truth=replay_ground_truth,
                    execute_horizon=agent.action_horizon,
                )
                length = 0
                for length, transition in enumerate(steps, start=1):
                    if transition.info["active_task_id"] != task_id:
                        raise RuntimeError(
                            f"Simulator returned a different task during {task}, episode {episode}."
                        )
                if length == 0:
                    raise RuntimeError(f"No transitions for {task}, episode {episode}.")
                reward = float(transition.reward)
                rewards.append(reward)
                lengths.append(length)
                forward_counts.append(transition.agent_forward_count)
                if on_episode is not None:
                    on_episode(task, episode, reward, length)
                if verbose:
                    print(
                        f"{task} episode {episode}: reward={reward}, steps={length}, policy calls={forward_counts[-1]}"
                    )
                if recorder:
                    if reward > 0.99:
                        path = videos / f"{task}_Episode{episode}_success.mp4"
                        recorder.save(str(path), env._lang_goal, reward)
                    else:
                        recorder._current_snaps.clear()
                    recorder._cam_motion.restore_pose()
                if save_video:
                    outcome = "success" if reward > 99 else "fail"
                    for summary in transition.summaries:
                        if isinstance(summary, VideoSummary):
                            path = videos / f"{task}_{outcome}_{video_counts[outcome]}.mp4"
                            save_video_summary(summary, path)
                            video_counts[outcome] += 1
            if logging:
                append_metrics(directory, task, rewards, lengths, forward_counts)
            scores.append(mean(rewards))
            if verbose:
                print(f"{task}: {scores[-1]:.2f}% success over {len(rewards)} episodes")
    return scores
