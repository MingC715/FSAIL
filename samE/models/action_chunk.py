"""Prepare demonstration chunks and decode valid actions for training metrics."""

from typing import NamedTuple

import numpy as np
import torch

from samE.mvt import aug_utils
from samE.mvt.augmentation import apply_se3_aug_con_sequence, apply_se3_aug_given_matrix
from samE.mvt.utils import place_pc_in_cube
from samE.utils.rvt_utils import move_pc_in_bound


class ChunkTargets(NamedTuple):
    world: torch.Tensor
    local: torch.Tensor
    rotations: np.ndarray
    inverse: list


def prepare_chunk(agent, pc, features, poses, *, augment):
    poses = poses[:, :agent.action_horizon]
    if augment:
        bounds = torch.as_tensor(agent.scene_bounds)
        xyz, quat, cloud, translation, rotation = apply_se3_aug_con_sequence(
            pcd=pc,
            action_gripper_pose=poses[:, 0],
            bounds=bounds,
            trans_aug_range=torch.as_tensor(agent._transform_augmentation_xyz),
            rot_aug_range=torch.as_tensor(agent._transform_augmentation_rpy),
            pc_aug=True,
        )
        positions, rotations = [xyz], [quat]
        for pose in poses[:, 1:].unbind(1):
            xyz, quat = apply_se3_aug_given_matrix(
                pcd=pc,
                action_gripper_pose=pose,
                bounds=bounds,
                trans_shift_4x4=translation,
                rot_shift_4x4=rotation,
            )
            positions.append(xyz)
            rotations.append(quat)
        pc = cloud
        world = torch.as_tensor(np.stack(positions, axis=1), device=pc.device)
        rotations = np.stack(rotations, axis=1)
    else:
        world = poses[..., :3]
        rotations = poses[..., 3:7].detach().cpu().numpy()

    rotations = aug_utils.normalize_quaternion(rotations)
    rotations[rotations[..., -1] < 0] *= -1
    pc, features = move_pc_in_bound(
        pc, features, agent.scene_bounds, no_op=not agent.move_pc_in_bound
    )
    bounds = None if agent._place_with_mean else agent.scene_bounds
    clouds, local, inverse = [], [], []
    for points, trajectory in zip(pc, world):
        normalized, undo = place_pc_in_cube(
            points, with_mean_or_bounds=agent._place_with_mean, scene_bounds=bounds
        )
        waypoints, _ = place_pc_in_cube(
            points, trajectory, with_mean_or_bounds=agent._place_with_mean, scene_bounds=bounds
        )
        clouds.append(normalized)
        local.append(waypoints)
        inverse.append(undo)
    return clouds, features, ChunkTargets(world, torch.stack(local), rotations, inverse)


@torch.no_grad()
def chunk_metrics(agent, tasks, targets, horizon, logits, grip_labels, collision_labels):
    q_trans, rot_q, grip_q, collision_q = logits
    steps = torch.arange(rot_q.size(1), device=rot_q.device)
    valid = steps[None, :] < horizon.reshape(-1, 1).to(steps.device)
    rows, times = valid.nonzero(as_tuple=True)
    if not rows.numel():
        raise ValueError("No valid actions in the evaluation batch")

    indices = rows.tolist()
    pred_wpt, pred_rot, _, _ = agent.get_pred(
        q_trans.transpose(1, 2)[valid],
        rot_q[valid],
        grip_q[valid],
        collision_q[valid],
        y_q=None,
        rev_trans=[targets.inverse[i] for i in indices],
        dyn_cam_info=None,
    )
    return dict(
        tasks=[tasks[i] for i in indices],
        wpt=targets.world[valid],
        pred_wpt=pred_wpt,
        action_rot=targets.rotations[indices, times.tolist()],
        pred_rot_quat=pred_rot,
        action_grip_one_hot=grip_labels[valid],
        grip_q=grip_q[valid],
        action_collision_one_hot=collision_labels[valid],
        collision_q=collision_q[valid],
    )
