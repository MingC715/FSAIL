import unittest

import torch
from torch import nn

from samE.models import samE_agent, samE_agent_tu


class Policy(nn.Module):
    num_img = 1
    img_size = 4

    def __init__(self, prompted):
        super().__init__()
        self.prompted = prompted
        self.trans = nn.Parameter(torch.zeros(1, 1, 3, 4, 4))
        self.feat = nn.Parameter(torch.zeros(1, 3, 220))

    def forward(self, pc, **kwargs):
        output = {
            "trans": self.trans.expand(len(pc), -1, -1, -1, -1),
            "feat": self.feat.expand(len(pc), -1, -1),
        }
        return (output, {}) if self.prompted else output

    def get_wpt(self, q_trans, dyn_cam_info, y_q):
        assert q_trans.shape[1:] == (self.img_size ** 2, self.num_img)
        return q_trans.new_zeros((len(q_trans), 3))

    def get_pt_loc_on_img(self, points, **kwargs):
        return points.new_ones((len(points), 1, self.num_img, 2))


def batch():
    poses = torch.zeros(2, 3, 7)
    poses[..., 0] = torch.tensor([[0.1, 0.8, 0.9], [0.2, 0.3, 0.7]])
    poses[..., -1] = -1
    return {
        "tasks": ["first", "second"],
        "horizon": torch.tensor([1, 2]),
        "gripper_pose_list": poses,
        "rot_grip_action_indicies_list": torch.zeros(2, 3, 4),
        "ignore_collisions_list": torch.zeros(2, 3),
        "obs_ignore_collisions": torch.zeros(2, 1),
        "low_dim_state": torch.zeros(2, 1, 4),
        "lang_goal_embs": torch.zeros(2, 1, 77, 512),
        "front_rgb": torch.zeros(2, 1, 3, 4, 4),
        "front_point_cloud": torch.zeros(2, 1, 3, 4, 4),
    }


class AgentUpdateTest(unittest.TestCase):
    def check_update(self, *, backprop, augmentation, rotation_loss):
        for module in (samE_agent, samE_agent_tu):
            with self.subTest(agent=module.__name__):
                model = Policy(module is samE_agent_tu)
                agent = module.samEAgent(
                    network=model, action_horizon=3, cameras=["front"], add_lang=True,
                    move_pc_in_bound=True, place_with_mean=False, num_rotation_classes=72,
                    scene_bounds=[-1.0] * 3 + [1.0] * 3, optimizer_type="adam",
                    transform_augmentation=augmentation, add_rgc_loss=rotation_loss,
                )
                agent.build(training=True, device="cpu")
                sample = batch()
                original = sample["gripper_pose_list"].clone()
                result = agent.update(
                    step=0, replay_sample=sample, backprop=backprop, eval_log=True, reset_log=True
                )
                metrics = result[0] if model.prompted else result
                self.assertEqual("ah_log" in metrics, backprop)
                self.assertEqual(model.trans.grad is not None, backprop)
                torch.testing.assert_close(sample["gripper_pose_list"], original)
                torch.testing.assert_close(
                    torch.tensor(metrics["eval_trans"]), torch.tensor([0.1, 0.2, 0.3])
                )
                self.assertEqual([len(agent.eval_grip[t]) for t in sample["tasks"]], [1, 2])

    def test_no_augmentation(self):
        self.check_update(backprop=True, augmentation=False, rotation_loss=True)

    def test_evaluation_uses_unaugmented_valid_actions(self):
        self.check_update(backprop=False, augmentation=True, rotation_loss=True)

    def test_translation_loss_only(self):
        self.check_update(backprop=True, augmentation=False, rotation_loss=False)
