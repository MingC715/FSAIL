import unittest
from pathlib import Path
from unittest.mock import patch
from zlib import crc32

import torch
from torch import nn

from samE.mvt.config import get_cfg_defaults
from topic.task_library import add_task, extract_action_head, new_library

from topic.train_one_r2 import load_training_state
from topic.r2_model import (
    RoutedMVTC_Sam,
    PromptRepresentationEMA,
    balanced_multimodal_query,
    configure_trainability,
)


class _FakeMVT(nn.Module):
    def __init__(self):
        super().__init__()
        self.mutimodel_prompt = nn.Parameter(torch.ones(5, 8))
        self.trans_decoder = nn.Linear(8, 8)
        self.feat_fc = nn.Linear(8, 8)
        self.sam_image_encoder = nn.Linear(8, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8), nn.Linear(8, 8)])


class _FakeModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.mvt1 = _FakeMVT()


class R2ModelUtilityTest(unittest.TestCase):
    def test_prompt_ema(self):
        ema = PromptRepresentationEMA(decay=0.5)
        ema.update(torch.tensor([[[1.0, 0.0], [1.0, 0.0]]]))
        ema.update(torch.tensor([[[0.0, 1.0], [0.0, 1.0]]]))
        self.assertEqual(ema.updates, 2)
        self.assertAlmostEqual(float(torch.linalg.vector_norm(ema.value())), 1.0, places=6)

    def test_prompt_only_freezes_everything_except_prompt(self):
        model = _FakeModel()
        counts = configure_trainability(model, "prompt_only")
        trainable = [name for name, value in model.named_parameters() if value.requires_grad]
        self.assertEqual(trainable, ["mvt1.mutimodel_prompt"])
        self.assertEqual(counts["trainable_parameters"], model.mvt1.mutimodel_prompt.numel())

    def test_frozen_mode_updates_only_prompt_and_action_head(self):
        model = _FakeModel()
        counts = configure_trainability(model, "frozen")
        trainable = {name for name, p in model.named_parameters() if p.requires_grad}
        expected = {"mvt1.mutimodel_prompt"} | {
            f"mvt1.{module}.{name}"
            for module in ("trans_decoder", "feat_fc") for name in ("weight", "bias")
        }
        self.assertEqual(trainable, expected)
        self.assertEqual(counts["trainable_parameters"], sum(
            p.numel() for name, p in model.named_parameters() if name in expected
        ))


    def test_balanced_multimodal_query_is_not_token_count_weighted(self):
        language = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]])
        vision = torch.tensor([[[0.0, 1.0]]]).repeat(1, 20, 1)
        prompt = torch.full((1, 3, 2), -100.0)
        query = balanced_multimodal_query(
            torch.cat((prompt, language, vision), dim=1),
            num_prompt=3,
            num_language=2,
        )
        expected = torch.tensor([[2.0**-0.5, 2.0**-0.5]])
        self.assertTrue(torch.allclose(query, expected, atol=1e-6))

    def test_balanced_multimodal_query_rejects_missing_visual_tokens(self):
        with self.assertRaises(ValueError):
            balanced_multimodal_query(torch.ones(1, 5, 8), num_prompt=3, num_language=2)


class RoutedForwardTest(unittest.TestCase):
    def setUp(self):
        rng = torch.random.fork_rng(devices=[])
        rng.__enter__()
        self.addCleanup(rng.__exit__, None, None, None)
        torch.manual_seed(crc32(self.id().encode()))
        self.model = self.make_model(RoutedMVTC_Sam)
        self.inputs = ([torch.randn(3, 3)], [torch.randn(3, 3)], torch.randn(1, 4), torch.randn(1, 2, 4))

    @staticmethod
    def make_model(model_class, **kwargs):
        cfg = get_cfg_defaults()
        cfg.update(
            depth=2,
            img_size=8,
            img_patch_size=4,
            attn_dim=8,
            attn_heads=2,
            attn_dim_head=4,
            attn_dropout=0.0,
            lang_len=2,
            lang_dim=4,
            ifSAM=False,
        )
        with patch("samE.mvt.mvtc_sam_tu.BoxRenderer") as renderer:
            renderer.return_value.num_img = 2
            renderer.return_value.return_value = torch.randn(2, 8, 8, 7)
            return model_class(
                **cfg, action_horizon=1, renderer_device="cpu", task_prompt={}, **kwargs
            ).eval()

    def predict(self):
        return self.model(*self.inputs)[0]

    def make_library(self, model, prompts, prototypes):
        state = model.state_dict()
        head = extract_action_head(state)
        source = Path(__file__)
        library = new_library(implementation_version="test", base_checkpoint=source, base_state=state)
        for index, (task, prompt) in enumerate(prompts.items()):
            add_task(
                library,
                task=task,
                session=index,
                learned_prompt=prompt,
                ces_representation=prototypes[task],
                raw_state={name: value + (index + 1) for name, value in head.items()},
                source_checkpoint=source,
                training_metadata={},
            )
        return library

    def assert_head(self, model, expected):
        actual = extract_action_head(model.state_dict())
        for name, value in expected.items():
            torch.testing.assert_close(actual[name], value, rtol=0, atol=0)

    @torch.no_grad()
    def test_retrieved_and_explicit_prompts_produce_the_same_actions(self):
        model = self.model
        prompt = model.mvt1.mutimodel_prompt
        checkpoint_prompt = prompt.detach().clone()
        session_head = extract_action_head(model.state_dict())
        prompts = {task: torch.randn_like(prompt) for task in ("left", "right")}
        joint = model.mvt1.layers[len(model.mvt1.layers) // 2][0]
        inputs = []
        handle = joint.register_forward_pre_hook(lambda layer, args: inputs.append(args[0]))
        self.predict()
        handle.remove()
        query = balanced_multimodal_query(
            inputs[0], num_prompt=model.mvt1.num_prompt, num_language=model.mvt1.lang_max_seq_len
        )[0]
        outputs = {}
        for selected in prompts:
            prototypes = {task: query if task == selected else -query for task in prompts}
            library = self.make_library(model, prompts, prototypes)
            model.set_task_library(library)
            self.assertEqual(model.route_statistics()["total"], 0)
            prompt.copy_(checkpoint_prompt)
            routed = self.predict()
            self.assertEqual(model.route_statistics()["counts"], {selected: 1})
            torch.testing.assert_close(prompt, checkpoint_prompt)
            self.assert_head(model, session_head)
            model.set_active_task(selected)
            expected = self.predict()
            torch.testing.assert_close(prompt, prompts[selected])
            self.assert_head(model, session_head)
            for name in ("trans", "feat"):
                with self.subTest(task=selected, output=name):
                    torch.testing.assert_close(routed[name], expected[name])
            outputs[selected] = routed
        for name in ("trans", "feat"):
            self.assertFalse(torch.allclose(outputs["left"][name], outputs["right"][name]))

    def test_topic_routes_a_mixed_batch_with_one_session_head(self):
        model = self.model
        head = extract_action_head(model.state_dict())
        prompts = {t: torch.randn_like(model.mvt1.mutimodel_prompt) for t in ("left", "right")}
        prototypes = dict(zip(prompts, torch.eye(8)[:2]))
        library = self.make_library(model, prompts, prototypes)
        tokens = torch.zeros(2, 8, 8)
        tokens[:, 5:] = torch.eye(8)[:2, None, :]
        model.set_task_library(library)
        routed = model._route_tokens(tokens)
        self.assertEqual(model.route_statistics()["last_route"], list(prompts))
        torch.testing.assert_close(routed[:, 5:], tokens[:, 5:])
        torch.testing.assert_close(routed[:, :5], torch.stack(list(prompts.values())))
        self.assert_head(model, head)

    def test_standard_base_adds_only_the_prompt(self):
        model = self.model
        weights = dict(model.state_dict())
        weights.pop("mvt1.mutimodel_prompt")
        with self.assertRaises(RuntimeError):
            load_training_state(model, weights, initialize_prompt=False)
        load_training_state(model, weights, initialize_prompt=True)
        weights.pop(next(iter(weights)))
        with self.assertRaises(RuntimeError):
            load_training_state(model, weights, initialize_prompt=True)

    def test_routing_follows_the_same_prompt_vectors_as_ces(self):
        model = self.model
        prompts = {t: torch.randn_like(model.mvt1.mutimodel_prompt) for t in ("left", "right")}
        keys = dict(zip(prompts, torch.eye(8)[:2]))
        library = self.make_library(model, prompts, keys)
        library["tasks"]["left"]["ces_representation"] = keys["right"]
        library["tasks"]["right"]["ces_representation"] = keys["left"]
        tokens = torch.zeros(1, 8, 8)
        tokens[:, 5:, 0] = 1
        model.set_task_library(library)
        routed = model._route_tokens(tokens)
        self.assertEqual(model.route_statistics()["last_route"], ["right"])
        torch.testing.assert_close(routed[0, :5], prompts["right"])

    def test_tsp_uses_the_selected_task_head(self):
        model = self.make_model(RoutedMVTC_Sam, method="tsp")
        prompts = {t: torch.randn_like(model.mvt1.mutimodel_prompt) for t in ("left", "right")}
        prototypes = dict(zip(prompts, torch.eye(8)[:2]))
        library = self.make_library(model, prompts, prototypes)
        model.set_task_library(library)
        model.set_active_task("left")
        self.assert_head(model, library["tasks"]["left"]["raw_action_head"])
        model.set_active_task(None)
        tokens = torch.zeros(1, 8, 8)
        tokens[:, 5:, 1] = 1
        model._route_tokens(tokens)
        self.assertEqual(model.route_statistics()["last_route"], ["right"])
        self.assert_head(model, library["tasks"]["right"]["raw_action_head"])

    @torch.no_grad()
    def test_joint_token_order_and_prompt_pooling(self):
        model = self.model
        mvt = model.mvt1
        observed = {}
        def capture_input(layer, args):
            observed["input"] = args[0].clone()

        def capture_output(layer, args, output):
            observed["output"] = args[0] + output

        def capture_fusion(layer, args):
            observed["fusion"] = args[0].clone()

        joint = mvt.layers[len(mvt.layers) // 2][0]
        handles = [
            joint.register_forward_pre_hook(capture_input),
            mvt.layers[-1][1].register_forward_hook(capture_output),
            mvt.fc_aft_attn.register_forward_pre_hook(capture_fusion),
        ]
        model.set_active_task("task", load_stored_prompt=False)
        try:
            self.predict()
        finally:
            for handle in handles:
                handle.remove()
        n = mvt.num_prompt
        torch.testing.assert_close(observed["input"][0, :n], mvt.mutimodel_prompt)
        joint_out = observed["output"]
        pooled = joint_out[:, :n].mean(dim=1, keepdim=True)
        visual = joint_out[:, n + mvt.lang_max_seq_len:]
        torch.testing.assert_close(observed["fusion"], visual + pooled)
        expected = torch.nn.functional.normalize(pooled[0, 0], dim=0)
        torch.testing.assert_close(model.prompt_representation(), expected)

    def test_training_preserves_prompt_gradient_and_unrouted_predictions(self):
        model = self.model.train()
        model.set_active_task("training", load_stored_prompt=False, load_stored_head=False)
        active = self.predict()
        prompt = model.mvt1.mutimodel_prompt
        (actual_grad,) = torch.autograd.grad(active["feat"].sum() + active["trans"].sum(), prompt)
        self.assertGreater(actual_grad.abs().sum().item(), 0)
        self.assertEqual(model._r2_prompt_ema.updates, 1)

        model.set_active_task(None)
        no_library = self.predict()
        pc, features, proprio, language = self.inputs
        image = model.render(pc, features, img_aug=0, dyn_cam_info=None)
        plain, _ = model.mvt1(img=image, proprio=proprio, lang_emb=language)
        (expected_grad,) = torch.autograd.grad(plain["feat"].sum() + plain["trans"].sum(), prompt)
        torch.testing.assert_close(actual_grad, expected_grad)
        for name in ("trans", "feat"):
            torch.testing.assert_close(active[name], plain[name])
            torch.testing.assert_close(no_library[name], plain[name])


if __name__ == "__main__":
    unittest.main()
