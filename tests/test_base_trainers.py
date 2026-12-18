import copy
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zlib import crc32

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

from samE import (
    train,
    train_prompt,
    train_createtu,
    train_onlyprompt_incremental,
    train_samE_incremental,
    train_tu_incremental,
)
from samE.mvt.sam_lora_image_encoder import LoRA_Sam, LoRA_Sam_a, LoRA_Sam_encoder
from samE.mvt.segment_anything.modeling import ImageEncoderViT
from samE.utils.rvt_utils import initial_weights, load_agent
from samE.mvt.segment_anything.build_sam import load_sam_weights


class BaseTrainerTest(unittest.TestCase):
    def test_prompt_and_action_heads_are_trainable_with_and_without_ddp(self):
        def policy():
            model = nn.Module()
            model.mvt1 = nn.Module()
            model.mvt1.mutimodel_prompt = nn.Parameter(torch.zeros(5, 8))
            model.mvt1.trans_decoder = nn.Linear(8, 1)
            model.mvt1.feat_fc = nn.Linear(8, 3)
            model.mvt1.encoder = nn.Linear(8, 8)
            return model

        def check(model):
            network = getattr(model, "module", model)
            prompt_and_features = {"mvt1.mutimodel_prompt", "mvt1.feat_fc.weight", "mvt1.feat_fc.bias"}
            both_heads = prompt_and_features | {"mvt1.trans_decoder.weight", "mvt1.trans_decoder.bias"}
            for configure, expected in (
                (train_prompt.count_and_unfreeze_param, both_heads),
                (train_createtu.count_param, both_heads),
                (train_tu_incremental.count_and_unfreeze_param, both_heads),
                (train_onlyprompt_incremental.count_param, prompt_and_features),
            ):
                network.requires_grad_(True)
                configure(model)
                self.assertEqual(
                    {name for name, p in network.named_parameters() if p.requires_grad}, expected
                )

        check(policy())
        with tempfile.TemporaryDirectory() as directory:
            if not dist.is_initialized():
                dist.init_process_group(
                    "gloo", init_method=(Path(directory) / "store").as_uri(), rank=0, world_size=1
                )
                self.addCleanup(dist.destroy_process_group)
            check(DistributedDataParallel(policy()))

    def test_strict_resume_accepts_complete_layouts_and_rejects_partial_policies(self):
        model = nn.Module()
        model.mvt1 = nn.Linear(3, 2)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
        agent = SimpleNamespace(_network=model, _optimizer=optimizer, _lr_sched=scheduler)
        expected = {key: value.clone() for key, value in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.pth"

            def load(state):
                torch.save(
                    dict(
                        epoch=2,
                        model_state=state,
                        optimizer_state=optimizer.state_dict(),
                        lr_sched_state=scheduler.state_dict(),
                    ),
                    path,
                )
                return load_agent(path, agent, strict_model=True)

            for inner in (False, True):
                for ddp in (False, True):
                    with self.subTest(inner=inner, ddp=ddp):
                        state = {}
                        for key, value in expected.items():
                            name = key.split(".", 1)[1] if inner else key
                            state["module." + name if ddp else name] = value
                        with torch.no_grad():
                            for parameter in model.parameters():
                                parameter.zero_()
                        self.assertEqual(load(state), 2)
                        for key, actual in model.state_dict().items():
                            torch.testing.assert_close(actual, expected[key])

            invalid = (
                {"other.weight": torch.ones(2, 3)},
                {"mvt1.weight": torch.ones(2, 3)},
                {"mvt1.weight": torch.ones(2, 3), "mvt1.bias": torch.ones(5)},
            )
            for state in invalid:
                with self.assertRaises(RuntimeError):
                    load(state)
                for key, actual in model.state_dict().items():
                    torch.testing.assert_close(actual, expected[key])
            model.extra = nn.Linear(2, 1)
            with self.assertRaisesRegex(RuntimeError, "Incomplete policy"):
                load({key.split(".", 1)[1]: value for key, value in expected.items()})

    def test_trainers_resume_at_the_next_epoch_and_stop_at_the_limit(self):
        args = SimpleNamespace(
            seed=crc32(self.id().encode()),
            demos=1,
            shot=1,
            base_checkpoint="base.pth",
            steps_per_epoch=1,
            replay_root="replay",
            data_folder="data",
            exp_cfg_path="",
            exp_cfg_opts="",
            mvt_cfg_path="",
            mvt_cfg_opts="",
            refresh_replay=False,
            base_multitask=True,
            previous_checkpoint_dir=None,
        )
        base = (train, train_prompt)
        graph = (train_createtu, train_tu_incremental, train_onlyprompt_incremental)
        for trainer in (*base, *graph, train_samE_incremental):
            for completed, expected in ((0, [1, 2]), (2, []), (5, [])):
                with self.subTest(trainer=trainer.__name__, epoch=completed), ExitStack() as stack:
                    cfg = trainer.exp_cfg_mod.get_cfg_defaults()
                    cfg.tasks = "open_drawer"
                    # The incremental trainers add one epoch for the first task.
                    cfg.epochs = 3 if trainer in base else 2
                    cfg.resume = "explicit-checkpoint" if completed == 0 else ""
                    directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
                    (directory / "model_last.pth").touch()
                    if trainer is train_tu_incremental:
                        args.initial_graph_checkpoint = directory / "graph.pth"
                        torch.save({"graph": {}}, args.initial_graph_checkpoint)
                    if trainer in base:
                        stack.enter_context(patch.object(trainer, "get_model_size"))
                    stack.enter_context(
                        patch.object(trainer.exp_cfg_mod, "get_cfg_defaults", return_value=cfg)
                    )
                    stack.enter_context(patch.object(trainer, "get_logdir", return_value=str(directory)))
                    dataset = stack.enter_context(
                        patch.object(
                            trainer, "get_dataset_sequence", autospec=True, return_value=([], None)
                        )
                    )
                    restore = stack.enter_context(
                        patch.object(trainer, "load_agent", return_value=completed)
                    )
                    for owner, name in (
                        (trainer.ddp_utils, "setup"),
                        (trainer.dist, "barrier"),
                        (torch.cuda, "set_device"),
                        (torch.cuda, "empty_cache"),
                        (trainer, "MVTC_Sam"),
                        (trainer.samE_agent, "samEAgent"),
                        (trainer, "dump_log"),
                        (trainer, "TensorboardManager"),
                    ):
                        stack.enter_context(patch.object(owner, name))
                    update = ({}, {}) if trainer in graph else {}
                    step = stack.enter_context(
                        patch.object(trainer, "train", side_effect=[update for _ in expected])
                    )
                    save = stack.enter_context(patch.object(trainer, "save_agent"))
                    trainer.experiment(rank=0, cmd_args=args, devices=[0], port=0)
                    self.assertEqual(dataset.call_args.args[5], args.data_folder)
                    if trainer in (train, train_prompt):
                        self.assertTrue(restore.call_args.kwargs["strict_model"])
                    self.assertEqual(step.call_count, len(expected))
                    saved = [
                        call.args[2]
                        for call in save.call_args_list
                        if Path(call.args[1]).name == "model_last.pth"
                    ]
                    self.assertEqual(saved, expected)


    def test_fresh_sam_and_full_policy_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sam.pth"
            with self.assertRaisesRegex(ValueError, "--sam-checkpoint"):
                initial_weights("", directory, True, None)
            with self.assertRaises(FileNotFoundError):
                initial_weights("", directory, True, path)
            self.assertEqual(initial_weights("", directory, False, None), (None, None))
            path.touch()
            self.assertEqual(initial_weights("", directory, True, path), (None, str(path.resolve())))
            last = Path(directory) / "model_last.pth"
            last.touch()
            self.assertEqual(initial_weights("", directory, True, None), (str(last), None))
            self.assertEqual(initial_weights("resume", directory, True, path), ("resume", None))


class SamWeightsTest(unittest.TestCase):
    @staticmethod
    def sam(size):
        model = nn.Module()
        model.image_encoder = ImageEncoderViT(
            img_size=size, patch_size=4, embed_dim=16, depth=2, num_heads=2, out_chans=8,
            use_rel_pos=True, window_size=2, global_attn_indexes=[1],
        )
        return model

    def test_image_encoder_adapts_only_position_grids(self):
        source, target = self.sam(32), self.sam(16)
        state = source.state_dict()
        for key, value in state.items():
            if "pos_embed" in key or "rel_pos" in key:
                value.fill_(0.25)
        load_sam_weights(target, state)
        for key, value in target.state_dict().items():
            expected = state[key] if value.shape == state[key].shape else torch.full_like(value, 0.25)
            torch.testing.assert_close(value, expected)
        with torch.no_grad():
            features = target.image_encoder(torch.randn(1, 3, 16, 16))
        self.assertTrue(torch.isfinite(features).all())

    def test_bad_encoder_weights_fail_before_any_update(self):
        state = self.sam(16).state_dict()
        target = self.sam(16)
        original = copy.deepcopy(target.state_dict())
        key = "image_encoder.patch_embed.proj.weight"
        for invalid in (
            {k: v for k, v in state.items() if k != key},
            {**state, key: torch.ones(1)},
            {**state, key: torch.full_like(state[key], float("nan"))},
            {**state, "image_encoder.extra": torch.zeros(1)},
        ):
            with self.assertRaises(ValueError):
                load_sam_weights(target, invalid)
            torch.testing.assert_close(target.state_dict(), original)


class EncoderAdapterTest(unittest.TestCase):
    def setUp(self):
        self.encoder = ImageEncoderViT(
            img_size=16, patch_size=4, embed_dim=16, depth=2, num_heads=2, out_chans=8
        )
        self.images = torch.randn(1, 3, 16, 16)

    def adapter(self, cls=LoRA_Sam_encoder, layers=(1,)):
        return cls(copy.deepcopy(self.encoder), r=2, lora_layer=layers)

    def test_invalid_lora_targets_leave_encoder_trainable(self):
        for layers in ([len(self.encoder.blocks)], [-1], [0, 0], []):
            with self.subTest(layers=layers), self.assertRaises(ValueError):
                LoRA_Sam_encoder(self.encoder, r=2, lora_layer=layers)
            self.assertTrue(all(p.requires_grad for p in self.encoder.parameters()))

    def test_round_trip_preserves_output_and_optimizer_parameters(self):
        with tempfile.TemporaryDirectory() as directory, torch.no_grad():
            trained = self.adapter()
            for layer in trained.w_As + trained.w_Bs:
                layer.weight.uniform_(-0.3, 0.3)
            expected = trained(self.images)
            for suffix in (".pt", ".pth"):
                with self.subTest(suffix=suffix):
                    path = Path(directory) / ("adapter" + suffix)
                    trained.save_lora_parameters(path)
                    restored = self.adapter()
                    params = [p for p in restored.parameters() if p.requires_grad]
                    optimizer = torch.optim.SGD(params, lr=0.01)
                    self.assertFalse(torch.equal(restored(self.images), expected))
                    restored.load_lora_parameters(path)
                    updated = [p for p in restored.parameters() if p.requires_grad]
                    self.assertEqual(
                        list(map(id, optimizer.param_groups[0]["params"])), list(map(id, updated))
                    )
                    self.assertTrue(torch.equal(restored(self.images), expected))
                    self.assertTrue(torch.equal(restored(self.images, False, 16), expected))

    def test_full_sam_adapters_restore_heads_and_reject_partial_updates(self):
        for cls in (LoRA_Sam, LoRA_Sam_a):
            with self.subTest(cls=cls.__name__), tempfile.TemporaryDirectory() as directory:
                sam = nn.Module()
                sam.image_encoder = copy.deepcopy(self.encoder)
                sam.prompt_encoder = nn.Linear(3, 4)
                sam.mask_decoder = nn.Linear(4, 2)
                adapter = cls(sam, r=2)
                path = Path(directory) / "adapter.pt"
                expected = copy.deepcopy(adapter.state_dict())
                identities = [id(p) for p in adapter.parameters()]
                adapter.save_lora_parameters(path)
                with torch.no_grad():
                    for weight in adapter._adapter_weights().values():
                        weight.add_(1)
                adapter.load_lora_parameters(path)
                torch.testing.assert_close(adapter.state_dict(), expected)
                self.assertEqual([id(p) for p in adapter.parameters()], identities)

                invalid = torch.load(path, weights_only=True)
                invalid["w_a_000"].fill_(10)
                invalid["mask_decoder.bias"].fill_(float("nan"))
                torch.save(invalid, path)
                with self.assertRaisesRegex(ValueError, "Non-finite"):
                    adapter.load_lora_parameters(path)
                torch.testing.assert_close(adapter.state_dict(), expected)

    def test_tensor_keys_and_dtype_conversion(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pth"
            trained = self.adapter()
            legacy = {}
            for prefix, layers in (("w_a_", trained.w_As), ("w_b_", trained.w_Bs)):
                for i, layer in enumerate(layers):
                    legacy[f"{prefix}{i:03d}"] = nn.Parameter(torch.randn_like(layer.weight))
            legacy["prompt_encoder.extra"] = torch.ones(1)
            torch.save(legacy, path)
            restored = self.adapter().double()
            restored.load_lora_parameters(path)
            for prefix, layers in (("w_a_", restored.w_As), ("w_b_", restored.w_Bs)):
                for i, layer in enumerate(layers):
                    self.assertEqual(layer.weight.dtype, torch.float64)
                    self.assertTrue(torch.equal(layer.weight, legacy[f"{prefix}{i:03d}"].double()))

    def test_invalid_weights_leave_the_encoder_intact(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            trained = self.adapter()
            trained.save_lora_parameters(path)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            target = self.adapter()
            original = [layer.weight.detach().clone() for layer in target.w_As + target.w_Bs]
            invalid = {
                "wrong shape": dict(saved, w_b_001=torch.ones(1)),
                "missing weight": {k: v for k, v in saved.items() if k != "w_b_001"},
                "unexpected weight": dict(saved, w_b_002=torch.ones(1)),
                "different target layers": dict(saved, lora_layers=[0]),
            }
            for reason, state in invalid.items():
                with self.subTest(reason=reason):
                    torch.save(state, path)
                    with self.assertRaises(ValueError):
                        target.load_lora_parameters(path)
                    for weight, layer in zip(original, target.w_As + target.w_Bs):
                        self.assertTrue(torch.equal(weight, layer.weight))

    def test_interrupted_save_preserves_previous_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "adapter.pt"
            adapter = self.adapter()
            adapter.save_lora_parameters(path)
            previous = path.read_bytes()

            def interrupted_save(state, output):
                Path(output).write_bytes(b"partial")
                raise OSError("interrupted write")

            with patch("torch.save", side_effect=interrupted_save):
                with self.assertRaises(OSError):
                    adapter.save_lora_parameters(path)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(Path(directory).iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
