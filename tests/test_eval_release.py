import csv
import inspect
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
from zlib import crc32

import torch

from samE import eval as standard
from samE import eval_prompt
from samE.mvt.renderer import select_feat_from_hm, select_feat_from_hm_cache
from samE.utils import peract_utils, rollouts
from samE.utils.replay_paths import MANIFEST, replay_folder, replay_source
from samE.utils.rvt_utils import get_eval_parser


class EvaluationTest(unittest.TestCase):
    def test_policy_only_evaluation(self):
        self.assertNotIn("--ground-truth", get_eval_parser().format_help())
        for evaluate in (standard.eval, eval_prompt.eval, rollouts.evaluate_tasks):
            self.assertNotIn("replay_ground_truth", inspect.signature(evaluate).parameters)

    def test_peract_config_is_local_to_the_experiment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "weights" / "policy"
            weights.mkdir(parents=True)
            for module in (standard, eval_prompt):
                args = dict(peract_official=True, peract_model_dir=str(weights))
                with self.subTest(module=module.__name__), patch.object(
                    peract_utils, "get_official_peract"
                ) as build:
                    config = root / "config.yaml"
                    config.touch()
                    module.load_agent(**args)
                    build.assert_called_once_with(config.resolve(), False, "cuda:0", bs=1)
                    build.return_value.load_weights.assert_called_once_with(str(weights))
                    config.unlink()
                    with self.assertRaisesRegex(FileNotFoundError, "exp_cfg_path"):
                        module.load_agent(**args)
                    supplied = root / "example.yaml"
                    supplied.touch()
                    module.load_agent(**args, exp_cfg_path=str(supplied))
                    build.assert_called_with(supplied, False, "cuda:0", bs=1)

    def test_generator_imports_rlbench_from_both_entry_points(self):
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, RLBENCH_DATASET_SEED=str(crc32(self.id().encode())))
        with tempfile.TemporaryDirectory() as tmp:
            generator = Path(tmp) / "generator.py"
            generator.write_text(
                "import sys\n"
                "from rlbench import ObservationConfig\n"
                "assert sys.argv[1:] == ['--tasks=reach_target']\n"
            )
            for launch in (["scripts/generate_rlbench.py"], ["-m", "scripts.generate_rlbench"]):
                with self.subTest(launch=launch):
                    subprocess.run(
                        [sys.executable, *launch, str(generator), "--tasks=reach_target"],
                        cwd=root, env=env, check=True, timeout=60,
                    )

    def test_policy_uses_configured_point_cloud_frame(self):
        root = Path(__file__).resolve().parents[1] / "configs"
        for module, name in ((standard, "sam_10task"), (eval_prompt, "sam_10task_muti5prompt")):
            config = root / name
            with self.subTest(name=name), patch.object(module, "MVTC_Sam"), patch.object(
                module.samE_agent, "samEAgent"
            ) as constructor, patch.object(module, "_load_complete_policy"), patch.object(
                module.torch, "load", return_value={"model_state": {}}
            ):
                module.load_agent(
                    "policy.pth",
                    exp_cfg_path=str(config / "exp_cfg.yaml"),
                    mvt_cfg_path=str(config / "mvt_cfg.yaml"),
                )
                self.assertIs(constructor.call_args.kwargs["place_with_mean"], False)
        parser = get_eval_parser()
        self.assertTrue(parser.parse_args([]).use_input_place_with_mean)
        self.assertFalse(parser.parse_args(["--force-place-with-mean"]).use_input_place_with_mean)

    def test_single_episode_tasks_have_independent_scores_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            rollouts, "CustomMultiTaskRLBenchEnv2"
        ) as env, patch.object(rollouts, "RolloutGenerator_sequence") as generator:
            generator.return_value.generator.side_effect = [
                iter([SimpleNamespace(info={"active_task_id": i}, reward=value, agent_forward_count=1)])
                for i, value in enumerate((100.0, 0.0))
            ]
            agent = MagicMock(action_horizon=1)
            records = []
            scores = standard.eval(
                agent,
                ["open_drawer", "turn_tap"],
                tmp,
                eval_episodes=1,
                start_episode=3,
                verbose=False,
                log_dir=tmp,
                on_episode=lambda *row: records.append(row),
            )
            self.assertEqual(scores, [100.0, 0.0])
            self.assertEqual(records, [("open_drawer", 3, 100.0, 1), ("turn_tap", 3, 0.0, 1)])
            with (Path(tmp) / "eval_results.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([float(row["success rate"]) for row in rows], scores)
            self.assertEqual([int(row["total_transitions"]) for row in rows], [1, 1])
            env.return_value.shutdown.assert_called_once()

    def test_empty_rollout_closes_the_simulator(self):
        with patch.object(rollouts, "CustomMultiTaskRLBenchEnv2") as env, patch.object(
            rollouts, "RolloutGenerator_sequence"
        ) as generator:
            generator.return_value.generator.return_value = iter(())
            with self.assertRaisesRegex(RuntimeError, "No transitions"):
                standard.eval(MagicMock(), ["turn_tap"], ".", eval_episodes=1, logging=False)
            env.return_value.shutdown.assert_called_once()

    def test_heatmap_cache_keeps_boundary_values_and_input_weights(self):
        image = torch.arange(12, dtype=torch.float32).reshape(1, 1, 3, 4)
        points = torch.tensor([[[1.5, 1.5], [3, 2], [0, 0], [-0.1, 1], [1, 3]]])
        weights = torch.ones(1, 5)
        values, indices, interpolation = select_feat_from_hm(points, image, weights)
        expected = torch.tensor([7.5, 11, 0, 0, 0])
        torch.testing.assert_close(values.flatten(), expected)
        torch.testing.assert_close(select_feat_from_hm_cache(indices, image, interpolation), values)
        torch.testing.assert_close(weights, torch.ones_like(weights))


class ReplayFolderTest(unittest.TestCase):
    def test_source_tracks_paths_data_and_preprocessing(self):
        with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ", {}, clear=True):
            root = Path(temp)
            for dataset in ("one", "two"):
                for name in ("episode0", "episode1"):
                    episode = root / dataset / name
                    episode.mkdir(parents=True)
                    for item in ("low_dim_obs.pkl", "variation_descriptions.pkl", "variation_number.pkl"):
                        (episode / item).write_bytes(b"metadata")
                    for modality in ("front_rgb", "front_depth"):
                        (episode / modality).mkdir()
                        (episode / modality / "0.png").write_bytes(b"frame")

            def fingerprint(dataset="one", count=1, horizon=5):
                return replay_source(root / dataset, count, cameras=["front"], horizon=horizon)

            initial = fingerprint()
            self.assertEqual(initial, fingerprint())
            self.assertNotEqual(initial, fingerprint(dataset="two"))
            self.assertNotEqual(initial, fingerprint(count=2))
            self.assertNotEqual(initial, fingerprint(horizon=3))
            episode = root / "one" / "episode0"
            (episode / "low_dim_obs.pkl").write_bytes(b"modified")
            modified = fingerprint()
            self.assertNotEqual(initial, modified)
            (episode / "front_depth/0.png").write_bytes(b"new frame")
            self.assertNotEqual(modified, fingerprint())
            with self.assertRaises(FileNotFoundError):
                fingerprint(dataset="missing")

    def test_reuse_rejects_stale_and_unmarked_buffers(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "reach_target"

            def build(source, refresh):
                with replay_folder(temp, directory.name, refresh, source=source) as folder:
                    Path(folder).mkdir()
                    (Path(folder) / "0.replay").write_bytes(b"transition")

            build("first", False)
            with replay_folder(temp, directory.name, False, source="first") as folder:
                self.assertEqual(Path(folder), directory)
            with self.assertRaisesRegex(ValueError, "refresh"):
                with replay_folder(temp, directory.name, False, source="second"):
                    self.fail("Reused stale transitions")
            build("second", True)
            with replay_folder(temp, directory.name, False, source="second"):
                pass
            (directory / MANIFEST).unlink()
            with self.assertRaisesRegex(ValueError, "metadata"):
                with replay_folder(temp, directory.name, False, source="second"):
                    self.fail("Reused unmarked transitions")
            build("second", True)
            (directory / "2.replay").write_bytes(b"gap")
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                with replay_folder(temp, directory.name, False, source="second"):
                    self.fail("Reused incomplete transitions")

    def test_failed_refresh_restores_previous_buffer(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp) / "open_drawer"
            directory.mkdir()
            original = directory / "0.replay"
            original.write_bytes(b"original")
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                with replay_folder(tmp, directory.name, True, source="changed") as folder:
                    Path(folder).mkdir()
                    (Path(folder) / "0.replay").write_bytes(b"new")
                    raise RuntimeError("interrupted")
            self.assertEqual(original.read_bytes(), b"original")

    def test_refresh_rejects_unrelated_paths_and_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "turn_tap"
            directory.mkdir()
            keep = directory / "keep.txt"
            keep.write_text("preserve")
            (root / "alias").symlink_to(directory, target_is_directory=True)
            for task in ("..", ".", str(directory), "alias", "turn_tap"):
                with self.subTest(task=task), self.assertRaises(ValueError):
                    with replay_folder(root, task, True, source="test"):
                        self.fail("Unexpected replay destination")
            self.assertEqual(keep.read_text(), "preserve")
