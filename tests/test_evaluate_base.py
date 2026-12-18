import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zlib import crc32

from scripts import evaluate_base as base


class BaseDeviceTests(unittest.TestCase):
    def test_seed_selection(self):
        seeds = [crc32(label.encode()) for label in ("first", "second")]
        expected = [(task, seed) for seed in seeds for task in base.PROTOCOL["base_tasks"]]
        self.assertEqual(list(base.cells(seeds)), expected)
        with self.assertRaisesRegex(ValueError, "unique"):
            list(base.cells(seeds + seeds))

    def test_requested_physical_device_is_used_and_completed_cell_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            checkpoint = root / "policy"
            checkpoint.write_bytes(b"fixture")
            config = base.ROOT / "configs" / base.CONFIGS["standard"]
            args = SimpleNamespace(
                work=root / "work",
                model_path=checkpoint,
                base_test=root,
                variant="standard",
                config=config,
                gpus=[1],
                min_free_mib=1024,
            )
            task, seed = next(base.cells([crc32(self.id().encode())]))
            uuid = "GPU-test-device"

            def evaluate(command, **kwargs):
                self.assertEqual(kwargs["env"]["CUDA_VISIBLE_DEVICES"], uuid)
                output = Path(command[command.index("--output-json") + 1])
                episodes = [{"episode": i, "success": 0, "length": 1} for i in range(base.EPISODES)]
                result = dict(
                    tasks=[task],
                    seed=seed,
                    variant="standard",
                    eval_episodes=base.EPISODES,
                    start_episode=0,
                    episode_length=25,
                    evaluation_protocol={"place_with_mean": False},
                    cameras=base.PROTOCOL["cameras"],
                    model={"sha256": base.digest(checkpoint)},
                    configs={k: {"sha256": v} for k, v in base.config_hashes(config).items()},
                    episodes={task: episodes},
                    success={task: 0},
                    raw_success_percent={task: 0},
                )
                output.write_text(json.dumps(result))

            with patch.object(
                base.subprocess, "check_output", side_effect=[uuid + ", 512", uuid + ", 2048"]
            ) as query, patch.object(base.time, "sleep") as wait, patch.object(
                base.subprocess, "run", side_effect=evaluate
            ) as run:
                base.execute(args, [(task, seed)])
                base.execute(args, [(task, seed)])
                self.assertEqual(query.call_count, 2)
                for call in query.call_args_list:
                    self.assertEqual(call.args[0][:3], ["nvidia-smi", "-i", str(args.gpus[0])])
                wait.assert_called_once()
                run.assert_called_once()
            record = json.loads(
                (base.cell_dir(args.work, "standard", task, seed) / "run.json").read_text()
            )
            self.assertEqual((record["gpu_index"], record["gpu_uuid"]), (args.gpus[0], uuid))
            path = base.cell_dir(args.work, "standard", task, seed) / "result.json"
            result = json.loads(path.read_text())
            result.pop("evaluation_protocol")
            path.write_text(json.dumps(result))
            with self.assertRaisesRegex(ValueError, "Point-cloud frame"):
                base.execute(args, [(task, seed)])
