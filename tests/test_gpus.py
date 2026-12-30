import os
import subprocess
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ekido_models import gpus


class GpuPlanTests(unittest.TestCase):
    def test_plan_waves_one_gpu(self):
        self.assertEqual(
            gpus.plan_waves(["qwen", "gemma"], 1),
            [[(0, "qwen")], [(0, "gemma")]],
        )
        self.assertEqual(
            gpus.plan_waves(["control", "loops"], 1),
            [[(0, "control")], [(0, "loops")]],
        )
        self.assertEqual(
            gpus.plan_waves(["control", "plus_2k", "plus_8k"], 1),
            [[(0, "control")], [(0, "plus_2k")], [(0, "plus_8k")]],
        )

    def test_plan_waves_two_gpus(self):
        self.assertEqual(
            gpus.plan_waves(["qwen", "gemma"], 2),
            [[(0, "qwen"), (1, "gemma")]],
        )
        self.assertEqual(
            gpus.plan_waves(["control", "loops"], 2),
            [[(0, "control"), (1, "loops")]],
        )
        self.assertEqual(
            gpus.plan_waves(["control", "plus_2k", "plus_8k"], 2),
            [[(0, "control"), (1, "plus_2k")], [(0, "plus_8k")]],
        )

    def test_plan_waves_caps_at_two_and_rejects_zero(self):
        self.assertEqual(
            gpus.plan_waves(["a", "b", "c"], 4),
            [[(0, "a"), (1, "b")], [(0, "c")]],
        )
        self.assertEqual(gpus.plan_waves([], 1), [])
        with self.assertRaises(ValueError):
            gpus.plan_waves(["a"], 0)

    def test_teacher_plan(self):
        two = gpus.teacher_plan(2)
        self.assertEqual(two["run"], ["26b", "31b"])
        self.assertEqual(two["skip"], {})
        self.assertEqual(two["parallel"], 4)
        self.assertEqual(two["ctx_size"], 8192)
        self.assertEqual(two["split_args"], ["--split-mode", "layer", "--tensor-split", "1,1"])
        self.assertEqual(two["n_gpu_layers"], [999])

        one = gpus.teacher_plan(1)
        self.assertEqual(one["run"], ["26b"])
        self.assertEqual(one["skip"], {"31b": "needs two GPUs"})
        self.assertEqual(one["parallel"], 2)
        self.assertEqual(one["ctx_size"], 4096)
        self.assertEqual(one["split_args"], [])
        self.assertEqual(one["n_gpu_layers"], sorted(one["n_gpu_layers"], reverse=True))
        self.assertEqual(one["n_gpu_layers"][-1], 0)
        self.assertIn(999, one["n_gpu_layers"])

        with self.assertRaises(ValueError):
            gpus.teacher_plan(0)

    def test_has_time_for_next(self):
        self.assertTrue(gpus.has_time_for_next(5400, 3600, 1800))
        self.assertFalse(gpus.has_time_for_next(5399, 3600, 1800))
        self.assertTrue(gpus.has_time_for_next(1800, 1800))
        self.assertFalse(gpus.has_time_for_next(1799, 1800))

    def test_count_gpus_uses_nvidia_smi_then_torch(self):
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            self.assertEqual(
                gpus.count_gpus(
                    run_fn=lambda *a, **k: SimpleNamespace(stdout="Tesla T4\nTesla T4\n"),
                    torch_count_fn=lambda: 9,
                ),
                2,
            )
            self.assertEqual(
                gpus.count_gpus(
                    run_fn=lambda *a, **k: SimpleNamespace(stdout="Tesla T4\n"),
                    torch_count_fn=lambda: 9,
                ),
                1,
            )

            def fail(*args, **kwargs):
                raise FileNotFoundError("nvidia-smi")

            self.assertEqual(gpus.count_gpus(run_fn=fail, torch_count_fn=lambda: 1), 1)
            self.assertEqual(
                gpus.count_gpus(
                    run_fn=lambda *a, **k: (_ for _ in ()).throw(subprocess.CalledProcessError(1, "nvidia-smi")),
                    torch_count_fn=lambda: 2,
                ),
                2,
            )

        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False):
            self.assertEqual(
                gpus.count_gpus(
                    run_fn=lambda *a, **k: SimpleNamespace(stdout="Tesla T4\n"),
                    torch_count_fn=lambda: 2,
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
