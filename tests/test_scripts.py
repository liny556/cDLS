"""Fast CLI checks. The shell tests intercept Python before any training starts."""

from pathlib import Path
import subprocess
import tempfile
import unittest

from plt_pcd import metric_paths


ROOT = Path(__file__).resolve().parents[1]


def invocations(script, *args):
    stub = 'python() { printf "%s\\n" "$*"; }; source "$@"'
    with tempfile.TemporaryDirectory() as folder:
        output = subprocess.check_output(
            ["bash", "-c", stub, "bash", str(ROOT / script), *args], cwd=folder, text=True
        )
    return output.splitlines()


class ScriptTests(unittest.TestCase):
    def test_ebm_commands_stay_intact(self):
        first, second = invocations("ebm.sh")
        self.assertIn("--sampler cdmala --step_size 0.15", first)
        self.assertIn("--sampler dula --step_size 0.10", second)
        for line in (first, second):
            self.assertIn("--base_dist", line)
            self.assertTrue(line.endswith("--eval_every 5000 --eval_sampling_steps 10000"))

    def test_ais_forwards_checkpoint_and_keeps_defaults(self):
        command, = invocations("ais.sh", "--ckpt_path", "run.pt")
        self.assertIn("--eval_sampler cdula --eval_step_size 0.1", command)
        self.assertTrue(command.endswith("--ckpt_path run.pt"))

    def test_generation_directory_matches_data_file(self):
        command, = invocations("generate_data.sh")
        path = "./DATASETS/ising_dim_25_sigma_.25"
        self.assertIn(f"--save_dir {path} --data_file {path}/data.pkl", command)

    def test_explicit_sigma_does_not_fall_back_to_legacy(self):
        root = Path("results")
        new = metric_paths(root, "cdmala", 0.25, 100)
        self.assertEqual(new, (root / "rmse_cdmala_0.25_100.npy", root / "times_cdmala_0.25_100.npy"))
        self.assertEqual(metric_paths(root, "cdmala", None, 100)[0], root / "rmse_cdmala_0.1_100.npy")
        with self.assertRaisesRegex(ValueError, "--sigma"):
            metric_paths(root, "cdula", None, 100)


if __name__ == "__main__":
    unittest.main()
