"""Small offline checks for environments with the experiment dependencies."""

from importlib.util import find_spec
import itertools
import os
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest


REQUIRED = ("torch", "torchvision", "numpy", "scipy", "matplotlib", "igraph", "tqdm", "seaborn")


@unittest.skipUnless(all(find_spec(name) for name in REQUIRED), "Install requirements.txt")
class ExperimentTests(unittest.TestCase):
    def test_reference_against_original_spin_sum(self):
        import torch
        import ising_sample
        from rbm import LatticeIsingModel

        model = LatticeIsingModel(3, 0.1, 0.2)
        spins = torch.tensor(list(itertools.product([-1., 1.], repeat=9)))
        weights = torch.exp(((spins @ model.J) * spins).sum(-1) + (0.2 * spins).sum(-1))
        reference = (spins * (weights / weights.sum())[:, None]).sum(0)
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(save_dir=folder, dim=3, sigma=0.1, bias=0.2,
                                   gt_mean_path=None, compute_gt_mean=False)
            with self.assertRaisesRegex(FileNotFoundError, "--gt_mean_path"):
                ising_sample.get_gt_mean(args, model)
            args.compute_gt_mean = True
            actual = ising_sample.get_gt_mean(args, model)
            self.assertTrue(torch.allclose(actual, reference, atol=1e-6))
            args.compute_gt_mean = False
            self.assertTrue(torch.equal(ising_sample.get_gt_mean(args, model).cpu(), actual))
        with self.assertRaisesRegex(ValueError, "--gt_mean_path"):
            ising_sample.exact_gt_mean(LatticeIsingModel(6))

    def test_checkpoint_precedence(self):
        from eval_ais import checkpoint_path

        args = SimpleNamespace(ckpt_path=None, save_dir="runs", dataset_name="static_mnist",
                               eval_sampler="cdula", eval_step_size=0.1)
        self.assertEqual(checkpoint_path(args), "runs/best_ckpt_static_mnist_cdula_0.1.pt")
        args.ckpt_path = "actual.pt"
        self.assertEqual(checkpoint_path(args), "actual.pt")

    def test_ising_learning_both_samplers(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder) / "data.pkl"
            with data.open("wb") as f:
                pickle.dump(np.eye(4, 9), f)
            for sampler in ("cdmala", "cdula"):
                command = [sys.executable, "pcd.py", "--sampler", sampler, "--save_dir", folder,
                           "--data_file", str(data), "--dim", "3", "--batch_size", "2",
                           "--buffer_size", "2", "--n_iters", "1", "--sampling_steps", "1"]
                if sampler == "cdula":
                    command += ["--cdula_step_size1", "0.2", "--cdula_step_size2", "0.01"]
                subprocess.run(command, check=True, env=dict(os.environ, MPLBACKEND="Agg"),
                               stdout=subprocess.DEVNULL, timeout=90)
                rmse = np.load(Path(folder) / f"rmse_{sampler}_0.25_1.npy")
                self.assertTrue(rmse.size and np.isfinite(rmse).all())
            subprocess.run(
                [sys.executable, "plt_pcd.py", "--save_dir", folder, "--sigma", "0.25",
                 "--sampling_steps", "1", "--samplers", "cdula", "cdmala"],
                check=True, env=dict(os.environ, MPLBACKEND="Agg"), timeout=90,
            )
            for prefix in ("logrmse", "time_logrmse"):
                plot = Path(folder) / f"{prefix}_sigma_0.25_1.pdf"
                self.assertTrue(plot.read_bytes().startswith(b"%PDF"))


if __name__ == "__main__":
    unittest.main()
