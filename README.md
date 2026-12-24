# Accelerating Discrete Langevin Samplers via Continuous Intermediates

**Guangyu Li and Ruqi Zhang** · AAAI 2027 · ProML 2026 Workshop

[Paper](https://arxiv.org/abs/2612.09123) · [Experiment guide](docs/experiments.md) · [Sampler implementation](samplers.py) · [Citation](#citation-and-credits)

cDLS takes a gradient step in continuous space before proposing a discrete update.
The two variants are cDULA (unadjusted) and cDMALA (Metropolis-adjusted).
Both use `cLangevinSampler` in [samplers.py](samplers.py).

[![cDLS follows the gradient from a discrete state into continuous space, constructs a discrete proposal, and updates the sample.](docs/assets/cdls-overview.png)](https://arxiv.org/html/2612.09123v1#Sx1.F1)

## Quick start

Run from the repository root. Use Python 3.9 on a platform with wheels for
the original PyTorch 1.9.1 and torchvision 0.10.1 releases.

```bash
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ising_sample.py --dim 3 --n_steps 20 --compute_gt_mean --no_ess --save_dir figs/smoke
```

This small offline check enumerates all 512 states on a 3×3 lattice and
runs five samplers. Look for `figs/smoke/log_rmse.pdf` and `mean.png`.
For effective sample size (ESS) and RBM sampling, also install
`python -m pip install -r requirements-ess.txt`.

## Experiments

| Experiment | What to measure | Entry points |
| --- | --- | --- |
| [Ising experiments](docs/experiments.md#ising-experiments) | Spin mean estimation and recovery of interaction weights | [Sampling](ising_sample.py) · [Data generation](generate_data.sh) · [Learning](pcd.py) · [Plots](plt_pcd.py) |
| [RBM experiments](docs/experiments.md#rbm-experiments) | Sample quality, effective sample size and runtime | [Sampling](rbm_sample.py) |
| [Deep EBM experiments](docs/experiments.md#deep-ebm-experiments) | Log likelihood estimated by annealed importance sampling | [Training](ebm.sh) · [Evaluation](ais.sh) |
| [Binary Bayesian neural networks](BinaryBNN/README.md) | Training log likelihood and test error | [Training and evaluation](BinaryBNN/bayesian_nn.py) |

The [experiment guide](docs/experiments.md) lists inputs, output paths,
and differences between the released settings and the paper. Run
`python -m unittest discover -s tests -v` for offline checks.

## Citation and credits

```bibtex
@article{li2026cdls,
  title = {Accelerating Discrete Langevin Samplers via Continuous Intermediates},
  author = {Li, Guangyu and Zhang, Ruqi},
  journal = {arXiv preprint arXiv:2612.09123},
  year = {2026}
}
```

This code builds on [Gibbs With Gradients](https://github.com/wgrathwohl/GWG_release)
and the [discrete Langevin implementation](https://github.com/ruqizhang/discrete-langevin).
The binary network experiments use the bundled [GWG code](BinaryBNN/GWG_release/README.md).
