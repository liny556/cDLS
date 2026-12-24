# Experiment guide

Run these commands from the repository root. Use separate directories for repeated runs
to avoid replacing logs and plots. Only load trusted checkpoints and pickle files.

## Ising experiments

### Sampling

Compare the estimated spin means with the reference values at each coupling strength.
The default run expects
`figs/ising_sample/gt_mean_dim5_sigma0.1_bias0.0.pt`, a vector of 25 spin means.
The reference tensor is external. Supply an existing tensor with
`--gt_mean_path`, or compute the exact mean locally.

```bash
python -m pip install -r requirements-ess.txt
python ising_sample.py --compute_gt_mean
```

The flag uses an existing tensor if present. Otherwise, the script enumerates
all spin configurations in batches and caches their probability-weighted mean.
A 5×5 lattice has 33,554,432 states. Enumeration is limited to 5×5 or smaller.
Use `--no_ess` to skip TensorFlow and the ESS plots. The default output folder
contains `log_rmse.pdf`, `mean.png`, timing arrays and per-sampler results.

### Learning interaction weights

Generate the training data once. The script waits for
generation to finish and reuses `DATASETS/ising_dim_25_sigma_.25/data.pkl`
if present. The original generator uses one million Gibbs steps.

```bash
bash generate_data.sh
python pcd.py --sampler cdula --cdula_step_size1 0.2 --cdula_step_size2 0.01
python pcd.py --sampler cdmala
python plt_pcd.py --samplers cdula cdmala --sigma 0.25 --sampling_steps 100
```

For cDULA learning, specify both step sizes explicitly. The example uses the
[published Ising learning settings](https://arxiv.org/html/2612.09123v1#A7.SS1).
For cDMALA, check the [step sizes](#cdmala-step-sizes) before comparing runs.

`pcd.py` writes `rmse_{sampler}_{sigma}_{sampling_steps}.npy` and
`times_{sampler}_{sigma}_{sampling_steps}.npy` under `figs/ising_learn/`.
The plotting command writes two PDFs there, one for iteration count and
one for runtime. If training used a different `--viz_every`, pass that value
to the plotter too. Without `--sigma` the plotter retains the historical
comparison of Gibbs, GWG and DULA at 0.25 with DMALA and cDMALA at 0.1.
It never substitutes a different file when metrics are missing.

## RBM experiments

Compare samples from a restricted Boltzmann machine (RBM) using runtime,
effective sample size (ESS) and maximum mean discrepancy (MMD).
For MNIST, torchvision downloads data to `../data/`. The script trains
an RBM or loads it from the cache.

```bash
python -m pip install -r requirements-ess.txt
python rbm_sample.py --data mnist
```

Read ESS from standard output. Generated images, `logmmd.pdf` and
`time_vs_logmmd.png` appear in `figs/rbm_sample/`.

## Deep EBM experiments

Train a deep energy-based model (EBM) on Static MNIST and use annealed
importance sampling (AIS) to estimate log likelihood.

**Compatibility note.** In a small CPU test with PyTorch 2.16.0, the
cDMALA training step with `--base_dist` stopped at `EBM.forward` in
`pcd_ebm_ema.py`. PyTorch's Bernoulli input check rejected a continuous
intermediate value. This can stop `ebm.sh` before it writes a checkpoint.
The model and its validation behavior are unchanged. The original PyTorch
1.9.1 environment has not been tested for this issue.

Place the three
files listed in the [dataset instructions](https://github.com/jmtomczak/vae_vampprior/blob/master/datasets/MNIST_static/README)
under `datasets/MNIST_static/`. The loader expects `binarized_mnist_train.amat`,
`binarized_mnist_valid.amat` and `binarized_mnist_test.amat`.

```bash
bash ebm.sh
bash ais.sh --eval_sampler cdmala --eval_step_size 0.15 \
  --ckpt_path figs/ebm/best_ckpt_static_mnist_cdmala_0.15.pt \
  --save_dir figs/ebm/ais_cdmala
```

The training script runs cDMALA at 0.15 and DULA at 0.10. The unmodified
`ais.sh` defaults refer to a separate cDULA checkpoint at 0.1.
The example selects cDMALA explicitly. `--eval_sampler` and `--eval_step_size`
identify the training run, while `--sampler` selects the AIS transition
(default GWG). Evaluation writes likelihoods to `log.txt` and sample images
to the chosen directory. Training and evaluation are compute-intensive.

## Binary Bayesian neural networks

See the [CUDA and data instructions](../BinaryBNN/README.md) to run the
binary network experiments with their own sampler module.

## cDMALA step sizes

The [released code](https://github.com/liny556/cDLS/tree/b4cf99a) and the
[published hyperparameters](https://arxiv.org/html/2612.09123v1#A7.SS1) differ
for cDMALA. Each pair lists the discrete step first and the continuous step
second. The commands above retain the released settings.

| cDMALA experiment | Released code | Paper |
| --- | --- | --- |
| Ising sampling | 0.4, 0.04 | 0.4, 0.2 |
| Ising learning | 0.2, 0.001 | 0.2, 0.01 |

## Dependencies

The [base dependencies](../requirements.txt) include the two versions
specified in the original README and the other imports used by these
entry points. The [ESS dependencies](../requirements-ess.txt) are a
compatible TensorFlow pair selected for setup. The original repository
did not provide a full environment lockfile.
