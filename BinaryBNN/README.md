# Binary Bayesian neural networks

The Table 7 experiments in [the paper](https://arxiv.org/html/2612.09123v1)
use a CUDA device and the local [GWG sampler](GWG_release/samplers.py).
Install the [base dependencies](../requirements.txt) with a CUDA-enabled
PyTorch build. Extract [BinaryBNN_data.zip](https://drive.google.com/file/d/1qNSo7G0eqiZcwrCnvisTU1nmMgZmnnUb/view?usp=sharing)
into `BinaryBNN/data/`. For the blog dataset the loader expects
`data/blog/train.csv` and `data/blog/test.csv` relative to this directory.

From the repository root, run the cDMALA example with the local sampler name.

```bash
cd BinaryBNN
python bayesian_nn.py --dataset blog --sampler clangevin-mh
```

The original default command is `python bayesian_nn.py` (blog, Gibbs).
The dataset options are `blog`, `news`, `adult` and `compas`. Outputs are
`training_ll.npy` and `test_rmse.npy` under
`logs/{dataset}/{sampler}_{batchsize}_{seed}/`.
