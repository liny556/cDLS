"""Plot Ising learning metrics from pcd.py."""

import argparse
from pathlib import Path


# The original comparison used two different sigmas. Preserve it only when
# --sigma is omitted, and identify the settings explicitly in the legend.
LEGACY_SIGMAS = {"gibbs": 0.25, "gwg": 0.25, "dmala": 0.1, "dula": 0.25, "cdmala": 0.1}
LABELS = {"gibbs": "Gibbs-1", "gwg": "GWG-1", "dmala": "DMALA", "dula": "DULA",
          "cdmala": "cDMALA", "cdula": "cDULA"}


def metric_paths(directory, sampler, sigma, sampling_steps):
    if sigma is None:
        if sampler not in LEGACY_SIGMAS:
            raise ValueError(f"Specify --sigma for {sampler}.")
        sigma = LEGACY_SIGMAS[sampler]
    suffix = f"{sampler}_{sigma}_{sampling_steps}.npy"
    return directory / f"rmse_{suffix}", directory / f"times_{suffix}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save_dir", type=Path, default=Path("figs/ising_learn"))
    parser.add_argument("--samplers", nargs="+", choices=list(LABELS), default=list(LEGACY_SIGMAS))
    parser.add_argument("--sigma", type=float, help="Use one training sigma for every selected sampler")
    parser.add_argument("--sampling_steps", type=int, default=100)
    parser.add_argument("--viz_every", type=int, default=1000)
    args = parser.parse_args()

    pairs = []
    for sampler in args.samplers:
        try:
            rmse, times = metric_paths(args.save_dir, sampler, args.sigma, args.sampling_steps)
        except ValueError as exc:
            parser.error(str(exc))
        for path in (rmse, times):
            if not path.is_file():
                parser.error(f"Missing {path}. Match --samplers, --sigma and --sampling_steps to pcd.py.")
        label = LABELS[sampler]
        if args.sigma is None:
            label += f" (σ={LEGACY_SIGMAS[sampler]})"
        pairs.append((label, rmse, times))

    import matplotlib.pyplot as plt
    import numpy as np
    import seaborn as sns

    sns.set(color_codes=True)
    sns.set_style("whitegrid")
    plt.rcParams.update({"figure.autolayout": True})
    curves = []
    for label, rmse, times in pairs:
        y, elapsed = np.log(np.load(rmse)), np.load(times)
        if y.shape != elapsed.shape:
            parser.error(f"Unequal metric lengths for {rmse} and {times}")
        curves.append((label, y, elapsed))

    suffix = ".1" if args.sigma is None else f"sigma_{args.sigma}_{args.sampling_steps}"
    for prefix, xlabel in (("logrmse", "Iters"), ("time_logrmse", "Runtime (s)")):
        fig, ax = plt.subplots()
        for label, y, elapsed in curves:
            x = elapsed if prefix == "time_logrmse" else np.arange(len(y)) * args.viz_every
            ax.plot(x, y, lw=2, label=label)
        ax.set_xlabel(xlabel, fontsize=17)
        ax.set_ylabel("log RMSE", fontsize=17)
        ax.tick_params(labelsize=17)
        ax.legend(fontsize=18)
        ax.set_xlim(left=0, right=1500 if prefix == "time_logrmse" else None)
        fig.savefig(args.save_dir / f"{prefix}_{suffix}.pdf")
        plt.close(fig)


if __name__ == "__main__":
    main()
