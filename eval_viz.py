"""
Track PSNR / SSIM progress across training by comparing the
fake_<epoch>.png / ehcd_<epoch>.png grids saved in <save_path>/viz/
during validation.

Each fake_<epoch>.png and ehcd_<epoch>.png is a make_grid() of the
first validation batch, saved via save_image() (values in [0, 1]),
so they load as normal 0-255 PNGs.

Usage:
    python eval_viz_progress.py --viz-dir save/v1/viz
    python eval_viz_progress.py --viz-dir save/v1/viz --plot progress.png
"""

import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.imqual_utils import getPSNR, getSSIM


def main():
    parser = argparse.ArgumentParser(description="PSNR/SSIM progress over training")
    parser.add_argument("--viz-dir", required=True, type=str,
                        help="path to <save_path>/viz directory")
    parser.add_argument("--plot", default="", type=str,
                        help="optional path to save a PSNR/SSIM-vs-epoch plot (png)")
    args = parser.parse_args()

    viz_dir = Path(args.viz_dir)
    if not viz_dir.exists():
        raise FileNotFoundError(f"viz dir '{viz_dir}' does not exist.")

    # Find all fake_<epoch>.png and pull out the epoch number
    fake_paths = sorted(
        viz_dir.glob("fake_*.png"),
        key=lambda p: int(re.search(r"fake_(\d+)\.png", p.name).group(1)),
    )

    if not fake_paths:
        raise RuntimeError(f"No fake_<epoch>.png files found in '{viz_dir}'.")

    epochs, psnrs, ssims = [], [], []

    for fake_path in fake_paths:
        epoch = int(re.search(r"fake_(\d+)\.png", fake_path.name).group(1))
        ehcd_path = viz_dir / f"ehcd_{epoch}.png"

        if not ehcd_path.exists():
            print(f"!! Skipping epoch {epoch}: missing {ehcd_path.name}")
            continue

        fake_im = Image.open(fake_path).convert("RGB")
        ehcd_im = Image.open(ehcd_path).convert("RGB")

        fake_np = np.array(fake_im)
        ehcd_np = np.array(ehcd_im)

        if fake_np.shape != ehcd_np.shape:
            print(f"!! Skipping epoch {epoch}: shape mismatch "
                  f"{fake_np.shape} vs {ehcd_np.shape}")
            continue

        # SSIM on RGB
        ssim = getSSIM(ehcd_np, fake_np)

        # PSNR on grayscale (L channel), matching measure_ssim_psnr.py
        fake_l = np.array(fake_im.convert("L"))
        ehcd_l = np.array(ehcd_im.convert("L"))
        psnr = getPSNR(ehcd_l, fake_l)

        epochs.append(epoch)
        psnrs.append(psnr)
        ssims.append(ssim)

        print(f"Epoch {epoch:4d}  PSNR={psnr:6.3f} dB  SSIM={ssim:.4f}")

    epochs = np.array(epochs)
    psnrs = np.array(psnrs)
    ssims = np.array(ssims)

    if len(epochs) == 0:
        print("No valid epoch pairs found.")
        return

    best_idx = int(np.argmax(psnrs))
    print("\n==== Summary ====")
    print(f"Epochs evaluated: {len(epochs)} "
          f"(range {epochs.min()}..{epochs.max()})")
    print(f"Best PSNR: {psnrs[best_idx]:.3f} dB at epoch {epochs[best_idx]} "
          f"(SSIM={ssims[best_idx]:.4f})")
    print(f"Final epoch ({epochs[-1]}): PSNR={psnrs[-1]:.3f} dB, SSIM={ssims[-1]:.4f}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax1 = plt.subplots(figsize=(8, 5))

        ax1.plot(epochs, psnrs, color="tab:blue", label="PSNR (dB)")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("PSNR (dB)", color="tab:blue")
        ax1.tick_params(axis="y", labelcolor="tab:blue")

        ax2 = ax1.twinx()
        ax2.plot(epochs, ssims, color="tab:orange", label="SSIM")
        ax2.set_ylabel("SSIM", color="tab:orange")
        ax2.tick_params(axis="y", labelcolor="tab:orange")

        fig.suptitle("Validation-grid PSNR / SSIM vs epoch")
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"\n>>> Saved plot to {args.plot}")


if __name__ == "__main__":
    main()