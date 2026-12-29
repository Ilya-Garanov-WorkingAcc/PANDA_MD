"""Full PANDA example using ONE packaged deterministic synthetic ProfileSet.

Run from the repository root after installing panda-md 0.1.3 and
its plot extra:
    python examples/figures/how_to_use_panda.py
    python examples/figures/how_to_use_panda.py --all-shapes

The data were independently constructed from the exact roll equation at
PANDA_2.0 commit eff655eef267bfdcc0b18c7e45f719b5c6af31ed.
No molecular-dynamics trajectory was used. Eight synthetic independent noise
realizations exercise the ProfileSet / fit_blocks API but are NOT MD time blocks.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec

import panda_md as panda

HERE = Path(__file__).resolve().parent
INPUT = HERE.parent / "data" / "how_to_use_roll_blocks.npz"
OUTPUT = HERE / "demo_results"
SOURCE_COMMIT = "eff655eef267bfdcc0b18c7e45f719b5c6af31ed"


def compare_slit_shapes(
    pore: panda.SlitPore, profile: panda.DensityProfile, spec: panda.FitSpec
) -> panda.ShapeComparison:
    names = pore.shape_names()
    curved = panda.compare_shapes(pore, profile, spec, shape_names=[n for n in names if n != "layer"])
    # Fixing phi leaves the layer with no free parameters. Evaluate its profile at that phi.
    layer_spec = spec.model_copy(update={"optimize": ()})
    layer = panda.compare_shapes(pore, profile, layer_spec, shape_names=["layer"])
    rows = sorted(
        (*curved.rows, *layer.rows),
        key=lambda row: (not (row.result and row.result.feasible), row.result.loss if row.result else float("inf")),
    )
    return panda.ShapeComparison(pore_name=pore.name, rows=tuple(rows))


def make_figure(
    roll: panda.InterfaceModel,
    result: panda.FitResult,
    comparison: panda.ShapeComparison,
    block_fits: panda.FitResultSet,
    profiles: panda.ProfileSet,
) -> Figure:
    """All three panels use PANDA results from the SAME saved ProfileSet."""
    plt.style.use(HERE / "scientific.mplstyle")
    fig = plt.figure(figsize=(17.5 / 2.54, 11.0 / 2.54))
    gs = GridSpec(
        2,
        2,
        figure=fig,
        height_ratios=[1.15, 1],
        width_ratios=[1.05, 1],
        hspace=0.40,
        wspace=0.40,
        left=0.14,
        right=0.97,
        top=0.90,
        bottom=0.135,
    )
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])

    z = result.coordinate
    error = profiles.sem() / 30.0
    ax0.fill_between(z, result.data - error, result.data + error, color="#356c98", alpha=0.19, linewidth=0)
    fit_z = np.linspace(-0.5, 0.5, 801)
    ax0.plot(
        fit_z, roll.profile(fit_z, **result.values), "--", color="#a84248", linewidth=1.15, label="Roll fit", zorder=4
    )
    ax0.plot(
        z,
        result.data,
        "o",
        mfc="none",
        mec="#225e8c",
        mew=0.75,
        markersize=3.8,
        markevery=4,
        label="Mean profile",
        zorder=2,
    )
    ax0.set_xlabel(r"$z/H$")
    ax0.set_ylabel(r"$\rho / \rho_{\mathrm{bulk}}$")
    ax0.set_xlim(-0.54, 0.54)
    ax0.set_xticks([-0.5, 0, 0.5])
    ax0.set_ylim(0, 0.68)
    ax0.legend(loc="lower center")

    rows = [row for row in comparison.rows if row.result is not None]
    skipped = [row for row in comparison.rows if row.result is None]
    names = [row.shape_name.title() for row in (*rows, *skipped)]
    losses = [row.result.loss for row in rows]
    indices = np.arange(len(names))
    best_loss = min(losses)
    ratios = np.asarray(losses) / best_loss
    ax1.axvspan(1, 1.02, color="#dbeaf4")
    ax1.set_xscale("log")
    ax1.set_xlim(0.72, max(ratios) * 1.55)
    ax1.set_xticks([1, 10, 100, 500], labels=["1", "10", "100", "500"])
    ax1.minorticks_off()

    ax1.set_ylim(-0.6, len(names) - 0.4)
    ax1.set_yticks(indices, names, fontsize=8)
    ax1.invert_yaxis()
    for i in indices:
        ax1.axhline(i, color="#d5dbe0", linewidth=0.6, zorder=0)
    ax1.set_xlabel(r"$L_1/L_{1,\min}$")
    for i, value in enumerate(ratios):
        near = value <= 1.02
        ax1.plot(
            value,
            i,
            "D",
            markersize=5,
            color="#225e8c",
            markerfacecolor="#225e8c" if near else "white",
            markeredgecolor="#225e8c",
            markeredgewidth=0.9,
            zorder=3,
        )
    for i in range(len(rows), len(names)):
        ax1.text(
            0.5,
            i,
            "No feasible start",
            transform=ax1.get_yaxis_transform(),
            ha="center",
            va="center",
            fontsize=8,
            color="#68747d",
            bbox=dict(facecolor="white", edgecolor="none", pad=1.5),
            zorder=4,
        )

    # Inset: the three lowest-loss shapes on a linear scale.
    close = ["roll", "perforation", "doughnut"]
    by_name = {row.shape_name: row for row in rows}
    if all(n in by_name for n in close):
        axi = ax1.inset_axes([0.50, 0.625, 0.475, 0.325])
        vals = [by_name[n].result.loss / best_loss for n in close]
        axi.axvspan(1, 1.02, color="#dbeaf4", zorder=0)
        for j in range(len(close)):
            axi.axhline(j, color="#d5dbe0", linewidth=0.5, zorder=0.5)
        for j, v in enumerate(vals):
            near = v <= 1.02
            axi.plot(
                v,
                j,
                "D",
                markersize=4,
                color="#225e8c",
                markerfacecolor="#225e8c" if near else "white",
                markeredgecolor="#225e8c",
                markeredgewidth=0.8,
                zorder=3,
            )
        axi.set_xlim(0.965, 1.24)
        axi.set_ylim(len(close) - 0.5, -0.5)
        axi.set_yticks(range(len(close)), ["Roll", "Perforation", "Doughnut"], fontsize=7)
        axi.set_xticks([1.0, 1.1, 1.2])
        axi.tick_params(
            axis="both", which="both", direction="in", labelsize=7, width=0.6, length=2.5, top=True, right=True
        )
        axi.set_xlabel(r"$L_1/L_{1,\min}$", fontsize=7.5, labelpad=1.0)
        for sp in axi.spines.values():
            sp.set_linewidth(0.6)
        axi.patch.set_edgecolor("black")

    x = np.arange(1, len(block_fits.results) + 1)
    thetas = block_fits.values("theta")
    m, sem = block_fits.mean("theta"), block_fits.sem("theta")
    ax2.axhspan(m - sem, m + sem, color="#dbeaf4", label="Mean ± SEM")
    ax2.plot(x, thetas, "o", color="#225e8c", markersize=4, label="Replicate fit")
    ax2.axhline(120.0, color="#555555", linewidth=1, linestyle="--", label="Input 120°")
    ax2.set_xticks(x)
    ax2.set_xlabel("Synthetic realisation")
    ax2.set_ylabel(r"$\theta$ (°)")
    ax2.set_ylim(float(np.min(thetas)) - 0.30, float(np.max(thetas)) + 0.12)
    ax2.legend(ncol=3, loc="lower center", fontsize=7.5, columnspacing=1)
    for letter, ax in zip("abc", (ax0, ax1, ax2), strict=True):
        ax.text(0, 1.05, f"({letter})", transform=ax.transAxes, fontsize=9)
    return fig


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-shapes", action="store_true", help="also fit every slit morphology")
    args = parser.parse_args()

    pore = panda.SlitPore(width_nm=8.0, length_nm=16.0)
    profiles = panda.ProfileSet.load(INPUT)
    roll = pore.interface("roll")
    mean_profile = profiles.mean()
    spec = panda.FitSpec(density_bulk_per_nm3=30.0, fixed={"phi": 0.50}, starts_per_parameter=20)

    result = roll.fit(mean_profile, density_bulk_per_nm3=30.0, fixed={"phi": 0.50}, starts_per_parameter=20)
    comparison = compare_slit_shapes(pore, mean_profile, spec)
    block_fits = panda.fit_blocks(roll, profiles, spec)

    assert profiles.block_count == 8

    assert len(comparison.rows) == 6
    assert 90.0 < result.values["theta"] <= 180.0

    print("PANDA version:", panda.__version__)
    print("Mean-profile fit:\n", result)
    print("Comparison, same profile:\n", comparison)
    print("Block estimates, same ProfileSet:\n", block_fits)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig = make_figure(roll, result, comparison, block_fits, profiles)
    for suffix in ("pdf", "png"):
        fig.savefig(OUTPUT / f"fig_how_to_use_panda.{suffix}", dpi=600, bbox_inches=None, facecolor="white")
    plt.close(fig)

    report = {
        "origin": "PANDA_2.0 source-verified API; deterministic synthetic ProfileSet, not MD",
        "source_commit": SOURCE_COMMIT,
        "panda_version": panda.__version__,
        "density_bulk_per_nm3": 30.0,
        "fixed_phi": 0.50,
        "starts_per_parameter": 20,
        "indistinguishable": list(comparison.indistinguishable),
        "blocks": profiles.block_count,
        "mean_fit": {
            "theta": float(result.values["theta"]),
            "delta": float(result.values["delta"]),
            "phi": float(result.values["phi"]),
            "loss": float(result.loss),
            "flags": list(result.problems()),
        },
        "comparison": [
            {
                "shape": row.shape_name,
                "loss": None if row.result is None else float(row.result.loss),
                "skipped_reason": row.skipped_reason,
            }
            for row in comparison.rows
        ],
        "block_theta_deg": block_fits.values("theta").tolist(),
        "block_mean_theta_deg": block_fits.mean("theta"),
        "block_sd_theta_deg": block_fits.std("theta"),
        "block_sem_theta_deg": block_fits.sem("theta"),
    }
    (OUTPUT / "how_to_use_panda_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.all_shapes:
        print("Full six-shape comparison (same input):\n", comparison)
    print(f"Output figure: {OUTPUT / 'fig_how_to_use_panda.pdf'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")
    main()
