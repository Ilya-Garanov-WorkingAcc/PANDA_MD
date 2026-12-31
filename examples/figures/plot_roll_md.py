"""Fit and plot the saved PANDA profiles of the slit-roll trajectory."""

import argparse
import json
from collections.abc import Mapping
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from how_to_use_panda import compare_slit_shapes
from matplotlib.axes import Axes
from numpy.lib.npyio import NpzFile

from panda_md import FitSpec, InterfaceModel, ProfileSet, SlitPore, fit_blocks

HERE = Path(__file__).resolve().parent


def plot_roll_section(ax: Axes, frame: NpzFile, model: InterfaceModel, values: Mapping[str, float]) -> None:
    """Overlay the mean-profile prediction on the centred 1-nm slice at 20 ns."""
    length, height = float(frame["length"]), float(frame["width"])
    for key, color in [("decane", "#6ea6c9"), ("water", "#bc4d45")]:
        ax.scatter(*frame[key].T, s=1.9, color=color, alpha=0.64, linewidths=0, rasterized=True)
    for wall in (-height / 2, height / 2):
        ax.axhline(wall, color="#65727a", lw=1.4)

    # The band spans y, so its model area fraction equals its x-width divided by Lx.
    edge = np.nextafter(0.5 - values["delta"], 0.0)
    u = np.linspace(-edge, edge, 301)
    half_width = length * model.profile(u, **values) / 2
    z = u * height
    ax.plot(np.r_[-half_width, half_width[::-1], -half_width[0]], np.r_[z, z[::-1], z[0]], color="#182e43", lw=1.35)
    ax.set(
        xlim=(-length / 2, length / 2),
        ylim=(-height / 2 - 0.32, height / 2 + 0.32),
        xlabel="$x$ (nm)",
        ylabel="$z$ (nm)",
        xticks=[-8, -4, 0, 4, 8],
        yticks=[-4, -2, 0, 2, 4],
        aspect="equal",
    )


def run(directory: Path, figure: Path, *, detect_equilibration: bool = False) -> None:
    figure.parent.mkdir(parents=True, exist_ok=True)
    meta = json.loads((directory / "roll_md_metadata.json").read_text(encoding="utf-8"))
    profiles = ProfileSet.load(directory / "roll_md_profiles.npz")
    pore = SlitPore.model_validate(meta["pore"])
    model = pore.interface("roll")
    densities = meta["bulk_density_per_nm3"]
    mean_profile = profiles.mean()
    result = model.fit(mean_profile, density_bulk_per_nm3=densities[1], starts_per_parameter=20)
    blocks = fit_blocks(model, profiles, result.spec)
    early = ProfileSet.load(directory / "roll_md_profiles_early.npz")
    early_blocks = fit_blocks(model, early, result.spec)
    assert len(blocks.results) == 10
    spec = FitSpec(density_bulk_per_nm3=densities[1], fixed={"phi": result.values["phi"]}, starts_per_parameter=20)
    comparison = compare_slit_shapes(pore, mean_profile, spec)
    angles = blocks.values("theta")
    early_angles = early_blocks.values("theta")
    midpoint = (blocks.block_start_ps + blocks.block_stop_ps) / 2000
    early_midpoint = (early_blocks.block_start_ps + early_blocks.block_stop_ps) / 2000
    summary = {
        "fit": dict(result.values),
        "loss": result.loss,
        "flags": result.problems(),
        "block_mean_deg": blocks.mean("theta"),
        "block_sd_deg": blocks.std("theta"),
        "block_flags": [r.problems() for r in blocks.results],
        "bulk_sensitivity_deg": [
            model.fit(mean_profile, density_bulk_per_nm3=d, starts_per_parameter=20).values["theta"] for d in densities
        ],
        "shape_losses": {r.shape_name: r.result.loss if r.result else None for r in comparison.rows},
        "shape_skip_reasons": {r.shape_name: r.skipped_reason for r in comparison.rows if r.skipped_reason},
        "indistinguishable": comparison.indistinguishable,
    }
    if detect_equilibration:
        from red import detect_equilibration_init_seq, detect_equilibration_window

        series = np.r_[early_angles, angles]
        starts_ns = np.r_[early_blocks.block_start_ps, blocks.block_start_ps] / 1000
        diagnostics = {}
        for label, detector in (
            ("bartlett_window", detect_equilibration_window),
            ("initial_sequence", detect_equilibration_init_seq),
        ):
            index, inefficiency, size = detector(series, method="min_sse", plot=False)
            diagnostics[label] = {
                "first_block_index": int(index),
                "cutoff_ns": float(starts_ns[index]),
                "statistical_inefficiency": float(inefficiency),
                "effective_sample_size": float(size),
            }
        summary["red_min_sse"] = diagnostics

    plt.style.use(HERE / "scientific.mplstyle")
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(17.5 / 2.54, 11.0 / 2.54))
    fig.subplots_adjust(left=0.10, right=0.975, bottom=0.115, top=0.935, wspace=0.36, hspace=0.42)
    a.plot(result.coordinate, result.data, color="#225e8c", lw=1.1, label="MD mean profile", zorder=2)
    fit_z = np.linspace(-0.5, 0.5, 801)
    a.plot(fit_z, model.profile(fit_z, **result.values), "--", color="#a84248", lw=1.2, label="Roll fit", zorder=4)
    a.set(
        xlabel=r"$z/H$", ylabel=r"$\rho/\rho_{\mathrm{bulk}}$", xlim=(-0.53, 0.53), xticks=[-0.5, -0.25, 0, 0.25, 0.5]
    )
    a.legend(loc="lower center")
    start, stop = meta["start_ns"], meta["stop_ns"]
    mean, sd = blocks.mean("theta"), blocks.std("theta")
    b.axvspan(start, stop, color="#f0f5f7", zorder=0)
    b.fill_between([start, stop], mean - sd, mean + sd, color="#bad7e5", zorder=1)
    b.hlines(result.values["theta"], start, stop, color="#a84248", ls="--", lw=1.2)
    b.plot(early_midpoint, early_angles, "o", mfc="white", mec="#225e8c", ms=4)
    b.plot(midpoint, angles, "o", color="#225e8c", ms=4)
    b.axvline(start, color="#708895", lw=0.8, ls=":")
    b.set(xlabel="Time (ns)", ylabel=r"$\theta$ (°)", xlim=(0, 20), xticks=[0, 5, 10, 15, 20])
    b.set_ylim(min(np.min(early_angles), min(angles)) - 2, max(angles) + 5)
    snapshot_data = HERE / "roll_074_snapshot.npz"
    with np.load(snapshot_data) as frame:
        plot_roll_section(d, frame, model, result.values)
    if detect_equilibration:
        cutoff = diagnostics["bartlett_window"]["cutoff_ns"]
        b.axvline(cutoff, color="#735a40", lw=1, ls="-.")
        b.text(
            cutoff + 0.35,
            0.06,
            "RED cutoff",
            transform=b.get_xaxis_transform(),
            va="bottom",
            color="#735a40",
            fontsize=8,
        )
    b.text(0.96, 0.95, "Fit window", transform=b.transAxes, ha="right", va="top", fontsize=8)
    snapshot = HERE / "roll_074_snapshot_blue.png"
    image = plt.imread(snapshot)
    rows, columns = image.shape[:2]
    c.imshow(image[int(0.07 * rows) : int(0.93 * rows), int(0.06 * columns) : int(0.94 * columns)])
    c.axis("off")
    for letter, ax in zip("abcd", (a, b, c, d), strict=True):
        ax.text(0, 1.035, f"({letter})", transform=ax.transAxes, va="bottom", fontsize=9)
    fig.savefig(figure, bbox_inches=None)
    fig.savefig(figure.with_suffix(".png"), dpi=600, bbox_inches=None)
    plt.close(fig)
    summary["block_mean_delta"] = blocks.mean("delta")
    summary["block_sd_delta"] = blocks.std("delta")
    all_delta = np.r_[early_blocks.values("delta"), blocks.values("delta")]
    np.savetxt(
        figure.parent / "roll_md_layer_history.csv",
        np.column_stack((np.r_[early_midpoint, midpoint], all_delta)),
        delimiter=",",
        header="time_mid_ns,delta_over_H",
        comments="",
        encoding="utf-8",
    )
    (figure.parent / "roll_md_fit.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savetxt(
        figure.parent / "roll_md_block_angles.csv",
        np.column_stack((midpoint, angles)),
        delimiter=",",
        header="time_mid_ns,theta_deg",
        comments="",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    plt.switch_backend("Agg")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, nargs="?", default=HERE.parent / "roll_md")
    parser.add_argument("figure", type=Path, nargs="?", default=HERE / "demo_results" / "roll_md_fit.pdf")
    parser.add_argument("--red", action="store_true", help="mark the RED cutoff (requires red-molsim)")
    args = parser.parse_args()
    run(args.directory, args.figure, detect_equilibration=args.red)
