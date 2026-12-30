"""Reproduce the PANDA CPC article's synthetic roll fit from the repository root."""

from panda_md import FitSpec, ProfileSet, SlitPore, compare_shapes, fit_blocks


def main() -> None:
    pore = SlitPore(width_nm=8.269, length_nm=17.271, base_aspect_ratio=0.2969)
    file = "examples/data/how_to_use_roll_blocks.npz"
    profiles = ProfileSet.load(file)
    profile = profiles.mean()
    roll = pore.interface("roll")
    spec = FitSpec(density_bulk_per_nm3=33.10, fixed={"phi": 0.49}, starts_per_parameter=20)

    fit = roll.fit(profile, density_bulk_per_nm3=33.10, fixed={"phi": 0.49}, starts_per_parameter=20)
    curved = [n for n in pore.own_registry() if n != "layer"]
    ranked = compare_shapes(pore, profile, spec, shape_names=curved)
    # The layer has no free parameters once phi is fixed.
    flat = spec.model_copy(update={"optimize": ()})
    layer = compare_shapes(pore, profile, flat, shape_names=["layer"])
    print(f"Layer loss: {layer.best.loss:.3f}")
    print(f"Roll angle: {fit.values['theta']:.2f} deg")
    print(f"Roll loss: {fit.loss:.6f}")
    print("Tied curved shapes:", ranked.indistinguishable)

    replicates = fit_blocks(roll, profiles, spec)
    print(f"Mean: {replicates.mean('theta'):.2f} deg")
    print(f"SD: {replicates.std('theta'):.2g} deg")


if __name__ == "__main__":
    main()
