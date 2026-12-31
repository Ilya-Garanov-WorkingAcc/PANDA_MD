"""Formula port: the new implementation matches the source code on a fixed grid.

References are JSON in data/, generators are generate_*.py alongside (source and commit are recorded in the file).
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from panda_md import CylinderPore, SlitPore
from panda_md.core.enums import ProfileCentering
from panda_md.pores.cylinder.capsule import CylinderCapsule
from panda_md.trajectory.arrays import ArrayTrajectory
from panda_md.trajectory.density import density_profile

DATA = Path(__file__).parent / "data"
TOLERANCE = 1e-12
SLIT_WIDTH_NM = 1.0


def load(name: str) -> dict[str, Any]:  # Any: the reference JSON structure is described in the generator
    reference: dict[str, Any] = json.loads((DATA / name).read_text(encoding="utf-8"))
    return reference


SLIT = load("slit_reference.json")


def case_id(case: dict[str, Any]) -> str:
    return f"l={case['length_ratio']}-θ={case.get('theta', '—')}-δ={case['delta']}-φ={case['phi']:.4f}"


@pytest.mark.parametrize("shape_name", ["droplet", "doughnut", "worm", "roll", "perforation", "layer"])
def test_slit_matches_old_panda(shape_name: str) -> None:
    coordinate = np.array(SLIT["coordinate"])
    for case in SLIT[shape_name]:
        pore = SlitPore(width_nm=SLIT_WIDTH_NM, length_nm=case["length_ratio"] * SLIT_WIDTH_NM)
        model = pore.interface(shape_name)
        values = {name: case[name] for name in ("theta", "delta", "phi") if name in case}
        np.testing.assert_allclose(
            model.profile(coordinate, **values), case["profile"], rtol=0.0, atol=TOLERANCE, err_msg=case_id(case)
        )
        np.testing.assert_allclose(
            model.phi_limits(**values), case["phi_limits"], rtol=0.0, atol=TOLERANCE, err_msg=case_id(case)
        )


def test_density_profile_matches_old_panda() -> None:
    """Liquid centering and bins over the box — as utils.get_center_pbc + get_numerical_density_profile."""
    with np.load(DATA / "density_reference.npz") as reference:
        trajectory = ArrayTrajectory(
            positions_nm=reference["positions_nm"], boxes_nm=reference["boxes_nm"], times_ps=reference["times_ps"]
        )
        box = reference["boxes_nm"][0]
        pore = SlitPore(width_nm=float(box[2]), length_nm=float(box[0]), base_aspect_ratio=float(box[1] / box[0]))
        profiles = density_profile(
            trajectory,
            pore,
            list(range(reference["positions_nm"].shape[1])),
            centering=ProfileCentering.LIQUID,
            bins=int(reference["bin_count"]),
        )
        np.testing.assert_allclose(
            profiles.mean().density_per_nm3, reference["density_per_nm3"], rtol=0.0, atol=TOLERANCE
        )


CYLINDER = load("cylinder_reference.json")
CYLINDER_DIAMETER_NM = 1.0


@pytest.mark.parametrize(
    "case", CYLINDER["cases"], ids=lambda case: f"θ={case['theta']}-δ={case['delta']}-l={case['length_ratio']}"
)
def test_cylinder_capsule_matches_alpha(case: dict[str, Any]) -> None:
    """Capsule in a cylinder = rollx of alpha.py: profile, φ interval, wall + meniscus area."""
    pore = CylinderPore(
        diameter_nm=CYLINDER_DIAMETER_NM,
        length_nm=case["length_ratio"] * CYLINDER_DIAMETER_NM,
        layer_width_nm=case["layer_width_ratio"] * CYLINDER_DIAMETER_NM,
    )
    model = pore.interface("capsule")
    values = {name: case[name] for name in ("theta", "delta", "phi")}
    coordinate = np.array(CYLINDER["coordinate"])
    np.testing.assert_allclose(model.profile(coordinate, **values), case["profile"], rtol=0.0, atol=TOLERANCE)
    np.testing.assert_allclose(model.phi_limits(**values), case["phi_limits"], rtol=0.0, atol=TOLERANCE)
    plug_length = CylinderCapsule().plug_length(pore.geometry(), model.supported_values(values))
    assert plug_length == pytest.approx(case["plug_length"], abs=TOLERANCE)
    terms = model.surface_terms(**values)
    assert terms.liquid_liquid_area + terms.liquid_solid_area == pytest.approx(case["surface"], abs=TOLERANCE)
