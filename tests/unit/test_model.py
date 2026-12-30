"""InterfaceModel is a shape in a specific pore; parameter values are in user units."""

import math

import numpy as np
import pytest

from panda_md.core.errors import MissingParameterValueError, UnknownParameterError
from panda_md.pores.slit import SlitPore

SLIT = SlitPore(width_nm=8.0, length_nm=16.0)


def test_model_lists_shape_parameters_and_shift() -> None:
    roll = SLIT.interface("roll")
    assert roll.parameters.names == ("theta", "delta", "phi", "shift")
    assert roll.default_optimize == ("theta", "delta")


def test_internal_values_convert_degrees_and_fill_defaults() -> None:
    values = SLIT.interface("roll").internal_values({"theta": 180.0, "phi": 0.4})
    assert values == {"theta": pytest.approx(math.pi), "delta": 0.0, "phi": 0.4, "shift": 0.0}


def test_missing_volume_fraction_is_reported() -> None:
    with pytest.raises(MissingParameterValueError, match="phi"):
        SLIT.interface("roll").profile([0.0], theta=120.0)


def test_unknown_parameter_is_reported() -> None:
    with pytest.raises(UnknownParameterError, match="angle"):
        SLIT.interface("roll").profile([0.0], theta=120.0, phi=0.4, angle=1.0)


def test_roll_profile_matches_closed_form_at_pore_center() -> None:
    theta, delta, phi = math.radians(120.0), 0.03, 0.4
    length_ratio = 2.0
    accessible = 1.0 - 2.0 * delta
    spot_width = (
        phi * length_ratio / accessible
        + accessible * (math.pi - 2 * theta) / (4 * math.cos(theta) ** 2)
        - 0.5 * accessible * math.tan(theta)
    )
    expected = (spot_width + accessible / abs(math.cos(theta)) + accessible * math.tan(theta)) / length_ratio
    profile = SLIT.interface("roll").profile(np.array([0.0, 0.49, 0.6]), theta=120.0, delta=delta, phi=phi)
    assert profile[0] == pytest.approx(expected, rel=1e-12)
    assert profile[1] == 0.0  # inside the wall layer δ
    assert profile[2] == 0.0  # beyond the wall


def test_feasibility_follows_volume_fraction_limits() -> None:
    roll = SLIT.interface("roll")
    lower, upper = roll.phi_limits(theta=120.0, delta=0.03, phi=0.5)
    assert 0.0 < lower < upper < 1.0
    assert roll.is_feasible(theta=120.0, delta=0.03, phi=0.5 * (lower + upper))
    assert not roll.is_feasible(theta=120.0, delta=0.03, phi=upper + 0.01)


@pytest.mark.parametrize(("shape_name", "phi"), [("doughnut", 0.2), ("perforation", 0.75)])
def test_slit_meniscus_energy_uses_both_surface_terms(shape_name: str, phi: float) -> None:
    model = SLIT.interface(shape_name)
    values = {"theta": 120.0, "delta": 0.05, "phi": phi}
    terms = model.surface_terms(**values)
    assert model.capillary_energy(**values) == pytest.approx(terms.liquid_liquid_area + 0.5 * terms.liquid_solid_area)


def test_each_pore_exposes_its_shapes() -> None:
    assert set(SlitPore.shape_names()) == {"droplet", "doughnut", "worm", "roll", "perforation", "layer"}


def test_layer_energy_is_two_flat_interfaces() -> None:
    rectangle = SlitPore(width_nm=1.0, length_nm=3.0, base_aspect_ratio=0.5)
    assert rectangle.interface("layer").capillary_energy(phi=0.5) == pytest.approx(2 * 0.5 * 9.0)


def test_cpc_distribution_pore_types() -> None:
    from panda_md.pores.registry import pore_types

    assert set(pore_types()) == {"slit", "cylinder"}
