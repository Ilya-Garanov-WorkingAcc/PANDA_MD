"""Stability diagram: at each point (l, φ), the shape with the smallest capillary functional."""

from typing import Any, ClassVar

import pytest

from panda_md import SlitPore
from panda_md.analysis.stability import stability_diagram
from panda_md.core.errors import PandaError, PandaWarning, UnsupportedRegimeError
from panda_md.pores.slit.roll import SlitRoll

SLIT = SlitPore(width_nm=6.0, length_nm=12.0)


def test_each_point_holds_the_feasible_shape_with_lowest_energy() -> None:
    diagram = stability_diagram(
        SLIT, contact_angle_deg=150.0, wall_layer=0.02, volume_fractions=(0.05, 0.3, 0.6), length_ratios=(1.0, 4.0)
    )
    assert diagram.volume_fractions == (0.05, 0.3, 0.6)
    assert diagram.length_ratios == (1.0, 4.0)
    for length_index, length_ratio in enumerate(diagram.length_ratios):
        pore = SlitPore(width_nm=6.0, length_nm=length_ratio * 6.0)
        for phi_index, phi in enumerate(diagram.volume_fractions):
            energies: dict[str, float] = {}
            for model in pore.available_interfaces():
                values = {"theta": 150.0, "delta": 0.02, "phi": phi}
                values = {name: value for name, value in values.items() if name in model.parameters.names}
                if model.is_feasible(**values):
                    energies[model.shape.name] = model.capillary_energy(**values)
            expected = min(energies, key=energies.__getitem__) if energies else None
            assert diagram.stable_shapes[length_index][phi_index] == expected


def test_shapes_can_be_restricted_and_unknown_names_fail() -> None:
    diagram = stability_diagram(
        SLIT,
        contact_angle_deg=150.0,
        wall_layer=0.0,
        volume_fractions=(0.1, 0.5),
        length_ratios=(2.0,),
        shape_names=("roll", "droplet"),
    )
    assert diagram.shape_names == ("roll", "droplet")
    assert {name for row in diagram.stable_shapes for name in row} <= {"roll", "droplet", None}
    with pytest.raises(PandaError, match="unknown_shape"):
        stability_diagram(
            SLIT,
            contact_angle_deg=150.0,
            wall_layer=0.0,
            volume_fractions=(0.1,),
            length_ratios=(2.0,),
            shape_names=("unknown_shape",),
        )


def test_doughnut_and_perforation_can_win_slit_stability_diagram() -> None:
    slit = SlitPore(width_nm=8.0, length_nm=16.0)
    diagram = stability_diagram(
        slit, contact_angle_deg=120.0, wall_layer=0.05, volume_fractions=(0.2, 0.75), length_ratios=(2.0,)
    )
    assert set(diagram.shape_names) == {"droplet", "doughnut", "worm", "roll", "perforation", "layer"}
    assert diagram.stable_shapes == (("doughnut", "perforation"),)


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"length_ratios": (0.0, 2.0)}, "pore length"),
        ({"contact_angle_deg": 2.6}, None),
        ({"contact_angle_deg": 190.0}, "angle θ"),
        ({"shape_names": ("roll", "roll")}, "duplicate"),
    ],
)
def test_stability_diagram_checks_its_input(arguments: dict[str, object], message: str | None) -> None:
    slit = SlitPore(width_nm=8.0, length_nm=16.0)
    call: dict[str, Any] = {
        "contact_angle_deg": 120.0,
        "wall_layer": 0.0,
        "volume_fractions": (0.2,),
        "length_ratios": (2.0,),
        **arguments,
    }
    if (
        message is None
    ):  # an angle in radians: warn; the slit has no formulas at θ ≈ 2.6° — an error (pre-release audit)
        with pytest.warns(PandaWarning, match="in degrees"), pytest.raises(UnsupportedRegimeError):
            stability_diagram(slit, **call)
        return
    with pytest.raises(PandaError, match=message):
        stability_diagram(slit, **call)


class TiePore(SlitPore):
    name: ClassVar[str] = "tie"


@TiePore.register
class FirstRoll(SlitRoll):
    name: ClassVar[str] = "first_roll"


@TiePore.register
class SecondRoll(SlitRoll):
    name: ClassVar[str] = "second_roll"


def test_equal_energies_go_to_the_first_candidate() -> None:
    pore = TiePore(width_nm=8.0, length_nm=16.0)
    for order in (("first_roll", "second_roll"), ("second_roll", "first_roll")):
        diagram = stability_diagram(
            pore,
            contact_angle_deg=120.0,
            wall_layer=0.0,
            volume_fractions=(0.3,),
            length_ratios=(2.0,),
            shape_names=order,
        )
        assert diagram.stable_shapes == ((order[0],),)


@pytest.mark.parametrize(("wall_layer", "volume_fraction"), [(-0.3, 0.3), (0.3, 0.3), (0.0, 1.3), (0.0, -0.1)])
def test_diagram_rejects_values_outside_parameter_bounds(wall_layer: float, volume_fraction: float) -> None:
    from panda_md import SlitPore
    from panda_md.core.errors import PandaError

    with pytest.raises(PandaError, match="outside"):
        stability_diagram(SlitPore(width_nm=4.0, length_nm=20.0), contact_angle_deg=130.0, wall_layer=wall_layer,
                          volume_fractions=[volume_fraction], length_ratios=[2.0])  # fmt: skip


def test_diagram_outside_derived_regime_is_not_silently_layer() -> None:
    """Pre-release audit: at θ < 90° the shapes with θ silently dropped out, and the whole slit became 'layer'."""
    from panda_md import SlitPore
    from panda_md.core.errors import UnsupportedRegimeError

    for angle in (60.0, 90.0):
        with pytest.raises(UnsupportedRegimeError, match="not derived"):
            stability_diagram(SlitPore(width_nm=4.0, length_nm=20.0), contact_angle_deg=angle, wall_layer=0.0,
                              volume_fractions=[0.3], length_ratios=[2.0])  # fmt: skip
