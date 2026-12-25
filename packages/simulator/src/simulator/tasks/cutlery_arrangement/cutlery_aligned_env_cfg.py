"""Cutlery arrangement recorded under the evaluation's conditions.

Same scene, robot, cameras and success rule as ``CutleryArrangementEnvCfg``; only what varies between
episodes changes: start positions, light and wording follow ``eval/cutlery_arrangement_eval.py``.
"""

from isaaclab.utils import configclass
from leisaac.utils.domain_randomization import domain_randomization

from simulator.utils.domain_randomization import (
    choose_object_reference_forms,
    randomize_light_conditions,
    randomize_objects_apart,
)

from .cutlery_arrangement_env_cfg import CutleryArrangementEnvCfg

# The evaluation uses +-5 cm. One extra centimetre keeps the edges of that area well inside the data.
POSITION_RANGE = (-0.06, 0.06)


@configclass
class CutleryAlignedEnvCfg(CutleryArrangementEnvCfg):
    """Recording configuration whose start conditions cover the evaluation file's."""

    reference_weights: dict[str, float] = {"name": 0.5, "color": 0.5}

    def __post_init__(self) -> None:
        super().__post_init__()
        self.scene.knife.init_state.pos = (6.95, 3.15, 0.75)
        self.scene.fork.init_state.pos = (7.05, 3.05, 0.75)

        area = {"x": POSITION_RANGE, "y": POSITION_RANGE, "z": (0.0, 0.0)}
        # Replaces the parent's three randomization events (same order, same names).
        domain_randomization(
            self,
            random_options=[
                randomize_objects_apart(pose_ranges={"knife": dict(area), "fork": dict(area)}, min_distance=0.08),
                randomize_light_conditions(
                    "rect_light",
                    intensity_range=(2500.0, 8000.0),
                    color_variation=0.0,
                    textures=[],
                    color_temperature_range=(3000.0, 6500.0),
                ),
                choose_object_reference_forms(self.reference_weights),
            ],
        )
