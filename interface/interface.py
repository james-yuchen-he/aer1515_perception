from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class CargoSpec:
    """
    Open-vocabulary cargo description. The backend treats `name` as an opaque
    label and only reasons about the box dimensions (meters):
      - width_m:  Lined up with the horizontal load beam (bay X-axis, facing aisle)
      - depth_m:  Extending into the rack bay (bay Y-axis, fork-entry direction)
      - height_m: Loaded height including deck + cargo (bay Z-axis)
    """
    name: str    # Free-form label, e.g. "GMA 40x48 pallet", "blue plastic tote"
    width_m: float
    depth_m: float
    height_m: float

    @property
    def dims_m(self) -> tuple[float, float, float]:
        """Returns (width_m, depth_m, height_m) tuple."""
        return (self.width_m, self.depth_m, self.height_m)


@dataclass
class FrontBoundaryMask:
    """2D segmentation masks for a single structural edge of the bay's front face."""
    mask_ids: str                 # e.g., ["U1"] 
    masks_2d: np.ndarray          # (H_img, W_img) boolean masks
    vlm_logprob: float            # Mean token log-probability of VLM selection
    is_floor: bool = False        # True if the mask is the floor (lower bound of a bay that rests on the floor)


@dataclass
class BayCubeQuery:
    """
    Minimal interface passed from the VLM front end to the LiDAR backend.
    Models the bay strictly as an axis-aligned 3D box anchored on its front face.
    """
    bay_id: str                         # Key used by LiDAR backend to look up known bay (W, D, H)
    cargo: list[CargoSpec]              # Cargo item(s) the front end wants evaluated (open vocabulary)

    # Front-Face Structural Boundaries (from VLM + SAM), in one image. None: the boundary is not seen in that image.
    # Over all the views given to the backend, each of the four boundaries must be seen somewhere (a view may miss any).
    left_upright: FrontBoundaryMask | None
    right_upright: FrontBoundaryMask | None
    upper_bound: FrontBoundaryMask | None   # Top shelf beam (or lintel)
    lower_bound: FrontBoundaryMask | None   # Bottom shelf beam, or the floor mask (is_floor) for a floor-level bay


@dataclass
class CargoFitVerdict:
    """Per-cargo verdict returned by the LiDAR backend."""
    is_sure: bool                       # True if front-face registration & ray visibility are reliable (False -> trigger NBV)
    fits_additional: bool               # True if at least 1 additional item of this cargo fits safely


# Backend return type: maps each requested CargoSpec.name to its verdict
BayEvaluationResult = dict[str, CargoFitVerdict]