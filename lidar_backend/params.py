"""Every tuning constant of the LiDAR backend, grouped by pipeline step. Lengths are in meters."""

# --- Priors on the rack and its loads ---------------------------------------------------------------------------------

# Bay depth, front face to back face (42" upright frames).
BAY_DEPTH_M = 1.0668

# Loads may stick out this far in front of the front beam (pallets overhang it by ~3"; 5-7 cm in the scenes).
# The cube starts this far in front of the front plane.
CARGO_OVERHANG_M = 0.10

# Loads may stick out this far behind the bay (a 48" deep pallet on 42" frames overhangs 3" front and back).
# The cube ends this far behind BAY_DEPTH_M.
CARGO_REAR_OVERHANG_M = 3 * 0.0254

# --- NFPA 13 clearances (step 4) --------------------------------------------------------------------------------------

# Transverse flue: a load must be at least this far from the next load along the beam.
FLUE_M = 6 * 0.0254

# A load must be at least this far from an upright.
UPRIGHT_GAP_M = 3 * 0.0254

# Room kept above a load's top while it is lifted in on the forks.
LIFT_CLEARANCE_M = 0.05

# A load height within this of the opening height is too close to call (the beam edges are good to ~0.25" = 0.6 cm).
HEIGHT_TOL_M = 0.01

# --- Matching LiDAR points to the image masks -------------------------------------------------------------------------

# Z-buffer neighbourhood for the camera-visibility test, in pixels.
VISIBLE_RADIUS_PX = 3

# A point is visible to the camera if it is within this depth of the nearest point around it.
VISIBLE_BAND = 0.10

# --- Plane fits (steps 1 and 2) ---------------------------------------------------------------------------------------

# A point within this of a plane is on it (LiDAR range noise is ~1 cm).
PLANE_TOL = 0.015

# With fewer LiDAR points on a mask than this, report "not enough LiDAR support": any 3 points define a plane, so a
# fit through a handful of points is meaningless.
MIN_LIDAR_POINTS = 10

# Beam points deeper (camera depth) than this percentile of them are dropped before the front-plane fit: they lie on
# the back of the shelf.
FRONT_DEPTH_PERCENTILE = 99.0

# A floor plane tilted more than this (degrees) is rejected: the mask is on something else.
FLOOR_MAX_TILT_DEG = 10.0

# --- Bay cube edges (step 2) ------------------------------------------------------------------------------------------

# Edges are robust extremes: ignore this share (%) of stray mask pixels / points.
EDGE_PERCENTILE = 1.0

# Upright points this close to the front plane are on the front post (its front and inner faces); farther ones are
# seen through the post's holes or past it.
UPRIGHT_PLANE_TOL = 0.08

# Beam points used for the top / bottom edges lie this far behind the front plane: the front beam's face and its
# underside / top. The rear beam of the same level (~0.9 m back) and the decking are dropped.
BEAM_DEPTH_BAND_M = (-0.03, 0.15)

# Beam points / pixels this close to an upright are ignored for the top / bottom edges: the beam's end connector
# plates reach several cm past the beam there.
BEAM_END_MARGIN_M = 0.05

# A LiDAR sees a beam's underside (top) if its sensor is at least this far below (above) it; otherwise the beam's
# edge comes from the mask pixels.
SENSOR_VIEW_MARGIN_M = 0.10

# The cube starts this far above the lower bound, so the decking / floor the load stands on is not counted as
# occupancy (5x the LiDAR noise).
SUPPORT_CLEARANCE = 0.05

# The cube stops this far below the upper bound, so the returns on the beam's underside are not counted as occupancy.
TOP_CLEARANCE = 0.02

# --- Occupancy grid (step 3) ------------------------------------------------------------------------------------------

# Grid cell states.
UNKNOWN, FREE, OCCUPIED = -1, 0, 1

# Top-down grid resolution.
GRID_CELL_M = 0.01

# Sampling step along a ray (skips only cells it clips at a corner).
RAY_STEP_M = GRID_CELL_M / 4

# Two neighbouring rays (by 2D direction) at most this far apart bound a wedge that is filled as free. The scenes'
# LiDAR fires every ~0.35 deg horizontally; a wider gap means missing returns, which stay UNKNOWN.
WEDGE_MAX_DEG = 0.5

# Rays cast per batch, to bound memory (~1000 samples per ray across a bay).
RAY_BATCH = 2_000
