# Reconstruction

Reconstruction turns a video of a physical event into a world package: the camera for every
frame, the ground, and each moving object with its class, measured dimensions, a rigid pose
track and events. Every quantity carries an uncertainty, and every result records which
perception model produced it. This guide covers running it, its inputs and outputs, what the
CPU baseline does at each stage, how uncertainty is computed, and the limits of v0. To plug in a
different model for a stage, see [Adding a perception model](perception-models.md).

## Running it

```sh
openbeam-v2e reconstruct clip.mp4 --config reconstruct.json --annotations annotations.json --out world/
```

```python
from openbeam_v2e.reconstruct.pipeline import reconstruct
summary = reconstruct("clip.mp4", "world/", config="reconstruct.json", annotations="annotations.json",
                      models={"masks": "sam2"})   # optional: a model per stage
```

AI agents call the same step through the `reconstruct` tool of the CLI and the MCP server
([AI agents](agents.md)). The return value is a JSON summary: the camera calibration and its
reprojection error, each object's dimensions with sigma and its fitted and held-out silhouette
overlap, the events, the models used and any warnings.

The video can be a file (decoded by an external `ffmpeg`, which V2E does not bundle), a
directory of numbered frames (PNG is read without extra packages; JPEG and other formats need
Pillow) or a `.npy` array of frames.

## Inputs

### Configuration (`v2e.reconstruct/1`)

Everything specific to one clip lives in its configuration, never in code:

```json
{"schema": "v2e.reconstruct/1",
 "video": {"path": "clip.mp4", "fps": 30, "frames": [0, 240], "stride": 1},
 "ground_z": 0.0,
 "camera": {
   "calibration": {"frame": 0, "sigma_px": 1.0,
                   "points": [{"world": [0.0, 0.0, 0.0], "image": [612.0, 388.0]},
                              {"world": [4.0, 0.0, 0.0], "image": [800.0, 390.0]}]},
   "tracking": "baseline.rotation_zoom"},
 "segmentation": {"model": "baseline.background", "params": {"neighbours": 16}},
 "depth": null,
 "detection": null,
 "pose": "baseline.silhouette",
 "objects": [{"id": "car_1", "class": "vehicle.car", "dims_prior": {"length": [4.6, 0.4]}}],
 "annotations": "annotations.json",
 "holdout": {"every": 5, "offset": 2},
 "events": {"rest_speed_mps": 0.2},
 "cache": ".cache/v2e"}
```

| Key | Meaning |
| --- | --- |
| `video` | Source, frame rate (overrides the file's), frame range `[first, end)` and stride. |
| `ground_z` | Height of the ground plane in the world frame. |
| `camera.calibration` | Evidence for the reference frame's camera (see below), or a complete `camera` (intrinsics and pose) with optional `sigmas` when it is already known. |
| `camera.tracking` | `baseline.rotation_zoom` for a camera that pans, tilts or zooms; `baseline.static` for a camera that does not move; `baseline.point_tracks` to solve the same camera model from any point tracker's tracks (`{"model": "baseline.point_tracks", "params": {"point_tracker": "cotracker"}}`, or the stage override `points=cotracker`). |
| `segmentation`, `depth`, `detection`, `pose` | The model per stage, as a name or `{"model": ..., "params": {...}}`. `depth` and `detection` are optional. |
| `objects` | The objects to fit: id, class (`vehicle.car`, `vehicle.truck`, `prop.box`, `prop.cylinder`, `prop.sphere`, ...), and optionally `template`, `template_params`, `motion` (`ground` or `free`), `dims_prior` (`{name: [value, sigma]}`) and `fit_dims`. Without this list the annotated objects are fitted, and without annotations the segmenter's own objects. |
| `annotations` | A `v2e.annotations/1` file or document (below). |
| `holdout` | Observed frames left out of the pose fit so that its residuals can be checked honestly: every n-th frame, or an explicit `frames` list. `null` holds nothing out. |
| `events` | Thresholds of the event detectors. |
| `physics.ballistic_segments` | Try ballistic refinement only on sustained-clearance segments of free objects (default on). No missing-event whole-clip fallback. |
| `physics.ballistic_max_chi2` | Maximum weighted residual per degree of freedom for a ballistic proposal (default 4; null disables this consistency screen, not clearance/ground checks). This is an uncalibrated heuristic for correlated poses. |
| `cache` | Directory of the stage cache; omit it to recompute everything. |
| `output.masks` | Also write the masks as PNG files. |

Calibration evidence, from most to least reliable:

- **Points** (`baseline.points`): pixels of points whose world coordinates you know, for
  example surveyed marks, the corners of a parking bay, a checkerboard laid on the ground. Four
  points on the ground or six in general position; more is better. `free_distortion: true` also
  fits radial lens distortion (needs points spread to the image edges).
- **Checkerboard** (`opencv.checkerboard`) locates the dark square centres in the reference frame.
  Set `camera.calibration.model` to `opencv.checkerboard` and supply `{"columns": 10, "rows": 9, "square_m": 0.018}`
  in `camera.calibration.params`, using the dimensions of your own board. Columns must be even and rows odd.
  The board lies face up at `ground_z`, with its centre at the world origin in XY and +X pointing away from the
  edge with dark corners at both ends. Use an oblique view or supply camera intrinsics.
  By default the observed cells must span the full board. For a partially cropped board,
  set `allow_partial` to `true` in the same parameters and mask any foreground occlusion.
  The estimator compares all possible offsets and axis orders against visible cell colours.
  It requires a uniquely supported board origin and checks reprojection on reserved squares.
  Uncertainty in `square_m` scales all inferred lengths proportionally. Install the
  `checkerboard` extra for OpenCV.
- **Line segments** (`baseline.vanishing`): segments `[x1, y1, x2, y2]` along two perpendicular
  ground directions (`lines_x`, `lines_y`: lane markings, kerbs, tiles) plus one scale fact:
  `camera_height_m` or `known_distance` (`{"a": [u, v], "b": [u, v], "m": 10.0}`, two ground pixels
  a known distance apart). Points, if also given, refine the result.
- **Nothing but a scale fact** (`baseline.auto`): vanishing points found in the image's straight
  edges. This is the weakest start; use it to get going and add points when you can. Without
  any scale fact V2E assumes a camera height of 1.6 m with a sigma of 0.5 m and says so in the
  warnings: everything metric then scales with that assumption.

### Annotations (`v2e.annotations/1`)

Reconstruction in v0 is assisted: tell it which objects to follow with a prompt on at least one
frame per object. A prompt is a box, an outline (polygon), a mask (an image file) or clicks:

```json
{"schema": "v2e.annotations/1",
 "objects": {
   "car_1": {"class": "vehicle.car",
             "prompts": [
               {"frame": 0,  "box": [412, 300, 655, 410]},
               {"frame": 30, "polygon": [[500, 300], [700, 300], [700, 400], [500, 400]]},
               {"frame": 45, "mask": "masks/car_1_000045.png"},
               {"frame": 60, "points": [[610, 350]], "labels": [1]}]}}}
```

A `v2e.outlines/1` document is accepted too. With a `detection` model configured and no
annotations, detections on the calibration frame become box prompts (for example
`{"model": "hf.detection", "classes": ["car"]}`).

## Outputs

The output directory is a world package: the 4DCodeBench layout (`camera.json`, `meshes/`,
`dynamics/`) written by `openbeam_v2e.world`, plus the V2E sidecars in `v2e/` (see
[World packages](world-package.md)):

| File | Content |
| --- | --- |
| `v2e/world.json` | Frame rate, frame count, image size, the provenance of every model used. |
| `v2e/camera_track.json` | Per frame: intrinsics, camera-to-world rotation (camera axes: x right, y down, z forward) and distortion; one camera position. |
| `v2e/objects.json`, `v2e/tracks/<id>.npz` | Each object's class, symmetry class, dimensions with sigma, visibility, and its pose track with per-frame position and attitude sigmas. |
| `v2e/uncertainty.json` | Camera sigma per frame (pixels), events as frame intervals, fitted and held-out residuals. |
| `v2e/outlines.json` | The observed outline of each object per frame (from the masks), for silhouette scoring. |
| `v2e/reconstruct_report.json` | The full detail: calibration with its covariance, the camera track with sigmas, each pose track with its 6x6 covariance per frame, velocities, per-frame fit diagnostics, the configuration, timings and the provenance records. |

Conventions: the world frame is right-handed, Z up, in metres. An object's body frame is +x
forward, +y left, +z up. In the world package its origin is the hull's bounding-box centre (the
reference point connectors report); the fits and `v2e/reconstruct_report.json` use the centre of
the hull's bottom face instead (a car resting on the ground has that origin on the ground). Pixel `(col, row)` covers `[col, col + 1)`, so pixel
centres sit at `+0.5`. Frames are renumbered from 0 for the first reconstructed frame; the
report lists the source frame of each.

## What the CPU baseline does

Each stage below is the default model. All of them run on a laptop CPU with NumPy and SciPy.

**Calibration** starts from a direct linear transform (points in general position) or a ground
homography with the focal length solved from the rotation constraints (points on the ground),
tries every start that applies, and refines the best by bounded robust least squares over pan,
tilt, roll, position and focal length (and distortion when asked). Automatic calibration fits
straight segments to edges, finds vanishing points by RANSAC and picks the pair of ground
directions that is best supported and agrees with other pairs on the focal length.

**Camera tracking** (`baseline.rotation_zoom`) uses the fact that views from one position differ
only by a rotation and a zoom, whatever the depth of the scene. Corners in a keyframe are tracked
with pyramidal Lucas-Kanade, the frame's pan, tilt, roll and focal length are solved from the
viewing rays of the keyframe with a robust loss, and the corners are then matched again directly
against the keyframe, which removes the drift of frame-to-frame chaining. A new keyframe starts
when too few corners survive or the zoom has changed by more than 12 %. Moving objects are
excluded where prompts mark them, and outvoted by the robust loss elsewhere.

**Segmentation** (`baseline.background`) builds a background for every frame from up to 16
other frames spread over the clip, each warped into the frame's view (exact for a camera at one
position). Pixels that differ from the per-pixel median are moving; shadows (darker, same
colour) are dropped; regions are assigned to objects by following each object's box from its
prompts, forwards from the first annotation and backwards from the last. The reverse pass fills
missing observations without replacing existing forward observations; each annotation resets
motion prediction, and annotated pixels take precedence over propagated masks. A prompt outside
the requested frame sampling grid can seed a box prediction, but is not emitted as an observation.
Missing foreground stays unobserved, even between annotations. A second pass leaves each object's
observed pixels and interpolated prompt boxes out of the background samples. This can retain an
object that stops, even when it occupies the same pixels for most of the clip. The interpolated
boxes only exclude samples: they do not become observed masks, and are not extrapolated beyond
the first or last annotation. Set `prompt_exclusion: false` in the segmentation model's `params`
to disable this extra exclusion. Pixels with no clean background sample fall back to the original
samples; a car that never uncovers its background still needs a prompt-driven segmenter such as
SAM 2. Morphological cleanup preserves silhouettes clipped by the image edge.

**Pose** (`baseline.silhouette`) fits a template hull to every mask: a box, a generic vehicle
(lower body plus a cabin), a cylinder or a sphere, sized by the object's dimensions. The fit
minimises two residuals, the mask's signed distance along the hull's projected outline and the
outline's signed distance at the mask boundary, by bounded robust least squares. Projected
polygons are clipped to the image rectangle before comparison; an object extending outside the
view is not penalised for its unseen outline. Ground objects have three degrees of freedom
(x, y, heading), free objects six. Headings start from the direction of travel (both ways are
tried, including reversing) or a search. Ground fits start at the first untruncated fitting mask
and revisit earlier masks backwards, with signed-time position seeds from fitted neighbours.
A weak adjacent-attitude prior stabilises ambiguous cropped outlines without assuming forward
motion. `clipped_heading_sigma_deg` in the pose model's `params` defaults to 15 degrees, combines
with the neighbour's yaw variance, and can be `null` to disable the prior. Visible shape evidence
can override it. The report's `ground_initialization` diagnostic records the seed, cropped fitting
frames and prior; if no complete mask exists it explicitly reports that fallback. This is a prior,
not new observed attitude evidence. Held-out masks are never used to select the seed or fit it.
Free objects search a coarse set of
attitudes on their first frame. Dimensions are then refitted jointly over a spread of frames
with the poses held, alternating twice. A constant-acceleration Rauch-Tung-Striebel smoother per
coordinate, weighted by each frame's covariance and driven by a jerk prior for the object class,
gives the final track, velocities and covariances for every frame, including frames without a
mask.

**Physics and events**: sustained estimated hull clearance above the height/position-sigma
thresholds selects candidate segments of free objects for an optional known-gravity fit. Missing
take-off/touchdown events never cause a whole-clip fallback. Every candidate needs at least three
fitted, observed poses; held-out and interpolated poses are prediction times, not measurements.
The weighted residual must pass `physics.ballistic_max_chi2`, and the proposed hull must not
penetrate the ground plane. Rejected candidates leave positions, velocities and residuals unchanged.
All candidate intervals are considered, including separate flights at clip boundaries, without
inventing boundary events. Accepted refinements refresh final silhouette IoUs (held-out masks only
score predictions); pre-refinement IoUs and candidate decisions remain in diagnostics.

Clearance alone does not identify gravity-only motion: an object can be held above the plane.
The consistency ratio is not a calibrated p-value because smoothed poses are correlated. This
simple model acts on the tracked body origin, not a measured centre of mass; rotation and other
forces can invalidate it. Input pose covariance is retained, not replaced by a falsely precise
conditional ballistic covariance. None of these screens classifies ground vehicles as airborne.
Events are frame intervals: `rest` (speed below a threshold long enough),
`take_off` and `touchdown` (the hull's lowest point leaves or returns to the ground) and
`impact` (an acceleration peak).

**Depth** is optional. `baseline.ground_plane` gives the metric depth of the ground; a model
with relative output (for example `hf.depth`) is aligned to metres on the ground plane, and its
depth inside an object's mask starts the pose fit of free objects.

## Uncertainty

- Every fit reports `s^2 (J^T J)^-1` from its Jacobian, with the residual scale measured robustly
  and inflated for the correlation between neighbouring outline samples.
- The calibration's own covariance moves every frame's camera together, so it is propagated into
  each object's track as a systematic term: the poses of representative frames are refitted
  with the camera perturbed along each principal axis of the calibration covariance. The same
  error scales the scene, so it widens the dimension sigmas too.
- The smoother turns per-frame covariances into covariances of the final track; frames without
  a mask get the model's (larger) uncertainty.
- Held-out frames are never used in the fit. Their silhouette overlap is reported apart from the
  fitted frames' (`residuals.held_out` in `v2e/uncertainty.json`).

What the sigmas do not include: a template that does not match the object's real shape (the
fitted and held-out overlaps show how well it matches), errors of the segmentation that are
consistent across frames (for example a shadow that is always attached), and moving cameras,
which are out of scope. A local fit covariance is not a calibrated description of multiple
plausible headings from a cropped or mismatched silhouette. Whole-track heading ambiguity and
long extrapolations outside visibility remain accuracy limitations.

## Choosing and installing models

Every stage takes any registered model. The optional adapters install as extras and import their
libraries only when they run:

| Model | Stage | Install |
| --- | --- | --- |
| `sam2` | segmentation | `pip install "openbeam-v2e[sam2]"` |
| `hf.depth` | depth | `pip install "openbeam-v2e[perception]"` |
| `hf.detection` | detection | `pip install "openbeam-v2e[perception]"` |
| `cotracker` | point tracking | `[perception]` plus CoTracker from its repository |
| `tapnext` | point tracking | `[perception]` plus tapnet from its repository: `pip install "tapnet[torch] @ git+https://github.com/google-deepmind/tapnet.git" einops` |

Model weights are downloaded from their hosts only when you run a model that needs them; check
each model's licence on its model card before you use its output. `tapnext` never downloads
weights: pass the local path of `tapnextpp_ckpt.pt`, `tapnextpp_512.ckpt` (with `resolution: 512`)
or `bootstapnext_ckpt.npz` as `checkpoint`. The stage override `points=tapnext` cannot carry the
checkpoint, so configure it in the camera stage:
`{"model": "baseline.point_tracks", "params": {"point_tracker": "tapnext", "point_tracker_params": {"checkpoint": "/path/to/tapnextpp_ckpt.pt"}}}`. `registry.describe()` lists
what your installation can run.

## The stage cache

With `cache` set, camera tracking and segmentation results are stored under a key that hashes
the video, the model, its parameters, the code of the model and the upstream results. A second
run with the same inputs reads them back bit for bit; changing any of them recomputes.

## Furniture in a registered room walkthrough

Run `python -m openbeam_v2e.reconstruct.room_furniture views.json` to locate
furniture observed from multiple camera positions. The existing
`demo-workspace` extra supplies OpenCV. The camera poses and sparse landmarks must share
a metric frame. Each depth map is calibrated against the visible landmarks.
Disjoint image tiles validate the scale. Two cameras at least 18 cm apart
must agree on the furniture class and surface position.

```json
{
  "landmarks_m": "landmarks.npy",
  "furniture_labels": {"19": "chair", "15": "table"},
  "views": [
    {"frame": 0, "arrays": "first.npz"},
    {"frame": 1, "arrays": "second.npz"}
  ]
}
```

The landmark array has shape `(N, 3)` in metres. Each view archive contains
`rgb` (uint8 RGB), `depth` (camera-axis depth), `classes` (integer class IDs),
`camera_matrix` (3 × 3 intrinsics), and `world_from_camera` (4 × 4 rigid
transform with camera axes right, down, forward). RGB and classes share the
original camera pixel grid. When a depth estimator resizes or crops that same
optical view, include `depth_camera_matrix` in the view archive. This 3 × 3
matrix describes the actual depth pixels, including any principal-point
shift from a crop. V2E maps the depth onto the original camera rays before
landmark calibration. A depth pixel with missing interpolation support stays
unavailable. Depth captured from a different optical center needs separate
geometric registration.
Set the class IDs to the vocabulary used by your segmentation model. Output
includes contributing frame IDs, held-out depth errors, and the 5th and 95th
percentile coordinates of the visible, corroborated surface in metres.
A missing calibration appears as `null`.

## Synthetic clips

`openbeam_v2e.reconstruct.synthetic` renders clips with exact truth from first principles (a
tiled ground, posts as landmarks, a car on a curve, a box thrown through the air, a camera at
one position that pans, tilts and zooms, optional lens distortion and noise). The tests use
them to check each stage against stated tolerances; the benchmark builds on the same renderer.
These are self-consistency checks on synthetic footage, not accuracy claims for real video.

## Measuring a hanging sheet from a marker grid

For a nearly flat hanging fabric, image width depends strongly on the viewing
angle. Fit two homographies from identified point correspondences in the same
undistorted camera. One maps the orthogonal grid on a horizontal work surface
to pixels. The other maps the fabric's marker columns and rows to pixels.
Include the margin outside the last marker when tracing the fabric outline.

```python
from openbeam_v2e.reconstruct.marked_sheet import measure_marked_sheet

measurement = measure_marked_sheet(
    worktop_to_pixel,
    markers_to_pixel,
    principal_px=(cx, cy),
    bounds=(left, top, right, bottom),
)
aspect = measurement.width_over_height
```

The bounds use marker index coordinates. The camera model assumes square
pixels and zero skew. Two finite orthogonal vanishing directions determine
the focal length for the supplied principal point. The row and column pitches
can differ on both grids. A direction at infinity leaves the focal length
unobservable and the function raises `ValueError`.

Check held-out point residuals, angular errors and sensitivity to the principal
point. Compare `pitch_ratio` across frames with different `obliquity_deg`
and confirm the boundaries where the full hem is visible. Large
`axis_error_deg` or `vertical_error_deg` indicate departures from a
rectangular sheet hanging perpendicular to the worktop. Absolute size,
thickness and material properties require separate measurements or priors.

### Posing a reconstructed sheet for a vertical probe

Hanging footage can show a textile face clearly. If a fixture pins all four
edges in that pose, the sheet can settle edge-on to a downward probe. A probe
aimed at one triangle can then start within the contact radius of another
triangle higher on the same flat sheet. For a development trial that calls for
the sheet to start broad face up, supply the object-only MJCF and a new output
filename.

```sh
python -m openbeam_v2e.reconstruct.sheet_pose hanging.xml face-up.xml
```

The tool rotates the authored rest points around their vertex centroid until
the normal defined by triangle winding points along world +Z. It preserves
triangle indices, edge lengths, object position, mass, elasticity, collision
radius and contact settings. A horizontal sheet already facing up is copied
byte for byte. The command prints the rotation and the hashes of both files.
Its destination must be a new file on a filesystem that supports hard links.

The input must be self-contained, with one free, consistently wound, planar
direct triangular `flexcomp` and full vertex degrees of freedom. Its optional
`pos` translation is supported. Curved rest surfaces, pins, other bodies,
includes, external textures and authored scale or rotation require separate
handling. Run the simulator's settle and contact checks on the posed copy to
measure clearance and material response.

## Estimating height when the top extends outside the image

Select the same identifiable upper surface in a complete overhead view and at
least two side views cropped along their top edge. Masks share each camera's
pixel grid. The calibrated cameras must use a common metric frame with the
support plane at Z=0. Choose candidate heights that extend either side of the
visible region.

```python
from openbeam_v2e.reconstruct.clipped_height import measure_clipped_height

measurement = measure_clipped_height(
    (overhead_camera, overhead_mask),
    [(left_camera, left_mask), (right_camera, right_mask)],
    heights_m,
)
```

The estimator traces rays in both directions between each side view and the
overhead view. It reports the least sampled height allowing 98% of interior
rays to reach the selected material or continue above a cropped edge.
Each pair reports observed and cropped ray counts separately. The estimator
rejects insufficient camera separation, missing image support and pair
estimates differing by more than 5%.

`minimum_visible_height_m` depends on calibration, pixel tolerance and the
search grid. The true height above the visible region remains unknown. Check
the inferred surface against an independent silhouette before authoring a
collision mesh.

## Resampling a measured solid

Use `openbeam_v2e.reconstruct.volume.resample_occupancy(field, shape)` to
transfer a 3D mask or fractional occupancy to a grid with different cell counts.
Both grids must span the same physical box with the same axis directions.
The output gives the fraction of each new cell occupied by the original solid,
assuming uniform fill inside each input cell.

Multiply the mean fraction by the physical box volume to recover the occupied
volume. For a collision mesh that requires whole cells, thresholding at 0.5
can change volume and split thin connections. Check connectivity and compare
the projected collision shape with a held-out image before using the mesh.

## Checking an unscaled block against photographs

With the `checkerboard` extra, use
`openbeam_v2e.reconstruct.block_outline.verify_cube_shape(rgb_views, centers, half_extents)`
to test whether an equal-edged solid better explains three uncalibrated views
than an existing compound of axis-aligned boxes. Supply RGB byte arrays with
an isolated object against a uniform background. Each outline must resolve
six edges. Centres and half extents are N × 3 arrays in common units.

Views 0 and 2 estimate one focal length relative to image width, assuming a
centred perspective camera. Only camera pose is fitted to view 1. The
comparison centres the old geometry, normalizes its longest span to unit
length and tests all 24 proper cube rotations in each camera. Acceptance
requires 96% silhouette intersection over union in every view, at least
three percentage points of mean improvement, and a held viewing direction
at least 10° from either fitting view after accounting for symmetry.
Unusable outlines raise `ValueError`. The returned measurements cover
shape compatibility and visible colour. Absolute size, mass and concealed
geometry need separate evidence or explicit assumptions.

## Estimating a rigid solid's resting pose

When the source leaves orientation undetermined, a compound of occupied
cuboids can topple from its initial frame. With the `demo-workspace` extra,
call `openbeam_v2e.reconstruct.rigid_rest.settle_inferred_compound(xml)`
on standalone MJCF. Supply one free body made of disjoint axis-aligned boxes
connected across their faces, above a horizontal plane at zero elevation.
An explicit body pose, constrained joints or disconnected material raise
`ValueError`.

The return value is a pair of replacement MJCF bytes and a measurement
dictionary. The first value is `None` when the method abstains. The dictionary
records the reason and the smallest signed margin of the horizontal mass
centre relative to the initial support polygon's edge lines. Positive values
indicate support inside that polygon. A change requires over 5° of rotation and quiet
contact after three seconds at both the original step and half that step.
The final orientations must agree to within 5°. The estimated pose preserves
the horizontal mass centre and places the lowest surface on the plane. A
further two seconds must show less than 1° of rotation and at most 1 mm of
translation and penetration. This estimates equilibrium under the supplied
mass and contact model. Use the observed orientation when the source specifies it.

## Measuring a pickup object's 3D axis

Two calibrated exterior cameras can measure the centre, axis, length and radius of a stationary
cylindrical tool before a pickup. Supply its complete outline in two distinct frames from each
camera. The measurement fits the training masks, projects that fit into the held masks, then
independently fits the held pair to measure how closely the two poses agree.

With the `demo-workspace` extra installed, run
`python -m openbeam_v2e.reconstruct.stereo_cylinder left.npz right.npz`.
Each NPZ contains `projection`, `mask`, `held_mask`, `frame_id` and `held_frame_id`. Both
3×4 camera projections map the same metric, Z-up world into OpenCV pixel coordinates.
The report gives the lowest observed cylinder surface in metres. Identifying a table, box or
receptacle that supports that surface requires separate scene evidence.

### Measuring a support surface from stereo edge fragments

Use `python -m openbeam_v2e.reconstruct.support_polygon observations.json` when two
fixed, calibrated cameras see the four sides of the same stationary support. Supply
a JSON array containing one record per camera. Each record holds its `id`, metric
`projection` (3×4), `frame_id`, `held_frame_id`, `edges_px` and `held_edges_px`.
Each edge array contains four line segments, each expressed as two full-image
`[u, v]` endpoints. Trace the sides in cyclic order, keeping the same start and
direction across time in each view. Different cameras can start on different
sides and use opposite directions. Short visible fragments can establish a
corner hidden by a bowl or gripper.

The result contains the four world-space corners, upward normal, stereo
parallax, and per-frame fit errors. The measured face can be a trapezoid and
can tilt. The support check requires a maximum three-pixel held projection
error, an independent corner discrepancy of at most 8 mm, at least three
degrees of parallax and a surface within 25 degrees of horizontal. The caller
must also establish which object physically rests on the measured surface.

## Completing partially observed tools

`python -m openbeam_v2e.reconstruct.demo_tool_priors INPUTS PRIOR OUTPUT` reconstructs a pen,
marker or glue stick when one or both ends are partly hidden. Install the `demo-workspace` extra.
`INPUTS` supplies the synchronized exterior videos, camera calibration and timestamps.
`PRIOR` contains the original observation-derived `submission/` and `geometry.json`.

The model considers horizontal and standing tools, and also a tool leaning against a known
receptacle. Two exterior cameras compare candidate poses against movement, edges and color at
separate source times. Nominal lengths and radii in metres are 0.137 and 0.0045 for a pen,
0.133 and 0.0075 for a marker, and 0.094 and 0.0125 for a glue stick. These are engineering
priors. The returned JSON distinguishes image-ranked candidates from a fallback based on class
and support. It records the chosen dimensions, source scores, contact bodies and motion under
one second of ordinary gravity. An output lacking a stable supported candidate retains the
original package. Use the existing `demo_rods` method when independently measured silhouettes
are required.

### Placing a cylinder from its visible end

When a holder hides most of an existing cylindrical tool, add `--cylinder-pose-prompt landmarks.json` to the command above. In each exterior view, mark the centre of the same flat end face and a point farther along the visible centreline toward the other end. The two shaft points can lie at different distances from the cap. Use full-resolution pixel coordinates at the beginning of the common camera timeline. The frame indices in the prompt must match those two frames.

```json
{
  "ext1": {"frame": 0, "cap": [668, 440], "shaft": [697, 459]},
  "ext2": {"frame": 0, "cap": [775, 446], "shaft": [752, 484]}
}
```

The method triangulates the visible end and determines the shaft direction from its projected line in both images. It places a single free cylinder with an existing `fromto` and inferred inertia, preserving its dimensions, material and surroundings. The returned record includes the ray gap in metres. If the directions disagree or the views cannot locate the same end face, the output retains the original scene. A native replay can then test settling, pickup and placement.

### Measuring a visible cap and barrel

For a horizontal pen or marker with two visible color bands, add
`--banded-prompt outlines.json` to the command above or pass `banded_prompt`
to `demo_tool_priors.reconstruct`. This mode reads the existing `PRIOR/submission/`
directly. It expects a free capsule named `moved_body` with an explicit density,
on a horizontal box named `support` attached to the stationary `table`.

In each exterior video, choose a crop around the rod while it rests on the table.
Outline the cap and barrel separately in the crop. The crop uses full-resolution
left, top, width and height in pixels. Polygon vertices use crop-relative
`[x, y]` pixels in perimeter order. Supply both views in the same file.

```json
{
  "ext1": {
    "crop_xywh": [200, 130, 150, 60],
    "cap": [[12, 20], [38, 20], [38, 35], [12, 35]],
    "barrel": [[38, 20], [131, 20], [131, 35], [38, 35]]
  },
  "ext2": {
    "crop_xywh": [410, 70, 60, 140],
    "cap": [[18, 94], [33, 94], [33, 119], [18, 119]],
    "barrel": [[18, 12], [33, 12], [33, 94], [18, 94]]
  }
}
```

The model segments RGB frames at 2.5% and 9.5% of the common time interval
with two- and three-pixel outline margins. Both frames should show the same
stationary tool. The optional `axis` is a previously measured unit vector
in the robot base frame. An independent `alternate_support_z_m` observation
and image shifts up to four pixels can inform the radius uncertainty.

The first frame, original calibration and tabletop height determine the pose.
The fit allows lengths of 75–180 mm, radii of 3.5–13 mm and caps occupying
10–40% of the length. Overlapping radius ranges produce a single
length-weighted radius. Both sections touch the table and inherit the
original density and friction. The JSON records the ranges, number of fits
at their iteration limit, sampled colors and silhouette errors. In both
second-frame views, overlap and mean boundary error must improve beyond
the variation between frames. A gravity check measures support contacts,
drift and speed. On an inconclusive result the output retains the original
submission.

### Recovering a tool leaning inside a mug

For a recording where the robot removes a marker from a mug and sets it on
the table, use `--leaning-prompt landmarks.json` or pass `leaning_prompt`
to `demo_tool_priors.reconstruct`. The prior submission needs a fixed
rectangular `source`, a horizontal target table and a free rod named
`moved_body`. The fitted shell models the mug's cavity and walls. A handle
and surface decoration are outside this model.

Supply `ext1` and `ext2` records in the JSON file. Use full-resolution
`[x, y]` pixels for every landmark. Read the initial frame at 2% of the
common video interval and the final frame at 97.5%.

| Field | Frame | Landmarks |
| --- | --- | --- |
| `rim` | Initial | At least six points around the outer lip, in both views |
| `base` | Initial | At least three points on the visible bottom edge, in one or both views |
| `marker` | Initial | Center of the exposed tip, then a point along the shaft toward the hidden end, in both views |
| `deposited` | Final | Both ends of the tool resting on the table, in one or both views |

The rim and base determine the tabletop height. The final view supplies the
length of the partly hidden tool. Its lower end touches the floor of the mug
and its shaft leans against the rim. The optional top-level `radius_m` is an
engineering prior of 7.5 mm by default. The fit can adjust it by up to 2 mm.
Shell thickness uses the same prior as `add_round_shell`.

When the wrist or mug hides an end after deposition, measure the length
in sections. Set `airborne_fractions` to two increasing fractions of the
common video interval between 0.09 and 0.975. Choose times when both
cameras show the exposed trailing end. Use a fixed seam on the tool as
the second point of `marker`. In each camera's `trailing` array, supply
one pair of pixels per time in the order `[seam, trailing_end]`.
The two stereo estimates add the initial tip-to-seam distance to the
seam-to-end distance at each time. You can omit `deposited` when you
provide these observations. All measured lengths must agree within 20 mm.

If the base is hard to see, mark two or more corresponding points along
the resting tool's axis as `deposited_anchors` in both final views.
Use the same order in both cameras. The estimated surface lies one nominal
radius below the median point height. The landmarks must span at least
50 mm horizontally, with less than 6 mm of height variation. Both stereo
methods reject a landmark that misses its image position by over 3 pixels.

The report records the height sensitivity to camera offsets, tool lengths,
settled pose, contacts and opening checks. Optical flow tracks the exposed
tip, shaft and rim onto an independent frame at 9% of the video interval.
In both cameras the rim error and settled tool error must each decrease by
more than one pixel. A gravity check limits endpoint drift to 20 mm.
On uncertain geometry, unstable support or lost tracks, the output retains
the original submission.

If a slender tool keeps rolling, set the top-level `retry_rolling_contact`
to `true`. When the initial gravity check fails with three-dimensional
contact, the model can retry with six-dimensional contacts on the tool
and holder. This activates the existing torsional and rolling friction
coefficients. Both bodies need three positive, explicit friction values.
The report includes the observed contact dimensions, drift and spin from
both attempts. The second attempt still needs to pass the physical and
image checks.

### Tools in shallow bowls

Set `holder` to `"shallow"` in the `--leaning-prompt` file for a tool lying
in a bowl or leaning against its rim. In each of `ext1` and `ext2`, supply
at least six initial `rim` pixels, the initial shaft diameter in `width_px`,
and two arrays named `initial` and `deposited`. At each time, mark three
centers along the tool in order from the exposed tip through a visible seam
to the opposite end. Use the same physical seam at both times. An occluded
initial heel or deposited tip can be `null` if the other stereo pair shows
both ends. The initial, check and deposited frames use 2%, 9% and 97.5% of
the common video interval. `radius_m` and `retry_rolling_contact` also
apply to this model.

The joint fit shares the tool's diameter, length and seam position across
both poses. The deposited tool sets the tabletop height. The initial pose
estimates the elevation of the supporting interior. The hidden bowl floor,
sloping walls and foot are engineering approximations. The foot can account
for up to 30 mm of elevation above the table. The model checks fit against
both cameras, table coverage, sensitivity to camera offsets, the open
interior and motion under gravity. The report records the two measured
poses, foot height and held-view comparisons.

#### Measuring the difference between the two support heights

For a cylinder resting horizontally at both times, its change in axis
height equals the difference between the two supporting surfaces. The
radius cancels. Add a `support_profile` object to the shallow-bowl prompt
to measure that difference from the tool outline. Both ends of the
deposited tool must be visible in each camera.

Inside `support_profile`, give each camera (`ext1` and `ext2`) an
`initial` and a `deposited` entry. Use pixels in the original image,
at 2% and 97.5% of the common video interval. One entry looks like this.

```json
{
  "upper": [[412, 274], [490, 282]],
  "lower": [[410, 288], [488, 296]],
  "tip": [396, 280],
  "heel": [505, 291]
}
```

Trace the visible long edges. Name them as they would appear with the
image rotated to point from the tip toward the heel on the right. Mark
each visible end at its outermost pixel along that direction. Omit
occluded edges. Set `support_profile.rounded_tip` to `true` for a domed
tip. This option changes the projected profile used for measurement.

The fitter locates nearby image gradients and compares the inferred height
difference with the centerline estimate. It repeats the comparison on
independent frames at 11.5% and 99.3%, swapping the fit and check times.
Both cameras must improve when a common calibration shift of up to four
pixels per camera is allowed. The comparison also needs to improve on
average with fixed cameras. The change must exceed the disagreement
between frame pairs, with sensitivity below 6 mm.

An accepted measurement adjusts the hidden foot and tabletop together,
anchored to the stationary bowl. The report includes the measured height
difference, camera errors, sensitivity and change in the tool's settled
pose. If the aperture or gravity check fails, the pose changes by 1 mm or
more, or the images are inconclusive, V2E keeps the initial bowl fit.

## Projecting observed color onto a support surface

The optional `--project-support-appearance` flag projects real video colors onto the existing stationary MuJoCo box named `support`. It fits color at three synchronized times per exterior camera and checks for temporal stability at three more. A final check compares native renders with three independent times excluded from the geometry, appearance fit and stability mask. An admitted patch must be visible on the physical support in both cameras, have consistent observed colors, cover at least 3% of each exterior image and reduce the mean absolute RGB error by at least three intensity levels on each measured region. The mesh carries zero mass and has contact disabled. Unknown or occluded regions retain their source appearance.

Use `project_support(inputs, baseline, output)` from `openbeam_v2e.reconstruct.demo_surface_appearance` to apply the projection directly to an existing submission. The returned evidence includes source frame indices, held-view coverage and the measured change in color error when enough observations are available. On an inconclusive measurement the output preserves the input asset bytes. This requires the `demo-workspace` extra and an available MuJoCo rendering backend.

## Measuring round containers from video

`openbeam_v2e.reconstruct.round_vessel.measure_round_vessel` estimates the center, base radius, rim radius and height of a cup, mug, bowl or pot. Supply the two calibrated exterior videos, a prior center and exterior dimensions in metres, the supporting plane height, and the observed position of the object at pickup or deposit. Use `role="source"` for a vessel that the action empties and `role="target"` for a vessel that receives an object.

The estimator measures the empty opening at two distinct times in both cameras. It compares the projected rim, bottom and sides with image gradients, checks stationary surface pixels, and checks whether the proposed outline is still visible at the opposite end of the action. Nominal dimensions limit the search. The returned evidence includes the two independent fits, frame indices and per-camera scores. An ambiguous measurement returns `accepted=False`.

`add_round_shell(asset, body, **result["geometry"], material=properties)` builds a fixed open MJCF body from an accepted fit. The base and twenty convex side sections share a wall thickness of 5.5% of the smaller radius, bounded to 1.8–5 mm. This thickness is an engineering prior. The function returns it in metres and preserves the supplied material and contact properties. Once the scene is saved, `check_round_shell(scene, body_name="target", **result["geometry"])` checks that six rays reach the physical floor and eight reach the interior walls. To test the empty opening of a loaded vessel, pass the moved object’s body name as `exclude_body`.

### Measuring a partly visible rim

When a gripper or the image boundary obscures a stationary vessel, you can select two times with clearer views and annotate the outer rim. This optional path assumes a horizontal circular opening. It leaves the automatic estimator unchanged.

```python
from openbeam_v2e.reconstruct.rim_extrema import measure_rim_extrema

views = [
    dict(id="left", projection=P_left, frame_id=12, held_frame_id=37,
         extrema_px=left_at_12, held_extrema_px=left_at_37),
    dict(id="right", projection=P_right, frame_id=12, held_frame_id=37,
         extrema_px=right_at_12, held_extrema_px=right_at_37),
]
result = measure_rim_extrema(views, support_z_m=table_z, base_radius_m=estimated_base)
```

Use calibrated 3×4 world-to-pixel projection matrices in a common metric, Z-up frame. Each annotation gives `[left_x, top_y, right_x, bottom_y]` in undistorted pixels. Mark a hidden extremum as `None`, even if the rim meets the edge of the image. Exclude handles and annotate each time independently. At least three extrema must be visible per camera at each time.

The fit uses the planes tangent to the outer rim and checks the first fit against the second pair of images and an independent fit. Both cameras must see the opening from at least 10° above its plane, with at least 3° of stereo parallax. The outline must span at least 16 pixels on both axes in each view. The maximum reprojection error is 4 pixels. The center displacement plus the radius change and the estimated sensitivity to a one-pixel perturbation must each fall within the smaller of 8 mm and 12% of the rim radius. These checks screen for geometric ambiguity. Repeating a fit cannot detect a shared calibration error or an incorrect assumption about the vessel's shape.

The support height and base radius are required priors. They determine the inferred vessel height and taper. The result records both fits, frame IDs, priors and checks. Only `accepted=True` supplies `geometry` for the shell builder and opening test. Verify the intended interaction separately.

### Movable cups

Use `add_free_round_shell` from the same module when the vessel itself moves. Supply the initial dimensions and support height from the observations. The stationary opening estimator above requires observations of a vessel that stays in place.

```python
from openbeam_v2e.reconstruct.round_vessel import add_free_round_shell, check_round_shell

prior_mass = float(prior_model.body_mass[prior_model.body("cup").id])
thickness_m = add_free_round_shell(
    asset, cup_body, **geometry, mass_kg=prior_mass, material=properties
)
tree.write(scene_path)
opening = check_round_shell(scene_path, body_name="cup", **geometry)
```

Pass exactly one of `mass_kg` for the empty vessel or `density_kg_m3` for the shell material. Keep mass and density out of the MJCF material dictionary. Record how the value was obtained. A mass carried over from an earlier reconstruction remains an estimate.

The builder puts one free joint on a named, world-aligned body directly under `worldbody`. It replaces the body's geoms, preserves an existing plain free joint and its name, and refuses other children or rotated frames. Use MJCF's default `inertiafromgeom="auto"`. The explicit inertial element gives the center of mass and principal moments of a uniform, smooth hollow frustum with a solid floor. The floor and side wall occupy disjoint height intervals in that calculation. The same 20 convex wall sections and circular base used for fixed vessels approximate the contact surface and contribute no additional mass. Handles and contents are outside this model.

Check the opening at the initial pose and test the intended grasp separately. The ray check alone cannot establish that a particular gripper will hold the cup.

## Recovering open rigid containers

`python -m openbeam_v2e.reconstruct.demo_containers INPUTS PRIOR OUTPUT` converts a solid receiver into an open box when the instruction explicitly places an object inside a box, crate, cutlery holder or utensil holder. The original exterior dimensions, body pose, density and friction carry over. The floor and four walls share an engineering thickness of 4.5% of the smaller horizontal dimension, bounded to 1.8–5 mm.

`INPUTS/instruction.txt` supplies the placement instruction. `PRIOR` contains the observation-derived `submission/` package, `geometry.json` with the receiver’s measured support score, and `observation.json` with the moved object’s observed start and final metric centres. The observed object must travel from outside the original footprint to inside it. The command checks the physical opening from five floor positions and four wall directions, then runs half a second of passive MuJoCo simulation. Its JSON result records the source positions, dimensions, thickness prior and contact checks. An unsupported revision copies the original package byte-for-byte. `OUTPUT` must be a new directory outside the source inputs.

`openbeam_v2e.reconstruct.rim_refinement.refine_round_rim(inputs, **geometry)` refines a measured circular mouth using a shared world coordinate system and four additional early image times. Use it when the receiver is initially empty and stationary. It fits the center, radius and rim height on alternating angular sectors in the two calibrated camera views, then verifies the first fit against the original geometry on previously unused frames. The result records the frame IDs, dimensions and per-camera scores. When accepted, its `geometry` can be passed to `add_round_shell` and `check_round_shell`. Check passive support and any application-specific deposit separately.

`openbeam_v2e.reconstruct.cuboid_comparison.compare_supported_cuboids(parent_corners_m, candidate_corners_m, views)` compares the eight actual world-space corners of each deployed box. Supply two records with a camera `id`, a 3×4 optical `projection`, distinct `frame_id` and `held_frame_id`, and convex silhouette points `outline_px` and `held_outline_px`. An optional `shift_px` comes from an independently measured calibration object. Image overlap and directional boundary error must improve in both held views beyond the motion measured between the two source frames. The geometry includes the proposed support height before projection.

## Placing demo objects from two-view masks

`python -m openbeam_v2e.reconstruct.demo_placement INPUT BASELINE OUTPUT --masks MASKS.npz` moves the `moved` and `target` bodies of an existing RoboSimReady demo submission to where the two calibrated exterior views show them in the first frame. Install the `demo-workspace` extra. `INPUT` supplies `cameras.json` and `instruction.txt`. Each of `ext1` and `ext2` in `cameras.json` needs `fx`, `fy`, `cx`, `cy`, `width`, `height` and `pose_camera_to_base`. `BASELINE` is a self-contained MuJoCo submission with top-level bodies named `moved` and `target`. `OUTPUT` must be a new directory outside both.

`MASKS.npz` holds boolean first-frame masks at full image resolution under the keys `ext1/moved`, `ext2/moved`, `ext1/target` and `ext2/target`. Any of them can be absent. Without `--masks` the command reads the first three frames of `INPUT/ext1.mp4` and `INPUT/ext2.mp4` and runs the registry's `hf.detection` and `sam2` models, which need the `perception` and `sam2` extras. It looks for the labels that `BASELINE/objects.json` gives `moved` and `target`, in lower case and without a leading article. A target labelled `table` is not looked for. In each view the best-scoring box per name above a score of 0.03 prompts SAM 2, and the mask of frame 0 is used. `--detector` and `--segmenter` name other model identifiers. The tests cover this path with stand-in models registered in place of the real ones.

An object's measured centre is the midpoint of the closest approach of the two rays through the centres of the largest connected mask component in each view. The body moves horizontally so that the centre of its collider bounds reaches that point. Its height is unchanged. Bounds follow the released evaluator: the body's own colliding geoms at the model's initial pose, or all its geoms when none collides, with planes excluded. The baseline placement stays in four cases:

- a mask is missing or empty in either view;
- the two rays pass more than 20 mm apart;
- the measured centre is under 25 mm or over 200 mm from the centre of the bounds;
- the body is a `target` wider than 0.6 m.

Any other top-level body except `table` moves by the same amount as `moved` when its horizontal bounds contain the centre of the moved body's bounds and it is at most 0.6 m wide. A tray or holder that the object starts on therefore comes along.

A mask centre is the centre of an outline, which can differ from the centre of the object. Perspective draws it toward the camera by about the square of the object's size over its distance, which is 2.5 mm for a 120 mm box one metre away. The 25 mm lower limit keeps differences of that size from moving a body.

`OUTPUT` is a complete copy of `BASELINE`. Only `scene.xml` can differ, and it keeps the baseline's bytes when nothing qualifies. The edited scene is loaded in MuJoCo, where `moved` and `target` must remain top-level bodies without child bodies and every shifted body must be where intended. A failure leaves no `OUTPUT`. `OUTPUT/demo-placement.json` (`v2e.demo-placement/1`) records, for each object, the mask and largest-component pixel counts, the pixel centres, the measured centre, the ray gap, the baseline collider bounds, and the move or the reason the baseline was kept. It also lists the bodies carried along and where the masks came from: the archive's SHA-256, or the models with the boxes and scores they returned. The command prints the same record. Distances are metres.

The limits are constants in the module. They were chosen on the public RoboSimReady demos, so results on those demos do not validate them independently.

### Accommodating the release-height rule

`--fill-release-surface` is off by default. The RoboSimReady contact test accepts a release only when a target surface lies within 30 mm of the object's predicted bottom at that moment ([RoboSimReady/code#2](https://github.com/RoboSimReady/code/issues/2)). A low object released above the floor of a deep container fails it, whatever the container's reconstructed shape. With the flag the command adds one invisible, massless, colliding box named `release_surface_fill` to the `target` body. The box is centred on the target's bounds after placement, covers 85% of their horizontal extent and reaches from their bottom to 20 mm below their top. It is written in the target body's own frame.

This box accommodates that rule. It is not a measurement and it is not what the container looks like inside. An object released into the target then rests near the rim instead of on the real floor. Use it only for a scene judged by that rule, and say so when reporting the result.

The box is added when all of these hold:

- the instruction contains the word in, into or inside (a literal test: "in front of" also counts);
- the `moved` body is under 45 mm tall;
- the `target` is at most 0.6 m wide and no taller than it is wide;
- a downward ray from 50 mm above the target's top, at the centre of its bounds, meets one of the target's colliders more than 30 mm below the top;
- the box would be at least 4 mm tall.

The evidence file records whether the fill was requested, the measured depth, the box in world coordinates and the geom in the target's frame, or the reason no box was added.

## Following a demo's objects through both videos

`python -m openbeam_v2e.reconstruct.demo_tracks INPUT BASELINE OUTPUT` tracks the moved object and the target of a RoboSimReady demo through both exterior videos and writes `OUTPUT/demo-tracks.json` (`v2e.demo-tracks/1`) and `OUTPUT/demo-masks.npz`. It needs the `demo-workspace`, `perception` and `sam2` extras. `INPUT` supplies `cameras.json`, `ext1.mp4`, `ext2.mp4` and optionally `timestamps.json`. `BASELINE/objects.json` gives the labels of `moved` and `target`, and `BASELINE/scene.xml` the height of the work surface: the top of the body named `table`, else of the widest top-level body over 0.45 m. `OUTPUT` must be a new folder.

At most 150 evenly spaced frames of each video are followed (`--frames`). The mask archive holds the first-frame masks under `ext1/moved`, `ext2/moved`, `ext1/target` and `ext2/target`, the keys `demo_placement` reads. The tracks hold, per view, the kept frame numbers and for each object one entry per kept frame: the mask's area, pixel centre and box, or null where there is no mask.

**Which object is the moved one.** A detector's best box for a name is often another object of that name. In the first frame of each view the detector is asked for the moved object's label and for the general names pen, marker, small object, tool and toy. Up to six boxes become candidates: the label's own boxes first, by score, then the others, leaving out boxes that overlap an earlier one by more than 0.4 (intersection over union) or cover more than 8% of the picture. SAM 2 follows all of them. A candidate is a mover when it has a mask in at least half the frames, stays within 0.35 of its own size of its start over the first tenth of the video, and later gets at least 1.5 sizes away. Size is the square root of the mask's area. The robot moves from the first frame, so the first condition leaves it out. The moved object is the pair of movers, one per view, whose start rays pass within 40 mm of each other and whose "has moved" series correlate by at least 0.4; of several such pairs, the one with the closest rays.

Where only one view has a mover, the ray through its start is cut with the plane 10 mm above the work surface, and an 80-pixel box around that point in the other view prompts SAM 2 there. The result is taken when it is a mover too and pairs with the first by the same two limits. Where no candidate moves, the best box of the label is kept. `moved_chosen_by` records which of the three happened, and `moved_choice` the movers found and the pair's start, ray gap and correlation.

The target is the best-scoring box of its label. A target labelled `table` is not looked for.

**What the tracks give.** These functions read the tracks and the calibration only. Distances are metres in the base frame.

- `triangulated(tracks, cameras, role)`: for every kept frame with a mask in both views, the midpoint of the closest approach of the two rays through the mask centres, and the gap between the rays.
- `rest_points(rows, frames)`: the start is the median of up to six frames at the beginning whose centres stay within 6 pixels of the first; the end is the median of the last six frames. Only frames whose rays pass within 25 mm count. The end comes with the number of frames, their spread and the mask area relative to the start.
- `carried_path(rows, frames, times)`: while the gripper holds the object the two move together, so the object's track is the gripper's path up to a constant offset. The lift is the frame after which the object is 12 mm above its level and stays above it for five frames. The grasp point is the object just before. The release is the last frame the object is still carried: the frame before its final descent becomes a fall of at least 0.28 m/s, or, when it is set down, the first frame within 15 mm of its resting height. The result is the rise and the sideways travel from grasp to release, the drop from release to rest, and whether the object was set down. Frames whose rays pass up to 60 mm apart count here, because the centres of a held, partly hidden object need not be one point. It returns the reason instead when the object is not seen to rise, is not seen at the end, or its track leaves the resting height by more than 25 mm afterwards.
- `rod_axis(cameras, masks)`: each view's long mask axis spans a plane with the camera centre, and the two planes meet in the rod's axis. The rod's ends are where the masks' ends (1st and 99th percentile along the axis) fall on that line, its radius the masks' half width at their depth. A mask must be at least 2.2 times longer than wide in one view, and the planes must meet at 12 degrees or more.

A mask centre is the centre of an outline. It shifts when the gripper hides part of the object and when the object turns in the grip. On the 88 public RoboSimReady demos, 52 episodes give a carried path; against the held-out robot logs its rise is within 30 mm in 32 of them and tends to be short, because a held object sags or turns. The fitted rod axis is within 40 degrees of square to the logged closing line in 60 of 64 rods. Those logs were used to check the functions and are not an input to them.

The tests cover the model path with stand-in detector and segmenter classes registered in place of the real ones.

## Revising a demo submission from how its object is handled

`python -m openbeam_v2e.reconstruct.demo_handling INPUT BASELINE OUTPUT --tracks TRACKS` revises an existing RoboSimReady demo submission with what `demo_tracks` measured. The benchmark replays the recorded robot motion in the submitted scene: the fingers close where the real gripper closed and open where it opened. The scene therefore has to agree with the gripper's path to about a centimetre. `TRACKS` is a `demo-tracks.json` or the folder holding it; `--masks` defaults to the `demo-masks.npz` beside it. `OUTPUT` must be a new directory outside `INPUT` and `BASELINE`. Install the `demo-workspace` extra. No robot log is read.

Three changes are measurements and always apply:

1. **Place.** The moved object's track must be seen to move (1.5 mask sizes in a view) and have a two-view start. The `moved` body then goes to that start: sideways when the centre of its collider bounds is more than 25 mm off, however far, and in height when it is 20 to 120 mm off. `demo_placement` refuses sideways moves over 200 mm because a first-frame mask may show another object; a track that moves has shown which object it is. The `target` goes to its own track's height under the same limits. A body placed lower than what is under it is set down on that. A free body placed higher is set down when it is within 12 mm, and otherwise stands on a rest: a static box 15% smaller than its outline in a body named `rest`, which is added to `objects.json` so that the evaluator counts contact with it.
2. **Rod.** When the moved object's two masks give a rod lying within 30 degrees of level whose centre is within 50 mm of the track's start, the body's geoms are replaced by one box along the fitted axis. Its section is square, as wide as the masks less 2 mm (6 to 45 mm), and it is 8 mm longer at each end than the masks show (40 to 220 mm in all), because masks lose a rod's tips. Mass, joint, colour and friction are kept. Flat sides hold between the gripper's pads at any height, while a round section holds only where the pads reach its middle. Where the baseline's own rod already lies within 15 mm, 20 degrees and 5 mm of thickness of the fit, it keeps its place, length and thickness, and only its section changes.
3. **Release.** With a carried path, the point where the object is let go is the placed body's centre plus the track's move from start to release. Without one, it is the track's resting place when that is seen in four or more frames within 30 mm of each other, at 0.4 or more of the starting mask area. A target at most 0.45 m wide that does not have the point over its outline is shifted sideways by the least distance that brings the point into the middle half of the outline, unless the shift is under 10 mm or would put the target over the place the object starts from. A fixed target narrower than 0.14 m cannot have had the open gripper inside it, so the object passed over its rim: the target is lowered until its top is 5 mm under the object's bottom at the release (the body's lowest point plus the carried rise), by at least 3 mm and at most 40 mm or 0.8 of its height.

Two changes are off by default. They are margins and accommodations, not measurements. Report their use with any result.

`--clearance-margin MM` lowers what the work surface collides with by that much when the moved body's lowest point is within 12 mm of the surface's top. The replayed arm is stiff: fingertips that come down to a table 2 mm too high press on it with tens of newtons, and two calibrated cameras do not place a table that well against the robot. On the public demos the lowest logged fingertip is on average 1.3 mm above the reconstructed table and below it in 40 of 88 scenes. The surface keeps its look at the measured height: each of its colliding geoms stops colliding, and an invisible copy collides the margin lower. The geoms must be written directly in the surface's body. Each free body that stood on the surface has its solid extended down to the copies: an invisible box under every collider that reaches the body's lowest level, with that collider's outline (a capsule's straight part), from the lowered colliders up to the collider's middle for round shapes or 4 mm into it otherwise. This skirt has friction 0.15 and one more contact priority than the collider, so that a body pushed by a finger slides rather than tips. Objects keep their height and the pictures do not change. Fixed bodies stay where they are. Between the visible surface and the lowered colliders the scene shows a table that nothing touches.

`--release-surface` adds or replaces one invisible, massless, colliding box named `release_surface_fill` in the `target` body when the instruction contains in, into or inside and the target is at most 0.45 m wide. It covers 85% of the target's horizontal bounds from their bottom up. With a carried path its top is 3 mm under the object's bottom at the release and at most 4 mm under the target's top; it is left out when that is less than 4 mm above the surface already under the release point. Without a carried path, a fixed target narrower than 0.14 m that has no such box gets one reaching 20 mm under its top. This accommodates the release-height rule described under `demo_placement`. It is not what the container holds, and an object released into the target rests on it.

`OUTPUT` is a complete copy of `BASELINE`. `scene.xml` can differ, and `objects.json` when a rest is added. The scene keeps the baseline's bytes when nothing applies. The revised scene is loaded in MuJoCo, where `moved` and `target` must remain top-level bodies without child bodies. A failure leaves no `OUTPUT`. `OUTPUT/demo-handling.json` (`v2e.demo-handling/1`) records the work surface and what stands on it, the track's start and carried path, every move, the rod fit and what was built or why not, the clearance decision, skirts, rests, and for the release the predicted bottom, any lowering of the rim and the surface's top or the reason there is none. The command prints the same record.

On the 88 public demos, with `--clearance-margin 15 --release-surface` and tracks from the scripts `demo_tracks` was ported from, the unchanged RoboSimReady evaluator passed 11 scenes where it passed 9 of the baseline cohort on the same Linux machine. Its three checks went from 13, 29 and 14 scenes to 21, 46 and 25 (contact points, free space, replay outcome), and the mean of its four picture comparisons fell by 0.2 points of 100. Four scenes passed that had not; two that had passed no longer did, both of which had been inside the 30 mm position limit by less than a millimetre. The limits are constants in the module and were chosen on those demos, so these numbers do not validate them independently.

## Limits of v0

- One camera at a fixed position. Pan, tilt, zoom and lens distortion are tracked; a camera
  that moves through the scene (dashcam, drone, walking handheld) is not.
- Rigid objects. Deformation, crush and detachment are not reconstructed.
- Assisted: each object needs a prompt on at least one frame (or a detection model).
- Metric scale comes from the calibration evidence. For free objects, size and distance trade
  off along the viewing ray, so their dimension prior matters unless the object is also seen
  against something of known size.
- Background subtraction needs objects to move out of their own footprint during the clip and
  can follow shadows that are not darker versions of the ground colour.
- Automatic calibration needs straight, converging ground lines in view and is the least
  reliable start.
