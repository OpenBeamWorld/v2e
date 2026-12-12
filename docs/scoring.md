# Scoring

```python
from openbeam_v2e.score import score_run, score_worlds, repeat_report

report = score_run("runs/one", scene="scene.json", out="runs/one/score.json")
```

`score_run(run, reference=None, scene=None, out=None)` accepts a connector run directory (its
rows are exported onto the reference timeline first), a world package directory or an
in-memory `World`. The reference defaults to the scene's world package. `score_worlds` does the
same on two `World` objects. The report is `v2e.score/1`; it works for any number and kind of
objects and has no scene-specific constants.

## Score profiles

`openbeam-v2e score`, the MCP `score` tool and Python `score_run` share the same profile
selection. The default `worlds` profile accepts `scene` and `reference` (`--reconstruction`
on the CLI). The two profiles below accept recorded evidence directly and run offline.
`--out FILE.json` writes the returned report. A directory receives `score.json`.
The CLI and MCP also return a wrapper with the report in `score`. Its `ok` field means that
the scorer ran successfully. Read the report for the outcome of the physical checks.

| Profile | Input | Measurements |
| --- | --- | --- |
| `native-drop` | An OpenBeam object ZIP and its raw `contact.json` | Checks the live actor's 3,000-triangle capacity and replays all 61 observations of a 150 mm free drop. Reports contact force, broken beams and maximum speed in the final ten observations. |
| `tissue-actions` | An OpenBeam action suite (`plan.json`) or tissue repair trial (`readiness.json`), including its packages and native samples | The suite measures deformation, recovery, lift, settling and fracture controls. The repair trial scores each recorded attempt. Missing measurements remain visible. |
| `robosimready` | An OpenBeam JBeam ZIP, an official object case ID and a local benchmark checkout | Object submission against the selected Object Real2Sim reference case. Geometry and physical evidence have separate measurements. |
| `robosimready-suite` | One cohort of existing official evaluator `report.json` files and the frozen benchmark manifest/protocols | Report coverage, measured outcomes, geometry and task success grouped by upstream engine and track. |

```sh
openbeam-v2e score runs/tissue --profile tissue-actions --out scores/tissue.json
openbeam-v2e score submissions/object.zip --profile native-drop --contact-report runs/drop/contact.json
openbeam-v2e score submissions/pink_sponge.zip --profile robosimready \
    --case-id input_3d_001 --benchmark-checkout RoboSimReady \
    --benchmark-data extracted-data --out scores/sponge.json
```

Native tissue captures with a signed-volume material use `openbeam.tissue-action-run/2`.
V2E verifies the raw action and game log digests, the spawned actor identity and the
material topology. The `native_volume` result gives the first recorded nonpositive
tetrahedron and active solver tick, minimum signed volume ratio, peak internal force
in newtons, and the number of elements disabled after fracture. A crossing can fail a
trial even when every 20 Hz observation is positive. A refused force law or missing
witness leaves the material response unmeasured. Cumulative measurements extend through
the last recorded active tick. The log emits a checkpoint every 2,000 active ticks.
V2E also reports the last world observation so that sleeping actors and the unlogged
tail are visible. Earlier v1 captures retain their sampled action measurements.

For a supported squeeze with fitted jaw clearance, `approach_clearance` measures
each pad separately along the narrower settled material axis. V2E uses the pad
vertices named in the robot package and the recorded arm–specimen contact.
At the last contact-free descent sample it reports both signed horizontal clearances
and whether each pad overlaps the specimen in height. A negative distance means the
pad projects past the original face. The separate minimum for each pad uses only
samples where that pad overlaps the specimen in height before first observed contact.
A pad that never reaches specimen height has a null minimum. Action thresholds remain
the same.

The RoboSimReady benchmark checkout supplies `data/benchmark/CHECKSUMS.json` for verifying
reference data. `--benchmark-data` names the directory containing `benchmark/objects/` and
defaults to `data/` in the checkout. The `v2e.robosimready-deformable/1` report measures reference dimensions and, where
available, surface geometry. A grasp report adds within-run deformation relative to the
submitted object's initial shape.
`--objects` supplies an external submission manifest, and `--grasp-report` supplies a
recorded gripper trial for the submitted package. V2E reads these inputs locally.

The geometry report compares principal-axis extents in metres. A zero reference
extent, such as sheet thickness, is omitted from relative error. V2E samples
20,000 area-weighted points on the collision surface and registers them to the
case's mesh or point cloud. It reports symmetric Chamfer distance, RMSE and the
5 mm F-score. The scale-free distances allow a separate uniform rescaling.
Package and frozen-reference hashes identify the inputs. Within-run deformation
fits each frame's named nodes to the initial native shape and reports the 95th
percentile residual in metres and as a fraction of the initial extent.

On the public `input_3d_001` sponge, an OpenBeam package with visually estimated
80 × 45 × 35 mm dimensions produced 21.21% mean size error, 6.26 mm Chamfer
distance and a 0.4603 F-score. All three matched the published evaluator on the
same geometry. Those figures describe the surface and size of that submission.
[Dataset and per-source licensing](https://huggingface.co/datasets/RoboSimReady/benchmark),
[reference scoring implementation](https://github.com/RoboSimReady/code/tree/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/objects)

```python
from openbeam_v2e.score import score_run

actions = score_run("runs/tissue", profile="tissue-actions", out="scores/tissue.json")
obj = score_run("submissions/pink_sponge.zip", profile="robosimready",
                case_id="input_3d_001", benchmark_checkout="RoboSimReady", benchmark_data="extracted-data")
```

The tissue profile produces `v2e.tissue-action-score/1` and keeps a missing native measurement
visible as `unmeasured`. The physical actions are an OpenBeam adaptation of everyday-object
tests. They use the suite and denominator recorded in the bundle.

For a native grasp, `trajectory_orientation` examines the settled state and every
recorded observation. A nonpositive signed-volume ratio means a diagnostic
tetrahedron collapsed or inverted relative to its authored orientation. The
report names its four nodes, the phase and the zero-based sample index at the
first such observation and at the minimum ratio. A null index identifies the
settled state. This diagnostic can detect a fold that recovered before release.
The suite’s original volume gates evaluate the settled and final states.

Point the same command at a directory created by OpenBeam's `run_tissue_readiness.py`
to score a single phantom's original and repaired attempts. That report uses
`v2e.tissue-readiness-score/1`. Fracture observations include the physics step
and source-node pair when the recorder identified individual beams.

## What is measured

| Block | Contents |
| --- | --- |
| `phases[].objects.<actor>` | position error at the hull's bounding-box centre (RMS, max, mean, RMS z-score against the reference's per-frame sigma), attitude error modulo the object's symmetry (RMS, max, RMS z-score), speed error, coverage, and silhouette IoU |
| `events[]` | each scene event (or the reconstruction's events) with its reference interval, the run's frame (the connector's reported event of the same name, else a detected event of the same kind and actors), the delta in frames and seconds, the sigma, a z-score and `within_sigma` |
| `objects.<actor>.at_events` | position, speed, yaw, pitch and roll in both worlds at each event, with position, speed and attitude differences |
| `objects.<actor>.after_events` | after each contact: rebound speed, displacement and yaw change to rest, time to rest, rest pose |
| `objects.<actor>.rollover` | vehicles: cumulative roll about the initial travel direction, quarter turns, roll onset, rest attitude (`wheels_down`, `side`, `roof`) |
| `objects.<actor>.bounce` | props: ground-contact times, apex heights, rebound ratios, bounce count, rest time and pose |
| `alignment.<actor>` | drive-in actors: position, heading and speed residual at frame 0 |
| `targets[]` | each scene target with the run's value, z-score and pass/fail |
| `claim` | the run's claim class (`native`, `emulated`, `scripted`, `incomplete`, `test_double`), provenance signature, validity, effects and content |
| `summary` | worst position and attitude RMS, mean IoU, events found and in sigma, targets passed, and `objective` |

**Attitude modulo symmetry.** Footage cannot show rotations that map an object onto itself,
so the error is the smallest angle over the object's symmetry group: none for vehicles; for
boxes the half and quarter turns allowed by the measured extents (the full cube group when all
sides match); for cylinders only the axis direction (and not its sign when the ends match);
spheres are not scored.

**Silhouettes.** The run's hull at the run's pose is drawn through the reference camera of
each sampled frame and compared with the observed outline (`v2e/outlines.json`) or, without
one, with the reference hull at the reference pose. Next to the raw IoU the report gives the
shape limit, the IoU the run's content reaches when placed exactly at the reference pose, and
the ratio of the two, which separates pose error from template shape mismatch.

**Events from tracks.** Contacts use exact distances from hull vertices to the other body's
triangles (objects against every static mesh and every other object). A pair touching at the
first frame starts in contact, so an object resting on the ground has no ground "contact"
event. A hit and bounce can happen entirely between two video frames; the detector still
counts it when the sampled distance dips to a minimum that is closer than the tolerance plus
half of the distance moved between neighbouring frames. An object is at rest from the first
frame of its last still stretch (under 0.05 m/s and 3 deg/s, lasting at least 0.5 s).

**Target metrics.** `speed_at_event`, `yaw_at_event`, `time_of_event`, `rebound_speed`,
`displacement_after_event`, `yaw_change_after_event`, `time_to_rest_after_event`,
`cumulative_roll_deg`, `quarter_turns`, `roll_onset_time`, `first_contact_time`,
`first_apex_height`, `first_rebound_ratio`, `bounce_count`, `rest_time`, `trajectory_rms`,
`attitude_rms` and `silhouette_iou` (`openbeam_v2e.score.TARGET_METRICS`).

**Objective.** One number for search, lower is better: every error is divided by the
uncertainty it should be judged against, squared, and averaged. Position and attitude RMS use
the reference's median sigma (at least 5 cm and 2 deg), event timing uses the event's sigma,
and coverage gaps, objects missing from the run and target z-scores add their own terms.
Search ranks candidates by the median objective over repeats.

## Official RoboSimReady report cohorts

```sh
openbeam-v2e score reports/one-agent-one-budget --profile robosimready-suite \
  --benchmark-checkout /path/to/RoboSimReady-code --track objects --engine mujoco \
  --out scores/official-objects.json
```

The input directory contains one agent, budget and repetition group. The importer finds official `report.json` files recursively. Supply separate directories for other groups. Multiple reports for the same item, track and engine are ambiguous and rejected. Omitting the two filters produces separate rows for every track and engine in the release. The checkout's `data/benchmark/MANIFEST.json`, `CHECKSUMS.json` and frozen protocols suffice for import. V2E checks the protocol files against the manifest, recomputes the canonical SHA-256 of each selected item protocol and binds each report to its item, engine version and protocol hash.

The `v2e.robosimready-suite/1` report lists every missing manifest ID. An observed pass fraction divides by items with that measurement. A confirmed-pass fraction divides by all manifest items. Reconstruction failures, evaluator errors and absent reports remain distinguishable. For objects and scenes, V2E recounts task rows by their upstream status and checks the recorded summaries. End-to-end task success divides passes by all reported task rows, and conditional success removes reconstruction-failure rows from that denominator. A skipped task or missing item supplies no task rows. Geometry means record their own measured-item counts. Demo replay passes require all three recorded checks for contact points, free space and replay outcome. No cross-engine aggregate is defined. [Official frozen protocol implementation](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/common/frozen.py) · [Upstream task denominator rules](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/common/tasks.py)

For the official Panda pickup, `panda_grasp` preserves the evaluator's task status and reason. Each recorded control carries its own measured acquisition, bilateral contact fraction, lift, drift, final gap, separation duration and residual force when available. The `panda_grasps` cohort summary counts trials with measured normal actions, measured acquisitions, and trials failing a required metric in each phase. One trial may fail several phases. A missing trajectory supplies no physical measurement. The interaction score retains the released eligibility and denominator. [Upstream object evaluator](https://github.com/RoboSimReady/code/tree/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/objects)

The Panda workcell records how the object settled and its measured width at the
planned pinch point when available. Both quantities can be measured before a
gripper trajectory runs. `pre_execution_failure_counts` identifies upstream
width rejections and unavailable robot paths. A recorded normal action can also
report the number of steps with tool contact, peak core entry, tracking error
and material slip. The original task verdict determines interaction credit.
[RoboSimReady object workcell](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/engines/isaac/deformable.py)

For each object report tagged `deformable`, `deformation_probe` records the official softness verdict. When available, it includes indentation depth in metres, force in newtons, the fraction of the hold spent in contact, and effective contact stiffness in N/m. V2E checks contact-based verdicts against the paired no-contact control and preserves inconclusive results when the probe loses contact. The cohort's `soft_per_measured` divides soft verdicts by all measured softness verdicts. The separate reported-object and status counts show coverage. This test uses the upstream pilot indentation threshold. Effective contact stiffness describes this particular probe and geometry. [RoboSimReady deformable metrics](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/objects/deformable/metrics.py)

### Public Object Real2Sim score

Pass the extracted benchmark data directory to score the public Object Real2Sim track under the 45-minute Table S5 definition. Keep one generation system, budget and cohort in the input report directory. The importer verifies report and reference identities. Generation provenance and timing must be recorded separately.

```bash
openbeam-v2e score reports/one-agent-45min --profile robosimready-suite \
  --benchmark-checkout /path/to/RoboSimReady-code --benchmark-data /path/to/extracted-data \
  --track objects --engine mujoco --out scores/public-object-track.json
```

The opt-in `public_object_track` uses the pinned public release's checksum catalog. Each object's verified `groundtruth/reference.json` must also match the digest in that engine's frozen item protocol. It identifies the shape reference and whether the benchmark gripper can grasp the object. Both engines score independently.

The evaluator's shared object report header lists a SHA-256 for every Python file under its evaluation package. V2E checks the canonical digest of that complete map against the 85 Git source files at commit `7f2aa14` for both engines. Missing or changed code identities leave the affected object's categories unverified. Each report's `public_object_evidence` also records the canonical digest and file count of the submitted-file map reported by the evaluator. A recorded empty map with an explicit admission rejection identifies a zero-credit submission. An absent map leaves the submission identity unknown. Bundling the original files beside the report lets V2E independently verify the submitted bytes. [Official report header and submitted-file inventory](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/common/report.py)

| Category | Eligible public items | Measurement |
| --- | ---: | --- |
| Geometry | 50 | Mean reported surface F-score at 5 mm, against 30 rigid scans and 20 deformable references |
| Dynamic | 50 | Mean of the physical-validity and simulation-readiness indicators for each object |
| Material | 20 | Fraction of deformables with a positive softness verdict |
| Interaction | 21 | Fraction of gripper-sized rigid objects that pass the official Panda grasp, lift and release |

An explicitly unloadable submission earns zero in each applicable category. An inconclusive softness probe earns zero positive softness credit and retains its original verdict. A recorded rejection of an object by the probe workcell likewise supplies no positive credit. Missing reports, evaluator faults and outstanding required measurements leave `object_track_score_0_100` null. Each category lists its eligible count, verified count, confirmed points and unverified IDs. When complete, the object subscore assigns half its weight to Interaction and one sixth each to Geometry, Dynamic and Material. The paper's overall ranking also requires the room and demonstration tracks. [Paper §§4–5 and Appendix E, Table S5](https://arxiv.org/html/2612.00957v1) · [Release object references](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/objects/cases.py)

### Public Scene Real2Sim and overall scores

For the pinned public release, `--track scenes` scores each of the 86 rooms.
Layout averages annotated object recall and body-type correctness. Appearance
uses mean SSIM across the source views. Geometry averages the 5 cm and 10 cm
surface F-scores in the registered room frame. Dynamic measures physical
validity. Interaction uses the room's pass rate across its resolved task
catalog, including both robots and multi-step chains. A room that fails
simulation readiness earns zero interaction credit even when some of its robot
tasks succeed. Each room has equal weight. The scorer records where a robot
profile, reference, measurement or evaluator identity is missing.
[Room protocol and scoring, §5 and Appendix E](https://arxiv.org/html/2612.00957v1#A5)

The fresh report importer checks the release's evaluator file hashes and each
room's frozen task catalog. For objects and rooms, put the exact submitted
files in a `submission/` directory beside the corresponding `report.json`.
V2E compares every path and byte digest against the evaluator's inventory,
including an explicitly empty submission. A mismatch stops scoring. When a
bundle contains only the report, `submission_bytes_verified` is false.
Execution receipts establish which submission ran and when.
The JSON lists per-room measurements, verified counts and incomplete components.
Public room scores assign half the weight to Interaction and one eighth each to
Layout, Appearance, Geometry and Dynamic.
[Official room evaluator](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/scenes/evaluate.py)

Point the suite at one generator's full cohort and supply `--benchmark-data`
for the object references. Omit `--track` to obtain one overall score per
engine. V2E averages the three complete track scores and leaves the overall
score empty while any track is incomplete. A competitive ranking also requires
independent verification of generation inputs, timing and methods for that cohort.
[Public 45-minute comparisons, Table S5](https://arxiv.org/html/2612.00957v1#A1.T5)

## Honesty rules

A reference that is itself an engine run, or engine-rendered synthetic truth, is labelled in
`warnings`: such comparisons support no accuracy claim. Claim classes are computed from the
run's effects, never typed in.

## Repeats

Engines whose runs are not bit-identical are compared on N repeats.
`repeat_report(reports)` (with `None` for failed runs) returns `v2e.score_repeat/1`: per metric
the median, the MAD scaled to a normal sigma, the robust interval `median +- 3 * 1.4826 * MAD`,
IQR, min and max, plus the failure fraction, and a warning when runs mix claim classes or
provenance signatures.

## Public demonstration scores

Each scored episode includes `replay_diagnostics` alongside its three replay checks. It records the grasp-line hit, jaw width and position errors, release errors, peak forbidden force, first affected control step, number of affected steps, gripper and object rise, slip, final relation verdict and mean pad load. Distances are metres and forces are newtons. A missing width or position measurement stays null. A numeric zero is a measured value. The evaluator averages the stronger pad's normal force during the hold, so sustained contact on both sides requires separate evidence. These fields explain the recorded verdict and carry no extra scoring weight. [Released replay metrics](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/metrics.py)

For the released 88 DROID episodes, `robosimready-suite` supplies `public_demo_track` for each engine. Appearance averages four equally weighted episode means: held-out wrist SSIM, exterior scene SSIM, moved-region SSIM and target-region SSIM. Exterior values are frame-weighted across the two cameras within an episode. An explicitly null SSIM in a completed native measurement earns zero for that applicable component. A verified failure to load, rejected scene or absent entrypoint earns zero for all five measures. Missing reports, incomplete measurements, evaluator errors and unverified inputs keep the affected components and track score unavailable. Signed SSIM values use the evaluator's native range of −1 to 1. Interaction is the fraction of complete replays that passed all three checks. The complete track score gives Appearance and Interaction half the weight each. [Paper, §5 and Appendix E](https://arxiv.org/html/2612.00957v1#A5)

`public_demo_track.replay_breakdown` groups source-bound replays by the three booleans in `check_order`. In `pass_combinations`, 1 means pass and 0 means fail. For example, `011` means only contact points failed. `failed_checks.two_or_more` includes `all_three`. Each manifest item appears once in either `measured_items` or `excluded`. Exclusions distinguish missing reports, unverified sources, evaluator errors, reconstruction failures and unavailable checks. The breakdown leaves the scoring denominator and all verdicts unchanged.

Within that breakdown, `recorded_task_outcomes` counts simulated objects that rose at least half as far as the recorded robot flange, finished in the labelled relation to the target, or met both criteria. All three counts use the same `measured_items` denominator. The lift threshold comes from the robot log. Direct measurements of object motion require tracking the object in the footage. Reports missing either component or contradicting the combined outcome are listed by episode and excluded from these counts. [Released demonstration metrics](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/metrics.py#L145-L165)

For `011` episodes, `release_height_only.confirmed_z_errors_m` maps episode IDs to absolute vertical errors in metres. Confirmation requires measured grasp and target intersections, position and width errors within the embedded protocol limits, and a failed release with lateral error within the position limit and vertical error strictly above it. The [released contact test](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/metrics.py#L77-L109) compares the target surface with the predicted object bottom at release, using the initial grasp and settled bottom. It does not measure the final placement height. The episode row links its report and protocol digests to the measured errors in `replay_diagnostics` and the confirmed limits in `release_height_diagnostic`. Other contact failures are counted separately. Missing or inconsistent evidence appears by ID in `unavailable`. No threshold is assumed when an embedded protocol or its limits are absent.

The native demonstration header includes its protocol and omits the submitted-file inventory and evaluator code hash. To bind an independently recorded execution, place `report.json`, the exact original `submission/` directory, and `demo-evidence.json` together within the cohort directory. Each candidate or published agent has a separate cohort identifier. Use its immutable execution and input records to create the receipt. An unbound native report still contributes its raw replay diagnostics. [Native demonstration report writer](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/evaluate.py)

```json
{
  "schema": "v2e.robosimready-demo-evidence/1",
  "cohort": "one-frozen-method-and-budget",
  "episode": "<official item ID>",
  "engine": "mujoco",
  "protocol_sha256": "<current frozen protocol digest>",
  "report_sha256": "<SHA-256 of unmodified report.json bytes>",
  "evaluator_source_sha256": "2b5cca58e0886122c925b869f413a74068f6e8429b6d969ed48dc89305e644d4",
  "submission_map_sha256": "<canonical SHA-256 of every submitted file's relative POSIX path to byte SHA-256 map>"
}
```

The evaluator fingerprint is the canonical JSON hash of the mapping from repository-relative paths to the byte hashes of all 103 Python files under `src/robosimready` at release `7f2aa14`. Record that value from the evaluator used for the run. The importer checks it against the release, checks the report and protocol, and rehashes the complete submission. Keep a physically present empty directory for a verified empty submission. An evidence receipt identifies the evaluator and asset. Independent execution records establish which inputs the run used. Old protocols remain separate even when their replay verdicts agree. [Official implementation](https://github.com/RoboSimReady/code/tree/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready)

### Replay contact attribution

```sh
python -m openbeam_v2e.score.robosimready_contacts EPISODE submission contacts.json \
  --stock /path/to/RoboSimReady-code --data /path/to/RoboSimReady-data
```

The released report gives the largest forbidden contact force and the top-level bodies touched. This command replays one MuJoCo submission directory for `EPISODE` with the evaluator in the `--stock` checkout and its `--data` directory, and writes a `v2e.robosimready-demo-contacts/1` report. It reads the contact list after every physics step the released replay takes between the log's first and last samples. The evaluator's files stay unchanged. The scene passes the released admission rules first, and a refused scene keeps its released status without a verdict. Appearance is not rendered. A scored report carries the three verdict rows from the released metrics. `stock_peak_difference_n` is zero when the attributed contacts reproduce the evaluator's own `max_contact_force_n`. Forces are newtons, distances are metres and steps are log steps. It needs the `demo-workspace` extra and the evaluator's own dependencies.

`attribution` groups the contacts by robot link, touched top-level body, geom, grasp phase and `counted_by_stock`. An unnamed geom appears as `geom<N>`, its index in the replayed model. The phases are `approach` before the gripper starts closing, `closing` until it settles, `holding` until it starts opening, `releasing` until three steps after it has reopened, and `retreat` afterwards. Each group records its contacts and physics steps, its first and last log step, and its largest single contact with that contact's log step, time, world position and penetration. `peak_step_sum_n` is the largest sum of the group's contacts within one physics step. Counted groups come first, ordered by that sum.

`counted_by_stock` is true when the released free-space check adds the contact to the force it judges against its 5 N limit. Any robot link on a listed top-level body counts, with two exceptions on the moved object. No link counts from the closing step until three steps after the gripper has reopened, and the pads and followers do not count before the closing step. A body absent from the evaluator's object list is never counted and appears in `unlisted_bodies_touched`. `stock_forbidden_peak_by_body` sums the counted contacts on each body within one physics step and keeps the largest step, as the evaluator does, so it can exceed every single contact. `stock_forbidden_peak` is the largest of these. Its fields are null when no contact is counted, and the evaluator's measured zero stays in `free_space.max_contact_force_n`. A contact without a finite force is counted in `unmeasured_contacts` and supplies no force. [Released free-space check](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/metrics.py#L112-L134) · [Released contact reading](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/evaluation/demos/mujoco_replay.py#L253-L276)

`geometry` records the gripper event steps, the logged grasp centre and release point, the closing and approach axes at the grasp, the moved object's start, settled and final positions, its predicted bottom height at release, the target surface under the release point and the box around each listed body at the first sample. `release_z_signed_error_m` is the target surface height minus the predicted bottom height, so it is positive when the surface lies above the predicted bottom. It is null when no release ray meets the target.

The replay follows the held-out robot log, so this report is evaluation evidence. It explains a verdict for an existing scene and must never be an input to a reconstruction. For that reason the command is a module entry point and is absent from the `score` tool offered to agents. Contact forces can differ between operating systems for the same scene, so compare newtons within one host.

## Measured foam stretching

The `gauge-stretch` profile compares a simulated foam surface against the 28 motion-capture markers in one of GAUGE’s 40 physical stretching trials. It uses the measured upper fixture as an input. Its outputs describe marker motion and surface-area change under that prescribed motion. The dataset supplies motion at 30 Hz. Reaction force was not recorded in these trial files. [GAUGE experiment](https://arxiv.org/abs/2608.05948) · [Pinned measurements and task metadata](https://huggingface.co/datasets/InternRobotics/GAUGE-Dataset/tree/f95bb06e7d11142f88ffd3b6b56c7258deb8fff6)

```sh
openbeam-v2e score soft-01.json --profile gauge-stretch --benchmark-data /data/GAUGE-Dataset --out score.json
```

Pass a JSON receipt with schema `openbeam.gauge-stretch-replay/1`, a descriptive `backend`, `material` (`soft` or `hard`), an integer `trial` from 1 through 20, and the run’s `solver_warnings` dictionary. A successful run has an empty dictionary. Supply the SHA-256 digests of the GAUGE metadata, the individual trial and the adjacent mesh archive in `metadata_sha256`, `reference_file_sha256` and `data_sha256`. V2E independently identifies all 40 pinned public trial files. A comparison with a local fixture has a null `public_reference_revision`. The backend label comes from the producer.

The mesh archive has the receipt’s basename and an `.npz` extension. It contains numeric arrays in metres, with a Z-up material frame. `rest` has shape (vertices, 3), `tets` contains four integer vertex indices per positively oriented tetrahedron and `xyz_m` has shape (frames, vertices, 3). `origin_m` is the published nominal bottom-face centre in lab coordinates. `frame_s` starts at zero and covers each observed frame. The specimen spans 50 × 50 × 200 mm. V2E checks the fixed lower face and measured upper-face motion to within one micrometre and checks every recorded tetrahedron for folding.

V2E matches marker identities once using the first observation. Each match must fall within half the minimum nominal marker spacing. It follows those same material points with tetrahedral interpolation and reports displacement error in millimetres and fractional triangle-area-change error in percentage points. The two controls are a stationary specimen and a through-height affine displacement driven by the same fixture. GAUGE’s 24 published face rows contain 12 unique triangles, all on one side. The displacement metric uses all 28 markers. These measurements carry no RoboSimReady leaderboard weight.

## Deformable rest-mesh transfer

```sh
python -m pip install '.[usd]'
openbeam-v2e score usd-submission --profile deformable-interop \
  --benchmark-data observed-flex/scene.xml --out rest-transfer.json
```

Supply a free, world-coordinate deformable in the reference MJCF and a standalone
OpenUSD package containing `scene.usda` and `meta.json`. The profile
compares corresponding vertices in metres, ordered triangles or tetrahedra,
rest coordinates, total mass, Young's modulus, Poisson's ratio, density and
sheet thickness. The source mass divided by its integrated material volume
gives the reference density. Each physical value has a relative tolerance of
one part per million. The position check requires exact agreement after
conversion to the USD point precision and reports distances to the original
double-precision source.

The MJCF can describe a direct triangle or tetrahedral `flexcomp`. For a tissue
volume it can also describe one full-DOF tetrahedral `flex` attached to explicit
world bodies. Each vertex body has an identity frame, a centered inertial and
three unrestricted orthogonal XYZ slides. The flex body list gives the vertex
order and each local vertex offset is zero. V2E independently checks that the
mass of each body equals the source density times one quarter of the summed
signed volumes of its incident tetrahedra. Each tetrahedron must have positive
volume and each vertex mass must agree within one part per million. The report
records the largest relative mass error in `source_mass_model`. This checks the
MJCF mass distribution. The USD comparison covers geometry and bulk material
properties. Measuring how either engine distributes dynamic loads requires a
separate simulation.

To check a diffuse image on a sheet or volume, supply a named MJCF material
referencing one local 2D PNG and one finite UV pair per vertex. Include
`surface.png` in the USD package and its SHA-256 in
`meta.json` under `provenance.diffuse_png_sha256`. V2E compares both image
digests with the manifest and follows the bound `UsdPreviewSurface` shader
to its texture and vertex coordinates. The check includes the color space,
opaque flex tint, repeat wrapping and a separate physics material. The
expected USD coordinates are `(u, 1-v)`. An MJCF horizontal flip changes
the first coordinate to `1-u`. A vertical flip changes the second to `v`.
V2E compares the resulting pairs at USD's single-precision storage accuracy.

Two-file packages continue to measure rest geometry and physical materials.
The report's `diffuse_image_compared` flag identifies comparisons that also
checked the authored image bytes and mapping. Evaluating the resulting pixels
under lighting requires rendering.

The report includes both source file identities, the submitted manifest
identity and the Pixar and NVIDIA schema versions. It measures authored asset
transfer. Evaluating contact forces, grasp success or RoboSimReady rank
requires separate simulation evidence. [RoboSimReady deformable asset contract](https://github.com/RoboSimReady/code/blob/7f2aa14ccc7b4cc00722b3872acb6c705f3f307f/src/robosimready/generation/prompts/objects_deformable/isaac.md)

## Gaussian rendering of native tissue

```sh
openbeam-v2e score splats --profile tissue-splats --benchmark-data asset.zip \
  --grasp-report grasp-report.json --out splat-score.json
```

Supply the export directory and the exact SO-101 package and native recording used to produce it.
V2E reads both uniform and per-axis sampling manifests. It checks the source hashes, 2 kHz
physics clock, 20 Hz observations and frame identities. Every exported centre is compared in
metres with trilinear interpolation of the eight recorded nodes. The shape check decodes the
quaternion and log standard deviations and compares the full covariance matrix against the
deformation of a uniform material subcell.

An optional `rest_nodes_m` array alongside `shape_xyz` describes a shaped
specimen. Supply one local XYZ triple in metres for each lattice corner,
with X varying fastest, then Y, then Z. The package reader checks each named
node against its declared position after rounding to five decimal places.
All six tetrahedra of each rounded cell must have positive oriented volumes.
The grasp and Gaussian checks also bind the recording to those rest nodes.
For shaped cells the Gaussian orientation check normalizes the Jacobian by
the length of each rest-axis tangent at the cell centre. Without the array,
the Gaussian check requires a rectilinear rest lattice. The score reports
`explicit_rest_nodes_verified` when it checked the declared geometry.

Each frame lists any visible cell that should have been withheld and any safe cell that was
omitted. The independent check covers localized and unlocalized fractures, the sign of the six
material tetrahedra and a whole-cell orientation certificate. A pass requires agreement on
visibility, maximum centre error of at most 1 µm and maximum relative covariance error of at
most 0.00001. A wholly withheld export with correct visibility has no measured position or
covariance error. The output reports both the number of recorded samples and the subset exported.
These comparisons measure numerical rendering fidelity. Physical marker error and force error
have their own measured references. [Gaussian representation](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/) · [Deformation of Gaussian covariance](https://xpandora.github.io/PhysGaussian/)

## Whole-specimen tissue compression

The `tissue-compression` profile compares predicted compressive forces to the published rheometer measurements of 58 cylindrical specimens from seven excised porcine spinal cords. The fixed split uses nine specimens from donor 1 for calibration and retains all 49 specimens from donors 2–7 for evaluation. These measurements describe bulk specimen compression. Organ-level response, injury, surgical performance and clinical accuracy require separate validation. [Data and CC BY 4.0 licence](https://zenodo.org/records/17152951) · [Neumann et al., Acta Biomaterialia](https://doi.org/10.1016/j.actbio.2026.04.036)

```sh
openbeam-v2e score prediction-receipt.json --profile tissue-compression \
  --benchmark-data /data/rheometer.zip --out scores/compression.json
```

Use receipt schema `openbeam.tissue-compression/1` with `backend` identifying the producer, `calibration_donor: 1`, `strains` containing the 14 fractional engineering strains from 0.01 through 0.14, and a `cases` object keyed by all 58 specimen IDs (for example `PSC0101`). Each case supplies `predicted_force_n` with 14 finite, compression-positive forces in newtons, relative to the initial acquisition. An explicitly failed case instead supplies `{"status":"failed","reason":"<recorded reason>"}`. The report preserves failures and the full denominator. Missing identities, mismatched archives and extrapolation are rejected. Extra producer provenance may accompany predictions.

The scorer verifies the source ZIP SHA-256 and member CRCs. It reads each specimen’s measured radius and height in metres, tares the raw displacement and force to the first acquisition, and linearly interpolates the published averaged negative-direction curve on the registered strain grid. It preserves measured force fluctuations. Each specimen gets a curve RMSE in mN and a signed bias at 14% strain in mN, calculated as prediction minus observation.

The linear control takes the median of nine donor-1 through-origin least-squares stress–strain slopes and multiplies it by the test specimen's nominal circular area and strain. The empirical control multiplies that area by the per-strain median donor-1 nominal stress. The report retains individual curves, donor medians, the unweighted mean and median of six donor medians, pooled specimen median, peak-strain bias and paired lower/equal/higher counts for all three methods. Missing held-out predictions leave the submitted full-cohort aggregates null. Controls continue to use all available measured references. The reported backend and its training provenance are producer declarations.
