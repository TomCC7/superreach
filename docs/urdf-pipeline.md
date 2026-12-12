# URDF-first training and deployment

Install the project in Python 3.12 with `pip install -e .` (add `.[test]` for pytest). To train on CUDA, follow the [GPU extra setup](gpu-training.md#install-for-urdf-training). The CPU path doesn't require ROS, RoboPlan, Warp, a display, pretrained weights, or a separate artifact download. All outputs should go in an ignored directory such as `run/`, or outside the checkout. Output paths must not exist yet.

## CPU quickstart

```sh
export CUDA_VISIBLE_DEVICES=
python -m superreach.urdf prepare --urdf examples/simple_6dof_arm.urdf --output run/scene
python -m superreach.urdf generate-data --scene run/scene --output run/refs-train --seed 20261118
python -m superreach.urdf generate-data --scene run/scene --output run/refs-eval --seed 20261119
python -m superreach.urdf train --scene run/scene --dataset run/refs-train --output run/fit \
  --updates 24 --disable-away --action-delay 20 --obs-delay 1 --kq-smooth .01 --command-slew -.10
python -m superreach.urdf eval --scene run/scene --dataset run/refs-eval --checkpoint run/fit/actor.pt \
  --output run/eval.json --plot run/delay.svg --delays 0 10 20 30 40
python -m superreach.urdf export --scene run/scene --checkpoint run/fit/actor.pt --output run/export
```

`run-e2e` does the same with one command and separate seeds for train/eval data. Use `export --help` (or any other subcommand with `--help`) for flags.

## Model and data boundary

- Provide an **expanded, fixed-base URDF with bounded independent revolute joints** on one serial root-to-tool chain. Fixed bodies and fixed side branches are fine. Select a tool explicitly if there are multiple leaves. Floating bases, prismatic or continuous axes, active grippers, mimic joints and multiple moving branches are not supported by this controller. Use an arm-only URDF where applicable. Provide physical inertias, collision geometry, and radian joint/velocity and Nm effort limits. MuJoCo's native importer owns URDF transform/inertia semantics.
- `--home-q` uses the joint order reported in `robot_spec.json`; choose a non-contact home inside the authored limits. A scalar gain broadcasts; vector gains follow the same order. Gains are simulation assumptions, not hardware calibration. The site is at the selected link origin. With `--ctrl-dt .02 --sim-dt .002`, the policy runs at 50 Hz with ten physics substeps. The policy issues unfiltered absolute `q_des` to force-limited PD actuators, not torques; controls are not clipped to the joint range, which is enforced in physics.
- `--exclude-contact BODY1 BODY2` explicitly excludes a named MuJoCo body pair (repeatable). Use it only for verified, unavoidable overlaps, such as a mounting seam; the exclusion is part of the saved scene and applies at all poses. Other collision pairs are unchanged.
- Relative local paths and `package://PACKAGE/...` are resolved (the latter needs `--package-root` pointing to the directory containing `PACKAGE`). STL, OBJ and MSH are supported; unsupported DAE visuals can be omitted explicitly via `--drop-visual-meshes`, which never strips collision meshes. Convert unsupported **collision** meshes offline rather than dropping them. The prepared scene copies content-addressed input assets into its output directory. Keep that directory intact. No robot mesh is bundled in Git.
- HOLD is a sampled stationary configuration; STEP is a discontinuous **reference** change; TRACK is a quintic joint-space interpolation with capped peak velocity and its native FK Cartesian trajectory. Stored configurations are checked against compiled MuJoCo contacts and limits at each policy tick. This is sampled self-collision screening with MuJoCo's body-pair filters, **not** swept-volume certification, Cartesian line planning, or a guarantee that the executed actor rollout remains collision-free. `--radius` controls how broadly to sample around home.

## Optional cuRobo V2-Fast reference generation

`generate-data --backend curobo` runs offline on an NVIDIA GPU. It does not require mjlab and does not change how `train`, `eval` or `export` consume a bank. CPU generation remains the default, with no cuRobo import. Use a separate Python 3.12 environment: cuRobo and the [mjlab training extra](gpu-training.md#install-for-urdf-training) use different Torch/CUDA pins.

```sh
uv venv --python 3.12 .venv-curobo
CUROBO_PY="$PWD/.venv-curobo/bin/python"
git clone https://github.com/NVlabs/curobo.git /path/to/curobo
git -C /path/to/curobo switch --detach 163e335cbfc559b6cec48dbcb9d82e4375ea2f70
# Install the pinned NVIDIA source with `uv pip install .[cu13-torch]` and matching CUDA wheels.
(cd /path/to/curobo && uv pip install --python "$CUROBO_PY" \
  --index pytorch=https://download.pytorch.org/whl/cu130 \
  '.[cu13-torch]' 'torch==2.9.1+cu130' 'mujoco==3.5.0' \
  'nvidia-cuda-nvrtc==13.0.48' 'nvidia-cuda-runtime==13.0.48')
uv pip install --python "$CUROBO_PY" -e .
uv pip check --python "$CUROBO_PY"
CUDA_VISIBLE_DEVICES=0 "$CUROBO_PY" -c 'import torch; print(torch.__version__, torch.ones(1, device="cuda"))'
```

Prepare the scene as shown in the [Panda example below](#7-dof-franka-emika-panda-on-cuda). Pass the **original URDF** and the same `--package-root` when it uses `package://` URIs; the backend verifies the URDF and collision mesh bytes against the prepared scene. Collision spheres are fitted to the authored collision geometry, not the original visuals or stock robot assets. Panda is the qualified example; other arms must pass the same geometry, joint layout, FK and trajectory checks.

```sh
URDF="$PANDA_PACKAGES/franka_description/robots/panda_arm.urdf"
CUDA_VISIBLE_DEVICES=0 "$CUROBO_PY" -m superreach.urdf generate-data --backend curobo \
  --scene run/panda-scene --urdf "$URDF" --package-root "$PANDA_PACKAGES" \
  --output run/panda-curobo-train --count 5334 --seed 20261118 --batch-size 32 --max-batches 256
CUDA_VISIBLE_DEVICES=0 "$CUROBO_PY" -m superreach.urdf generate-data --backend curobo \
  --scene run/panda-scene --urdf "$URDF" --package-root "$PANDA_PACKAGES" \
  --output run/panda-curobo-eval --count 64 --seed 20261119 --batch-size 32 --max-batches 256
```

This produces 16,002 training and 192 independently seeded evaluation references. Each suite has the requested `--count` (an alias for `--cases-per-suite`); the training TRACK suite has 1,778 plans per goal type. From the mjlab training environment, run a bounded handoff check before a long run:

```sh
CUDA_VISIBLE_DEVICES=0 python -m superreach.urdf train --device cuda --num-envs 2048 --updates 16 \
  --scene run/panda-scene --dataset run/panda-curobo-train --output run/panda-curobo-preflight
```

Check `status.json` for `phase: complete` and finite gradients and `training.json` for 16 completed steps on each optimizer. This checks bank loading and training, not held-out tracking quality.

- HOLD and STEP endpoints are sampled and checked in MuJoCo. cuRobo generates TRACK in three roughly equal quotas: joint goals, full-pose goals and two oriented Cartesian waypoints. Only successful plans are considered. Native timesteps and velocities are used for resampling onto the scene's control clock, with a stationary terminal hold. The default 301 samples at 50 Hz span six seconds. `--max-batches` bounds the solve attempts per mode; underfilled quotas fail rather than silently substituting paths.
- Omitting `--radius` samples over the full authored joint limits with collision rejection. This is not uniform Cartesian coverage: local goals and planner acceptance affect the distribution. Setting `--radius` bounds endpoint proposals, not the full planned path. Every exported tick passes native joint/velocity limits and sampled MuJoCo contact checks; TRACK also checks acceleration against planner limits, FK parity and goal fidelity. Neither fitted spheres nor sampled contacts certify continuous clearance, obstacles, hardware execution or policy quality.
- The same `references.npz` and `dataset.json` format feeds either trainer. `benchmark.json` records planner attempts and accepted/exported counts by mode, synchronized solve times, per-suite joint/TCP bounds and fitted-sphere coverage. `run-e2e --data-backend curobo` selects the same generator independently of `--device`; use separate stages for different train and eval sizes.

## Training and evaluation

Both backends use dual goal encoders, tri-mode conditioning, causal 16-frame history, absolute joint commands, and a differentiable world model. CUDA adds batched mjlab/MuJoCo Warp simulation, device-resident replay, multi-step open-loop residual dynamics supervision with real mean applied controls, and batched BPTT through the frozen world model. Actor returns use a discounted target-critic bootstrap; the critic learns with GAE and an EMA target. Imagination and dynamics supervision do not optimize through episode resets. The CUDA trainer ports N53’s staggered partial resets, 1,000-tick lane-stratified replay, and episode-persistent mode schedule (15% chance of one switch). Switch ticks 80–220 on a 300-tick episode scale to reference length. Dynamics uses real-data state/command normalization, delay conditioning and separate position/velocity error scales. Each actor update follows ten 8-frame dynamics minibatches and one 33-frame dynamics minibatch with a low-speed-ranked quarter; short references cap these windows without changing the actor horizon. CUDA uses Muon on hidden linear weights, Adam on the rest, and a global gradient-norm cap of 200 per learner. The CPU learner uses a small, one-step dynamics model for diagnostics.

| Flag | Effect |
| --- | --- |
| `--wm-batch 512` | CUDA samples per short world-model minibatch; the long minibatch stays at 64. |
| `--actor-batch 1024` | CUDA rollout starts per actor/critic imagination update. |
| `--lr-scale 1.0` | Positive, finite multiplier for CUDA world-model and critic learning rates and both endpoints of the actor's cosine schedule. Only `1.0` is accepted on CPU. |
| `--action-delay 20` | Max randomized delay in ms sampled per episode in integer simulator substeps, 0 to 40 ms supported. Issued commands are queued; the world model sees mean applied control over the same delayed substeps. |
| `--obs-delay 1` | Max randomized observation delay in policy frames; delay affects measured q/dq, not the issued-command channel or validity. Supported: 0–2. |
| `--kq-smooth .01 --kq-sigma .0025` | Penalize squared command sensitivity to a perturbation of only the newest observed q, in rad. Zero skips this loss entirely. |
| `--command-slew -.10` | Nonpositive coefficient on squared issued-command rate. `--command-accel 0` leaves the second-difference penalty off. |
| `--disable-away` | Remove away penalties in all modes and approach shaping in joint mode; keep Cartesian approach. |
| `--goal-source online` | Draw a fresh contact-screened stationary FK target at episode reset, without reading a training archive. Pass no `--dataset`; with `run-e2e`, a separately generated evaluation bank still exists. This changes the training goal distribution and is not a single-variable comparison with mixed-bank training. |

See [physical domain randomization](urdf-physical-dr.md) for opt-in payload and hardware variation, history-only SysID, payload-jump evaluation, and the full 40 ms N81 recipe.

CPU and CUDA `train` and `run-e2e` support two opt-in tracking shapes.
`--tracking-reward log-multiscale` replaces the broad and fine tiers with a single
smooth log-Charbonnier term per applicable error. `--tracking-reward linear-log`
adds a log penalty to a smooth linear tracking term, preserving far-field slope
while strengthening near-target gradients. Its peak tracking rate is 5.5 in every
mode. Neither option changes the other reward terms.
`--tracking-log-scale` sets the TCP scale in metres (default `0.003`, valid range
`[1e-6, 1.0]`); orientation and joint scales change proportionally.
`--tracking-log-weight` (default `2.0`, valid range `(0, 100]`) applies only to
`linear-log`. The default `--tracking-reward legacy` ignores both knobs.
Opt-in settings are recorded in the training recipe and checkpoint lineage, and in
CUDA `status.json`.

`training.json` records completed optimizer counts and per-update losses/gradient norms. `actor.pt` is an inference checkpoint, not a resumable optimizer snapshot. Evaluation reloads the actor and runs it against actual native physics, no teacher or world-model substitution. `eval.json` includes suite/mode/case identities, action delays, observed duration, TCP/orientation/joint error, rollout contact ticks, issued-command slew, joint acceleration and joint jitter (RMS of the second position difference divided by √6; includes intended motion). Metrics are over observed post-step samples, and a divergent rollout is retained and makes the CLI fail. P95 values are per rollout; the optional SVG averages those per-case P95s across completed cases and exposes incomplete counts separately. A small CPU run checks interfaces, not tracking quality or hardware readiness.

## 7-DoF Franka Emika Panda on CUDA

Use the arm-only `panda_arm.urdf` from the NVIDIA Isaac Sim URDF importer, with its original collision meshes and inertials. Set `PANDA_PACKAGES` to the local directory containing `franka_description/`. The explicit drop flag removes unsupported DAE **visuals only**. If you have a different asset source, check the tool link and joint order before copying gains/home values.

```sh
python -m superreach.urdf prepare \
  --urdf "$PANDA_PACKAGES/franka_description/robots/panda_arm.urdf" \
  --package-root "$PANDA_PACKAGES" --drop-visual-meshes --end-effector-link panda_link8 \
  --home-q 0 -0.45 0 -2.2 0 1.8 0.8 --kp 100 100 90 80 35 25 15 --kd 12 12 10 8 4 3 2 \
  --output run/panda-scene
python -m superreach.urdf generate-data --scene run/panda-scene --output run/panda-train \
  --episodes-per-suite 128 --seed 20261118
python -m superreach.urdf generate-data --scene run/panda-scene --output run/panda-eval \
  --episodes-per-suite 4 --seed 20261119
python -m superreach.urdf train --scene run/panda-scene --dataset run/panda-train --output run/panda-fit \
  --device cuda --num-envs 2048 --updates 300 --action-delay 20 --obs-delay 1 \
  --kq-smooth .01 --kq-sigma .0025 --command-slew -.10 --command-accel 0 --disable-away
python -m superreach.urdf eval --scene run/panda-scene --dataset run/panda-eval \
  --checkpoint run/panda-fit/actor.pt --output run/panda-eval.json --delays 0 10 20 30 40
python -m superreach.urdf export --scene run/panda-scene \
  --checkpoint run/panda-fit/actor.pt --output run/panda-onnx
```

CUDA defaults to 2,048 worlds, 20,000 updates, a 32-tick actor horizon, and `--disable-away` (override with `--no-disable-away`). The CPU defaults stay unchanged, including its 8-tick actor horizon. `--episodes-per-suite` is an alias for `--cases-per-suite`; increase it when building larger banks, with a separate, independently seeded evaluation bank. `run-e2e` can use `--device cuda --export-onnx`, but shares the requested bank size between its training and evaluation banks. For long runs, use the separate stages above to size them independently.

The CUDA world model predicts state rates integrated at the policy period, using its own empirical state/action standardization (`std + 0.01`) rather than the actor's proprioception floor. Collection uses 0.003 rad command exploration; imagination and deployment use the unmodified absolute actor output.

For the 1,000-update Panda tracking check, keep the CUDA defaults for delay and reward (20 ms, one observation frame, slew −0.10, accel 0, and `--disable-away`). The control used 40 ms/two-frame delays, −0.30/−0.001 penalties, and away shaping. On the same 216 held-out native rollouts at 0 and 20 ms, the N53-aligned training settings reduced mean TCP error from 503.5 to 229.0 mm in JOINT, 171.8 to 129.5 mm in EEF_6D, and 146.9 to 96.3 mm in XYZ_ONLY. Updating the world model and exploration alone with the older reward/delay flags did not recover JOINT (506.5 mm). This comparison tests the settings together, not their individual effects. All rollouts completed; XYZ_ONLY recorded 181 sampled penetration ticks in the aligned run versus none in the control, so the tracking gains do not establish collision-free operation.

CUDA uses separate training graphs for short and long world-model updates, and for policy/critic forward and backward. Replay samples the same reset-free windows without scanning every retained transition; metrics and failure checks read back together at logging boundaries. The trainer retains four collection ticks per learner call: collecting fewer ticks per call regressed Panda tracking in all three modes.

With collection and optimizer budgets matched, the 1,000-update Panda check on RTX 3090 went from 1.31 to 4.10 actor updates/s. On the same 216 held-out rollouts, mean TCP error changed from 229.0 to 226.1 mm (JOINT), 129.5 to 129.4 mm (EEF_6D), and 96.3 to 96.5 mm (XYZ_ONLY). All 216 rollouts completed in both runs. These are single-seed measurements, not bitwise or per-case parity.

The trainer appends `metrics.jsonl` and refreshes `status.json` with the completed update, PID, gradient finiteness, total and per-optimizer clipping counts, and elapsed-time update rate. It writes `training.json` and `actor.pt` on completion; an interrupted run is not resumable. `eval` and `export` still run on CPU.

On an RTX 3090 the 300-update smoke collected 2.49 million transitions at 5.27 updates/s (~63 minutes for 20,000 at that rate, not a measured full run). The first/last 20 updates averaged 0.04074/0.01457 open-loop dynamics MSE. Over the same 180 held-out native rollouts (all three modes and suites, 0–40 ms), GPU-training vs CPU-training yielded 76.6 vs 160.0 mm mean TCP error and 122.9 vs 214.2 mm mean of per-case TCP P95, with no failed cases or sampled penetration ticks in either run. Both used 300 optimizer updates, not matched transition counts. The errors are still large; the smoke tests the pipeline, not tracking quality or hardware readiness.

A separate CPU ONNX Runtime rollout drove all 11,340 held-out ticks using mixed-mode batches. On those exact observations, the largest PyTorch/ONNX command difference was `4.77e-7 rad`.

ONNX inputs are `history` (16 × (3N+1) oldest-to-newest rows: q, dq, previous issued command, valid bit), `goal_pose` (XYZ in metres, quaternion WXYZ), `goal_q` (ordered radians), and integer `mode` (0 EEF, 1 XYZ, 2 joint); all have a leading batch dimension. The output is `issued_q` in radians.
