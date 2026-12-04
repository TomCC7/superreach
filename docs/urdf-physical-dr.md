# Physical domain randomization for fixed-base URDFs

Physical DR is opt-in (`train --dr-profile PATH`). The scene and reference-bank identities do not change. No-profile training and evaluation use the original plant and inference contract. Physical profiles describe simulation priors, not measured part tolerances or hardware payload qualification.

```sh
python -m superreach.urdf train --device cpu --scene "$SCENE" --dataset "$TRAIN" \
  --dr-profile "$PROFILE" --sysid-weight .01 --output "$RUN"
python -m superreach.urdf eval --scene "$SCENE" --dataset "$EVAL" \
  --checkpoint "$RUN/actor.pt" --dr-profile "$PROFILE" --payload-kg 3 --output "$REPORT"
# Optional 0→3 kg inertia switch: add a positive tick within every trajectory.
python -m superreach.urdf eval --scene "$SCENE" --dataset "$EVAL" \
  --checkpoint "$RUN/actor.pt" --dr-profile "$PROFILE" --payload-kg 0 \
  --payload-switch-kg 3 --payload-switch-tick 150 --output "$JUMP_REPORT"
```

A profile binds the scene, mount, and controlled names. `panda-tight-v1` is for the pinned seven-joint Panda without a separate load collision model. It uses 2,048 fixed catalog rows, centered anchors 0–3 kg by 0.5 kg, and a 40 mm solid-sphere inertia proxy with nominal CoM 35 mm along tool +Z and catalog offsets up to ±15 mm XY and ±20 mm Z. Exact-empty payload and exact-nominal hardware use separate 10% training draws. Gains and effort limits remain fixed. Link mass scales by 0.95–1.05, link CoM offsets independently by ±3 mm, and principal moments scale together by 0.92–1.08. Over the compiled nominal values it adds independently sampled damping, friction and armature, with caps 0.30/0.60/0.20 for J1–4 and 0.15/0.35/0.08 for J5–7 (SI units). The Menagerie Panda/FR3 armature/damping and Gaz et al. Panda friction model motivate order-of-magnitude prior choices, not an identification of this simulated actuator or a match to its true passive torque law. Sensor and delay defaults do not change.

Physical truth conditions the world model and critic, not the policy. A positive `--sysid-weight` trains a separate decoder from the existing causal history latent on the realized, active physical columns. `actor.pt` and ONNX keep the original tensor keys and policy signature (`history`, `goal_pose`, `goal_q`, `mode` → `issued_q`). An evaluation switch changes mass properties before the designated issued-command tick without imparting an impulse or clearing observation/command history; this is not a model of grasping. Neither native contacts nor FK clearance include payload geometry.

The packaged `general-fixed-arm-v1` is an unpinned example, not a calibrated prior. Locate it with `python -c 'from superreach.urdf.dr import preset; print(preset("general-fixed-arm-v1"))'`, copy it, and configure the mount, load anchors, and hardware ranges for your arm. Set the scene, joint, version, and catalog bindings for reproducible runs. The optional pinned Panda tests take the prepared scene directory via `SUPERREACH_TEST_PANDA_SCENE`; the scene is not bundled.

## N81 CUDA recipe

Use the [CUDA setup](gpu-training.md) and supply a prepared `SCENE`, separate `TRAIN`/`EVAL` banks, a per-arm `PROFILE`, and a fresh `RUN` directory. This reproduces the training settings. Exact archival reproduction additionally requires the original scene, banks, profile/catalog, and runtime, which are not bundled.

```sh
python -m superreach.urdf train --device cuda --scene "$SCENE" --dataset "$TRAIN" \
  --dr-profile "$PROFILE" --output "$RUN" --goal-source bank --seed 20261118 \
  --updates 20000 --horizon 32 --num-envs 4096 --wm-batch 1024 --actor-batch 2048 \
  --lr-scale 2 --action-delay 40 --obs-delay 1 --kq-smooth .01 --kq-sigma .0025 \
  --command-slew=-.10 --command-accel 0 --disable-away --sysid-weight .01 \
  --tracking-reward linear-log --tracking-log-weight 2 --tracking-log-scale .003
```

At the default 2 ms simulator step and 20 ms policy period, the 40 ms action-delay ceiling means a uniform draw of 0–20 simulator substeps per reset. Observation delay is separate (0–1 policy frames). The action-delay ceiling was the only recipe change from N79. The optional FK self-clearance reward was disabled.

For nominal native evaluation, omit the profile and use `--delays 0 20 40 --eval-obs-delay 0`. With a profile, `--payload-kg` fixes the centered anchor but does **not** disable the hardware sampler. The example CLI above does not recreate the archived paired nominal/perturbed hardware ledger. In that evaluation, 192 held-out references × three modes yielded 576 cases per condition, with 300 post-step scores per case. Both N81 checkpoints had zero native rollout failures (5,760 OpenYAM; 6,912 Metal Arm). Pooled TCP P95 was over scored ticks, not the mean of per-case P95s. Sampled same-input ONNX action parity had a maximum absolute error of 1.31×10⁻⁶ rad for each actor, not an independently ONNX-driven closed-loop comparison. See the [README](../README.md#n81-physical-domain-randomization-and-40-ms-training-delay) for the promotion verdict.

CUDA uses a finite immutable bank of combined hardware/payload draws and their native-derived constants, not native recomputation at each reset. Per-lane replay keeps the immutable recipe index. Before using CUDA for training, check native/Warp parity and run a full-shape smoke covering friction solver capacity, lane isolation, CUDA graphs, and SysID gradients.
