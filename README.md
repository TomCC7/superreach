# SuperReach

**Precise, payload-adaptive robot arm control from any URDF through online system identification.**

[Live Browser Demo](https://huggingface.co/spaces/playercc7/superreach) · [Project Write-up](https://tomcc7.github.io/projects/superreach/)

SuperReach trains a single closed-loop neural controller to track 6D end-effector poses, 3D Cartesian positions, or joint-angle targets for a fixed-base serial robot arm. By reading recent joint motion and command history, the policy infers hardware differences and unknown payloads online—staying stable across units and changing loads without per-arm tuning. Bring any expanded URDF with bounded revolute joints, or start with the included 6-DoF example; no pretrained weights or external datasets are required.

## Features

- **End-to-end URDF-to-ONNX pipeline**: Prepare a MuJoCo scene, generate reference motions, train with a differentiable world model on CPU or CUDA, evaluate closed-loop in native MuJoCo, and export ONNX.
- **Tri-mode tracking at 50 Hz**: One compact actor handles 6D pose, XYZ position, and joint-angle goals, outputting direct absolute joint-position commands (`q_des`).
- **Online system identification**: Trains with physical domain randomization, 0–40 ms action delay, and a training-only SysID auxiliary head so a single checkpoint adapts to unknown payloads and unit-to-unit variation.
- **Sim-to-real ready**: Deployed directly onto a physical OpenYAM arm via browser WebCAN (~3–4 mm mean static TCP error up to 1.0 kg at 2× playback speed; 7.7 mm with 2.0 kg at 0.25× speed, estimated from joint encoders).

## Quickstart: train a MakerMods Metal Arm policy on CUDA

Run these blocks in order from the SuperReach checkout, in the same Bash shell. You need Git, [uv](https://docs.astral.sh/uv/), and an NVIDIA GPU on Linux x86-64 with a driver compatible with CUDA 13.0. The environment, robot assets, and run outputs all go into a fresh scratch directory.

**1. Install the CUDA training stack.**

```sh
set -e
WORK=$(mktemp -d)
printf 'Quickstart workspace: %s\n' "$WORK"
uv venv --python 3.12 "$WORK/venv"
. "$WORK/venv/bin/activate"
uv pip install -e '.[gpu,test]' --torch-backend cu130
uv pip check
python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))'
```

**2. Prepare the arm.** Clone the pinned public, no-gripper URDF. Its base and first-link collision meshes overlap at their mounting seam. Exclude only that pair in the compiled scene; all meshes and other collision checks stay in place. The training TCP is the origin of `link6`.

```sh
git clone https://github.com/makermods-robotics/metal-python-ros.git "$WORK/metal"
git -C "$WORK/metal" switch --detach bccf3c82a21453a7b1784a94966456e16ff0f008
PACKAGES="$WORK/metal/metal_ros2/src"
python -m superreach.urdf prepare \
  --urdf "$PACKAGES/metal_description/urdf/metal_no_gripper.urdf" \
  --package-root "$PACKAGES" --end-effector-link link6 \
  --exclude-contact base_link link1 \
  --home-q 0 -1.05 1.45 -0.4 0 0 \
  --kp 300 500 500 400 25 20 --kd 5 5 5 4 0.2 0.2 \
  --output "$WORK/scene"
```

**3. Generate training and held-out references.** This runs on CPU and samples separate HOLD, STEP, and TRACK banks (16,002 training and 192 held-out trajectories at 50 Hz). No external dataset or planner is needed.

```sh
python -m superreach.urdf generate-data --scene "$WORK/scene" \
  --output "$WORK/train-bank" --seed 20261118 --cases-per-suite 5334 --ticks 301 --radius 0.8
python -m superreach.urdf generate-data --scene "$WORK/scene" \
  --output "$WORK/eval-bank" --seed 20261119 --cases-per-suite 64 --ticks 301 --radius 0.8
```

**4. Bind and validate a physical domain randomization (DR) profile.** Start from the packaged generic prior, set a 0–3 kg simulated payload range, and bind the profile to this scene, joint order, MuJoCo version, and generated payload catalog. These are simulation settings, not measured tolerances or a hardware payload rating.

```sh
python - "$WORK" <<'PY'
import json
import sys
from pathlib import Path

from superreach.urdf.dr import load_dr, preset
from superreach.urdf.scene import digest, load_scene

work = Path(sys.argv[1])
scene = work / 'scene'
_, spec = load_scene(scene)
profile = json.loads(preset('general-fixed-arm-v1').read_text())
profile.update(name='metal-quickstart-v1', description='Uncalibrated Metal Arm simulation prior')
profile['binding'].update(scene_digest=digest(spec), joint_names=spec['joint_names'], mujoco=spec['mujoco'])
profile['payload'].update(max_kg=3.0, anchors_kg=[0., 0.5, 1., 1.5, 2., 2.5, 3.])
path = work / 'dr-profile.json'
path.write_text(json.dumps(profile, indent=2) + '\n')
profile['payload']['catalog_sha256'] = load_dr(scene, path).catalog_sha256
path.write_text(json.dumps(profile, indent=2) + '\n')
print('Admitted DR catalog:', load_dr(scene, path).catalog_sha256)
PY
```

**5. Train the policy on CUDA.** Trains a full 50 Hz tri-mode policy (20,000 updates, 4,096 parallel worlds, 0–40 ms randomized action delay, and history-based online SysID) and writes `train/actor.pt` and `train/training.json` (~1.5 hours on a 16 GB GPU such as an RTX 5060 Ti). To run a fast 1-minute sanity check first, lower `--cases-per-suite 32 --ticks 101`, `--num-envs 64 --wm-batch 64 --actor-batch 128`, and `--updates 128`.

```sh
python -m superreach.urdf train --device cuda --scene "$WORK/scene" \
  --dataset "$WORK/train-bank" --dr-profile "$WORK/dr-profile.json" \
  --output "$WORK/train" --seed 20261118 --updates 20000 --horizon 32 \
  --num-envs 4096 --wm-batch 1024 --actor-batch 2048 --lr-scale 2 \
  --action-delay 40 --obs-delay 1 --kq-smooth .01 --kq-sigma .0025 \
  --command-slew=-.10 --command-accel 0 --disable-away --sysid-weight .01 \
  --tracking-reward linear-log --tracking-log-weight 2 --tracking-log-scale .003
```

**6. Evaluate and export.** Native MuJoCo evaluation runs on CPU, first on the nominal plant and then with a centered 3 kg payload and sampled hardware variation. Inspect the reports for rollout failures, contacts, and tracking error before using the exported `export/actor.onnx` and `export/policy.json`. Export does not certify the policy for hardware.

```sh
python -m superreach.urdf eval --scene "$WORK/scene" --dataset "$WORK/eval-bank" \
  --checkpoint "$WORK/train/actor.pt" --delays 0 20 40 \
  --output "$WORK/eval.json" --plot "$WORK/delay.svg"
python -m superreach.urdf eval --scene "$WORK/scene" --dataset "$WORK/eval-bank" \
  --checkpoint "$WORK/train/actor.pt" --delays 0 20 40 \
  --dr-profile "$WORK/dr-profile.json" --payload-kg 3 --output "$WORK/eval-3kg.json"
python -m superreach.urdf export --scene "$WORK/scene" \
  --checkpoint "$WORK/train/actor.pt" --output "$WORK/export"
```

## Documentation

- [URDF Pipeline Guide](docs/urdf-pipeline.md) — supported robot/mesh formats, training flags, evaluation metrics, ONNX I/O, optional cuRobo V2-Fast reference generation, and a 7-DoF Franka Panda walkthrough.
- [CUDA Training Setup](docs/gpu-training.md) — batched `mjlab` / MuJoCo Warp GPU training (`pip install -e '.[gpu,test]'` and `--device cuda`).
- [Physical Domain Randomization](docs/urdf-physical-dr.md) — opt-in physical DR, history-based SysID loss, and 0–40 ms delay training recipe.

## Citation

If you use SuperReach in your work, please cite:

```bibtex
@software{chen2026superreach,
  author = {Chen, Che and Dimensional},
  title  = {SuperReach: Precise Robot Arm Control through Online SysID},
  year   = {2026},
  url    = {https://github.com/dimensionalOS/superreach}
}
```

## Acknowledgements

- [SuperMimic](https://supermimic.github.io/) (ETH Zurich, Chong Zhang) for the differentiable world-model and policy training framework.
- [PolicyIK](https://tinaliu0123.github.io/PolicyIK/) for inspiring the end-effector tracking formulation.

## License

Licensed under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) and [third_party/MakerMods-LICENSE.txt](third_party/MakerMods-LICENSE.txt) for third-party attributions.
