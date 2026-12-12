# SuperReach

**Precise, payload-adaptive robot arm control from any URDF through online system identification.**

[Live Browser Demo](https://huggingface.co/spaces/playercc7/superreach) · [Project Write-up](https://tomcc7.github.io/projects/superreach/)

SuperReach trains a single closed-loop neural controller to track 6D end-effector poses, 3D Cartesian positions, or joint-angle targets for a fixed-base serial robot arm. By reading recent joint motion and command history, the policy infers hardware differences and unknown payloads online—staying stable across units and changing loads without per-arm tuning. Bring any expanded URDF with bounded revolute joints, or start with the included 6-DoF example; no pretrained weights or external datasets are required.

## Features

- **End-to-end URDF-to-ONNX pipeline**: Prepare a MuJoCo scene, generate reference motions, train with a differentiable world model on CPU or CUDA, evaluate closed-loop in native MuJoCo, and export ONNX.
- **Tri-mode tracking at 50 Hz**: One compact actor handles 6D pose, XYZ position, and joint-angle goals, outputting direct absolute joint-position commands (`q_des`).
- **Online system identification**: Trains with physical domain randomization, 0–40 ms action delay, and a training-only SysID auxiliary head so a single checkpoint adapts to unknown payloads and unit-to-unit variation.
- **Sim-to-real ready**: Deployed directly onto a physical OpenYAM arm via browser WebCAN (~3–4 mm mean static TCP error up to 1.0 kg at 2× playback speed; 7.7 mm with 2.0 kg at 0.25× speed, estimated from joint encoders).

## Quickstart

On Linux x86-64 with Git, [uv](https://docs.astral.sh/uv/), and an NVIDIA driver compatible with CUDA 13.0:

```sh
git clone https://github.com/dimensionalOS/superreach.git
cd superreach
uv sync --extra gpu
uv run prep
uv run train
uv run eval
uv run export
```

`prep` fetches the pinned MakerMods Metal Arm and builds the scene and reference banks. `train` fits a 50 Hz tri-mode policy with physical domain randomization and online SysID. Everything goes under `runs/metal-arm/`: inspect `eval.json`, `delay.svg`, and `eval-3kg.json` before using `export/actor.onnx` and `export/policy.json`. The payload test is in simulation, not a hardware rating.

- **Sanity check:** Add `--quick` to both `prep` and `train`; use a fresh run directory for the full run.
- **Your own robot:** Run `uv run prep --urdf path/to/arm.urdf --out runs/my-arm`, then add `--run runs/my-arm` to the remaining commands.
- **CPU training:** Use `uv sync` and `uv run train --device cpu --quick` (evaluation always runs on CPU).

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
