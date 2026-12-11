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

Requires Python 3.12.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES= python -m pytest -q
```

Run a full CPU smoke pipeline (`prepare` → `generate-data` → `train` → `eval` → `export`) on the included 6-DoF arm:

```sh
python -m superreach.urdf run-e2e --device cpu \
  --urdf examples/simple_6dof_arm.urdf \
  --output run/primitive \
  --updates 24 --disable-away --export-onnx \
  --plot run/primitive/delay.svg
```

To run individual stages or inspect options:

```sh
python -m superreach.urdf --help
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
