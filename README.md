# SuperReach

SuperReach trains a single policy to track end-effector pose, Cartesian position, or joint-angle targets for a fixed-base robot arm in simulation. Bring an expanded URDF with a serial chain of bounded revolute joints, or start with the included six-joint example. No pretrained weights or datasets are required.

[Live Demo (hosted separately)](https://huggingface.co/spaces/playercc7/superreach) · [Project write-up](https://tomcc7.github.io/projects/superreach/) · [Dimensional](https://dimensional.org)

## CPU quickstart

From the repository root, with Python 3.12:

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
CUDA_VISIBLE_DEVICES= python -m pytest -q

python -m superreach.urdf run-e2e --device cpu \
  --urdf examples/simple_6dof_arm.urdf --output run/primitive \
  --updates 24 --disable-away --export-onnx --plot run/primitive/delay.svg
```

`run-e2e` combines `prepare` → `generate-data` → `train` → `eval` → `export` (ONNX export is opt-in). It builds a MuJoCo scene, generates separate training and evaluation references, trains the actor, and evaluates it closed-loop in native MuJoCo. The actor issues absolute joint-position commands at 50 Hz by default. Use `superreach-urdf --help` or `python -m superreach.urdf --help` to run the stages individually.

## CUDA and custom arms

- [URDF pipeline guide](docs/urdf-pipeline.md): supported robot and mesh formats, training flags, evaluation metrics, ONNX interface, and a seven-joint Franka Panda walkthrough.
- [CUDA training setup](docs/gpu-training.md): install `.[gpu,test]` for the batched mjlab/MuJoCo Warp trainer and select `--device cuda`. Tune the CUDA learner with `--wm-batch` (512), `--actor-batch` (1024), and `--lr-scale` (1.0). CPU and CUDA trainers use the same checkpoint format; evaluation and export run on CPU.
- [Optional cuRobo V2-Fast setup](docs/urdf-pipeline.md#optional-curobo-v2-fast-reference-generation): GPU reference generation in a separate environment. The default generator uses CPU MuJoCo and requires no cuRobo installation.

## N81: physical domain randomization and 40 ms training delay

The opt-in [N81 recipe](docs/urdf-physical-dr.md#n81-cuda-recipe) combines physical DR, a history-only SysID loss (0.01), and linear-log tracking (weight 2, scale 3 mm). It uses a 0–40 ms randomized action delay, 4,096 CUDA environments, 1,024/2,048 world-model/actor batches, 2× learning rates, and 20,000 updates per robot. The default training recipe and deployed actor inputs are unchanged.

In the archived native simulations, rated-load TCP P95 improved over the same-robot N64 controls. At 2 kg, OpenYAM went from 421.83 to 18.93 mm with centered load and from 415.85 to 18.49 mm with perturbed hardware. At 3 kg, Metal Arm went from 107.53 to 28.10 mm and from 94.50 to 22.65 mm, respectively. **Neither policy passed the promotion gates:** OpenYAM missed 40 ms HOLD and exceeded the nominal contact ceiling; Metal Arm missed HOLD at all three delays and TRACK at 0 ms. These are single-seed simulation results, not hardware qualification.

## Acknowledgements and license

SuperReach was developed at [Dimensional](https://dimensional.org) ([dimensionalOS](https://github.com/dimensionalOS)). [SuperMimic](https://supermimic.github.io/) informed the differentiable world model and policy training; the CUDA learner incorporates components credited to ETH Zurich and Chong Zhang. [PolicyIK](https://tinaliu0123.github.io/PolicyIK/) inspired the end-effector tracking formulation.

[Apache-2.0](LICENSE); see [NOTICE](NOTICE) for attribution. The [MakerMods license referenced in the notice](third_party/MakerMods-LICENSE.txt) is retained here for provenance. Simulation results are not hardware validation or collision-safety guarantees.
