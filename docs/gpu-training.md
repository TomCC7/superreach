# CUDA training for URDF arms

## Install for URDF training

Use Linux x86-64, Python 3.12, and an NVIDIA GPU with a driver compatible with CUDA 13.0. Install the CUDA stack in a separate virtual environment:

```sh
python3.12 -m venv .venv-urdf-gpu
. .venv-urdf-gpu/bin/activate
python -m pip install -e '.[gpu,test]' --extra-index-url https://download.pytorch.org/whl/cu130
python -m pip check
python -c 'import torch; from mjlab.sim import Simulation; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name())'
CUDA_VISIBLE_DEVICES= python -m pytest -q -rs  # Native CUDA tests skip
CUDA_VISIBLE_DEVICES=0 python -m pytest -q -rs # Includes CUDA graph and native simulation tests
```

The `gpu` extra pins mjlab 1.6.1, MuJoCo and MuJoCo Warp 3.11.0, and Warp 1.14.0. The Panda smoke used PyTorch 2.14.1+cu130. The optional [cuRobo planner](urdf-pipeline.md#optional-curobo-v2-fast-reference-generation) uses its own environment and is not needed for CUDA training with CPU-generated data.

## Select a training backend

Use `--device cuda` on `train` or `run-e2e` to require CUDA. `--device auto` uses CPU if CUDA or the optional simulator imports are unavailable; failures after backend selection do not fall back to CPU. `--device cpu` is the default. Use `CUDA_VISIBLE_DEVICES` to select a GPU and `--num-envs` to size the CUDA batch.

See the [Franka Panda walkthrough](urdf-pipeline.md#7-dof-franka-emika-panda-on-cuda) for scene preparation, reference data generation, training, native evaluation and ONNX export.

## Optional differentiable FK self-clearance

Set `--self-collision-fk-weight W` to subtract `dt * W * sum(relu(margin - clearance)^2)` from each imagined transition and from the real-transition critic TD target. The enabled critic mixes imagined and real losses equally. `--self-collision-margin` is in metres and defaults to `0.03`; at this margin `W=600` costs `0.54` reward units per second for one pair at zero clearance. With weight zero (the default), there is no proxy setup, FK calculation, additional replay field, or reward change. The actor/checkpoint ABI and world-model objective are unchanged.

The trainer builds pairs from the compiled fixed-base scene (non-world bodies, contact masks, explicit pairs/excludes, and MuJoCo's weld/parent rules). Sphere and capsule axes are exact; boxes, cylinders, ellipsoids and meshes use enclosing proxies. A box-face projection bound tightens the capsule estimate. The estimated clearance is piecewise differentiable; it is neither a mesh penetration depth nor a safety certificate, and it is evaluated at sampled poses, not swept between them. Contact-free references can be inside the requested margin or be conservatively flagged by the proxies. Validate margin and weight against your robot's actual contact and tracking metrics before adopting them.

See the [N81 recipe](urdf-physical-dr.md#n81-cuda-recipe) for the 40 ms physical-DR training configuration. It leaves the optional clearance reward disabled.
