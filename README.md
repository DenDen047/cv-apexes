# Computer Vision Apexes

A personal shelf of the computer vision models that worked best in hands-on trials, ready to run one-off from a local web UI.

Models are picked from papers by trying them on my own data, not by benchmark scores, and the ones that hold up are sorted by task. The web UI runs on your machine. Only the network itself runs on a [Modal](https://modal.com) GPU, in an app that exists just for the length of one run, so nothing stays up and billed between runs.

| Task | Model | What it does |
|---|---|---|
| Depth | [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | Metric depth (meters) and focal length from one photo, with an interactive 3D view |
| Human motion | [ExMR](https://github.com/twehrbein/ExMR) | SMPL-X body, hand and foot motion from one video, with rendered videos, an animated 3D view and AMASS/BVH exports (needs SMPL-X and MANO) |
| Garment | [TERZI](https://github.com/emirhanbilgic/TERZI) | Separate 3D garment mesh on an SMPL-X body from one photo, with a 3D view; the body is estimated with SAM 3D Body (needs SMPL-X) |

## Setup

Requirements: [pixi](https://pixi.sh) and a Modal account.

```bash
git clone https://github.com/DenDen047/cv-apexes.git
cd cv-apexes
pixi install
pixi run modal setup                 # log in to Modal once
cp config.example.toml config.toml   # personal settings, not committed
```

`config.toml` holds the settings that differ per person, such as the output folder and the Modal environment. Only the template `config.example.toml` is tracked by git.

Some models need files that require a (free) registration, such as SMPL-X and MANO. Point `[assets]` in `config.toml` at the folder that holds their zips (a mounted network share works) and upload them once to a private Modal volume:

```bash
pixi run upload-assets
```

## Usage

```bash
pixi run ui
```

Open http://127.0.0.1:7860, pick a task and a model, upload your data and press Run. Results are shown in the browser and saved under `outputs/<model>/<time>/`. Results that have a 3D form, such as depth, also open in an interactive 3D viewer (drag to rotate, scroll to zoom), and the `.glb` file is saved alongside.

The first run of a model builds its Modal image and bakes the weights into it, which takes a few minutes. Later runs start in seconds.

## Adding a model

Each model is a folder under `cv_apexes/models/` with two files:

- `remote.py`: the Modal app. Only GPU work goes here; weights are downloaded while the image is built, not at run time.
- `ui.py`: the Gradio controls and the local pre- and post-processing. It defines `TASK`, `NAME` and `build()`.

Register the `ui` module in `cv_apexes/registry.py`.

## License

The code in this repository is MIT licensed, see [LICENSE](LICENSE). Each model's weights keep their own license, which is often non-commercial; check the model's repository before use.
