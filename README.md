# Computer Vision Apexes

A personal shelf of the computer vision models that worked best in hands-on trials, ready to run one-off from a local web UI.

Models are picked from papers by trying them on my own data, not by benchmark scores, and the ones that hold up are sorted by task. The web UI runs on your machine. Only the network itself runs on a [Modal](https://modal.com) GPU, in an app that exists just for the length of one run, so nothing stays up and billed between runs.

| Task | Model | What it does |
|---|---|---|
| `image-to-depth` | [Depth Pro 2](https://github.com/apple-aiml-research/ml-depth-pro-2) | Metric depth (meters) and focal length from one photo, with a 3D view of the points or a surface through them |
| `image-to-depth` | [MoGe-3](https://github.com/microsoft/MoGe) | Metric point map, depth, normals and field of view from one photo, with fine detail; a 3D view of the points or a surface through them, in the photo's colors or shaded by the normals, and the full-resolution mesh and point cloud |
| `image-to-depth` | [MoGe-2](https://github.com/microsoft/MoGe) | MoGe-3's page with MoGe-2's four checkpoints (ViT-L with or without normals, ViT-B, ViT-S): the same maps, 3D view and files, without the refinement; the ViT-L without normals gives no normal map |
| `image-to-depth` | [ContextDepth](https://github.com/Zeyu-Xiao/contextdepth) | Metric depth of a photo and of three outpaintings that widen it by 10% per side (OneReward + MoGe-2), with the estimated camera and a 3D view of each; optionally one prediction picked with the DIODE reference bank. Needs access to FLUX.1-Fill-dev on Hugging Face |
| `stereo-to-depth` | [FoundationStereo](https://github.com/NVlabs/FoundationStereo) | Disparity from a rectified stereo pair, with FoundationStereo's two checkpoints and Fast-FoundationStereo's three; given the camera matrix and baseline, also metric depth, a point cloud and a 3D view |
| `video-to-human-motion` | [ExMR](https://github.com/twehrbein/ExMR) | SMPL-X body, hand and foot motion from one video, with rendered videos, an animated 3D view and AMASS/BVH exports (needs SMPL-X and MANO) |
| `video-to-human-motion` | [GVHMR](https://github.com/zju3dv/GVHMR) | SMPL-X body motion of the main person in a video, in the camera and on the ground, with a static camera, SimpleVO or DPVO; rendered videos and an animated 3D view (needs SMPL-X and SMPL) |
| `image-to-human-mesh` | [UniBody](https://github.com/DaraVaram/UniBody) | 3D body mesh with hands (MHR) for everyone in one photo, in a single network call, with the meshes drawn over the photo and a 3D view that starts from the photo's viewpoint (needs access to SAM 3D Body on Hugging Face) |
| `video-to-multiview-video` | [4DAnyone](https://github.com/ant-research/4DAnyone) | Synchronized videos of a person from up to dozens of viewpoints, from one video or photo and optional reference videos, with a mosaic of all views and a viewer you drag to orbit the person; before a run, a 3D preview of the first frame (Depth Pro 2 and BiRefNet) shows where the cameras will be and what each one frames, and follows the camera settings as they change (needs SMPL-X) |
| `image-to-garment-mesh` | [TERZI](https://github.com/emirhanbilgic/TERZI) | Separate 3D garment mesh on an SMPL-X body from one photo, with a 3D view that shows the garment and the body together or apart. All four TERZI models; the garments come from an automatic SAM mask, a mask you paint, or the whole outfit; the body from PromptHMR, SAM 3D Body or your own file (needs SMPL-X, SMPL and the PromptHMR files) |
| `video-to-try-on-video` | [WearAct](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct) | The person in a video dressed in the garment of one picture, at 480p and chunk by chunk, with a video of input, garment and result side by side; pick a garment and its instruction from upstream's wardrobe of 95, or try the README's two dance videos |
| `image-to-head-mesh` | [GNM Head](https://github.com/google/GNM) | 3D head mesh (GNM) with eyes, teeth and tongue, fitted to one face in a photo or a video, with the landmarks and the mesh drawn next to the input, a 3D view from the camera's viewpoint that plays the frames, the model's parameters, and the expressions as 68 OpenXR blendshapes |
| `image-to-4d-face` | [Face Anything](https://github.com/kocasariumut/FaceAnything) | Depth, normals and canonical coordinates of a face from one photo or a video, consistent over time, with upstream's orbit videos and point tracks, per-frame point clouds and a 3D view that plays the frames |
| `images-to-point-cloud` | [WorldMirror 3](https://github.com/Wang-pengfei/WorldMirror-3) | Camera poses, intrinsics, depth with confidence and one colored point cloud of a scene, from 1 to 400 unordered photos or a video, without any camera data; every frame next to its depth, and a 3D view of the cloud with the estimated cameras |
| `video-to-4d-scene` | [MoGe-4D](https://github.com/microsoft/MoGe-4D) | Metric 3D points that follow the motion in a video, with cameras, depth and upstream's overview video, or one point cloud of a still scene from unordered photos; a 3D view that plays the moving points among the still ones, with the estimated cameras. The field of view can be given; with the estimated one, telephoto shots came out too close in trials |
| `images-to-3DGS` | [4K4World](https://github.com/weiyixue999/4K4World) | 3D Gaussians of a scene at 4K from 3 to 9 photos taken from the front, with cameras estimated by COLMAP (DA3 or Pi3X if you choose, or your own `scene.json`), videos between the input cameras and around the middle one, and a 3D view of the Gaussians |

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

Some models need files that require a (free) registration, such as SMPL-X, SMPL and MANO, or that are shared only through the authors' Google Drive, such as PromptHMR's checkpoint. Point `[assets]` in `config.toml` at the folder that holds them (a mounted network share works; `config.example.toml` lists each file and where to get it) and upload them once to a private Modal volume:

```bash
pixi run upload-assets
```

## Usage

```bash
pixi run ui
```

Open http://127.0.0.1:7860. The first page shows every model as a card with a picture from its paper; pick a card, or a model from the list of tasks on the left, upload your data and press Run. The pictures are not in the repository: the UI downloads them from the papers' pages on its first start and keeps them under `.cache/teasers/`, so a card shows a plain panel until its picture has arrived and the page is reloaded. WearAct's page fetches upstream's wardrobe and examples (about 50 MB) the same way, into `.cache/wearact/`. Results are shown in the browser and saved under `outputs/<model>/<time>/`. Each model's **Saved runs** list shows its earlier results again without running anything. **Open folder** at the bottom of the task list opens the output folder in the file manager of the computer that runs the UI, and **Delete all saved results** at the bottom of the task list removes every model's saved runs from the output folder. Results that have a 3D form, such as depth, also open in an interactive 3D viewer (drag to rotate, scroll to zoom). Depth results show one point per pixel, with a point size slider that applies as you drag it, or a surface through the points.

The first run of a model builds its Modal image and bakes the weights into it, which takes a few minutes. Later runs start in seconds.

## Adding a model

Each model is a folder under `cv_apexes/models/` with two files:

- `remote.py`: the Modal app. Only GPU work goes here; weights are downloaded while the image is built, not at run time.
- `ui.py`: the Gradio controls and the local pre- and post-processing. It defines `TASK`, `NAME`, `LEDE` (one line on what the model does, shown on its page and its card), `ACCENT` (the page's accent color, light and dark), `TEASER` (where the card's picture comes from, with the frame of a GIF or video and a crop) and `build()`, which lays the page out with the helpers in `cv_apexes/theme.py`. It may also define `CSS` for styles of its own, and `STATIC_DIRS` for folders of its own files that the page shows, such as WearAct's wardrobe.

Register the `ui` module in `cv_apexes/registry.py`.

## License

The code in this repository is MIT licensed, see [LICENSE](LICENSE). Each model's weights keep their own license, which is often non-commercial; check the model's repository before use.
