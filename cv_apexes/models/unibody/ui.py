"""Local side of UniBody: upload a photo, call Modal, save the body meshes and show them in 3D."""

import json
import time
from pathlib import Path

import gradio as gr
import numpy as np
import trimesh
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

from cv_apexes import runs, view3d
from cv_apexes.animated_glb import vertex_normals
from cv_apexes.models.unibody import remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import (
    model_header,
    saved_files,
    saved_html,
    section_label,
    stats_html,
    timing_html,
)

TASK = "image-to-human-mesh"
NAME = "UniBody"
PAPER = "https://arxiv.org/abs/2612.24195"
CODE = "https://github.com/DaraVaram/UniBody"
ACCENT = ("#11708F", "#6FC3E0")  # sky blue, the color of upstream's overlay
OUTPUT_FOLDER = "unibody"
LEDE = "A 3D body mesh with hands for everyone in one photo, in a single fast pass."
# UniBody's column of the tennis photo in the project page's comparison
TEASER = Teaser(
    "https://daravaram.github.io/UniBody/figures/qual-crowds.webp",
    crop=(0.752, 0.5605, 0.999, 0.954),
)

# One color per person in the 3D view, largest person first; the first is the overlay's blue
PEOPLE_COLORS = (
    "#61ADEB",
    "#E8965A",
    "#7CC08A",
    "#D97FA8",
    "#E3C46B",
    "#9A8FE0",
    "#5FC4BE",
    "#C9A184",
)
# Decoder choice -> remote.EXIT_LAYERS
DECODERS = {
    "All 6 layers": 0,
    **{f"First {n}" if n > 1 else "First 1": n for n in remote.EXIT_LAYERS if n},
}
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 45%, transparent)",
    "color-mix(in srgb, var(--accent) 25%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 75%, transparent)",
    "color-mix(in srgb, var(--accent) 60%, transparent)",
]


def _linear(color: str) -> list[float]:
    """RGBA of a hex color in linear light, as glTF's color factors are read."""
    return [(int(color[i : i + 2], 16) / 255) ** 2.2 for i in (1, 3, 5)] + [1.0]


def write_meshes(verts: np.ndarray, faces: np.ndarray, path: Path) -> None:
    """Write everyone's mesh to one GLB, one node and one color per person.

    Parameters
    ----------
    verts
        ``(people, V, 3)`` in meters in the camera frame (x right, y down, z forward).
    faces
        ``(F, 3)`` triangles, the same for everyone.
    path
        The GLB file, in glTF's frame: y up, the camera at the origin looking down -z.
    """
    scene = trimesh.Scene()
    for i, person in enumerate(verts * np.array([1, -1, -1], dtype=verts.dtype)):
        # with the normals given, trimesh does not compute them, which is slow without scipy
        mesh = trimesh.Trimesh(
            person, faces, vertex_normals=vertex_normals(person, faces), process=False
        )
        mesh.visual = TextureVisuals(
            material=PBRMaterial(
                baseColorFactor=_linear(PEOPLE_COLORS[i % len(PEOPLE_COLORS)]),
                metallicFactor=0.0,
                roughnessFactor=0.8,
            )
        )
        scene.add_geometry(mesh, node_name=f"person_{i + 1}", geom_name=f"person_{i + 1}")
    path.write_bytes(scene.export(file_type="glb", include_normals=True))


def run(
    image_path: str | None,
    confidence: float,
    max_people: float | None,
    focal_px: float | None,
    decoder: str,
    fast: bool,
    timed_calls: float | None,
) -> tuple:
    """Recover the body meshes of the people in the uploaded photo and save the results.

    Parameters
    ----------
    image_path
        The photo.
    confidence
        Person detection threshold.
    max_people
        How many people to reconstruct, the largest first; empty or 0 for upstream's 16.
    focal_px
        Focal length in pixels; empty or 0 for the image diagonal.
    decoder
        A key of ``DECODERS``.
    fast
        Compile the network and run the decoder in bf16, as in the paper's timings.
    timed_calls
        Extra network calls to measure its time; empty or 0 for none.

    Returns
    -------
    tuple
        As ``show``.
    """
    if image_path is None:
        raise gr.Error("Upload a photo first.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    settings = {
        "focal_px": focal_px or None,
        "confidence": confidence,
        "max_people": int(max_people or remote.DEFAULT_MAX_PEOPLE),
        "exit_after": DECODERS[decoder],
        "fast": fast,
        "timed_calls": int(timed_calls or 0),
    }
    path = Path(image_path)
    begin = time.perf_counter()
    result = run_remote(remote.app, lambda: remote.predict.remote(path.read_bytes(), settings))
    wall = time.perf_counter() - begin
    if not result["files"]:
        raise gr.Error("No person was found in the photo. Try a lower detection threshold.")

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    with np.load(out_dir / "unibody.npz") as arrays:
        write_meshes(arrays["verts"], arrays["faces"], out_dir / "meshes.glb")
    record = {"input": path.name, "options": settings, "wall_s": wall, **result["stats"]}
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The photo next to upstream's overlay, the HTML summary, the saved files and the 3D view's
        value.
    """
    record = runs.read_record(out_dir)
    options, times = record["options"], record["timings"]
    people, detected = record["people"], record["detected"]
    with np.load(out_dir / "unibody.npz") as arrays:
        distances = arrays["cam_t"][:, 2]
        # what the 3D view orbits around, in its frame (y up)
        target = np.median(arrays["verts"].reshape(-1, 3), axis=0) * [1, -1, -1]
    near, far = f"{distances.min():.1f}", f"{distances.max():.1f}"
    stats = [
        (
            "People",
            str(people),
            "",
            "all that were found" if people == detected else f"the largest of {detected} found",
        ),
        ("Distance", near if near == far else f"{near}–{far}", "m", "from the camera"),
        (
            "Focal length",
            f"{record['focal_px']:.0f}",
            "px",
            "given" if options["focal_px"] else "image diagonal",
        ),
        ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
    ]
    if record["network_ms"] is not None:
        note = f"everyone in one call, median of {options['timed_calls']}"
        stats.insert(1, ("Network", f"{record['network_ms']:.0f}", "ms", note))
    summary = stats_html(stats)
    summary += timing_html(
        [
            ("Start-up", max(record["wall_s"] - sum(times.values()), 0.0)),
            ("Person detection", times["detect"]),
            ("Model load", times["load"]),
            ("Meshes", times["infer"]),
            ("Timed calls", times["measure"]),
            ("Overlay and files", times["render"]),
        ],
        TIMING_COLORS,
    ) + saved_html(out_dir)
    fov = np.degrees(2 * np.arctan(record["height"] / (2 * record["focal_px"])))
    view = view3d.mesh_value(
        out_dir / "meshes.glb",
        float(fov),
        target,
        "Everyone in the camera frame, in meters; one color per person",
    )
    downloads = [str(out_dir / file) for file in ("meshes.glb", "unibody.npz", "overlay.jpg")]
    return str(out_dir / "overlay.jpg"), summary, gr.File(downloads, visible=True), view


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(TASK, NAME, LEDE, PAPER, CODE, "SAM License and DINOv3 License")
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            image = gr.Image(type="filepath", label="Photo with one or more people", height=360)
            confidence = gr.Slider(
                0.05,
                0.95,
                value=remote.DEFAULT_CONFIDENCE,
                step=0.05,
                label="Detection threshold",
                info="YOLO11 pose finds the people and their wrists. Lower finds more of them: "
                "0.3 for a crowd.",
            )
            max_people = gr.Number(
                value=remote.DEFAULT_MAX_PEOPLE,
                minimum=1,
                precision=0,
                label="People at most",
                info="The largest in the photo are kept.",
            )
            focal_px = gr.Number(
                value=0,
                minimum=0,
                label="Focal length (px, optional)",
                info="Sets the distance and the perspective. 0: the image diagonal.",
            )
            with gr.Accordion("More options", open=False):
                decoder = gr.Radio(
                    list(DECODERS),
                    value=next(iter(DECODERS)),
                    label="Decoder",
                    info="UniBody was also trained to predict the body after each of the first "
                    "three layers; stopping there is faster and less accurate.",
                )
                timed_calls = gr.Number(
                    value=remote.DEFAULT_TIMED_CALLS,
                    minimum=0,
                    precision=0,
                    label="Timed calls",
                    info="Repeats the network to measure its time; the meshes stay the same. "
                    "0: no measurement.",
                )
                fast = gr.Checkbox(
                    value=False,
                    label="Compile the network",
                    info="The paper's timing setup: torch.compile and a bf16 decoder. Compiling "
                    "takes two to three minutes, so one photo takes longer in all.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            overlay = gr.Image(label="Photo and meshes", height=420, interactive=False)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: meshes.glb, unibody.npz (MHR meshes, keypoints)")
    section_label("3D", "from the photo's viewpoint; drag to rotate, scroll to zoom")
    view = view3d.viewer()
    outputs = [overlay, summary, files, view]
    run_event = button.click(
        run,
        inputs=[image, confidence, max_people, focal_px, decoder, fast, timed_calls],
        outputs=outputs,
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
