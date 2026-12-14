"""Local side of 4DAnyone: upload, call Modal, save the views and show them in an orbit viewer."""

import json
import math
import re
import time
from collections.abc import Iterator
from datetime import datetime
from fractions import Fraction
from pathlib import Path

import av
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes import runs
from cv_apexes.models.fdanyone import preview, remote
from cv_apexes.remote import run_remote
from cv_apexes.teasers import Teaser
from cv_apexes.theme import model_header, saved_files, saved_html, section_label, stats_html

TASK = "video-to-multiview-video"
NAME = "4DAnyone"
PAPER = "https://arxiv.org/abs/2608.20335"
CODE = "https://github.com/ant-research/4DAnyone"
ACCENT = ("#7A2E5C", "#E59AC6")  # plum
OUTPUT_FOLDER = "4danyone"
LEDE = "Synchronized videos of a person from many viewpoints, from one casual video."
TEASER = Teaser(
    "https://raw.githubusercontent.com/ant-research/4DAnyone/HEAD/docs/assets/inference-24-views.jpg"
)

INPUT_TYPES = ("Video", "Photo")
# A photo becomes a still video, as in the trial: the same frame this many times at this rate
STILL_FRAMES = 150
STILL_FPS = 30
# Width of the mosaic of all views; the tiles keep the 9:16 of the generated videos
MOSAIC_MAX_WIDTH = 1920
# The trial's speed on an A100: about 75 s per view, all stages included
SECONDS_PER_VIEW = 75

# Orbit viewer: every view as a video element, one shown at a time and kept at the same time.
# Dragging sideways turns around the person, up and down changes the camera height. The template
# re-renders when a run sets new views; the handlers sit on the outer element, so they stay.
VIEWER_TEMPLATE = """
${value && value.views && value.views.length ? `
<div class="orbit">
  <div class="stage">
    ${value.views.map((v, i) => `<video src="${v.url}" data-yaw="${v.yaw}" data-pitch="${v.pitch}"
      data-layer="${v.layer}" class="${i === 0 ? 'on' : ''}" muted loop playsinline
      preload="auto"></video>`).join('')}
    <div class="angle"></div>
  </div>
  <div class="controls">
    <button class="play" type="button">Pause</button>
    <input class="yaw" type="range" min="0" max="${value.views.length - 1}" value="0" step="1">
  </div>
</div>` : `<div class="orbit empty">The generated views appear here after a run.</div>`}
"""
VIEWER_JS = """
const state = { index: 0, playing: true, drag: null };
const videos = () => [...element.querySelectorAll('.orbit video')];
const label = (v) => `yaw ${Number(v.dataset.yaw).toFixed(0)}°, pitch ${v.dataset.pitch}°`;
function show(index) {
  const all = videos();
  if (!all.length) return;
  index = (index + all.length) % all.length;
  const current = all[state.index] || all[0];
  const next = all[index];
  if (next !== current) {
    next.currentTime = current.currentTime;
    if (state.playing) next.play().catch(() => {});
    current.pause();
    current.classList.remove('on');
    next.classList.add('on');
  }
  state.index = index;
  const slider = element.querySelector('.orbit .yaw');
  if (slider) slider.value = index;
  const angle = element.querySelector('.orbit .angle');
  if (angle) angle.textContent = `${index + 1} / ${all.length} · ${label(next)}`;
}
function sameLayerStep(step) {
  const all = videos();
  const layer = all[state.index].dataset.layer;
  const ring = all.map((v, i) => [v, i]).filter(([v]) => v.dataset.layer === layer).map(([, i]) => i);
  const at = ring.indexOf(state.index);
  return ring[(at + step + ring.length * 64) % ring.length];
}
function otherLayer(step) {
  const all = videos();
  const layers = [...new Set(all.map((v) => v.dataset.layer))];
  const current = all[state.index];
  const target = layers[layers.indexOf(current.dataset.layer) + step];
  if (target === undefined) return state.index;
  // the view of the other layer with the nearest yaw
  let best = state.index, gap = Infinity;
  all.forEach((v, i) => {
    if (v.dataset.layer !== target) return;
    const d = Math.abs(((Number(v.dataset.yaw) - Number(current.dataset.yaw) + 540) % 360) - 180);
    if (d < gap) { gap = d; best = i; }
  });
  return best;
}
// a new run re-renders the template: start again at the first view, playing
new MutationObserver(() => {
  const all = videos();
  if (all.length && !all.some((v) => v.dataset.ready)) {
    all.forEach((v) => { v.dataset.ready = '1'; });
    state.index = 0; state.playing = true;
    all[0].play().catch(() => {});
    show(0);
  }
}).observe(element, { childList: true, subtree: true });
element.addEventListener('input', (e) => {
  if (e.target.classList.contains('yaw')) show(Number(e.target.value));
});
element.addEventListener('click', (e) => {
  if (!e.target.classList.contains('play')) return;
  const current = videos()[state.index];
  state.playing = !state.playing;
  if (state.playing) current.play().catch(() => {}); else current.pause();
  e.target.textContent = state.playing ? 'Pause' : 'Play';
});
element.addEventListener('pointerdown', (e) => {
  if (!e.target.closest('.orbit .stage')) return;
  state.drag = { x: e.clientX, y: e.clientY };
  e.target.setPointerCapture(e.pointerId);
  e.preventDefault();
});
element.addEventListener('pointermove', (e) => {
  if (!state.drag) return;
  const dx = e.clientX - state.drag.x, dy = e.clientY - state.drag.y;
  if (Math.abs(dx) >= 24) { show(sameLayerStep(dx > 0 ? -1 : 1)); state.drag.x = e.clientX; }
  if (Math.abs(dy) >= 48) { show(otherLayer(dy > 0 ? -1 : 1)); state.drag.y = e.clientY; }
});
element.addEventListener('pointerup', () => { state.drag = null; });
element.addEventListener('pointercancel', () => { state.drag = null; });
"""
CSS = (
    preview.CSS
    + """
.orbit { display: flex; flex-direction: column; align-items: center; gap: 10px; }
.orbit.empty { padding: 48px 0; color: var(--body-text-color-subdued); }
.orbit .stage { position: relative; height: 640px; aspect-ratio: 704 / 1280; cursor: grab;
  touch-action: none; user-select: none; background: #1f2229; border-radius: 6px; overflow: hidden; }
.orbit .stage:active { cursor: grabbing; }
.orbit video { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain;
  visibility: hidden; pointer-events: none; }
.orbit video.on { visibility: visible; }
.orbit .angle { position: absolute; left: 8px; bottom: 8px; padding: 2px 8px; border-radius: 4px;
  font: 12px var(--font-mono); color: #fff; background: rgba(0, 0, 0, .55); }
.orbit .controls { display: flex; gap: 12px; align-items: center; width: min(100%, 520px); }
.orbit .controls .yaw { flex: 1; accent-color: var(--accent); }
.orbit .controls .play { padding: 4px 14px; border: 1px solid var(--border-color-primary);
  border-radius: 4px; background: var(--background-fill-secondary); color: var(--body-text-color); }
"""
)


def still_video(photo: Path, path: Path) -> Path:
    """Write a photo as a still video of ``STILL_FRAMES`` frames, the model's only input form."""
    with Image.open(photo) as image:
        frame = ImageOps.exif_transpose(image).convert("RGB")
    # H.264 in 4:2:0 needs even sides
    frame = frame.crop((0, 0, frame.width // 2 * 2, frame.height // 2 * 2))
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx264", rate=STILL_FPS)
        stream.width, stream.height, stream.pix_fmt = frame.width, frame.height, "yuv420p"
        stream.options = {"crf": "12"}
        picture = av.VideoFrame.from_image(frame)
        for _ in range(STILL_FRAMES):
            container.mux(stream.encode(picture))
        container.mux(stream.encode())
    return path


def parse_pitches(text: str) -> list[int]:
    """Camera heights from ``"15"`` or ``"-10, 15, 35"``, checked as upstream does."""
    try:
        pitches = [int(part) for part in re.split(r"[\s,]+", text.strip(" []")) if part]
    except ValueError:
        raise gr.Error(
            f"Pitches must be whole degrees separated by commas, got {text!r}."
        ) from None
    low, high = remote.PITCH_RANGE
    if not pitches or len(set(pitches)) != len(pitches):
        raise gr.Error("Give one or more different pitches.")
    if any(not low <= p <= high for p in pitches):
        raise gr.Error(f"Each pitch must be from {low} to {high} degrees.")
    return pitches


def plan_hint(views_per_layer: float | None, pitches: str) -> str:
    """Markdown line under the camera settings: the number of views and a rough time."""
    try:
        layers = len(parse_pitches(pitches))
    except gr.Error as error:
        return f"⚠ {error.message}"
    total = int(views_per_layer or 0) * layers
    if total <= 0 or total % remote.VIEWS_PER_GROUP:
        return f"⚠ {total} views in all: the total must be a multiple of {remote.VIEWS_PER_GROUP}."
    minutes = total * SECONDS_PER_VIEW / 60
    return f"{total} views in all. Roughly {minutes:.0f} min on an A100 (the trial's speed)."


def camera_settings(
    views_per_layer: float | None, pitches: str, start_yaw: float | None, yaw_span: float | None
) -> tuple[int, list[int], int, int]:
    """Check the camera settings as ``run`` does, except the multiple of six for the total."""
    views = int(views_per_layer or 0)
    if views <= 0:
        raise gr.Error("Views per height must be at least 1.")
    span = int(yaw_span or 360)  # 0 or empty: a full ring
    if not 1 <= span <= 360:
        raise gr.Error("Yaw span must be from 1 to 360 degrees.")
    return views, parse_pitches(pitches), int(start_yaw or 0), span


def make_preview(
    input_type: str,
    video_path: str | None,
    photo_path: str | None,
    start_time: float | None,
    views_per_layer: float | None,
    pitches: str,
    start_yaw: float | None,
    yaw_span: float | None,
    progress: gr.Progress = gr.Progress(),  # noqa: B008 - Gradio injects the tracker this way
) -> tuple[preview.Preview, dict, str]:
    """Show the first frame in 3D with the cameras of the current settings.

    Returns
    -------
    tuple[preview.Preview, dict, str]
        The placed frame (for later settings), the viewer's value and what it assumed.
    """
    settings = camera_settings(views_per_layer, pitches, start_yaw, yaw_span)
    frame = preview.grab_frame(input_type, video_path, photo_path, start_time)
    root = runs.root(OUTPUT_FOLDER) / "previews"
    out_dir = root / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out_dir.mkdir(parents=True)
    progress(None, desc="Depth and mask of the first frame on Modal")
    placed = preview.estimate(frame, out_dir)
    notes = " ".join(placed.notes)
    return placed, preview.rig_value(placed, *settings), notes


def update_preview(
    placed: preview.Preview | None,
    views_per_layer: float | None,
    pitches: str,
    start_yaw: float | None,
    yaw_span: float | None,
) -> dict:
    """Redraw the preview's cameras for new settings; keep them while the settings are invalid."""
    if placed is None:
        return gr.skip()
    try:
        settings = camera_settings(views_per_layer, pitches, start_yaw, yaw_span)
    except gr.Error:
        return gr.skip()
    return preview.rig_value(placed, *settings)


def mosaic(videos: list[Path], layers: int, path: Path) -> Path:
    """Tile all views into one video, a row per camera height (or a few rows for one ring)."""
    count = len(videos)
    if layers > 1:
        rows = layers
    else:  # about 16:9 overall from 9:16 tiles
        rows = max(1, round(math.sqrt(count / 3.2)))
    cols = math.ceil(count / rows)
    containers = [av.open(str(video)) for video in videos]
    try:
        first = containers[0].streams.video[0]
        tile_w = min(first.width, MOSAIC_MAX_WIDTH // cols) // 2 * 2
        tile_h = round(tile_w * first.height / first.width) // 2 * 2
        rate = first.average_rate or Fraction(30)
        with av.open(str(path), "w") as out:
            stream = out.add_stream("libx264", rate=rate)
            stream.width, stream.height, stream.pix_fmt = cols * tile_w, rows * tile_h, "yuv420p"
            stream.options = {"crf": "20"}
            for frames in zip(*(c.decode(video=0) for c in containers), strict=False):
                canvas = np.zeros((rows * tile_h, cols * tile_w, 3), np.uint8)
                for i, frame in enumerate(frames):
                    r, c = divmod(i, cols)
                    tile = frame.to_ndarray(format="rgb24", width=tile_w, height=tile_h)
                    canvas[r * tile_h : (r + 1) * tile_h, c * tile_w : (c + 1) * tile_w] = tile
                out.mux(stream.encode(av.VideoFrame.from_ndarray(canvas, format="rgb24")))
            out.mux(stream.encode())
    finally:
        for container in containers:
            container.close()
    return path


def receive(
    messages: Iterator[dict], out_dir: Path, progress: gr.Progress
) -> tuple[dict, list[str]]:
    """Write the files streamed from Modal and follow upstream's log in the progress bar.

    Returns
    -------
    tuple[dict, list[str]]
        The last message (``seconds``, ``gpu``) and every log line.
    """
    log: list[str] = []
    done: dict = {}
    for message in messages:
        if message["kind"] == "log":
            line = message["line"]
            log.append(line)
            # tqdm lines look like "Generate 24 target views:  50%|█████     | 2/4 [...]"
            if match := re.match(r"(.+?):\s+(\d+)%\|", line):
                progress(int(match[2]) / 100, desc=match[1])
            elif not line.startswith("python "):
                progress(None, desc=line[:120])
        elif message["kind"] == "file":
            target = out_dir / message["name"]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(message["data"])
        else:
            done = message
    return done, log


def run(
    input_type: str,
    video_path: str | None,
    photo_path: str | None,
    references: list[str] | None,
    views_per_layer: float | None,
    pitches: str,
    start_yaw: float | None,
    yaw_span: float | None,
    enable_turbo: bool,
    enable_rcp: bool,
    enable_tcr: bool,
    target_fps: float | None,
    start_time: float | None,
    seed: float | None,
    progress: gr.Progress = gr.Progress(),  # noqa: B008 - Gradio injects the tracker this way
) -> tuple[str, str, gr.File, dict]:
    """Generate the views of the person in the uploaded video or photo and save them.

    Parameters
    ----------
    input_type
        One of ``INPUT_TYPES``.
    video_path, photo_path
        The uploaded video and photo; only the one of ``input_type`` is used.
    references
        Up to ``remote.MAX_REFERENCES`` synchronized videos from other angles.
    views_per_layer
        Views evenly spread over ``yaw_span`` at each camera height.
    pitches
        Camera heights in degrees, such as ``"15"`` or ``"-10, 15, 35"``.
    start_yaw, yaw_span
        First yaw and the range of yaws in degrees; 0 faces the person, 360 is a full ring.
    enable_turbo, enable_rcp, enable_tcr
        4DAnyone-Turbo (4 steps), proposals from six views first, and shifting view groups
        between steps.
    target_fps
        Frame rate of the output; 0 or empty keeps the input's (or the nearest of 24, 25, 30).
    start_time
        Start of the clip in the input, in seconds.
    seed
        Random seed.
    progress
        Gradio progress tracker.

    Returns
    -------
    tuple[str, str, gr.File, dict]
        As ``show``.
    """
    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    if input_type == "Photo":
        if photo_path is None:
            raise gr.Error("Upload a photo first.")
        source = still_video(Path(photo_path), out_dir / "input_still.mp4")
        name = Path(photo_path).name
    else:
        if video_path is None:
            raise gr.Error("Upload a video first.")
        source = Path(video_path)
        name = source.name
    references = references or []
    if len(references) > remote.MAX_REFERENCES:
        raise gr.Error(f"Give at most {remote.MAX_REFERENCES} reference videos.")
    layer_pitches = parse_pitches(pitches)
    views = int(views_per_layer or 0)
    total = views * len(layer_pitches)
    if total <= 0 or total % remote.VIEWS_PER_GROUP:
        raise gr.Error(f"The total number of views must be a multiple of {remote.VIEWS_PER_GROUP}.")
    yaw_span = int(yaw_span or 360)  # 0 or empty: a full ring
    if not 1 <= yaw_span <= 360:
        raise gr.Error("Yaw span must be from 1 to 360 degrees.")
    settings = {
        "views_per_layer": views,
        "layer_pitches": layer_pitches,
        "start_yaw": int(start_yaw or 0),
        "yaw_span": yaw_span,
        "enable_rcp": enable_rcp,
        "enable_tcr": enable_tcr,
        "enable_turbo": enable_turbo,
        "target_fps": target_fps or "auto",  # Gradio sends 0 for an empty number box
        "start_time": float(start_time or 0),
        "seed": int(seed or 0),
    }
    reference_files = [(Path(p).read_bytes(), Path(p).suffix) for p in references]
    progress(0, desc="Starting on Modal")
    begin = time.perf_counter()
    done, log = run_remote(
        remote.app,
        lambda: receive(
            remote.generate.remote_gen(
                source.read_bytes(), source.suffix, reference_files, settings
            ),
            out_dir,
            progress,
        ),
    )
    wall = time.perf_counter() - begin
    (out_dir / "log.txt").write_text("\n".join(log) + "\n")

    cameras = json.loads((out_dir / "cameras.json").read_text())["cameras"]
    progress(None, desc="Tiling the views")
    videos = [out_dir / camera["video"] for camera in cameras]
    mosaic(videos, len(layer_pitches), out_dir / "mosaic.mp4")

    record = {
        "input": name,
        "input_type": input_type.lower(),
        "references": [Path(p).name for p in references],
        "options": settings,
        "gpu": done["gpu"],
        "seconds": done["seconds"],
        "wall_s": wall,
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple[str, str, gr.File, dict]:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple[str, str, gr.File, dict]
        The mosaic video, the HTML summary, the saved files and the orbit viewer's views.
    """
    record = runs.read_record(out_dir)
    cameras = json.loads((out_dir / "cameras.json").read_text())["cameras"]
    metadata = json.loads((out_dir / "metadata.json").read_text())
    options, wall, seconds, gpu = (
        record["options"],
        record["wall_s"],
        record["seconds"],
        record["gpu"],
    )
    layers, yaw_span = len(options["layer_pitches"]), options["yaw_span"]
    generation = metadata["generation"]
    output = metadata["output"]
    summary = stats_html(
        [
            ("Views", f"{len(cameras)}", "", f"{layers} height(s), {yaw_span}° span"),
            (
                "Frames",
                f"{output['frames_per_video']}",
                "",
                f"{output['width']}x{output['height']} at {float(Fraction(output['fps'])):.4g} fps",
            ),
            ("GPU time", f"{seconds / 60:.1f}", "min", f"{wall / 60:.1f} min in all"),
            (
                "GPU memory",
                f"{generation['peak_vram_allocated_bytes'] / 1e9:.1f}",
                "GB",
                f"peak allocated on {gpu}",
            ),
        ],
    ) + saved_html(out_dir)
    viewer = {
        "views": [
            {
                "url": f"/gradio_api/file={(out_dir / camera['video']).resolve()}",
                "yaw": camera["yaw"],
                "pitch": camera["pitch"],
                "layer": camera["layer_index"],
            }
            for camera in cameras
        ]
    }
    downloads = [str(out_dir / f) for f in ("mosaic.mp4", "cameras.json", "metadata.json")]
    return str(out_dir / "mosaic.mp4"), summary, gr.File(downloads, visible=True), viewer


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "Apache-2.0",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            input_type = gr.Radio(list(INPUT_TYPES), value="Video", label="Input")
            video = gr.Video(
                sources=["upload"],
                label="Video (one person, at least 121 frames)",
                height=300,
            )
            photo = gr.Image(type="filepath", label="Photo", height=300, visible=False)
            references = gr.File(
                label="Reference videos (optional, 1 to 4)",
                file_count="multiple",
                file_types=["video"],
            )
            gr.Markdown(
                "Synchronized videos of the same performance from other angles. They fix what "
                "one view cannot show, such as the back. Each is cropped to the middle 9:16.",
                elem_classes=["hint"],
            )
            with gr.Accordion("More options", open=False):
                enable_turbo = gr.Checkbox(
                    value=True,
                    label="Turbo (4 steps)",
                    info="Off: the base model with 24 steps, about 6x slower to denoise; upstream "
                    "found the quality comparable.",
                )
                enable_rcp = gr.Checkbox(
                    value=True,
                    label="Proposals first (RCP)",
                    info="Drafts six views before the rest, for a single video and more than six "
                    "views. Reference videos turn it on themselves.",
                )
                enable_tcr = gr.Checkbox(
                    value=True,
                    label="Rotate view groups (TCR)",
                    info="Shifts the groups of views between steps, so all views agree.",
                )
                with gr.Row():
                    target_fps = gr.Number(
                        value=None,
                        minimum=0,
                        label="Frame rate (fps, optional)",
                        info="Empty: the input's, or 24, 25 or 30 if it divides evenly.",
                    )
                    start_time = gr.Number(
                        value=0, minimum=0, label="Start (s)", info="Of the 121 frames used"
                    )
                seed = gr.Number(value=remote.DEFAULT_SEED, precision=0, label="Seed")
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Cameras", "the first frame in 3D with the cameras of the run")
            preview_view = preview.viewer()
            with gr.Row():
                views_per_layer = gr.Number(
                    value=remote.DEFAULT_VIEWS_PER_LAYER,
                    minimum=1,
                    precision=0,
                    label="Views per height",
                    info="Evenly spread over the yaw span. 6 is a quick first test.",
                )
                pitches = gr.Textbox(
                    value=remote.DEFAULT_PITCHES.strip("[]"),
                    label="Camera heights (pitch, degrees)",
                    info="One ring per value, from -15 to 45, such as 15 or -10, 15, 35.",
                )
            with gr.Row():
                start_yaw = gr.Slider(
                    minimum=-180,
                    maximum=180,
                    value=0,
                    step=1,
                    label="Start yaw (°)",
                    info="Where the first camera is: 0 faces the person, 90 is on their right.",
                )
                yaw_span = gr.Slider(
                    minimum=1,
                    maximum=360,
                    value=360,
                    step=1,
                    label="Yaw span (°)",
                    info="The arc the cameras spread over; 360 is a full ring.",
                )
            plan = gr.Markdown(
                plan_hint(remote.DEFAULT_VIEWS_PER_LAYER, remote.DEFAULT_PITCHES),
                elem_classes=["hint"],
            )
            preview_button = gr.Button("Preview cameras", variant="secondary")
            preview_note = gr.Markdown(
                "Depth Pro 2 and BiRefNet on the first frame (about a minute on Modal), then the "
                "cameras move with the settings, without Modal.",
                elem_classes=["hint"],
            )
    section_label("Output", "all views")
    saved_runs = runs.picker(OUTPUT_FOLDER)
    with gr.Row(equal_height=False):
        with gr.Column(scale=6, min_width=280):
            tiled = gr.Video(label="Views", height=420, interactive=False)
        with gr.Column(scale=4, min_width=280):
            summary = gr.HTML(padding=False)
            files = saved_files()
    section_label("Orbit", "drag sideways to turn, up and down to change height")
    viewer = gr.HTML(
        value=None,
        html_template=VIEWER_TEMPLATE,
        js_on_load=VIEWER_JS,
        elem_classes=["orbit-viewer"],
    )

    input_type.change(
        lambda kind: (gr.Video(visible=kind == "Video"), gr.Image(visible=kind == "Photo")),
        inputs=input_type,
        outputs=[video, photo],
    )
    for control in (views_per_layer, pitches):
        control.change(
            plan_hint, inputs=[views_per_layer, pitches], outputs=plan, show_progress="hidden"
        )
    placed = gr.State(None)
    camera_inputs = [views_per_layer, pitches, start_yaw, yaw_span]
    previewing = preview_button.click(
        make_preview,
        inputs=[input_type, video, photo, start_time, *camera_inputs],
        outputs=[placed, preview_view, preview_note],
    )
    # settings moved while Modal was busy
    previewing.success(
        update_preview,
        inputs=[placed, *camera_inputs],
        outputs=preview_view,
        show_progress="hidden",
    )
    for control in camera_inputs:
        control.change(
            update_preview,
            inputs=[placed, *camera_inputs],
            outputs=preview_view,
            show_progress="hidden",
        )
    # a new input or start makes the preview stale, and one still on Modal is dropped
    for control in (input_type, video, photo, start_time):
        control.change(
            lambda: (None, None),
            outputs=[placed, preview_view],
            cancels=[previewing],
            show_progress="hidden",
        )
    run_event = button.click(
        run,
        inputs=[
            input_type,
            video,
            photo,
            references,
            views_per_layer,
            pitches,
            start_yaw,
            yaw_span,
            enable_turbo,
            enable_rcp,
            enable_tcr,
            target_fps,
            start_time,
            seed,
        ],
        outputs=[tiled, summary, files, viewer],
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, [tiled, summary, files, viewer], run_event)
