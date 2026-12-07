"""Local side of Omni-Reason-1: upload videos and an instruction, call Modal, save the answer."""

import json
import time
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from cv_apexes.config import load_config
from cv_apexes.models.omni_reason import remote
from cv_apexes.remote import run_remote
from cv_apexes.theme import model_header, saved_files, section_label, stats_html

TASK = "video-to-video"
NAME = "Omni-Reason-1"
PAPER = "https://omni-reason.com/paper"
CODE = "https://github.com/hokindeng/omni-reason"
ACCENT = ("#2F5E7A", "#86BEDD")  # steel blue

# Where the input comes from: your files, or one of upstream's included examples, which bring
# their own instruction (and reference)
SOURCES = {
    "Your video": None,
    "Example: highlight the robot": "robot",
    "Example: colorize from a reference": "colorization",
}
# Instructions to start from: the two examples' and the depth one of upstream's README
INSTRUCTIONS = {
    "Highlight the robot": (
        "Highlight the complete visible physical robot in green, including the robot arm body, "
        "gripper, joints, and physically attached cables. Preserve the original scene, camera "
        "view, timing, and every non-robot pixel. Do not highlight furniture, printed robot "
        "images, reflections, shadows, screens, rails, pillows, drawers, or unrelated objects. "
        "Do not infer or complete robot geometry that is invisible or outside the frame."
    ),
    "Colorize from a reference": (
        "Colorize the entire grayscale video using the provided RGB image of its first frame as "
        "the color reference. Keep the colors of people, objects, and the scene consistent with "
        "the reference and stable over time. Preserve all motion, camera movement, structure, "
        "frame timing, and resolution. Return the complete color video."
    ),
    "Depth": (
        "Create a frame-aligned depth visualization. Show the nearest surfaces in dark purple or "
        "blue and the farthest in dark red."
    ),
}
OPTIMIZATIONS = {
    "reuse": "upstream's default, the same pixels as the reference code",
    "reference": "the reference code, without reusing the text encoding",
    "fast": "reuses the clean conditioning inside each run; rounding may differ",
    "compiled": "fast, plus compiled transformer blocks; slower to start",
}
MAX_INPUTS = 4  # inputs and references each: the model's role positions
FPS = 24  # the model's timeline


def _optional(value: float | None) -> int | None:
    """Turn an empty or zero Gradio number into ``None`` (upstream's default), else an int."""
    return int(value) if value else None


def run(
    source: str,
    video: str | None,
    more_inputs: list[str] | None,
    prompt: str,
    references: list[str] | None,
    frames: float,
    height: float,
    width: float,
    seed: float,
    steps: float,
    cfg_scale: float,
    source_frames: float | None,
    source_start: float | None,
    reference_frames: float | None,
    reference_start: float | None,
    optimization: str,
    resident: bool,
) -> tuple[str, gr.File, str]:
    """Generate the answer video and save it with its settings.

    Parameters
    ----------
    source
        A key of ``SOURCES``.
    video, more_inputs
        The input video and any further input videos.
    prompt
        The task instruction.
    references
        Reference images or videos, optional.
    frames, height, width, seed, steps, cfg_scale, source_frames, source_start,
    reference_frames, reference_start, optimization, resident
        Upstream's options of the same names (``height`` and ``width`` are ``--bucket``);
        an empty window option keeps upstream's default.

    Returns
    -------
    tuple
        The answer video, the downloadable files and an HTML summary.
    """
    example = SOURCES[source]
    inputs = [video] if video else []
    inputs += more_inputs or []
    if example is None:
        if not inputs:
            raise gr.Error("Upload an input video first, or pick an example.")
        if not prompt.strip():
            raise gr.Error("Write the task instruction first.")
    if len(inputs) > MAX_INPUTS or len(references or []) > MAX_INPUTS:
        raise gr.Error(f"At most {MAX_INPUTS} input videos and {MAX_INPUTS} references.")

    def files(paths: list[str]) -> list[tuple[bytes, str]]:
        return [(Path(p).read_bytes(), Path(p).suffix.lower()) for p in paths]

    settings: dict[str, Any] = {
        "example": example,
        "frames": int(frames),
        "height": int(height),
        "width": int(width),
        "steps": int(steps),
        "cfg_scale": float(cfg_scale),
        "seed": int(seed),
        "optimization": optimization,
        "resident": resident,
        "source_frames": _optional(source_frames),
        "reference_frames": _optional(reference_frames),
        "source_start": _optional(source_start),
        "reference_start": _optional(reference_start),
    }
    function = remote.predict_resident if resident else remote.predict
    begin = time.perf_counter()
    try:
        result = run_remote(
            remote.app,
            lambda: function.remote(
                prompt.strip(),
                [] if example else files(inputs),
                [] if example else files(references or []),
                settings,
            ),
        )
    except ValueError as error:  # upstream's checks: frame counts, bucket, token budget
        raise gr.Error(str(error)) from error
    wall = time.perf_counter() - begin

    out_dir = (
        load_config().paths.output_dir / "omni_reason" / datetime.now().strftime("%Y%m%d-%H%M%S")
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in result["files"].items():
        (out_dir / name).write_bytes(content)
    stats = result["stats"]
    names = [Path(p).name for p in inputs] if not example else [example]
    record = {"inputs": names, "options": settings, "wall_s": wall, **stats}
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))

    summary = stats_html(
        [
            (
                "Frames",
                f"{settings['frames']}",
                "",
                f"{settings['frames'] / FPS:.1f} s at {FPS} fps",
            ),
            (
                "Size",
                f"{settings['width']}×{settings['height']}",
                "",
                f"{stats['tokens']:,} tokens",
            ),
            (
                "GPU time",
                f"{stats['seconds']:.0f}",
                "s",
                f"{stats['load_seconds']:.0f} s to load, {wall:.0f} s in all, {stats['gpu']}",
            ),
        ],
        saved=out_dir,
    )
    if example:
        summary += f'<p class="hint">Instruction: {escape(stats["prompt"])}</p>'
    downloads = [str(out_dir / name) for name in sorted(result["files"])]
    return str(out_dir / "sample_000.mp4"), gr.File(downloads, visible=True), summary


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    model_header(
        TASK,
        NAME,
        "One video model for hundreds of vision tasks: give it a video and an instruction, get "
        "the answer as a video.",
        PAPER,
        CODE,
        "LTX-2 Community and Gemma terms",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=4, min_width=280):
            section_label("Input")
            source = gr.Radio(list(SOURCES), value="Your video", label="Input")
            video = gr.Video(sources=["upload"], label="Input video", height=260)
            preset = gr.Dropdown(
                list(INSTRUCTIONS),
                value=None,
                label="Start from an instruction",
                info="Fills the box below; edit it freely.",
            )
            prompt = gr.Textbox(
                lines=4,
                label="Instruction",
                placeholder="Describe the task, such as what to track, restore, edit or predict.",
            )
            references = gr.File(
                label="References (optional, up to 4)",
                file_count="multiple",
                file_types=["image", "video"],
            )
            reference_hint = gr.Markdown(
                "An image or a video the task needs, such as a colored first frame to colorize "
                "from, or the appearance of a person to keep.",
                elem_classes=["hint"],
            )
            with gr.Row():
                frames = gr.Number(
                    value=25,
                    precision=0,
                    minimum=1,
                    step=8,
                    label="Frames",
                    info="8n+1: 25 is about 1 s, 49 about 2 s, 97 about 4 s.",
                )
                seed = gr.Number(value=42, precision=0, label="Seed")
            with gr.Row():
                height = gr.Number(value=256, precision=0, minimum=32, step=32, label="Height (px)")
                width = gr.Number(value=448, precision=0, minimum=32, step=32, label="Width (px)")
            gr.Markdown(
                "The input is resampled to 24 fps, scaled and center-cropped to this size, and "
                "only its first frames are used. Multiples of 32; longer or larger answers may not "
                "fit the model's token budget.",
                elem_classes=["hint"],
            )
            with gr.Accordion("More options", open=False):
                with gr.Row():
                    steps = gr.Number(value=50, precision=0, minimum=2, label="Steps")
                    cfg_scale = gr.Number(value=1.5, minimum=0, label="Guidance (CFG)")
                more_inputs = gr.File(
                    label="More input videos (optional)",
                    file_count="multiple",
                    file_types=["video"],
                )
                with gr.Row():
                    source_start = gr.Number(
                        value=None,
                        precision=0,
                        minimum=0,
                        label="Input start (frame at 24 fps)",
                        info="Empty: 0. 24 starts 1 s in.",
                    )
                    source_frames = gr.Number(
                        value=None,
                        precision=0,
                        minimum=1,
                        label="Input frames",
                        info="8n+1. Empty: the answer's.",
                    )
                with gr.Row():
                    reference_start = gr.Number(
                        value=None,
                        precision=0,
                        minimum=0,
                        label="Reference start (frame)",
                        info="Of a video reference.",
                    )
                    reference_frames = gr.Number(
                        value=None,
                        precision=0,
                        minimum=1,
                        label="Reference frames",
                        info="8n+1; an image keeps one.",
                    )
                optimization = gr.Radio(
                    list(OPTIMIZATIONS),
                    value="reuse",
                    label="Computation",
                    info="; ".join(f"{key}: {text}" for key, text in OPTIMIZATIONS.items()) + ".",
                )
                resident = gr.Checkbox(
                    value=False,
                    label="Keep every model on the GPU (H100 or 80 GB A100)",
                    info="Faster per step. Off: upstream's default, the models take turns on a "
                    "48 GB L40S.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=6, min_width=280):
            section_label("Output")
            answer = gr.Video(label="Answer", height=420, interactive=False)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: answer video, inference-config.json")

    preset.change(lambda key: INSTRUCTIONS.get(key, gr.skip()), inputs=preset, outputs=prompt)
    source.change(
        lambda key: [gr.update(visible=SOURCES[key] is None)] * 5,
        inputs=source,
        outputs=[video, preset, prompt, references, reference_hint],
    )
    button.click(
        run,
        inputs=[
            source,
            video,
            more_inputs,
            prompt,
            references,
            frames,
            height,
            width,
            seed,
            steps,
            cfg_scale,
            source_frames,
            source_start,
            reference_frames,
            reference_start,
            optimization,
            resident,
        ],
        outputs=[answer, files, summary],
    )
