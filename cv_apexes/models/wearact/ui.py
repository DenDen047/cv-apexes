"""Local side of WearAct: upload a video and a garment, call Modal, save and show the try-on."""

import itertools
import json
import shutil
import time
from pathlib import Path
from typing import Any

import gradio as gr

from cv_apexes import runs
from cv_apexes.models.wearact import remote, wardrobe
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

TASK = "video-to-try-on-video"
NAME = "WearAct"
PAPER = "https://arxiv.org/abs/2612.13700"
CODE = "https://github.com/TaobaoTmall-AlgorithmProducts/WearAct"
ACCENT = ("#A8325E", "#EE97B9")  # rose
OUTPUT_FOLDER = "wearact"
LEDE = "The person in a video dressed in the garment of one picture, chunk by chunk."
TEASER = Teaser(
    "https://raw.githubusercontent.com/TaobaoTmall-AlgorithmProducts/WearAct/HEAD/assets/figures/teaser.jpg",
    crop=(0.0, 0.045, 0.5, 0.515),
)
STATIC_DIRS = [wardrobe.static_dir()]
CSS = """
.model-wearact .wardrobe .thumbnail-item { background: #FFFFFF; }
.model-wearact .wardrobe .thumbnail-item img { object-fit: contain !important; }
"""

AUTOMATIC = "Automatic: the nearest to the video"
SIZES = {
    AUTOMATIC: None,
    **{f"{w} × {h} · {name}": (h, w) for name, (h, w) in remote.BUCKETS.items()},
}
ALL = "All"
LANGUAGES = ("English", "Chinese")
TIMING_COLORS = [
    "var(--border-color-primary)",
    "color-mix(in srgb, var(--accent) 30%, transparent)",
    "color-mix(in srgb, var(--accent) 55%, transparent)",
    "var(--accent)",
    "color-mix(in srgb, var(--accent) 75%, transparent)",
]


def _steps(text: str | None, label: str, default: tuple[int, ...]) -> list[int]:
    """Parse a schedule such as ``1000, 750, 500, 250`` as the pipeline checks it; empty: ``default``."""
    if not text or not text.strip():
        return list(default)
    try:
        steps = [int(part) for part in text.replace(",", " ").split()]
    except ValueError as error:
        raise gr.Error(f"{label}: whole numbers separated by commas.") from error
    if not steps or not all(0 <= s <= 1000 for s in steps):
        raise gr.Error(f"{label}: one or more numbers from 0 to 1000.")
    if any(a <= b for a, b in itertools.pairwise(steps)):
        raise gr.Error(f"{label}: the numbers must go down.")
    return steps


def _config(
    first: str | None, later: str | None, shift: float | None, extra: str | None
) -> dict[str, Any] | None:
    """Collect the changes to upstream's DEFAULT_CONFIG, or ``None`` when there are none."""
    config: dict[str, Any] = {}
    first_steps = _steps(first, "First chunk steps", remote.FIRST_CHUNK_STEPS)
    if tuple(first_steps) != remote.FIRST_CHUNK_STEPS:
        config["denoising_step_list_first_chunk"] = first_steps
    later_steps = _steps(later, "Later chunk steps", remote.LATER_STEPS)
    if tuple(later_steps) != remote.LATER_STEPS:
        config["denoising_step_list"] = later_steps
    if shift and shift != remote.TIMESTEP_SHIFT:
        config["model_kwargs"] = {"timestep_shift": float(shift)}
    if extra and extra.strip():
        try:
            overrides = json.loads(extra)
        except ValueError as error:
            raise gr.Error(f"Config overrides are not valid JSON: {error}") from error
        if not isinstance(overrides, dict):
            raise gr.Error('Config overrides: a JSON object, such as {"local_attn_size": 4}.')
        config |= overrides
    return config or None


def run(
    video_path: str | None,
    reference_path: str | None,
    prompt: str | None,
    size: str,
    seed: float | None,
    max_frames: float | None,
    height: float | None,
    width: float | None,
    first_steps: str | None,
    later_steps: str | None,
    shift: float | None,
    extra: str | None,
    strict: bool,
    compare: bool,
    showcase: bool,
    chunks: bool,
) -> tuple:
    """Dress the person in the video in the garment and save the results.

    Parameters
    ----------
    video_path
        The uploaded video.
    reference_path
        The garment picture, uploaded or picked from the wardrobe.
    prompt
        The instruction, referring to the picture as ``[image1]``.
    size
        A key of ``SIZES``.
    seed
        Random seed.
    max_frames
        Only the first frames; empty or 0 for all.
    height, width
        Any size instead of ``size``; both empty or 0 to use ``size``.
    first_steps, later_steps
        The denoising schedules of the first chunk and of the later ones.
    shift
        The scheduler's timestep shift.
    extra
        Further changes to upstream's DEFAULT_CONFIG, as JSON; applied last.
    strict
        Require the architecture in the checkpoint's metadata.
    compare, showcase, chunks
        Also save the side-by-side video, the chunk-by-chunk video, each chunk as a clip.

    Returns
    -------
    tuple
        As ``show``.
    """
    if video_path is None:
        raise gr.Error("Upload a video first.")
    if reference_path is None:
        raise gr.Error("Upload a garment picture, or pick one from the wardrobe.")
    # Gradio sends None for an empty text box
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Write the instruction, or pick a garment from the wardrobe.")
    if "[image1]" not in prompt:
        gr.Warning("The instruction does not mention [image1], the garment picture.")
    # Gradio sends 0 for an empty number box; 0 means "not set" for these
    if bool(height) != bool(width):
        raise gr.Error("Give both a height and a width, or neither.")
    if height and width:
        if height < 32 or width < 32:
            raise gr.Error("Height and width must be at least 32.")
        chosen = (int(height), int(width))
    else:
        chosen = SIZES[size]
    settings: dict[str, Any] = {
        "height": chosen[0] if chosen else None,
        "width": chosen[1] if chosen else None,
        "max_frames": int(max_frames) if max_frames else None,
        "seed": int(seed if seed is not None else remote.DEFAULT_SEED),
        "compare": compare,
        "showcase": showcase,
        "chunks": chunks,
        "strict": strict,
        "config": _config(first_steps, later_steps, shift, extra),
    }
    video, reference = Path(video_path), Path(reference_path)
    begin = time.perf_counter()
    result = run_remote(
        remote.app,
        lambda: remote.predict.remote(
            video.read_bytes(),
            video.suffix.lower() or ".mp4",
            reference.read_bytes(),
            reference.suffix.lower() or ".png",
            prompt,
            settings,
        ),
    )
    wall = time.perf_counter() - begin

    out_dir = runs.new_out_dir(OUTPUT_FOLDER)
    for file, content in result["files"].items():
        (out_dir / file).write_bytes(content)
    # the garment, which the record names and the comparison shows
    shutil.copyfile(reference, out_dir / f"garment{reference.suffix.lower()}")
    names = {g.key: g.name for g in wardrobe.garments()}
    record = {
        "input": video.name,
        "garment": names.get(reference.stem, reference.name),
        "prompt": prompt,
        "size": "custom" if height and width else size,
        "options": settings,
        "wall_s": wall,
        **result["stats"],
    }
    (out_dir / "run.json").write_text(json.dumps(record, indent=1))
    return show(out_dir)


def show(out_dir: Path) -> tuple:
    """Build what the page shows for a saved run, just finished or chosen from the list.

    Returns
    -------
    tuple
        The try-on video, the side-by-side video, the chunk-by-chunk video, the HTML summary and
        the saved files.
    """
    record = runs.read_record(out_dir)
    options = record["options"]
    frames, fps = record["frames"], record["fps"]
    seconds, stream = record["seconds"], record["stream_s"]
    if options["height"] is None:
        how = "nearest of the five"
    elif (options["height"], options["width"]) in remote.BUCKETS.values():
        how = "chosen"
    else:
        how = "custom, not one WearAct was trained on"
    summary = stats_html(
        [
            ("Garment", record["garment"], "", ""),
            ("Frames", f"{frames:,}", "", f"{frames / fps:.1f} s at {fps:g} fps"),
            ("Size", f"{record['width']}×{record['height']}", "", how),
            (
                "Try-on speed",
                f"{frames / stream:.1f}",
                "fps",
                f"{record['chunks']} chunks in {stream:.0f} s",
            ),
            ("GPU memory", f"{record['peak_memory_gb']:.1f}", "GB", f"peak on {record['gpu']}"),
        ],
    )
    load = record["load_s"]
    summary += timing_html(
        [
            ("Start-up and transfer", max(record["wall_s"] - seconds, 0.0)),
            ("Model load", load),
            ("Encode", record["encode_s"]),
            ("Denoise", record["denoise_s"]),
            ("Decode", record["decode_s"]),
        ],
        TIMING_COLORS,
    )
    other = seconds - load - record["encode_s"] - record["denoise_s"] - record["decode_s"]
    summary += (
        f'<div class="saved">{other:.0f} s more inside the run went to reading the video and '
        "writing the files.</div>"
    ) + saved_html(out_dir)
    downloads = [str(p) for p in sorted(out_dir.iterdir()) if p.is_file() and p.name != "run.json"]
    extra = [out_dir / name for name in ("compare.mp4", "showcase.mp4")]
    return (
        str(out_dir / "tryon.mp4"),
        *(gr.Video(str(p) if p.exists() else None, visible=p.exists()) for p in extra),
        summary,
        gr.File(downloads, visible=True),
    )


def _shown(kind: str) -> list[wardrobe.Garment]:
    return [g for g in wardrobe.garments() if kind in (ALL, g.kind)]


def _thumbs(kind: str) -> list[tuple[str, str]]:
    return [(g.thumb, g.name) for g in _shown(kind)]


def _gallery(kind: str) -> gr.Gallery:
    return gr.Gallery(_thumbs(kind), selected_index=None)


def _wardrobe_note() -> str:
    if wardrobe.garments():
        return ""
    if wardrobe.fetching():
        return "Fetching upstream's wardrobe and examples from GitHub…"
    return "Upstream's wardrobe could not be fetched; see the log. Upload a garment picture."


def pick(kind: str, language: str, evt: gr.SelectData) -> tuple[str, str]:
    """Use the clicked garment and its instruction."""
    garment = _shown(kind)[evt.index]
    return garment.image, garment.prompt_en if language == "English" else garment.prompt_zh


def build() -> None:
    """Lay out this model's controls inside the current Gradio container."""
    wardrobe.fetch_in_background()
    model_header(
        TASK,
        NAME,
        LEDE,
        PAPER,
        CODE,
        "CC BY-NC-ND 4.0",
    )
    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=300):
            section_label("Input")
            video = gr.Video(sources=["upload"], label="Video", height=300)
            gr.Markdown(
                "Any aspect ratio: the video is cropped to the nearest of five 480p sizes. The "
                "result keeps its frame rate.",
                elem_classes=["hint"],
            )
            with gr.Row(equal_height=False):
                reference = gr.Image(
                    type="filepath",
                    sources=["upload", "clipboard"],
                    label="Garment",
                    height=260,
                    min_width=160,
                    scale=2,
                )
                prompt = gr.Textbox(
                    label="Instruction",
                    lines=7,
                    scale=3,
                    min_width=200,
                    placeholder="Replace the person's top with the … shown in [image1], keeping "
                    "their other clothing, motion, expression, and background unchanged.",
                    info="Name the garment and refer to the picture as [image1]; English or "
                    "Chinese.",
                )
            with gr.Accordion("Wardrobe and examples from upstream", open=True):
                note = gr.Markdown(_wardrobe_note(), elem_classes=["hint"])
                kind = gr.Radio([ALL, *wardrobe.KINDS.values()], value=ALL, label="Kind")
                language = gr.Radio(
                    list(LANGUAGES),
                    value="English",
                    label="Language of the instruction",
                    info="The trial used English.",
                )
                gallery = gr.Gallery(
                    _thumbs(ALL),
                    show_label=False,
                    columns=5,
                    height=330,
                    allow_preview=False,
                    object_fit="contain",
                    elem_classes=["wardrobe"],
                )
                gr.Markdown(
                    "Click a garment to use it with its instruction. The README's examples fill "
                    "in the video too:",
                    elem_classes=["hint"],
                )
                with gr.Row():
                    example_buttons = [
                        gr.Button(name, variant="secondary", size="sm", min_width=0)
                        for name in wardrobe.EXAMPLES
                    ]
            size = gr.Dropdown(
                list(SIZES),
                value=AUTOMATIC,
                label="Size (width × height)",
                info="The five 480p sizes WearAct was trained on; the video is cropped to fill it.",
            )
            with gr.Accordion("More options", open=False):
                with gr.Row():
                    seed = gr.Number(
                        value=remote.DEFAULT_SEED, precision=0, label="Seed", min_width=100
                    )
                    max_frames = gr.Number(
                        value=None,
                        minimum=0,
                        precision=0,
                        label="Max frames",
                        info="Empty or 0: the whole video.",
                        min_width=100,
                    )
                with gr.Row():
                    height = gr.Number(
                        value=None,
                        minimum=0,
                        precision=0,
                        label="Height (any)",
                        info="With a width, instead of Size; padded to a multiple of 32.",
                        min_width=100,
                    )
                    width = gr.Number(
                        value=None, minimum=0, precision=0, label="Width (any)", min_width=100
                    )
                with gr.Row():
                    first_steps = gr.Textbox(
                        ", ".join(map(str, remote.FIRST_CHUNK_STEPS)),
                        label="First chunk steps",
                        info="Denoising timesteps of the first chunk, going down.",
                        min_width=140,
                    )
                    later_steps = gr.Textbox(
                        ", ".join(map(str, remote.LATER_STEPS)),
                        label="Later chunk steps",
                        info="Of each later chunk; more steps, slower.",
                        min_width=140,
                    )
                    shift = gr.Number(
                        value=remote.TIMESTEP_SHIFT,
                        label="Timestep shift",
                        min_width=100,
                    )
                extra = gr.Textbox(
                    label="Config overrides (JSON, applied last)",
                    placeholder='{"local_attn_size": 4}',
                    info="Any other key of DEFAULT_CONFIG in upstream's inference/pipeline_wan.py.",
                )
                compare = gr.Checkbox(
                    value=True, label="Side-by-side video: input · garment · try-on"
                )
                showcase = gr.Checkbox(
                    value=False,
                    label="Chunk-by-chunk video",
                    info="The three panels with the chunk number and a progress bar over them.",
                )
                chunks = gr.Checkbox(value=False, label="Each chunk as a clip (zip)")
                strict = gr.Checkbox(
                    value=False,
                    label="Strict checkpoint metadata",
                    info="Require the architecture inside the checkpoint.",
                )
            button = gr.Button("Run", variant="primary", size="lg", elem_classes=["run-button"])
        with gr.Column(scale=5, min_width=300):
            section_label("Output")
            saved_runs = runs.picker(OUTPUT_FOLDER)
            tryon = gr.Video(label="Try-on", height=480, interactive=False)
            summary = gr.HTML(padding=False)
            files = saved_files("Saved files: try-on, side-by-side and garment")
    section_label("Side by side", "input · garment · try-on")
    side = gr.Video(show_label=False, height=440, interactive=False, visible=False)
    showcase_video = gr.Video(label="Chunk by chunk", height=440, interactive=False, visible=False)

    # the wardrobe arrives in the background on the first start: look for it until it is there
    timer = gr.Timer(2.0, active=not wardrobe.garments())

    def refresh(chosen: str) -> tuple:
        done = bool(wardrobe.garments()) or not wardrobe.fetching()
        return _gallery(chosen), _wardrobe_note(), gr.Timer(active=not done)

    timer.tick(refresh, inputs=kind, outputs=[gallery, note, timer], show_progress="hidden")
    kind.change(_gallery, inputs=kind, outputs=gallery, show_progress="hidden", queue=False)
    gallery.select(pick, inputs=[kind, language], outputs=[reference, prompt])

    def use_example(index: int, chosen_language: str) -> tuple:
        examples = wardrobe.examples()
        if not examples:
            raise gr.Error("The examples are not fetched yet; try again in a moment.")
        example = examples[index]
        text = example.prompt_en if chosen_language == "English" else example.prompt_zh
        return example.video, example.reference, text

    for index, example_button in enumerate(example_buttons):
        example_button.click(
            lambda chosen_language, index=index: use_example(index, chosen_language),
            inputs=language,
            outputs=[video, reference, prompt],
            show_progress="hidden",
        )

    outputs = [tryon, side, showcase_video, summary, files]
    run_event = button.click(
        run,
        inputs=[
            video,
            reference,
            prompt,
            size,
            seed,
            max_frames,
            height,
            width,
            first_steps,
            later_steps,
            shift,
            extra,
            strict,
            compare,
            showcase,
            chunks,
        ],
        outputs=outputs,
    )
    runs.wire(saved_runs, OUTPUT_FOLDER, show, outputs, run_event)
