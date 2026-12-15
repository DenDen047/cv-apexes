"""Saved runs: one folder per run under the output folder, listed for loading and deleted together.

A run writes its files and ``run.json`` to ``OUTPUT/<model folder>/<time>/``, then builds what the
page shows from that folder alone, with the model's ``show``. Loading a saved run calls the same
``show``, so a loaded run looks just as it did when it finished.
"""

import json
import os
import platform
import shutil
import subprocess
import sys
from collections.abc import Callable, Sequence
from datetime import datetime
from html import escape
from pathlib import Path
from typing import Any

import gradio as gr

from cv_apexes.config import REPO_ROOT, load_config

STAMP = "%Y%m%d-%H%M%S"
# Every picker made by ``picker``, so that the app can refresh them all after a delete
PICKERS: list[tuple[str, gr.Dropdown]] = []


def root(folder: str) -> Path:
    """Return the model's folder under the output folder, such as ``outputs/moge_3``."""
    return load_config().paths.output_dir / folder


def new_out_dir(folder: str) -> Path:
    """Make a fresh, timestamped folder for one run of the model.

    Two runs in the same second get ``-2``, ``-3`` and so on, so they never share a folder.
    """
    base = root(folder)
    base.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime(STAMP)
    for attempt in range(1, 1000):
        out_dir = base / (stamp if attempt == 1 else f"{stamp}-{attempt}")
        try:
            out_dir.mkdir()
        except FileExistsError:
            continue
        return out_dir
    raise gr.Error(f"Too many runs in one second under {base}.")


def read_record(out_dir: Path) -> dict[str, Any]:
    """Read the run's ``run.json``."""
    return json.loads((out_dir / "run.json").read_text())


def label(name: str, record: dict[str, Any]) -> str:
    """One line for the picker: when, on what and with what."""
    try:
        when = datetime.strptime(name[:15], STAMP).strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        when = name
    parts = [when, record.get("input") or record.get("left") or ""]
    parts.append(
        str(
            record.get("model")
            or record.get("mode")
            or record.get("camera")
            or record.get("garment")
            or ""
        )
    )
    return " · ".join(part for part in parts if part)


def saved(folder: str) -> list[tuple[str, str]]:
    """Finished runs of the model, newest first, as ``(label, folder name)``.

    A folder without ``run.json`` is a run that failed or is still running, and is left out.
    """
    base = root(folder)
    if not base.is_dir():
        return []
    choices = []
    for out_dir in sorted(base.iterdir(), key=lambda p: p.name, reverse=True):
        try:
            record = read_record(out_dir)
        except (OSError, ValueError):
            continue
        choices.append((label(out_dir.name, record), out_dir.name))
    return choices


def refreshed(folder: str, select_newest: bool = False) -> gr.Dropdown:
    """Update a picker to the current list, optionally choosing the newest run."""
    choices = saved(folder)
    value = choices[0][1] if select_newest and choices else None
    return gr.Dropdown(choices=choices, value=value)


def picker(folder: str) -> gr.Dropdown:
    """Make the list of the model's saved runs; choosing one loads it (see ``wire``)."""
    dropdown = gr.Dropdown(
        choices=saved(folder),
        value=None,
        label="Saved runs",
        info="Choose one to show its results again, without running it.",
        elem_classes=["saved-runs"],
    )
    PICKERS.append((folder, dropdown))
    return dropdown


def wire(
    dropdown: gr.Dropdown,
    folder: str,
    show: Callable[..., Any],
    outputs: Sequence[gr.components.Component],
    run_event: gr.events.Dependency,
    inputs: Sequence[gr.components.Component] = (),
) -> gr.events.Dependency:
    """Load the chosen run with ``show``, and list a new run as soon as it finishes.

    Parameters
    ----------
    dropdown
        From ``picker``.
    folder
        The model's output folder name.
    show
        ``show(out_dir, *inputs)``, returning the values of ``outputs``, as the run returns them.
    outputs
        The run's outputs.
    run_event
        The run button's click event.
    inputs
        Components whose values ``show`` needs besides the folder, such as a display choice.

    Returns
    -------
    gr.events.Dependency
        The load event, for steps that follow a load as they follow a run.
    """

    def load(name: str | None, *values: object) -> object:
        out_dir = root(folder) / (name or "")
        if not name or not (out_dir / "run.json").is_file():
            raise gr.Error("This run is no longer in the output folder.")
        try:
            return show(out_dir, *values)
        except (KeyError, FileNotFoundError) as error:
            # an earlier version of the app wrote fewer files or other run.json keys
            raise gr.Error(
                f"This run was saved by an earlier version of the app and cannot be shown here. "
                f"Its files are in {out_dir}."
            ) from error

    run_event.success(
        lambda: refreshed(folder, select_newest=True), outputs=dropdown, show_progress="hidden"
    )
    return dropdown.input(load, inputs=[dropdown, *inputs], outputs=list(outputs))


def folder_size(path: Path) -> int:
    """Total bytes of the files under ``path``."""
    total = 0
    for parent, _, files in os.walk(path):
        for file in files:
            try:
                total += (Path(parent) / file).lstat().st_size
            except OSError:
                pass
    return total


def human(size: int) -> str:
    """Bytes as ``12 MB`` or ``3.4 GB``."""
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    return f"{size / 1e6:.0f} MB"


def usage(folders: Sequence[str]) -> tuple[int, int]:
    """Count the runs and bytes saved under the models' folders."""
    runs = size = 0
    for folder in folders:
        base = root(folder)
        if base.is_dir():
            runs += len(saved(folder))
            size += folder_size(base)
    return runs, size


def usage_html(folders: Sequence[str]) -> str:
    """Describe what is saved, for the side panel."""
    runs, size = usage(folders)
    output_dir = load_config().paths.output_dir
    # the default folder in the repository reads better as "outputs" than as a full path
    shown = (
        output_dir.relative_to(REPO_ROOT) if output_dir.is_relative_to(REPO_ROOT) else output_dir
    )
    where = escape(str(shown))
    if not size:
        return f'<div class="storage-note">Nothing saved in <code>{where}</code></div>'
    plural = "" if runs == 1 else "s"
    return (
        f'<div class="storage-note"><b>{runs}</b> run{plural} · <b>{human(size)}</b> in '
        f"<code>{where}</code></div>"
    )


def open_folder() -> Path:
    """Open the output folder in the file manager of the machine that runs the app.

    The folder opens on that machine's screen, which is not the browser's when the page is
    reached over the network.
    """
    output_dir = load_config().paths.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    if sys.platform == "darwin":
        command = ["open", str(output_dir)]
    elif sys.platform == "win32":
        command = ["explorer", str(output_dir)]
    else:
        command = ["xdg-open", str(output_dir)]
    try:
        # explorer returns 1 even when it opened the folder, so only a missing command counts
        subprocess.run(command, check=sys.platform != "win32", timeout=10)
    except (OSError, subprocess.SubprocessError) as error:
        raise gr.Error(f"Could not open {output_dir}: {error}") from error
    return output_dir


def machine() -> str:
    """Return the name of the machine that runs the app, such as ``Mac-Studio``."""
    return platform.node().removesuffix(".local") or "this computer"


def delete_all(folders: Sequence[str]) -> int:
    """Delete every saved run of the models, and their camera previews; return the bytes freed.

    Only the models' own folders under the output folder go, never anything else in it.
    """
    freed = 0
    for folder in folders:
        base = root(folder)
        if base.is_dir():
            freed += folder_size(base)
            shutil.rmtree(base)
    return freed
