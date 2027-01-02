"""Local web UI: tasks and their models in a left-hand list, the chosen model's page on the right."""

from types import ModuleType

import gradio as gr

from cv_apexes import overview, runs, teasers, view3d
from cv_apexes.config import load_config
from cv_apexes.registry import MODELS, slug
from cv_apexes.theme import CSS, build_theme, model_css

TITLE = "Computer Vision Apexes"
HOME = "overview"


def storage_panel(folders: list[str]) -> tuple[gr.HTML, list[gr.Dropdown]]:
    """Side panel section: what is saved, with buttons that open its folder and delete it all.

    Returns the usage line and every model's saved-run list, for refreshing them on page load.
    """
    with gr.Column(elem_classes=["nav-group", "nav-storage"]):
        gr.HTML('<div class="nav-caption">Saved results</div>', padding=False)
        note = gr.HTML(runs.usage_html(folders), padding=False)
        reveal = gr.Button("Open folder", variant="secondary", size="sm")
        ask = gr.Button("Delete all saved results", variant="secondary", size="sm")
        with gr.Column(visible=False, elem_classes=["storage-confirm"]) as confirm:
            gr.HTML(
                '<div class="storage-note">Every model\'s runs and camera previews are deleted '
                "from the output folder. This cannot be undone.</div>",
                padding=False,
            )
            with gr.Row():
                delete = gr.Button("Delete", variant="stop", size="sm", min_width=0)
                cancel = gr.Button("Cancel", variant="secondary", size="sm", min_width=0)

    pickers = [dropdown for _, dropdown in runs.PICKERS]

    def delete_runs() -> list:
        freed = runs.delete_all(folders)
        gr.Info(f"Deleted {runs.human(freed)} of saved results.")
        return [
            runs.usage_html(folders),
            gr.Button(visible=True),
            gr.Column(visible=False),
            *(runs.refreshed(folder) for folder, _ in runs.PICKERS),
        ]

    def open_folder() -> None:
        output_dir = runs.open_folder()
        gr.Info(f"Opened {output_dir} on {runs.machine()}.")

    reveal.click(open_folder, show_progress="hidden", queue=False)
    ask.click(
        lambda: (runs.usage_html(folders), gr.Button(visible=False), gr.Column(visible=True)),
        outputs=[note, ask, confirm],
        show_progress="hidden",
    )
    cancel.click(
        lambda: (gr.Button(visible=True), gr.Column(visible=False)),
        outputs=[ask, confirm],
        show_progress="hidden",
        queue=False,
    )
    delete.click(delete_runs, outputs=[note, ask, confirm, *pickers])
    return note, pickers


def main() -> None:
    """Build and launch the UI on localhost."""
    tasks: dict[str, list[ModuleType]] = {}
    for model in MODELS:
        tasks.setdefault(model.TASK, []).append(model)
    teasers.fetch_missing((slug(model), model.TEASER) for model in MODELS)

    with gr.Blocks(title=TITLE, fill_width=True) as demo:
        gr.HTML(
            f'<div class="app-bar"><span class="wordmark">{TITLE}</span>'
            '<span class="tagline">Computer vision models that held up on real data, '
            "one run at a time on a Modal GPU</span></div>",
            padding=False,
        )
        with gr.Row(equal_height=False, elem_classes=["shell"]):
            with gr.Column(scale=0, min_width=260, elem_classes=["side-nav"]):
                buttons: dict[str, gr.Button] = {
                    HOME: gr.Button(
                        "Overview",
                        variant="primary",
                        size="md",
                        elem_classes=["nav-item", "nav-home"],
                    )
                }
                gr.HTML('<div class="nav-caption">Tasks</div>', padding=False)
                # Each task is a heading; its models hang under it on a guide line
                for task, models in tasks.items():
                    with gr.Column(elem_classes=["nav-group"]):
                        gr.HTML(f'<div class="nav-task">{task}</div>', padding=False)
                        with gr.Column(elem_classes=["nav-models"]):
                            for model in models:
                                buttons[slug(model)] = gr.Button(
                                    model.NAME,
                                    variant="secondary",
                                    size="md",
                                    elem_classes=["nav-item", f"model-{slug(model)}"],
                                )
                storage = gr.Column(elem_classes=["nav-storage-slot"])
            # The tab bar is hidden; the list on the left switches the tabs
            with (
                gr.Column(scale=1, min_width=320),
                gr.Tabs(selected=HOME, elem_classes=["model-tabs"]) as pages,
            ):
                with gr.Tab("Overview", id=HOME, elem_classes=["overview"]):
                    cards = overview.build(MODELS, len(tasks))
                for model in MODELS:
                    with gr.Tab(
                        model.NAME, id=slug(model), elem_classes=["model", f"model-{slug(model)}"]
                    ):
                        model.build()
        # after the pages, whose saved-run lists the delete button refreshes
        folders = [model.OUTPUT_FOLDER for model in MODELS]
        with storage:
            note, pickers = storage_panel(folders)
        # marks the end of the page, which is otherwise hard to tell from more content below
        gr.HTML(
            f'<div class="app-foot" role="contentinfo"><span class="wordmark">{TITLE}</span>'
            f"<span>{len(MODELS)} models in {len(tasks)} tasks · each run is one Modal app, "
            "torn down when it ends · results are saved under the output folder</span>"
            '<a href="https://github.com/DenDen047/cv-apexes" target="_blank" '
            'rel="noopener">Source</a></div>',
            padding=False,
        )

        def show(chosen: str) -> list:
            return [gr.Tabs(selected=chosen)] + [
                gr.Button(variant="primary" if name == chosen else "secondary") for name in buttons
            ]

        # the cards and lists were filled when the app started: bring them up to date on each
        # page load, which also shows the card pictures downloaded since
        demo.load(
            lambda: [
                overview.cards_html(MODELS),
                runs.usage_html(folders),
                *(runs.refreshed(f) for f, _ in runs.PICKERS),
            ],
            outputs=[cards, note, *pickers],
            show_progress="hidden",
        )

        for name, button in buttons.items():
            button.click(
                lambda chosen=name: show(chosen),
                outputs=[pages, *buttons.values()],
                show_progress="hidden",
                queue=False,
            )

    css = (
        CSS
        + overview.CSS
        + view3d.CSS
        + "\n".join(
            model_css(slug(model), model.ACCENT) + getattr(model, "CSS", "") for model in MODELS
        )
    )
    output_dir = str(load_config().paths.output_dir)
    # results are served from the output folder as they are, not copied to Gradio's cache, and
    # by URL to the viewers that load them themselves (the 3D views, 4DAnyone's orbit); a model's
    # STATIC_DIRS hold files of its own, such as WearAct's wardrobe
    static = [output_dir, overview.static_dir()]
    static += [path for model in MODELS for path in getattr(model, "STATIC_DIRS", [])]
    gr.set_static_paths(static)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        theme=build_theme(),
        css=css,
        footer_links=[],
        allowed_paths=static,
        show_error=True,  # say what went wrong, not only that something did
    )


if __name__ == "__main__":
    main()
