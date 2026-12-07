"""Local web UI: tasks and their models in a left-hand list, the chosen model's page on the right."""

from types import ModuleType

import gradio as gr

from cv_apexes import view3d
from cv_apexes.config import load_config
from cv_apexes.registry import MODELS
from cv_apexes.theme import CSS, build_theme, model_css

TITLE = "Computer Vision Apexes"


def slug(model: ModuleType) -> str:
    """Folder name of the model, such as ``depth_pro_2``."""
    return model.__name__.split(".")[-2]


def main() -> None:
    """Build and launch the UI on localhost."""
    tasks: dict[str, list[ModuleType]] = {}
    for model in MODELS:
        tasks.setdefault(model.TASK, []).append(model)

    with gr.Blocks(title=TITLE, fill_width=True) as demo:
        gr.HTML(
            f'<div class="app-bar"><span class="wordmark">{TITLE}</span>'
            '<span class="tagline">Computer vision models that held up on real data, '
            "one run at a time on a Modal GPU</span></div>",
            padding=False,
        )
        with gr.Row(equal_height=False, elem_classes=["shell"]):
            with gr.Column(scale=0, min_width=260, elem_classes=["side-nav"]):
                gr.HTML('<div class="nav-caption">Tasks</div>', padding=False)
                buttons: dict[str, gr.Button] = {}
                # Each task is a heading; its models hang under it on a guide line
                for task, models in tasks.items():
                    with gr.Column(elem_classes=["nav-group"]):
                        gr.HTML(f'<div class="nav-task">{task}</div>', padding=False)
                        with gr.Column(elem_classes=["nav-models"]):
                            for model in models:
                                buttons[slug(model)] = gr.Button(
                                    model.NAME,
                                    variant="primary" if not buttons else "secondary",
                                    size="md",
                                    elem_classes=["nav-item", f"model-{slug(model)}"],
                                )
            # The tab bar is hidden; the list on the left switches the tabs
            with (
                gr.Column(scale=1, min_width=320),
                gr.Tabs(elem_classes=["model-tabs"]) as pages,
            ):
                for model in MODELS:
                    with gr.Tab(
                        model.NAME, id=slug(model), elem_classes=["model", f"model-{slug(model)}"]
                    ):
                        model.build()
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

        for name, button in buttons.items():
            button.click(
                lambda chosen=name: show(chosen),
                outputs=[pages, *buttons.values()],
                show_progress="hidden",
                queue=False,
            )

    css = (
        CSS
        + view3d.CSS
        + "\n".join(
            model_css(slug(model), model.ACCENT) + getattr(model, "CSS", "") for model in MODELS
        )
    )
    # the output folder is served too, for viewers that load saved results by URL (4DAnyone)
    demo.queue(default_concurrency_limit=1).launch(
        server_name="127.0.0.1",
        theme=build_theme(),
        css=css,
        footer_links=[],
        allowed_paths=[str(load_config().paths.output_dir)],
    )


if __name__ == "__main__":
    main()
