"""Local web UI: one tab per task, one sub-tab per model."""

import gradio as gr

from cv_apexes.registry import MODELS


def main() -> None:
    """Build and launch the UI on localhost."""
    tasks: dict[str, list] = {}
    for model in MODELS:
        tasks.setdefault(model.TASK, []).append(model)

    with gr.Blocks(title="cv-apexes") as demo:
        gr.Markdown("# cv-apexes")
        for task, models in tasks.items():
            with gr.Tab(task):
                for model in models:
                    with gr.Tab(model.NAME):
                        model.build()
    demo.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1")


if __name__ == "__main__":
    main()
