"""Run one Modal function call in a short-lived app."""

import html
import re
from collections.abc import Callable

import gradio as gr
import modal

from cv_apexes.config import load_config

# The line of a traceback that names the exception, such as "torch.OutOfMemoryError: CUDA out of ..."
EXCEPTION_LINE = re.compile(
    r"^(?:\w+\.)*(?:(\w+): (.+)|(\w+(?:Error|Exception|Interrupt)):?)$", re.MULTILINE
)
MAX_MESSAGE = 400


def explain(error: Exception) -> str:
    """Say in one or two sentences what went wrong in a Modal call, as HTML for the page."""
    name, message = type(error).__name__, str(error)
    # An exception of a library that only the image has arrives as Modal's own, with the remote
    # traceback in its text; the last exception in there is the real one
    _, _, remote_traceback = message.partition("remote traceback:\n")
    if found := EXCEPTION_LINE.findall(remote_traceback):
        name, message = found[-1][0] or found[-1][2], found[-1][1]
    elif isinstance(error, modal.exception.FunctionTimeoutError):
        return "The run took longer than its time limit and was stopped."
    message = message.strip()
    if "out of memory" in message.lower():
        first = message.partition(". ")[0]
        message = f"The GPU ran out of memory. Try fewer frames or a smaller size. ({first})"
    else:
        message = f"{name}: {message}" if message else name
    return html.escape(message if len(message) <= MAX_MESSAGE else message[:MAX_MESSAGE] + "…")


def run_remote[T](app: modal.App, call: Callable[[], T]) -> T:
    """Start ``app``, run ``call`` inside it, then stop the app.

    The app exists only while ``call`` runs, so no GPU container is left running (and billed)
    after the result comes back. What goes wrong is shown on the page until it is closed; the whole
    traceback is in the log.
    """
    environment = load_config().modal.environment
    try:
        with modal.enable_output(), app.run(environment_name=environment):
            return call()
    except gr.Error:
        raise
    except Exception as error:
        raise gr.Error(explain(error), duration=None) from error
