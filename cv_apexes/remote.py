"""Run one Modal function call in a short-lived app."""

from collections.abc import Callable

import modal

from cv_apexes.config import load_config


def run_remote[T](app: modal.App, call: Callable[[], T]) -> T:
    """Start ``app``, run ``call`` inside it, then stop the app.

    The app exists only while ``call`` runs, so no GPU container is left running (and billed)
    after the result comes back.
    """
    environment = load_config().modal.environment
    with modal.enable_output(), app.run(environment_name=environment):
        return call()
