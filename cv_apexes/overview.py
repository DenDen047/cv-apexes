"""Overview page: one card per model with a picture from its paper; a card opens the model."""

from html import escape
from types import ModuleType

import gradio as gr

from cv_apexes.registry import slug
from cv_apexes.teasers import CACHE

# A card clicks the model's entry in the left-hand list, which switches the page
JS = """
element.addEventListener('click', (event) => {
  const card = event.target.closest('[data-model]');
  if (!card) return;
  const entry = document.querySelector(`.side-nav button.nav-item.model-${card.dataset.model}`);
  if (!entry) return;
  entry.click();
  window.scrollTo({ top: 0, behavior: 'smooth' });
});
"""

CSS = """
/* The model pages' header, without the links column */
.overview .model-head { --accent: var(--body-text-color-subdued); grid-template-columns: 1fr; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 24px 20px;
  padding-bottom: 8px; }
.cards .card { display: flex; flex-direction: column; align-items: stretch; padding: 0; margin: 0;
  text-align: left; font: inherit; color: inherit; cursor: pointer; overflow: hidden;
  background: var(--background-fill-primary); border: 1px solid var(--border-color-primary);
  border-radius: 10px; transition: border-color .15s, box-shadow .15s, transform .15s; }
.cards .card:hover { border-color: var(--accent); transform: translateY(-2px);
  box-shadow: 0 8px 24px color-mix(in srgb, var(--accent) 22%, transparent); }
.cards .card:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }
.cards .thumb { display: block; aspect-ratio: 16 / 10; overflow: hidden; background: #FFFFFF;
  border-bottom: 3px solid var(--accent); }
.cards .thumb img { display: block; width: 100%; height: 100%; object-fit: cover;
  transition: transform .3s; }
.cards .card:hover .thumb img { transform: scale(1.04); }
/* No picture yet: a panel in the model's color with its task */
.cards .thumb.empty { display: flex; align-items: center; justify-content: center;
  background: color-mix(in srgb, var(--accent) 16%, var(--background-fill-secondary));
  font-family: var(--font-mono); font-size: 13px; color: var(--accent); }
.cards .body { display: flex; flex-direction: column; gap: 4px; padding: 12px 16px 16px; }
.cards .task { font-family: var(--font-mono); font-size: 12px; color: var(--accent); }
.cards .name { font-family: "Libertinus Serif", "Hiragino Mincho ProN", Georgia, serif;
  font-size: 22px; font-weight: 700; line-height: 1.2; color: var(--body-text-color); }
.cards .lede { font-size: 13px; line-height: 1.5; color: var(--body-text-color-subdued); }
"""


def _picture(model: ModuleType) -> str:
    path = model.TEASER.path(slug(model))
    if not path.exists():
        return f'<span class="thumb empty">{escape(model.TASK)}</span>'
    return f'<span class="thumb"><img src="/gradio_api/file={path}" alt=""></span>'


def cards_html(models: list[ModuleType]) -> str:
    """Grid of cards, in the order of the left-hand list.

    A picture still being downloaded shows as a plain panel until the next page load.
    """
    cards = "".join(
        f'<button type="button" class="card model-{slug(model)}" data-model="{slug(model)}" '
        f'aria-label="Open {escape(model.NAME)}">{_picture(model)}'
        f'<span class="body"><span class="task">{escape(model.TASK)}</span>'
        f'<span class="name">{escape(model.NAME)}</span>'
        f'<span class="lede">{escape(model.LEDE)}</span></span></button>'
        for model in models
    )
    return f'<div class="cards">{cards}</div>'


def build(models: list[ModuleType], tasks: int) -> gr.HTML:
    """Lay out the overview page and return its card grid, for refreshing on page load."""
    gr.HTML(
        '<header class="model-head"><div class="kicker">overview</div><h2>Models</h2>'
        f'<p class="lede">{len(models)} models in {tasks} tasks. Each picture comes from the '
        "model's paper or project page; pick one to open it.</p></header>",
        padding=False,
    )
    return gr.HTML(cards_html(models), js_on_load=JS, padding=False)


def static_dir() -> str:
    """Folder the card pictures are served from."""
    CACHE.mkdir(parents=True, exist_ok=True)
    return str(CACHE)
