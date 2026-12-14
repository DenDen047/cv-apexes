"""Look of the web UI: paper and ink, thin rules, one accent color per model.

The neutrals follow the research-report template of the html-report-writing skill. Each model
module sets ``ACCENT = (light, dark)``; ``model_css`` scopes it to that model's page, so the run
button, focus rings and selected options take the model's color and nothing else does.
"""

import inspect
from html import escape
from pathlib import Path

import gradio as gr

# light, dark
BG = ("#FFFFFF", "#151514")
SURFACE = ("#F7F6F3", "#1D1D1B")
RAISED = ("#E8E5DE", "#2F2E2B")
INK = ("#161616", "#E8E6E1")
MUTED = ("#4A4A48", "#A8A6A0")
SUBTLE = ("#8C8A84", "#9A9892")
RULE = ("#D9D6CF", "#3A3936")
LINK = ("#5B2E9E", "#B79CF0")
ERROR = ("#B3261E", "#F08A80")

# Background of the 3D viewers: soft dark gray, not black, so dark meshes still read
VIEWER_CLEAR = (0x1F / 255, 0x22 / 255, 0x29 / 255, 1.0)

SANS = ["Hiragino Sans", "Noto Sans JP", "system-ui", "sans-serif"]
MONO = ["SF Mono", "Menlo", "ui-monospace", "monospace"]


_THEME_KEYS = set(inspect.signature(gr.themes.Base.set).parameters)


def _pair(name: str, value: tuple[str, str]) -> dict[str, str]:
    """Light and dark values of one theme variable; some variables have no dark variant."""
    pair = {name: value[0]}
    if f"{name}_dark" in _THEME_KEYS:
        pair[f"{name}_dark"] = value[1]
    return pair


def build_theme() -> gr.themes.Base:
    """Gradio theme with the shared neutrals; accents come from ``model_css``."""
    theme = gr.themes.Base(font=SANS, font_mono=MONO, radius_size="md", spacing_size="md")
    colors = {
        "body_background_fill": BG,
        "background_fill_primary": BG,
        "background_fill_secondary": SURFACE,
        "block_background_fill": BG,
        "panel_background_fill": SURFACE,
        "body_text_color": INK,
        "body_text_color_subdued": MUTED,
        "block_title_text_color": INK,
        "block_label_text_color": MUTED,
        "block_info_text_color": SUBTLE,
        "accordion_text_color": MUTED,
        "border_color_primary": RULE,
        "block_border_color": RULE,
        "panel_border_color": RULE,
        "input_border_color": RULE,
        "input_border_color_hover": SUBTLE,
        "input_border_color_focus": INK,
        # fields and secondary buttons sit a step off the page, so they read as controls
        "input_background_fill": SURFACE,
        "input_background_fill_focus": SURFACE,
        "input_placeholder_color": SUBTLE,
        "color_accent": INK,
        "color_accent_soft": SURFACE,
        "border_color_accent": INK,
        "border_color_accent_subdued": RULE,
        "loader_color": INK,
        "slider_color": INK,
        "link_text_color": LINK,
        "link_text_color_hover": LINK,
        "link_text_color_visited": LINK,
        "link_text_color_active": LINK,
        "button_primary_background_fill": INK,
        "button_primary_background_fill_hover": MUTED,
        "button_primary_border_color": INK,
        "button_primary_text_color": BG,
        "button_secondary_background_fill": SURFACE,
        "button_secondary_background_fill_hover": RAISED,
        "button_secondary_border_color": RULE,
        "button_secondary_text_color": INK,
        "checkbox_background_color_selected": INK,
        "checkbox_border_color_selected": INK,
        "checkbox_border_color": SUBTLE,
        "checkbox_label_background_fill": BG,
        "checkbox_label_background_fill_hover": SURFACE,
        "checkbox_label_background_fill_selected": SURFACE,
        "checkbox_label_border_color": RULE,
        "checkbox_label_border_color_selected": INK,
        "code_background_fill": SURFACE,
        "error_text_color": ERROR,
        "error_border_color": ERROR,
        "error_icon_color": ERROR,
        "table_border_color": RULE,
    }
    settings: dict[str, str] = {}
    for name, value in colors.items():
        settings |= _pair(name, value)
    settings |= {
        "block_label_background_fill": "transparent",
        "block_label_background_fill_dark": "transparent",
        "block_label_border_width": "0px",
        "block_label_text_size": "11px",
        "block_label_text_weight": "600",
        "block_label_shadow": "none",
        "block_title_text_size": "13px",
        "block_title_text_weight": "600",
        "block_info_text_size": "12px",
        "block_border_width": "1px",
        "block_radius": "10px",
        "block_shadow": "none",
        "block_shadow_dark": "none",
        "button_primary_shadow": "none",
        "button_large_radius": "8px",
        "button_large_text_weight": "600",
        "button_large_padding": "12px 16px",
        "input_radius": "6px",
        "input_border_width": "1px",
        "button_border_width": "1px",
        "input_shadow": "none",
        "input_shadow_focus": "none",
        "checkbox_label_shadow": "none",
        "shadow_drop": "none",
        "shadow_drop_lg": "0 8px 24px rgba(22,22,22,.16)",
        "layout_gap": "16px",
        "prose_text_size": "14px",
        "body_text_size": "14px",
    }
    return theme.set(**settings)


CSS = (
    f"""
/* color_accent has no dark variant in the theme */
.dark {{ --color-accent: {INK[1]}; }}
"""
    + """
.gradio-container { max-width: none !important; padding: 8px 32px 32px !important; }
footer { display: none !important; }

/* App bar */
.app-bar { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap;
  padding: 20px 0 14px; border-bottom: 1px solid var(--body-text-color); margin-bottom: 4px; }
.app-bar .wordmark { font-family: "Libertinus Serif", "Hiragino Mincho ProN", Georgia, serif;
  font-size: 28px; font-weight: 700; letter-spacing: -0.01em; color: var(--body-text-color); }
.app-bar .tagline { font-size: 13px; color: var(--body-text-color-subdued); }
.app-foot { display: flex; align-items: baseline; gap: 16px; flex-wrap: wrap; margin-top: 56px;
  padding: 16px 0 28px; border-top: 1px solid var(--body-text-color); font-size: 12px;
  color: var(--body-text-color-subdued); }
.app-foot .wordmark { font-family: "Libertinus Serif", "Hiragino Mincho ProN", Georgia, serif;
  font-size: 16px; color: var(--body-text-color); }
.app-foot a { margin-left: auto; color: var(--body-text-color-subdued); }

/* Left-hand list of tasks and models; it switches the hidden tabs on the right */
.shell { gap: 32px !important; flex-wrap: nowrap; }
.side-nav { position: sticky; top: 16px; align-self: flex-start; gap: 22px !important;
  padding: 18px 20px 0 0; border-right: 1px solid var(--border-color-primary); min-height: 70vh; }
.side-nav .nav-caption { font-size: 11px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
  color: var(--body-text-color-subdued); padding-bottom: 8px; border-bottom: 1px solid var(--border-color-primary); }
.side-nav .nav-group, .side-nav .nav-models { flex: none !important; }
.side-nav .nav-group { gap: 6px !important; }
.side-nav .nav-storage-slot { flex: none !important; margin-top: 6px; padding-top: 16px;
  border-top: 1px solid var(--border-color-primary); }
.side-nav .storage-note { font-size: 12px; line-height: 1.5; color: var(--body-text-color-subdued); }
.side-nav .storage-confirm button.stop { background: transparent !important;
  color: var(--error-text-color) !important; border: 1px solid var(--error-border-color) !important; }
.side-nav .storage-confirm button.stop:hover {
  background: color-mix(in srgb, var(--error-text-color) 14%, transparent) !important; }
.side-nav .storage-note b { color: var(--body-text-color); font-weight: 600; }
.side-nav .storage-note code { font-family: var(--font-mono); font-size: 11px; background: none;
  padding: 0; word-break: break-all; }
/* Task heading: mono, ink, with a small marker so it reads as a group, not an entry */
.side-nav .nav-task { display: flex; align-items: center; gap: 8px; font-family: var(--font-mono);
  font-size: 12.5px; font-weight: 600; color: var(--body-text-color); white-space: nowrap; }
.side-nav .nav-task::before { content: ""; width: 7px; height: 7px; flex: none;
  border: 1.5px solid var(--body-text-color-subdued); border-radius: 2px; }
/* Models: indented under the heading on a thin guide line */
.side-nav .nav-models { gap: 2px !important; margin-left: 17px; padding-left: 0;
  border-left: 1px solid var(--border-color-primary); }
.side-nav button.nav-item { justify-content: flex-start; text-align: left; width: 100%; margin-left: -1px;
  background: transparent !important; border: 0 !important; border-left: 2px solid transparent !important;
  border-radius: 0 6px 6px 0 !important; color: var(--body-text-color-subdued) !important;
  font-size: 14px; font-weight: 500; padding: 7px 12px 7px 16px; min-height: 34px; box-shadow: none !important; }
.side-nav button.nav-item:hover { background: var(--background-fill-secondary) !important;
  color: var(--body-text-color) !important; }
.side-nav button.nav-item.primary { background: var(--background-fill-secondary) !important;
  border-left-color: var(--accent) !important; color: var(--body-text-color) !important; font-weight: 600; }
/* The overview entry sits above the tasks, flush with them, in ink */
.side-nav button.nav-item.nav-home { --accent: var(--body-text-color); margin-left: 0;
  border-radius: 6px !important; padding-left: 12px; flex: none; }
.model-tabs > .tab-wrapper { display: none !important; }
.model-tabs, .model-tabs > .tabitem { border: 0 !important; padding: 0 !important; background: none !important; }
@media (max-width: 900px) {
  .shell { flex-wrap: wrap; }
  .side-nav { position: static; min-height: 0; border-right: 0; padding-right: 0; min-width: 100% !important; }
}

/* Model header */
.model-head { display: grid; grid-template-columns: 1fr auto; gap: 4px 24px; align-items: end;
  padding: 18px 0 16px; }
.model-head .kicker { grid-column: 1; font-family: var(--font-mono); font-size: 13px;
  color: var(--accent); }
.model-head h2 { margin: 0; font-family: "Libertinus Serif", "Hiragino Mincho ProN", Georgia, serif;
  font-size: 30px; font-weight: 700; line-height: 1.15; color: var(--body-text-color); }
.model-head .lede { grid-column: 1; margin: 2px 0 0; font-size: 14px; color: var(--body-text-color-subdued); }
.model-head nav { grid-column: 2; grid-row: 1 / span 3; display: flex; gap: 8px; flex-wrap: wrap;
  justify-content: flex-end; align-self: center; }
@media (max-width: 640px) {
  .model-head { grid-template-columns: 1fr; }
  .model-head nav { grid-column: 1; grid-row: auto; justify-content: flex-start; margin-top: 8px; }
  .app-bar .tagline { display: none; }
}
.chip { display: inline-flex; align-items: center; gap: 6px; height: 30px; padding: 0 12px;
  border: 1px solid var(--border-color-primary); border-radius: 999px; font-size: 12px;
  color: var(--body-text-color) !important; text-decoration: none !important; white-space: nowrap; }
a.chip:hover { border-color: var(--body-text-color); }
.chip svg { width: 14px; height: 14px; flex: none; }
.chip.license { color: var(--body-text-color-subdued) !important; border-style: dashed; }

/* Section labels above the input and output columns */
.section-label { font-size: 11px; font-weight: 600; letter-spacing: .14em; text-transform: uppercase;
  color: var(--body-text-color-subdued); padding-bottom: 8px;
  border-bottom: 1px solid var(--border-color-primary); margin-bottom: 4px; }
.section-label b { color: var(--accent); font-weight: 600; }

/* Block labels become small uppercase captions */
.model [data-testid="block-label"] { text-transform: uppercase; letter-spacing: .1em; }

/* 3D viewers sit in a dark well, also before anything is loaded */
.model .viewer { background: #1F2229 !important; border-color: #1F2229 !important; }
.model .viewer [data-testid="block-label"] { color: #A8A6A0; }
.model .block { box-shadow: none; }
.model .run-button { min-height: 44px; }
/* The row over a 3D view: its label, then the display switches and the point size */
.model .viewer-head { align-items: end; gap: 16px; }
.model .viewer-head > .html-container, .model .viewer-head > div:first-child { flex: 1 1 240px; }

/* Results: numbers first */
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 0;
  border-top: 1px solid var(--body-text-color); border-bottom: 1px solid var(--body-text-color); }
.stats > div { padding: 12px 14px 10px 0; }
.stats dt { font-size: 11px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
  color: var(--body-text-color-subdued); }
.stats dd { margin: 4px 0 0; font-family: var(--font-mono); font-size: 22px; font-weight: 500;
  font-variant-numeric: tabular-nums; color: var(--body-text-color); }
.stats dd.text { font-size: 15px; padding-top: 6px; overflow-wrap: anywhere; }
.stats dd small { font-size: 12px; color: var(--body-text-color-subdued); margin-left: 3px; }
.stats .note { display: block; font-family: var(--font); font-size: 12px; margin-top: 2px;
  color: var(--body-text-color-subdued); }
.saved { display: flex; align-items: center; gap: 6px; margin-top: 10px; font-size: 12px;
  color: var(--body-text-color-subdued); }
.model .hint p { font-size: 12px; color: var(--body-text-color-subdued); margin: 0; }
.saved svg { width: 14px; height: 14px; flex: none; }
.saved code { font-family: var(--font-mono); font-size: 12px; background: none; padding: 0;
  overflow-wrap: anywhere; color: var(--body-text-color); }

/* Color scale under the depth image */
.scale { margin: 2px 0 4px; }
.scale .bar { height: 10px; border-radius: 2px; }
.scale .ends { display: flex; justify-content: space-between; margin-top: 4px; font-size: 12px;
  color: var(--body-text-color-subdued); font-variant-numeric: tabular-nums; }

/* Per-stage timing bar */
.timing { margin-top: 14px; }
.timing .label { font-size: 11px; font-weight: 600; letter-spacing: .1em; text-transform: uppercase;
  color: var(--body-text-color-subdued); margin-bottom: 6px; }
.timing .bar { display: flex; height: 12px; border-radius: 3px; overflow: hidden; gap: 2px; }
.timing .bar span { display: block; min-width: 3px; }
.timing ul { list-style: none; padding: 0; margin: 8px 0 0; display: flex; flex-wrap: wrap; gap: 4px 16px;
  font-size: 12px; color: var(--body-text-color-subdued); }
.timing li { margin: 0; }
.timing li i { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 6px; }
.timing li b { font-family: var(--font-mono); font-weight: 500; color: var(--body-text-color); }
"""
)


def model_css(slug: str, accent: tuple[str, str]) -> str:
    """CSS that gives one model's page its accent color."""
    rules = []
    for scope, color, on_color in ((".", accent[0], BG[0]), (".dark .", accent[1], BG[1])):
        rules.append(
            f"{scope}model-{slug} {{ --accent: {color};"
            f" --button-primary-background-fill: {color};"
            f" --button-primary-background-fill-hover: color-mix(in srgb, {color} 82%, {on_color});"
            f" --button-primary-border-color: {color};"
            f" --button-primary-text-color: {on_color};"
            f" --color-accent: {color}; --loader-color: {color}; --slider-color: {color};"
            f" --checkbox-background-color-selected: {color};"
            f" --checkbox-border-color-selected: {color};"
            f" --checkbox-label-border-color-selected: {color};"
            f" --input-border-color-focus: {color}; }}"
        )
    return "\n".join(rules)


# Simple stroke icons (24x24, currentColor)
_ICONS = {
    "paper": '<path d="M6 3h8l4 4v14H6z"/><path d="M14 3v4h4M9 12h6M9 16h6"/>',
    "code": '<path d="m8 8-4 4 4 4M16 8l4 4-4 4M13.5 5l-3 14"/>',
    "license": '<rect x="5" y="10" width="14" height="10" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/>',
    "folder": '<path d="M3 6.5A1.5 1.5 0 0 1 4.5 5H9l2 2h8.5A1.5 1.5 0 0 1 21 8.5v9a1.5 1.5 0 0 1-1.5 1.5h-15A1.5 1.5 0 0 1 3 17.5z"/>',
}


def icon(name: str) -> str:
    """Inline SVG icon drawn with the current text color."""
    return (
        '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" '
        f'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">{_ICONS[name]}</svg>'
    )


def model_header(task: str, name: str, lede: str, paper: str, code: str, license: str) -> None:
    """Title block of a model page: task, name, one-line description and links."""
    gr.HTML(
        f'<header class="model-head"><div class="kicker">{escape(task)}</div>'
        f"<h2>{escape(name)}</h2>"
        f'<p class="lede">{escape(lede)}</p>'
        f'<nav><a class="chip" href="{escape(paper)}" target="_blank" rel="noopener">'
        f"{icon('paper')}Paper</a>"
        f'<a class="chip" href="{escape(code)}" target="_blank" rel="noopener">{icon("code")}Code</a>'
        f'<span class="chip license" title="License of the weights">{icon("license")}'
        f"{escape(license)}</span></nav></header>",
        padding=False,
    )


def saved_files(title: str = "Saved files") -> gr.File:
    """Show a run's saved files in a closed accordion, so a long list keeps the 3D view close."""
    with gr.Accordion(title, open=False, elem_classes=["saved-files"]):
        return gr.File(show_label=False, file_count="multiple", interactive=False)


def section_label(text: str, detail: str = "") -> None:
    """Small uppercase caption over a column."""
    extra = f" · <b>{escape(detail)}</b>" if detail else ""
    gr.HTML(f'<div class="section-label">{escape(text)}{extra}</div>', padding=False)


def stats_html(items: list[tuple[str, str, str, str]], saved: Path | None = None) -> str:
    """Row of large numbers.

    Parameters
    ----------
    items
        ``(label, value, unit, note)`` for each number; ``unit`` and ``note`` may be empty.
    saved
        Output folder shown under the numbers.
    """
    cells = "".join(
        # names such as a model name get a smaller, wrapping style; numbers stay large
        f"<div><dt>{escape(label)}</dt>"
        + ('<dd class="text">' if any(c.isalpha() for c in value) else "<dd>")
        + escape(value)
        + (f"<small>{escape(unit)}</small>" if unit else "")
        + (f'<span class="note">{escape(note)}</span>' if note else "")
        + "</dd></div>"
        for label, value, unit, note in items
    )
    html = f'<dl class="stats">{cells}</dl>'
    if saved is not None:
        html += saved_html(saved)
    return html


def saved_html(folder: Path) -> str:
    """One line naming the folder the results were saved to."""
    return f'<div class="saved">{icon("folder")}<code>{escape(str(folder))}</code></div>'


def timing_html(stages: list[tuple[str, float]], colors: list[str]) -> str:
    """Horizontal bar with one segment per processing stage, sized by its time in seconds."""
    total = sum(seconds for _, seconds in stages) or 1.0
    segments = "".join(
        f'<span style="flex:{max(seconds, 0) / total:.4f};background:{color}" '
        f'title="{escape(name)} {seconds:.1f} s"></span>'
        for (name, seconds), color in zip(stages, colors, strict=True)
    )
    keys = "".join(
        f'<li><i style="background:{color}"></i>{escape(name)} <b>{seconds:.1f}</b> s</li>'
        for (name, seconds), color in zip(stages, colors, strict=True)
    )
    return (
        f'<div class="timing"><div class="label">Time per stage · <span style="text-transform:none">{total:.0f} s</span></div>'
        f'<div class="bar">{segments}</div><ul>{keys}</ul></div>'
    )
