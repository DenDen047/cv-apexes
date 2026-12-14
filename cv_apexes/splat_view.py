"""The 3D view of 3D Gaussians, drawn with Spark (World Labs' Gaussian renderer for three.js).

A ``gr.HTML`` loads a ``.splat`` file from the output folder and draws it. The camera starts at
the view the reconstruction was built from and orbits the middle of the scene in front of it.
"""

import time
from pathlib import Path
from typing import Any

import gradio as gr

from cv_apexes.theme import section_label

VIEWER_HEIGHT = 600
THREE = "https://esm.sh/three@0.180.0"
# the same three.js as above, so that Spark's objects are the page's
SPARK = "https://esm.sh/@sparkjsdev/spark@2.4.0?deps=three@0.180.0"

TEMPLATE = """
${value && value.url ? `
<div class="gs" data-url="${value.url}" data-fov="${value.fov}"
  data-position="${value.position.join(',')}" data-target="${value.target.join(',')}"
  data-up="${value.up.join(',')}">
  <div class="gs-stage"><div class="gs-status">Loading ${value.count.toLocaleString()}
    Gaussians…</div></div>
  <div class="gs-bar">
    <span>${value.count.toLocaleString()} Gaussians · ${value.note || ''}</span>
    <button class="gs-reset" type="button">Base view</button>
  </div>
</div>` : `<div class="gs empty">The 3D view appears here after a run.</div>`}
"""
JS = (
    """
const THREE_URL = '"""
    + THREE
    + """';
const SPARK_URL = '"""
    + SPARK
    + """';
const state = { url: null, view: null };

function dispose() {
  if (!state.view) return;
  state.view.renderer.setAnimationLoop(null);
  state.view.observers.forEach((o) => o.disconnect());
  state.view.controls.dispose();
  state.view.mesh.dispose();
  state.view.renderer.dispose();
  state.view = null;
}

async function build(box) {
  const url = box.dataset.url;
  state.url = url;
  dispose();
  const stage = box.querySelector('.gs-stage');
  const status = box.querySelector('.gs-status');
  const [THREE, { OrbitControls }, { SparkRenderer, SplatMesh }] = await Promise.all([
    import(THREE_URL),
    import(THREE_URL + '/examples/jsm/controls/OrbitControls.js'),
    import(SPARK_URL),
  ]);
  const bytes = new Uint8Array(await (await fetch(url)).arrayBuffer());
  if (state.url !== url) return;  // a newer result arrived meanwhile

  const vector = (name) => new THREE.Vector3(...box.dataset[name].split(',').map(Number));
  const position = vector('position'), target = vector('target'), up = vector('up');
  const distance = position.distanceTo(target) || 1;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1f2229);
  const camera = new THREE.PerspectiveCamera(Number(box.dataset.fov), 1, distance / 1000,
    distance * 1000);
  const renderer = new THREE.WebGLRenderer({ antialias: false });
  renderer.setPixelRatio(window.devicePixelRatio);
  scene.add(new SparkRenderer({ renderer }));
  // upstream's frame is OpenCV's (y down, z forward): turned half a circle about x
  const mesh = new SplatMesh({ fileBytes: bytes, fileType: 'splat' });
  mesh.quaternion.set(1, 0, 0, 0);
  scene.add(mesh);
  stage.appendChild(renderer.domElement);

  camera.up.copy(up);
  const controls = new OrbitControls(camera, renderer.domElement);
  // slow: the scenes are seen from the front, and fall apart a little way around
  controls.rotateSpeed = 0.15;
  controls.zoomSpeed = 0.6;
  const baseView = () => {
    camera.up.copy(up);
    camera.position.copy(position);
    controls.target.copy(target);
    controls.update();
  };
  const resize = () => {
    const width = stage.clientWidth, height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
  };
  // draw continuously while the view is on screen: Spark sorts the Gaussians between frames
  const loop = () => renderer.render(scene, camera);
  const resizer = new ResizeObserver(resize);
  resizer.observe(stage);
  const visibility = new IntersectionObserver(([entry]) =>
    renderer.setAnimationLoop(entry.isIntersecting ? loop : null));
  visibility.observe(stage);
  state.view = { renderer, controls, mesh, baseView, observers: [resizer, visibility] };
  baseView();
  resize();
  await mesh.initialized;
  if (status) status.remove();
}

function check() {
  const box = element.querySelector('.gs[data-url]');
  if (box && !box.querySelector('canvas') && box.dataset.url) {
    build(box).catch((error) => {
      const status = box.querySelector('.gs-status');
      if (status) status.textContent = `Could not draw the Gaussians: ${error.message || error}`;
    });
  }
  if (!box) { dispose(); state.url = null; }
}
new MutationObserver(check).observe(element, { childList: true, subtree: true });
check();
element.addEventListener('click', (e) => {
  if (e.target.classList.contains('gs-reset') && state.view) state.view.baseView();
});
"""
)
CSS = f"""
.gs {{ display: flex; flex-direction: column; gap: 8px; }}
.gs.empty {{ height: {VIEWER_HEIGHT}px; align-items: center; justify-content: center;
  background: #1f2229; border-radius: 6px; color: #a8a6a0; font-size: 13px; }}
.gs-stage {{ position: relative; height: {VIEWER_HEIGHT}px; background: #1f2229;
  border-radius: 6px; overflow: hidden; touch-action: none; }}
.gs-stage canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
.gs-stage canvas:active {{ cursor: grabbing; }}
.gs-status {{ position: absolute; inset: 0; display: flex; align-items: center;
  justify-content: center; color: #a8a6a0; font-size: 13px; pointer-events: none; }}
.gs-bar {{ display: flex; align-items: center; gap: 16px; flex-wrap: wrap; min-height: 28px;
  font-size: 12px; color: var(--body-text-color-subdued); }}
.gs-bar .gs-reset {{ margin-left: auto; padding: 4px 12px; border: 1px solid
  var(--border-color-primary); border-radius: 4px; background: var(--background-fill-secondary);
  color: var(--body-text-color); font-size: 12px; }}
"""


def value(path: Path, camera: dict[str, Any], count: int, note: str = "") -> dict[str, Any]:
    """Return the viewer's value for a ``.splat`` file.

    Parameters
    ----------
    path
        The ``.splat`` file, in the output folder.
    camera
        ``position``, ``target`` and ``up`` of the starting view in three.js's frame, and
        ``fov`` (vertical, degrees).
    count
        Number of Gaussians in the file.
    note
        A short line shown under the view.
    """
    # the output folder is served (app.py's allowed_paths); the stamp defeats the cache
    url = f"/gradio_api/file={path.resolve()}?v={time.time_ns()}"
    return {"url": url, "count": count, "note": note, **camera}


def viewer() -> gr.HTML:
    """Make the 3D view."""
    return gr.HTML(
        value=None, html_template=TEMPLATE, js_on_load=JS, padding=False, elem_classes=["view3d"]
    )


def head() -> None:
    """Label the row over the 3D view."""
    section_label("3D", "drag to rotate, scroll to zoom, right-drag to pan")
