"""The 3D view: a depth model's points or a surface through them, or a model's own meshes.

A small three.js viewer in a ``gr.HTML`` draws them. Points are one per pixel of the grid, and the
point size slider changes a shader value, so they resize as the slider moves. The surface is a GLB
mesh through the same points. A run puts its point grid in a ``gr.State`` (a ``Scene``) and
``wire`` draws it; changing the display or the look writes the file again locally, without
calling Modal. The camera starts where the photo was taken, and stays where it is when only the
display or the look changes. Points and meshes can also be sequences, which the viewer plays. The
view can also draw the cameras a model estimated, as frustums shaped by their intrinsics; it then
starts from behind and above them, so that they are in view.
"""

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np

from cv_apexes.depth_mesh import keep_near, point_cloud, points_to_glb
from cv_apexes.theme import section_label

# Points: one per pixel of the grid, as estimated. Surface: a mesh through them, which fills the
# gaps between pixels but is cut at depth edges.
DISPLAYS = ("Points", "Surface")
DEFAULT_DISPLAY = "Points"
VIEWER_HEIGHT = 600
# Bytes per point in the viewer's .bin: float32 position (3), float32 footprint, uint8 color (3)
POINT_BYTES = 12 + 4 + 3
THREE = "https://esm.sh/three@0.160.0"

TEMPLATE = """
${value && value.url ? `
<div class="pc" data-kind="${value.kind}" data-url="${value.url}" data-count="${value.count}"
  data-faces="${value.faces || 0}" data-fov="${value.fov}" data-target="${value.target.join(',')}"
  data-frames="${(value.frames || []).join(',')}" data-fps="${value.fps || 10}"
  data-still="${value.still || 0}"
  data-cameras="${(value.cameras || []).join(',')}">
  <div class="pc-stage"></div>
  <div class="pc-bar">
    ${value.frames && value.frames.length > 1 ? `
    <button class="pc-play" type="button">Pause</button>
    <input class="pc-frame" type="range" min="0" max="${value.frames.length - 1}" value="0"
      step="1"><span class="pc-frame-label">1 / ${value.frames.length}</span>` : ''}
    ${value.kind === 'points' ? `
    <label>Point size <input class="pc-size" type="range" min="0.25" max="4" step="0.05"
      value="1"><output>1.00</output></label>
    <span>1: neighboring points just touch, seen from the camera ·
      ${value.count.toLocaleString()} points</span>` : `<span>${value.note ||
      'Mesh through the points, cut where depth jumps'}</span>`}
    ${value.cameras ? `<label><input class="pc-cameras" type="checkbox" checked> Cameras</label>
    <label>Size <input class="pc-camera-size" type="range" min="0.25" max="4" step="0.05"
      value="1"></label>` : ''}
    <span class="pc-views">
      ${value.cameras ? '<button class="pc-overview" type="button">Overview</button>' : ''}
      <button class="pc-reset" type="button">Photo view</button>
    </span>
  </div>
</div>` : `<div class="pc empty">The 3D view appears here after a run.</div>`}
"""
# Each point is a square of `scale` times the width its grid cell covers at its depth, so the
# cloud looks like the photo from the camera and keeps its proportions when zoomed
JS = (
    """
const THREE_URL = '"""
    + THREE
    + """';
const state = { scale: 1, url: null, view: null, camera: null, timer: null, cameras: true,
  cameraScale: 1 };
const VERTEX = `
  attribute float footprint;
  attribute vec3 rgb;
  uniform float scale;
  uniform float projScale;
  varying vec3 vRgb;
  void main() {
    vRgb = rgb;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    // rounded up: rounded to the nearest pixel, touching points leave thin seams
    gl_PointSize = max(1.0, ceil(scale * footprint * projScale / -mv.z));
  }`;
const FRAGMENT = `
  varying vec3 vRgb;
  void main() { gl_FragColor = vec4(vRgb, 1.0); }`;

function dispose() {
  clearInterval(state.timer);
  state.timer = null;
  if (!state.view) return;
  state.view.observer.disconnect();
  state.view.controls.dispose();
  state.view.renderer.dispose();
  state.view.scene.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) [].concat(o.material).forEach((m) => { if (m.map) m.map.dispose();
      if (m.emissiveMap) m.emissiveMap.dispose(); m.dispose(); });
  });
  state.view = null;
}

function frameCounts(box) {
  return box.dataset.frames ? box.dataset.frames.split(',').map(Number) : [];
}

async function pointsObject(THREE, box, data) {
  const n = Number(box.dataset.count);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(data, 0, n * 3), 3));
  geometry.setAttribute('footprint', new THREE.BufferAttribute(new Float32Array(data, n * 12, n), 1));
  geometry.setAttribute('rgb', new THREE.BufferAttribute(new Uint8Array(data, n * 16, n * 3), 3, true));
  const material = new THREE.ShaderMaterial({
    uniforms: { scale: { value: state.scale }, projScale: { value: 1 } },
    vertexShader: VERTEX,
    fragmentShader: FRAGMENT,
  });
  const counts = frameCounts(box);
  const still = Number(box.dataset.still);
  const starts = counts.map((_, i) => counts.slice(0, i).reduce((a, b) => a + b, still));
  const setFrame = (i) => geometry.setDrawRange(starts[i], counts[i]);
  const object = new THREE.Group();
  object.add(new THREE.Points(geometry, material));
  if (still && counts.length > 1) {  // the points that every frame shows, from the same buffers
    const rest = new THREE.BufferGeometry();
    Object.entries(geometry.attributes).forEach(([name, values]) => rest.setAttribute(name, values));
    rest.setDrawRange(0, still);
    object.add(new THREE.Points(rest, material));
  }
  return { object, material, setFrame };
}

// one mesh that moves: every frame's positions, then the triangles and the vertex colors
async function meshObject(THREE, box, data) {
  const n = Number(box.dataset.count), faces = Number(box.dataset.faces);
  const end = data.byteLength - n * 3 - faces * 12;
  const positions = new THREE.BufferAttribute(new Float32Array(n * 3), 3);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', positions);
  geometry.setAttribute('color', new THREE.BufferAttribute(new Uint8Array(data, end + faces * 12, n * 3), 3, true));
  geometry.setIndex(new THREE.BufferAttribute(new Uint32Array(data, end, faces * 3), 1));
  const setFrame = (i) => {
    positions.array.set(new Float32Array(data, i * n * 12, n * 3));
    positions.needsUpdate = true;
    geometry.computeVertexNormals();
  };
  setFrame(0);
  const object = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial(
    { vertexColors: true, roughness: 0.6, side: THREE.DoubleSide }));
  object.frustumCulled = false;  // its bounds are the first frame's
  return { object, material: null, setFrame };
}

async function surfaceObject(THREE, box, data) {
  const { GLTFLoader } = await import(THREE_URL + '/examples/jsm/loaders/GLTFLoader.js');
  const gltf = await new GLTFLoader().parseAsync(data, '');
  return { object: gltf.scene, material: null };
}

// The estimated cameras as frustums, colored from the first (blue) to the last (red). Each comes
// as 15 numbers: its center and the corners of its frame (top left, top right, bottom right,
// bottom left), which hold its rotation and its intrinsics. A triangle marks the top.
async function camerasObject(THREE, box, target) {
  const [{ LineSegments2 }, { LineSegmentsGeometry }, { LineMaterial }] = await Promise.all(
    ['LineSegments2', 'LineSegmentsGeometry', 'LineMaterial'].map(
      (name) => import(THREE_URL + '/examples/jsm/lines/' + name + '.js')));
  const values = box.dataset.cameras.split(',').map(Number);
  const frustums = [];
  for (let i = 0; i < values.length; i += 15) {
    frustums.push([0, 3, 6, 9, 12].map((k) => new THREE.Vector3().fromArray(values, i + k)));
  }
  // where they look on average, the point between them and the scene, and how far all that reaches
  const forward = new THREE.Vector3(), middle = new THREE.Vector3();
  for (const [center, a, b, c, d] of frustums) {
    middle.add(center);
    forward.add(a.clone().add(b).add(c).add(d).divideScalar(4).sub(center).normalize());
  }
  middle.divideScalar(frustums.length);
  const [first, one, , three] = frustums[0];
  if (forward.length() < 0.3 * frustums.length) {  // they look all around: use the first one
    forward.copy(one).add(three).divideScalar(2).sub(first);
  }
  forward.normalize();
  const focus = middle.clone().add(target).divideScalar(2);
  const radius = Math.max(target.distanceTo(focus),
    ...frustums.map(([center]) => center.distanceTo(focus)));
  // at size 1 every frame is drawn at the same distance from its center: a share of the scene,
  // less for the many cameras of a video, which would hide each other
  const depth = one.clone().add(three).divideScalar(2).distanceTo(first);
  const share = 0.12 * Math.max(Math.min(1, Math.sqrt(12 / frustums.length)), 0.25);
  const unit = share * radius / (depth || 1);

  const crowded = frustums.slice(1).some(([center]) => center.distanceTo(first) < 0.05 * radius);

  const lineMaterials = [
    new LineMaterial({ vertexColors: true, linewidth: 2 }),
    // the parts behind the scene show through faintly
    new LineMaterial({ vertexColors: true, linewidth: 2, transparent: true, opacity: 0.25,
      depthTest: false, depthWrite: false }),
  ];
  const faceMaterials = [0.1, 0.35].map((opacity) => new THREE.MeshBasicMaterial({ transparent: true,
    vertexColors: true, opacity, side: THREE.DoubleSide, depthWrite: false }));
  const group = new THREE.Group(), own = new THREE.Group(), others = new THREE.Group();
  group.add(own, others);
  group.visible = state.cameras;

  // corners as indices into [center, 4 corners, 3 points of the top mark]
  const EDGES = [0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 3, 3, 4, 4, 1, 5, 6, 6, 7, 7, 5];
  const SIDES = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1], FRAME = [1, 2, 3, 1, 3, 4, 5, 6, 7];
  const fill = (parent, start, end) => {
    const parts = [EDGES, SIDES, FRAME].map((order) => ({ order, positions: [], colors: [] }));
    for (let i = start; i < end; i++) {
      const [center, ...corners] = frustums[i];
      const [a, b, c, d] = corners.map((corner) =>
        corner.clone().sub(center).multiplyScalar(unit * state.cameraScale).add(center));
      const up = a.clone().sub(d), top = (x) => a.clone().lerp(b, x).addScaledVector(up, 0.06);
      const points = [center, a, b, c, d, top(0.35), top(0.65), top(0.5).addScaledVector(up, 0.2)];
      const color = new THREE.Color().setHSL(
        0.6 * (1 - i / Math.max(frustums.length - 1, 1)), 0.9, 0.6);
      for (const part of parts) {
        for (const k of part.order) {
          part.positions.push(...points[k].toArray());
          part.colors.push(color.r, color.g, color.b);
        }
      }
    }
    if (!parts[0].positions.length) return;
    const lines = new LineSegmentsGeometry();
    lines.setPositions(parts[0].positions);
    lines.setColors(parts[0].colors);
    lineMaterials.forEach((material) => parent.add(new LineSegments2(lines, material)));
    parts.slice(1).forEach(({ positions, colors }, k) => {
      const geometry = new THREE.BufferGeometry();
      geometry.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
      geometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));
      parent.add(new THREE.Mesh(geometry, faceMaterials[k]));
    });
  };
  const draw = () => {
    for (const parent of [own, others]) {
      parent.children.forEach((child) => child.geometry.dispose());
      parent.clear();
    }
    fill(own, 0, 1);
    fill(others, 1, frustums.length);
  };
  draw();
  return {
    group,
    draw,
    resize: (width, height) => lineMaterials.forEach((m) => m.resolution.set(width, height)),
    // seen from the first camera itself, its own frame and the others' faces would only cover the
    // picture, and so would the frames of cameras right next to it, as in a video
    before: (camera) => {
      const away = camera.position.distanceTo(first) > 0.05 * radius;
      own.visible = away;
      others.visible = away || !crowded;
      others.children.forEach((child) => { if (!child.isLineSegments2) child.visible = away; });
    },
    // from behind and above the cameras, a little to the side, with them and the scene in view
    overview: (camera, controls) => {
      const side = new THREE.Vector3().crossVectors(forward, camera.up).normalize();
      const from = forward.clone().multiplyScalar(-1).addScaledVector(camera.up, 0.6)
        .addScaledVector(side, 0.6).normalize();
      const half = THREE.MathUtils.degToRad(camera.fov) / 2;
      camera.position.copy(focus).addScaledVector(from, 1.1 * radius / Math.sin(half));
      controls.target.copy(focus);
      controls.update();
    },
  };
}

async function build(box) {
  const url = box.dataset.url;
  state.url = url;
  dispose();
  const [THREE, { OrbitControls }] = await Promise.all([
    import(THREE_URL),
    import(THREE_URL + '/examples/jsm/controls/OrbitControls.js'),
  ]);
  const data = await (await fetch(url)).arrayBuffer();
  if (state.url !== url) return;  // a newer result arrived meanwhile
  const make = { points: pointsObject, mesh: meshObject, surface: surfaceObject };
  const { object, material, setFrame } = await make[box.dataset.kind](THREE, box, data);
  if (state.url !== url) return;
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1f2229);
  scene.add(object);
  // for the shaded surface; the photo surface is emissive and the points are unlit
  scene.add(new THREE.HemisphereLight(0xffffff, 0x444444, 1.2));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(-0.5, 0.6, 0.6);

  const stage = box.querySelector('.pc-stage');
  const target = new THREE.Vector3(...box.dataset.target.split(',').map(Number));
  const distance = target.length() || 1;
  const cameras = box.dataset.cameras ? await camerasObject(THREE, box, target) : null;
  if (state.url !== url) return;
  if (cameras) {
    scene.add(cameras.group);
    box.querySelector('.pc-cameras').checked = state.cameras;
    box.querySelector('.pc-camera-size').value = state.cameraScale;
  }
  const camera = new THREE.PerspectiveCamera(Number(box.dataset.fov), 1, distance / 1000, distance * 1000);
  camera.add(sun);  // the light moves with the camera, from its upper left
  scene.add(camera);
  const renderer = new THREE.WebGLRenderer({ antialias: box.dataset.kind !== 'points' || !!cameras });
  renderer.setPixelRatio(window.devicePixelRatio);
  stage.appendChild(renderer.domElement);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.rotateSpeed = 0.4;  // the default turns half a circle for a drag of half the height
  const render = () => {
    if (cameras) cameras.before(camera);
    renderer.render(scene, camera);
  };
  const photoView = () => {
    state.camera = null;
    camera.position.set(0, 0, 0);  // where the photo was taken
    controls.target.copy(target);
    controls.update();
    render();
  };
  const overview = () => {
    state.camera = null;
    cameras.overview(camera, controls);
    render();
  };
  const resize = () => {
    const width = stage.clientWidth, height = stage.clientHeight;
    if (!width || !height) return;
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    if (cameras) cameras.resize(width, height);
    if (material) {
      const fov = THREE.MathUtils.degToRad(camera.fov);
      material.uniforms.projScale.value = renderer.getDrawingBufferSize(new THREE.Vector2()).y / (2 * Math.tan(fov / 2));
    }
    render();
  };
  controls.addEventListener('change', render);
  controls.addEventListener('end', () => {
    state.camera = { target: box.dataset.target, position: camera.position.toArray(),
      orbit: controls.target.toArray() };
  });
  const observer = new ResizeObserver(resize);
  observer.observe(stage);
  state.view = { renderer, controls, scene, material, observer, render, photoView, overview,
    cameras };
  // frames of a sequence: one after the other in the file, drawn one at a time
  const counts = frameCounts(box);
  if (counts.length > 1) {
    const frameSlider = box.querySelector('.pc-frame');
    const frameLabel = box.querySelector('.pc-frame-label');
    let frame = 0;
    const show = (i) => {
      frame = (i + counts.length) % counts.length;
      setFrame(frame);
      frameSlider.value = frame;
      frameLabel.textContent = `${frame + 1} / ${counts.length}`;
      render();
    };
    const play = () => {
      clearInterval(state.timer);
      state.timer = setInterval(() => show(frame + 1), 1000 / Number(box.dataset.fps));
    };
    state.view.show = show;
    state.view.play = play;
    show(0);
    play();
  }
  const slider = box.querySelector('.pc-size');
  if (slider) {
    slider.value = state.scale;
    box.querySelector('output').textContent = Number(state.scale).toFixed(2);
  }
  resize();
  // the same scene in another display or look: keep the camera where it was
  if (state.camera && state.camera.target === box.dataset.target) {
    camera.position.fromArray(state.camera.position);
    controls.target.fromArray(state.camera.orbit);
    controls.update();
    render();
  } else if (cameras) {
    overview();
  } else {
    photoView();
  }
}

function check() {
  const box = element.querySelector('.pc[data-url]');
  if (box && !box.querySelector('canvas') && box.dataset.url) build(box);
  if (!box) { dispose(); state.url = null; }
}
new MutationObserver(check).observe(element, { childList: true, subtree: true });
check();
element.addEventListener('input', (e) => {
  if (e.target.classList.contains('pc-frame') && state.view && state.view.show) {
    state.view.show(Number(e.target.value));
    return;
  }
  if (e.target.classList.contains('pc-cameras')) {
    state.cameras = e.target.checked;
    if (state.view && state.view.cameras) {
      state.view.cameras.group.visible = state.cameras;
      state.view.render();
    }
    return;
  }
  if (e.target.classList.contains('pc-camera-size')) {
    state.cameraScale = Number(e.target.value);
    if (state.view && state.view.cameras) {
      state.view.cameras.draw();
      state.view.render();
    }
    return;
  }
  if (!e.target.classList.contains('pc-size')) return;
  state.scale = Number(e.target.value);
  e.target.parentElement.querySelector('output').textContent = state.scale.toFixed(2);
  if (state.view && state.view.material) {
    state.view.material.uniforms.scale.value = state.scale;
    state.view.render();
  }
});
element.addEventListener('click', (e) => {
  if (e.target.classList.contains('pc-reset') && state.view) state.view.photoView();
  if (e.target.classList.contains('pc-overview') && state.view) state.view.overview();
  if (e.target.classList.contains('pc-play') && state.view && state.view.play) {
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
      e.target.textContent = 'Play';
    } else {
      state.view.play();
      e.target.textContent = 'Pause';
    }
  }
});
"""
)
CSS = f"""
.pc {{ display: flex; flex-direction: column; gap: 8px; }}
.pc.empty {{ height: {VIEWER_HEIGHT}px; align-items: center; justify-content: center;
  background: #1f2229; border-radius: 6px; color: #a8a6a0; font-size: 13px; }}
.pc-stage {{ height: {VIEWER_HEIGHT}px; background: #1f2229; border-radius: 6px; overflow: hidden;
  touch-action: none; }}
.pc-stage canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
.pc-stage canvas:active {{ cursor: grabbing; }}
.pc-bar {{ display: flex; align-items: center; gap: 16px; flex-wrap: wrap; min-height: 28px;
  font-size: 12px; color: var(--body-text-color-subdued); }}
.pc-bar label {{ display: flex; align-items: center; gap: 8px; font-size: 13px; font-weight: 600;
  color: var(--body-text-color); }}
.pc-bar .pc-size {{ width: 220px; accent-color: var(--accent); }}
.pc-bar .pc-cameras {{ accent-color: var(--accent); }}
.pc-bar .pc-camera-size {{ width: 110px; accent-color: var(--accent); }}
.pc-bar output {{ font-family: var(--font-mono); font-weight: 400; min-width: 3em; }}
.pc-bar .pc-frame {{ width: 200px; accent-color: var(--accent); }}
.pc-bar .pc-frame-label {{ font-family: var(--font-mono); min-width: 5em; }}
.pc-bar .pc-play {{ padding: 4px 12px; border: 1px solid var(--border-color-primary);
  border-radius: 4px; background: var(--background-fill-secondary); color: var(--body-text-color);
  font-size: 12px; }}
.pc-bar .pc-views {{ margin-left: auto; display: flex; gap: 8px; }}
.pc-bar .pc-views button {{ margin: 0; padding: 4px 12px; border: 1px solid var(--border-color-primary);
  border-radius: 4px; background: var(--background-fill-secondary); color: var(--body-text-color);
  font-size: 12px; }}
"""


@dataclass
class Scene:
    """A run's point grid and where its files go.

    Attributes
    ----------
    rgb
        The photo ``(H, W, 3)`` uint8.
    points
        ``(h, w, 3)`` in meters in the OpenCV camera frame.
    valid
        ``(h, w)`` points to show.
    pixels
        ``(u, v, width, height)``: pixel coordinates of each point in an image of that size.
    out_dir, name
        Files are written as ``out_dir / f"{name}-{points|surface}[-shaded].{bin|glb}"``.
    max_depth_ratio
        The surface's cut at depth edges, as ``points_to_glb``.
    normals
        Optional ``(h, w, 3)`` normals, for the shaded look.
    """

    rgb: np.ndarray
    points: np.ndarray
    valid: np.ndarray
    pixels: tuple[np.ndarray, np.ndarray, int, int]
    out_dir: Path
    name: str
    max_depth_ratio: float = 1.1
    normals: np.ndarray | None = None


def _url(path: Path) -> str:
    # the output folder is served (app.py's allowed_paths); the stamp defeats the cache
    return f"/gradio_api/file={path.resolve()}?v={time.time_ns()}"


def points_value(
    path: Path,
    cloud: dict[str, Any],
    frames: list[int] | None = None,
    fps: float | None = None,
) -> dict[str, Any]:
    """Write points for the viewer to ``path`` and return the viewer's value, without the camera.

    Parameters
    ----------
    path
        The ``.bin`` file: float32 positions ``(N, 3)``, float32 footprints ``(N,)`` and uint8
        colors ``(N, 3)``, one after the other.
    cloud
        ``positions`` in the viewer's frame (y up, the camera at the origin looking down -z),
        ``footprints``: the width in meters at which each point just touches its neighbors seen
        from the camera, and ``colors``, as ``depth_mesh.point_cloud`` gives them.
    frames
        For a sequence: the number of points of each frame, stored one frame after the other.
    fps
        The sequence's playback rate.

    Returns
    -------
    dict[str, Any]
        ``kind``, ``url``, ``count`` and, for a sequence, ``frames`` and ``fps``; the caller adds
        ``fov`` (vertical, degrees) and ``target`` (the point to orbit around), and may add
        ``cameras``: 15 numbers for each camera to draw, its center and the four corners of its
        frame from the top left clockwise, in the viewer's frame. With ``still``, a sequence's
        file starts with that many points that every frame shows, before those of ``frames``.
    """
    positions = np.ascontiguousarray(cloud["positions"], dtype=np.float32)
    with path.open("wb") as f:
        f.write(positions.tobytes())
        f.write(np.ascontiguousarray(cloud["footprints"], dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(cloud["colors"], dtype=np.uint8).tobytes())
    return saved_points_value(path, frames, fps)


def saved_points_value(
    path: Path, frames: list[int] | None = None, fps: float | None = None
) -> dict[str, Any]:
    """Return the viewer's value for a points file ``points_value`` wrote, without the camera."""
    count = path.stat().st_size // POINT_BYTES
    value: dict[str, Any] = {"kind": "points", "url": _url(path), "count": count}
    if frames is not None and len(frames) > 1:
        value |= {"frames": list(frames), "fps": fps or 10}
    return value


def mesh_value(path: Path, fov: float, target: np.ndarray, note: str) -> dict[str, Any]:
    """Return the viewer's value for a GLB of a model's own meshes, seen from the photo's camera.

    Parameters
    ----------
    path
        The GLB, in the viewer's frame (y up, the camera at the origin looking down -z).
    fov
        The photo's vertical field of view in degrees.
    target
        The point to orbit around.
    note
        Text under the view.
    """
    return {
        "kind": "surface",
        "url": _url(path),
        "count": 0,
        "fov": round(fov, 3),
        "target": [round(float(x), 4) for x in target],
        "note": note,
    }


def write_moving_mesh(
    path: Path, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray
) -> None:
    """Write a mesh whose vertices move for the viewer.

    Parameters
    ----------
    path
        The ``.bin`` file: float32 positions ``(T, V, 3)``, uint32 triangles ``(F, 3)`` and uint8
        colors ``(V, 3)``, one after the other.
    vertices
        ``(T, V, 3)`` in the viewer's frame (y up, the camera at the origin looking down -z).
    faces
        ``(F, 3)`` triangles, the same for every frame.
    colors
        ``(V, 3)`` uint8 sRGB.
    """
    linear = np.round((colors / 255) ** 2.2 * 255)  # three.js reads vertex colors as linear light
    with path.open("wb") as f:
        f.write(np.ascontiguousarray(vertices, dtype=np.float32).tobytes())
        f.write(np.ascontiguousarray(faces, dtype=np.uint32).tobytes())
        f.write(linear.astype(np.uint8).tobytes())


def moving_mesh_value(
    path: Path,
    shape: tuple[int, int, int],
    fps: float | None,
    fov: float,
    target: np.ndarray,
    note: str,
) -> dict[str, Any]:
    """Return the viewer's value for a file ``write_moving_mesh`` wrote.

    Parameters
    ----------
    path
        The ``.bin`` file.
    shape
        The number of frames, vertices and triangles in it.
    fps
        The playback rate; unused for a single frame.
    fov, target, note
        As for ``mesh_value``.
    """
    frames, count, faces = shape
    value = mesh_value(path, fov, target, note)
    return value | {
        "kind": "mesh",
        "count": count,
        "faces": faces,
        "frames": [count] * frames,
        "fps": fps or 10,
    }


def render(scene: Scene, display: str, shaded: bool = False) -> dict[str, Any]:
    """Write the viewer's file for ``display`` and return the viewer's value.

    Points go in a ``.bin`` of float32 positions ``(N, 3)``, float32 footprints ``(N,)`` and uint8
    colors ``(N, 3)``, one after the other, as ``depth_mesh.point_cloud`` gives them; the surface
    in a GLB in the camera frame.
    """
    show_points = display == "Points"
    normals = scene.normals if shaded else None
    # the surface needs only the field of view, the same for a coarser grid
    cloud = point_cloud(
        scene.rgb,
        scene.points,
        scene.valid,
        pixels=scene.pixels,
        normals=normals,
        **({} if show_points else {"max_points": 50_000}),
    )
    suffix = "-shaded" if shaded else ""
    # the orbit target from every point, so that it is the same for both displays and the viewer
    # keeps its camera when switching
    valid = keep_near(scene.points, scene.valid)
    target = np.median(scene.points[valid], axis=0) * [1, -1, -1] if valid.any() else np.zeros(3)
    value: dict[str, Any] = {
        "fov": round(float(cloud["fov_y"]), 3),
        "target": [round(float(x), 4) for x in target],
    }
    if show_points:
        path = scene.out_dir / f"{scene.name}-points{suffix}.bin"
        return {**value, **points_value(path, cloud)}
    path, _ = points_to_glb(
        scene.rgb,
        scene.points,
        scene.valid,
        scene.out_dir / f"{scene.name}-surface{suffix}.glb",
        max_depth_ratio=scene.max_depth_ratio,
        pixels=scene.pixels,
        normals=normals,
        center=False,
    )
    return {**value, "kind": "surface", "url": _url(path), "count": 0}


def view_controls() -> gr.Radio:
    """Make the display switch for the row over the 3D view."""
    return gr.Radio(
        list(DISPLAYS), value=DEFAULT_DISPLAY, show_label=False, container=False, min_width=200
    )


def viewer() -> gr.HTML:
    """Make the 3D view."""
    return gr.HTML(
        value=None, html_template=TEMPLATE, js_on_load=JS, padding=False, elem_classes=["view3d"]
    )


def head() -> None:
    """Label the row over the 3D view."""
    section_label("3D", "drag to rotate, scroll to zoom, right-drag to pan")


def wire(
    run_event: gr.events.Dependency,
    scene: gr.State,
    display: gr.Radio,
    view: gr.HTML,
    look: gr.Radio | None = None,
) -> None:
    """Draw the scene after each run and whenever the display or the look changes.

    Parameters
    ----------
    run_event
        The run button's click event, whose outputs include ``scene``.
    scene
        The state holding the run's ``Scene``, or ``None`` when there is nothing to show.
    display
        From ``view_controls``.
    view
        From ``viewer``.
    look
        Optional radio whose value ``"Shaded"`` shows the gray, normal-lit look.
    """

    def update(current: Scene | None, chosen: str, look_value: str = "") -> dict[str, Any] | None:
        return None if current is None else render(current, chosen, look_value == "Shaded")

    inputs = [scene, display] + ([look] if look is not None else [])
    run_event.then(update, inputs=inputs, outputs=view)
    for event in (display.change,) + ((look.change,) if look is not None else ()):
        event(update, inputs=inputs, outputs=view, show_progress="hidden")
