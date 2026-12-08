"""Camera preview for 4DAnyone: one frame in 3D with the cameras a run would place around it.

Depth Pro 2 gives the frame's metric depth and BiRefNet the person, on Modal. The rest runs
here, so moving the camera settings redraws the cameras at once. The scene is put in upstream's
world (``canonical_human_world``): y up, the origin on the ground under the person, the person
facing +z. The cameras are placed as upstream's ``camera_ring``, and the radius is solved as its
``solve_radius``, from the person's points instead of the body's keypoints.

Two things differ from a run, which has the whole clip and the body from GVHMR: the person is
taken to face the camera, and the ground is the lowest point of the person, or 1.7 m under the
top of the head when the frame cuts the person off at the bottom.
"""

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import av
import gradio as gr
import numpy as np
from PIL import Image, ImageOps

from cv_apexes.depth_mesh import keep_near
from cv_apexes.models.fdanyone import remote
from cv_apexes.remote import run_remote

# The generated views: 704 x 1280 with a focal length of 1664 px, as upstream's cameras.json
OUTPUT_WIDTH, OUTPUT_HEIGHT = 704, 1280
FOCAL_NORMALIZED = 1664 / 1280
# Upstream's FramingConfig and CameraConfig, for a full body
TARGET_HEIGHT = 1.0
MIN_RADIUS, MAX_RADIUS = 1.5, 8.0
HEIGHT_RATIO, WIDTH_RATIO = 0.80, 0.90
FRAMING_VIEWS, FRAMING_PITCH = 24, 15
# The person's height when the frame does not show the feet
ASSUMED_HEIGHT = 1.7
# Points: about this many along the long side of the frame
GRID_LONG_SIDE = 400
# Points this far in depth from the person's median are background seen past its edges
PERSON_DEPTH_BAND = 0.75
# The most a body is deep from front to back, from the 5th to the 95th percentile
PERSON_MAX_DEPTH = 0.5
# Points whose neighbors differ in depth by more than this factor are dropped as edges
EDGE_RATIO = 1.08
VIEWER_HEIGHT = 460
THREE = "https://esm.sh/three@0.160.0"


@dataclass
class Preview:
    """A frame placed in upstream's world, ready for any camera settings.

    Attributes
    ----------
    person
        ``(N, 3)`` world points of the person, a subsample for the radius solve.
    source
        The input camera's ``camera_to_world`` (OpenCV axes), ``4 x 4``.
    source_size, source_focal
        The frame's ``(width, height)`` and focal length in pixels.
    url, count
        The viewer's point file and its number of points.
    notes
        What the preview assumed, for the line under the button.
    """

    person: np.ndarray
    source: np.ndarray
    source_size: tuple[int, int]
    source_focal: float
    url: str
    count: int
    notes: list[str]


def grab_frame(
    input_type: str, video_path: str | None, photo_path: str | None, start_time: float | None
) -> Image.Image:
    """Take the frame the run starts from: the photo, or the video's frame at ``start_time``."""
    if input_type == "Photo":
        if photo_path is None:
            raise gr.Error("Upload a photo first.")
        with Image.open(photo_path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    if video_path is None:
        raise gr.Error("Upload a video first.")
    with av.open(video_path) as container:
        stream = container.streams.video[0]
        # the start counts from the stream's first frame, which need not be at 0 s
        origin = float(stream.start_time * stream.time_base) if stream.start_time else 0.0
        start = origin + float(start_time or 0)
        if start > origin:
            container.seek(int(start * av.time_base), backward=True)
        for frame in container.decode(stream):
            if frame.time is None or frame.time >= start - 1e-3:
                image = frame.to_image()
                # phones store portrait video as landscape with a rotation to apply
                return image.rotate(frame.rotation, expand=True) if frame.rotation else image
    raise gr.Error(f"The video has no frame at {start:g} s.")


def look_at(position: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``camera_to_world`` of a camera at ``position`` looking at ``target``, as upstream's.

    Upstream builds PyTorch3D's look-at rotation and flips it to OpenCV axes (x right, y down,
    z forward); the result is the same as this.
    """
    up = np.array([0.0, 1.0, 0.0])
    z = target - position
    z /= np.linalg.norm(z)
    x = np.cross(up, z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    c2w = np.eye(4)
    # PyTorch3D's rows are x, y, z; OpenCV negates the first two
    c2w[:3, :3] = np.stack([-x, -y, z], axis=1)
    c2w[:3, 3] = position
    return c2w


def ring(
    radius: float,
    views: int,
    pitches: list[int],
    start_yaw: float,
    yaw_span: float,
    target_height: float = TARGET_HEIGHT,
) -> list[dict[str, Any]]:
    """Upstream's ``camera_grid`` around the origin of its world, the person facing +z.

    Yaw 0 is in front of the person; a yaw of 90 is on the person's right (-x). The radius is
    horizontal, and a camera at pitch p is ``radius * tan(p)`` above the target height.
    """
    target = np.array([0.0, target_height, 0.0])
    cameras = []
    for layer, pitch in enumerate(pitches):
        height = target_height + radius * np.tan(np.deg2rad(pitch))
        for index in range(views):
            yaw = start_yaw + index / views * yaw_span
            angle = np.deg2rad(yaw)
            position = np.array([-radius * np.sin(angle), height, radius * np.cos(angle)])
            cameras.append(
                {
                    "yaw": round(yaw % 360, 2),
                    "pitch": pitch,
                    "layer": layer,
                    "c2w": look_at(position, target),
                }
            )
    return cameras


def output_focal(source_size: tuple[int, int]) -> float:
    """Focal length in pixels of the generated 704 x 1280 views, as upstream makes it.

    Upstream renders the cameras at the source's size with a focal length of 1.3 times its
    height, then crops the middle 9:16 and scales that to 704 x 1280.
    """
    width, height = source_size
    aspect = OUTPUT_HEIGHT / OUTPUT_WIDTH
    crop_height = min(height, round(width * aspect)) if height / width >= aspect else height
    return FOCAL_NORMALIZED * height * OUTPUT_HEIGHT / crop_height


def solve_radius(points: np.ndarray, pitches: list[int], aspect: float) -> float:
    """Upstream's ``solve_radius``: the nearest ring that frames the person in every view.

    The person's height, seen from each camera of a 24-view ring at each pitch, must stay
    within 80 % of the generated frame's height and its width within 90 % of the width. Upstream
    measures the body's keypoints over the whole clip; this measures the visible points of one
    frame, from the 0.5th to the 99.5th percentile. ``aspect`` is the source's width over its
    height, before the crop to 9:16, as upstream.
    """
    points_h = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    framing_pitches = list(dict.fromkeys([*pitches, FRAMING_PITCH]))

    def fill(radius: float) -> float:
        worst = 0.0
        for camera in ring(radius, FRAMING_VIEWS, framing_pitches, 0, 360):
            local = points_h @ np.linalg.inv(camera["c2w"]).T
            depth = local[:, 2]
            if (depth <= 1e-6).any():
                return np.inf
            u = FOCAL_NORMALIZED * local[:, 0] / depth / aspect
            v = FOCAL_NORMALIZED * local[:, 1] / depth
            height = np.subtract(*np.percentile(v, [99.5, 0.5]))
            width = np.subtract(*np.percentile(u, [99.5, 0.5]))
            worst = max(worst, height / HEIGHT_RATIO, width / WIDTH_RATIO)
        return worst

    if fill(MIN_RADIUS) <= 1:
        return MIN_RADIUS
    if fill(MAX_RADIUS) > 1:
        return MAX_RADIUS
    lower, upper = MIN_RADIUS, MAX_RADIUS
    for _ in range(20):
        middle = (lower + upper) / 2
        if fill(middle) > 1:
            lower = middle
        else:
            upper = middle
    return upper


def depth_edges(z: np.ndarray, ratio: float = EDGE_RATIO) -> np.ndarray:
    """Mark grid points next to a jump in depth, which sit between the near and the far side."""
    padded = np.pad(z, 1, mode="edge")
    shifted = [
        padded[1 + dv : 1 + dv + z.shape[0], 1 + du : 1 + du + z.shape[1]]
        for dv in (-1, 0, 1)
        for du in (-1, 0, 1)
    ]
    stack = np.stack(shifted)
    return stack.max(axis=0) > ratio * stack.min(axis=0)


def place(
    rgb: np.ndarray, depth: np.ndarray, focal: float, mask: np.ndarray, out_dir: Path
) -> Preview:
    """Put the frame in upstream's world and write the viewer's point file.

    Parameters
    ----------
    rgb, depth, mask
        The frame ``(H, W, 3)``, its depth in meters and the person's mask (255 on the person).
    focal
        Focal length in pixels, from Depth Pro 2.
    out_dir
        Where ``points.bin`` goes.
    """
    height, width = depth.shape
    step = max(1, round(max(height, width) / GRID_LONG_SIDE))
    v, u = np.mgrid[step // 2 : height : step, step // 2 : width : step]
    z = depth[v, u]
    camera_points = np.stack(
        [(u - width / 2) * z / focal, (v - height / 2) * z / focal, z], axis=-1
    )
    valid = keep_near(camera_points, np.ones(z.shape, bool)) & ~depth_edges(z)
    person = valid & (mask[v, u] >= 128)
    if person.sum() < 200:
        raise gr.Error("No person found in the frame. Try another start time.")
    middle = np.median(z[person])
    person &= np.abs(z - middle) < PERSON_DEPTH_BAND
    if person.sum() < 200:
        raise gr.Error("The person's depth is too scattered to place them. Try another start time.")
    notes = ["Assumes the person faces the camera; a run turns the cameras to the body's front."]
    # monocular depth can make a person far deeper than a body is, which would push the cameras
    # out in the radius solve: squash the person toward the median depth
    low, high = np.percentile(z[person], [5, 95])
    if high - low > PERSON_MAX_DEPTH:
        squash = PERSON_MAX_DEPTH / (high - low)
        z = np.where(person, middle + (z - middle) * squash, z)
        camera_points = np.stack(
            [(u - width / 2) * z / focal, (v - height / 2) * z / focal, z], axis=-1
        )
        notes.append(
            f"Depth Pro 2 made the person {high - low:.1f} m deep; the preview squashes them to "
            f"{PERSON_MAX_DEPTH} m."
        )

    # up: the person's long axis when it stands near the frame's vertical, else the frame's up
    ours = camera_points[person]
    up = np.array([0.0, -1.0, 0.0])
    values, vectors = np.linalg.eigh(np.cov((ours - ours.mean(axis=0)).T))
    axis = vectors[:, -1] * np.sign(vectors[:, -1] @ up)
    if values[-1] > 2 * values[-2] and axis @ up > np.cos(np.deg2rad(30)):
        up = axis / np.linalg.norm(axis)
    heights = ours @ up
    top = np.percentile(heights, 99.5)
    # the feet are out of the frame when the mask reaches its bottom edge
    cut = bool((mask[-max(2, height // 100) :] >= 128).mean() > 0.01)
    if cut:
        ground = min(np.percentile(heights, 0.5), top - ASSUMED_HEIGHT)
        notes.append(
            f"The frame cuts the person off at the bottom: the ground is {ASSUMED_HEIGHT} m "
            "under the top of the head, and a run zooms in on what the frame shows, which the "
            "view through a camera does not."
        )
    else:
        ground = np.percentile(heights, 0.5)

    # world axes: y up, z from the person toward the camera (the person's front), x = y cross z
    center = ours.mean(axis=0)
    toward = -center - (-center @ up) * up
    front = toward / np.linalg.norm(toward)
    right = np.cross(up, front)
    rotation = np.stack([right, up, front])
    origin = center + (ground - center @ up) * up
    world = (camera_points - origin) @ rotation.T
    source = np.eye(4)
    source[:3, :3] = rotation  # camera axes in the world
    source[:3, 3] = -origin @ rotation.T

    keep = valid.ravel()
    positions = world.reshape(-1, 3)[keep].astype(np.float32)
    small = np.asarray(Image.fromarray(rgb).resize((width, height)))[v, u].reshape(-1, 3)[keep]
    # each point covers its grid cell at its depth, so the cloud has no gaps from the camera
    footprints = (z.ravel()[keep] * step / focal).astype(np.float32)
    flags = person.ravel()[keep].astype(np.uint8)
    path = out_dir / "points.bin"
    with path.open("wb") as f:
        for array in (positions, footprints, small.astype(np.uint8), flags):
            f.write(np.ascontiguousarray(array).tobytes())
    sample = world[person]
    sample = sample[np.random.default_rng(0).permutation(len(sample))[:4000]]
    if cut:
        # upstream solves the radius from the whole body, out of the frame too: stand in for the
        # hidden legs with a column of points down to the ground
        bottom = np.percentile(sample[:, 1], 1)
        # as dense along the height as the visible points, so the percentiles count them
        count = int(len(sample) * bottom / max(np.ptp(sample[:, 1]), 0.1))
        legs = np.stack([np.zeros(count), np.linspace(0, bottom, count), np.zeros(count)], axis=-1)
        sample = np.concatenate([sample, legs])
    return Preview(
        person=sample,
        source=source,
        source_size=(width, height),
        source_focal=focal,
        url=f"/gradio_api/file={path.resolve()}?v={time.time_ns()}",
        count=len(positions),
        notes=notes,
    )


def estimate(frame: Image.Image, out_dir: Path) -> Preview:
    """Run Depth Pro 2 and BiRefNet on Modal for ``frame`` and place it."""
    frame.save(out_dir / "frame.png")
    buffer = io.BytesIO()
    frame.save(buffer, "PNG")
    result = run_remote(remote.preview_app, lambda: remote.estimate.remote(buffer.getvalue()))
    rgb = np.asarray(frame.convert("RGB"))
    preview = place(rgb, result["depth"], result["focallength_px"], result["mask"], out_dir)
    preview.notes.insert(0, f"Depth and mask in {result['seconds']:.0f} s on {result['gpu']}.")
    return preview


def rig_value(
    preview: Preview, views: int, pitches: list[int], start_yaw: float, yaw_span: float
) -> dict[str, Any]:
    """Make the viewer's value for these camera settings."""
    width, height = preview.source_size
    radius = solve_radius(preview.person, pitches, width / height)
    cameras = ring(radius, views, pitches, start_yaw, yaw_span)
    rig = {
        "radius": round(radius, 3),
        "target": [0, TARGET_HEIGHT, 0],
        "focal": output_focal(preview.source_size),
        "size": [OUTPUT_WIDTH, OUTPUT_HEIGHT],
        "cameras": [
            {**camera, "c2w": np.round(camera["c2w"], 5).ravel().tolist()} for camera in cameras
        ],
        "source": {
            "c2w": np.round(preview.source, 5).ravel().tolist(),
            "focal": preview.source_focal,
            "size": list(preview.source_size),
        },
    }
    text = json.dumps(rig, separators=(",", ":"))
    return {"url": preview.url, "count": preview.count, "rig": quote(text)}


TEMPLATE = """
${value && value.url ? `
<div class="cp" data-url="${value.url}" data-count="${value.count}" data-rig="${value.rig}">
  <div class="cp-stage"><canvas></canvas><div class="cp-label"></div></div>
  <div class="cp-bar">
    <button class="cp-free" type="button">Free view</button>
    <button class="cp-through" type="button">Through a camera</button>
    <input class="cp-camera" type="range" min="0" max="0" value="0" step="1">
    <label><input class="cp-background" type="checkbox" checked> Background</label>
    <span class="cp-info"></span>
  </div>
</div>` : `<div class="cp empty">Press "Preview cameras" to see the first frame in 3D with the
  cameras around the person.</div>`}
"""
# The scene is in upstream's world (y up, the person facing +z). Points are squares as wide as
# their grid cell at their depth, as in view3d. Cameras are frustums at 0.12 of the radius per
# unit of focal length; the first camera (yaw 0) is drawn in the accent color, the input camera
# in yellow. "Through a camera" looks from the chosen camera with the generated frame's field of
# view and 9:16 shape, which shows how the person will be framed.
JS = (
    """
const THREE_URL = '"""
    + THREE
    + """';
const state = { url: null, load: null, view: null, rigText: null, through: -1, pose: null,
  background: true };
const VERTEX = `
  attribute float footprint;
  attribute vec3 rgb;
  attribute float person;
  uniform float projScale;
  uniform float background;
  varying vec3 vRgb;
  void main() {
    vRgb = person > 0.5 ? rgb : rgb * 0.45;
    vec4 mv = modelViewMatrix * vec4(position, 1.0);
    gl_Position = projectionMatrix * mv;
    gl_PointSize = max(1.0, ceil(footprint * projScale / -mv.z));
    // hidden background: outside the clip volume, so it is never drawn
    if (person < 0.5 && background < 0.5) gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
  }`;
const FRAGMENT = `
  varying vec3 vRgb;
  void main() { gl_FragColor = vec4(vRgb, 1.0); }`;

function dispose() {
  if (!state.view) return;
  state.view.observer.disconnect();
  state.view.controls.dispose();
  state.view.renderer.dispose();
  state.view.scene.traverse((o) => {
    if (o.geometry) o.geometry.dispose();
    if (o.material) o.material.dispose();
  });
  state.view = null;
}

function frustum(THREE, c2w, focal, size, depth, color) {
  const [w, h] = size;
  const corners = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) =>
    new THREE.Vector3((u - w / 2) / focal * depth, (v - h / 2) / focal * depth, depth));
  const top = new THREE.Vector3(0, -h / 2 / focal * depth * 1.25, depth);  // marks image up
  const points = [];
  corners.forEach((c, i) => { points.push(new THREE.Vector3(), c, c, corners[(i + 1) % 4]); });
  points.push(corners[0], top, top, corners[1]);
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const lines = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color }));
  lines.matrixAutoUpdate = false;
  lines.matrix.fromArray(c2w).transpose();
  return lines;
}

function drawRig(THREE, view, rig) {
  if (view.rigGroup) {
    view.scene.remove(view.rigGroup);
    view.rigGroup.traverse((o) => { if (o.geometry) o.geometry.dispose();
      if (o.material) o.material.dispose(); });
  }
  const group = new THREE.Group();
  const size = rig.radius * 0.12;
  view.frustums = rig.cameras.map((camera, i) => {
    const color = i === 0 ? 0xe59ac6 : [0x9ec5ff, 0x8fe3c0, 0xffc78a, 0xc9a7ff][camera.layer % 4];
    const lines = frustum(THREE, camera.c2w, rig.focal / rig.size[1],
      [rig.size[0] / rig.size[1], 1], size, color);
    group.add(lines);
    return lines;
  });
  const s = rig.source;
  group.add(frustum(THREE, s.c2w, s.focal / s.size[1], [s.size[0] / s.size[1], 1], size * 1.4,
    0xffe066));
  // the rings of the cameras, and the person's front
  [...new Set(rig.cameras.map((c) => c.layer))].forEach((layer) => {
    const first = rig.cameras.find((c) => c.layer === layer);
    const y = first.c2w[7];
    const circle = [];
    for (let k = 0; k <= 96; k++) {
      const a = (k / 96) * Math.PI * 2;
      circle.push(new THREE.Vector3(Math.cos(a) * rig.radius, y, Math.sin(a) * rig.radius));
    }
    group.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(circle),
      new THREE.LineBasicMaterial({ color: 0x5a6070 })));
  });
  group.add(new THREE.ArrowHelper(new THREE.Vector3(0, 0, 1), new THREE.Vector3(0, 0.02, 0),
    rig.radius * 0.35, 0xe59ac6, rig.radius * 0.06, rig.radius * 0.04));
  view.scene.add(group);
  view.rigGroup = group;
  view.rig = rig;
}

function pointsObject(THREE, data, n) {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(data, 0, n * 3), 3));
  geometry.setAttribute('footprint', new THREE.BufferAttribute(new Float32Array(data, n * 12, n), 1));
  geometry.setAttribute('rgb', new THREE.BufferAttribute(new Uint8Array(data, n * 16, n * 3), 3, true));
  geometry.setAttribute('person', new THREE.BufferAttribute(new Uint8Array(data, n * 19, n), 1));
  const material = new THREE.ShaderMaterial({
    uniforms: { projScale: { value: 1 }, background: { value: state.background ? 1 : 0 } },
    vertexShader: VERTEX, fragmentShader: FRAGMENT,
  });
  return { object: new THREE.Points(geometry, material), material };
}

async function build(box) {
  const url = box.dataset.url;
  if (state.url !== url) {
    state.url = url;
    state.pose = null;
    state.through = -1;
    state.load = Promise.all([
      import(THREE_URL), import(THREE_URL + '/examples/jsm/controls/OrbitControls.js'),
      fetch(url).then((r) => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); }),
    ]);
  }
  let THREE, OrbitControls, data;
  try {
    [THREE, { OrbitControls }, data] = await state.load;
  } catch (error) {
    box.querySelector('.cp-label').textContent = `Could not load the points (${error.message}).`;
    return;
  }
  // Gradio may have redrawn the template meanwhile: draw into what is on the page now
  box = element.querySelector('.cp[data-url]');
  if (!box || box.dataset.url !== url) return;
  const canvas = box.querySelector('canvas');
  if (state.view && state.view.canvas === canvas) { setRig(box); return; }
  dispose();
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x1f2229);
  const { object, material } = pointsObject(THREE, data, Number(box.dataset.count));
  scene.add(object);
  const rig = JSON.parse(decodeURIComponent(box.dataset.rig));
  const grid = new THREE.GridHelper(rig.radius * 3, 12, 0x4a4f5c, 0x343844);
  scene.add(grid);
  const camera = new THREE.PerspectiveCamera(50, 1, 0.02, 500);
  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true });
  renderer.setPixelRatio(window.devicePixelRatio);
  const controls = new OrbitControls(camera, canvas);
  controls.rotateSpeed = 0.5;
  const stage = box.querySelector('.cp-stage');
  const view = { THREE, scene, camera, renderer, controls, material, stage, box, canvas };
  view.render = () => renderer.render(scene, camera);
  view.resize = () => {
    const through = state.through >= 0 && view.rig.cameras[state.through];
    let width = stage.clientWidth, height = stage.clientHeight;
    if (!width || !height) return;
    if (through) width = Math.min(width, Math.round(height * view.rig.size[0] / view.rig.size[1]));
    canvas.style.width = width + 'px';
    canvas.style.height = height + 'px';
    renderer.setSize(width, height, false);
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    material.uniforms.projScale.value =
      renderer.getDrawingBufferSize(new THREE.Vector2()).y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    view.render();
  };
  view.free = () => {
    state.through = -1;
    controls.enabled = true;
    camera.fov = 50;
    camera.matrixAutoUpdate = true;
    const r = view.rig.radius;
    if (state.pose) {
      camera.position.fromArray(state.pose.position);
      controls.target.fromArray(state.pose.target);
    } else {
      // from the front right and above, far enough to see the ring and the input camera
      const s = view.rig.source.c2w;
      const reach = Math.max(r, Math.hypot(s[3], s[11])) * 1.9;
      camera.position.set(reach * 0.55, reach * 0.5, reach * 0.67);
      controls.target.set(0, view.rig.target[1] * 0.8, 0);
    }
    camera.up.set(0, 1, 0);
    view.frustums.forEach((f) => { f.visible = true; });
    controls.update();
    view.resize();
    label(view);
  };
  view.look = (index) => {
    const c = view.rig.cameras[index];
    if (!c) return;
    if (state.through < 0) state.pose = { position: camera.position.toArray(),
      target: controls.target.toArray() };
    state.through = index;
    controls.enabled = false;
    // OpenCV axes to three.js (y up, looking down -z)
    const m = new THREE.Matrix4().fromArray(c.c2w).transpose()
      .multiply(new THREE.Matrix4().makeScale(1, -1, -1));
    m.decompose(camera.position, camera.quaternion, new THREE.Vector3());
    camera.fov = THREE.MathUtils.radToDeg(2 * Math.atan(view.rig.size[1] / 2 / view.rig.focal));
    // the camera looked through would only frame the view
    view.frustums.forEach((f, i) => { f.visible = i !== index; });
    view.resize();
    label(view);
  };
  controls.addEventListener('change', view.render);
  controls.addEventListener('end', () => {
    if (state.through < 0) state.pose = { position: camera.position.toArray(),
      target: controls.target.toArray() };
  });
  view.observer = new ResizeObserver(view.resize);
  view.observer.observe(stage);
  state.view = view;
  setRig(box);
  if (state.through >= 0 && state.through < view.rig.cameras.length) view.look(state.through);
  else view.free();
}

function label(view) {
  view.box.querySelector('.cp-background').checked = state.background;
  const text = view.box.querySelector('.cp-label');
  const slider = view.box.querySelector('.cp-camera');
  const c = view.rig.cameras[state.through];
  slider.max = view.rig.cameras.length - 1;
  if (c) slider.value = state.through;
  text.textContent = c ? `camera ${state.through + 1} / ${view.rig.cameras.length} · yaw `
    + `${c.yaw.toFixed(0)}°, pitch ${c.pitch}°` : 'drag to orbit, scroll to zoom, right-drag to pan';
  view.box.querySelector('.cp-info').textContent =
    `radius ${view.rig.radius.toFixed(2)} m · ${view.rig.cameras.length} cameras · `
    + 'pink: first camera · yellow: input';
}

function setRig(box) {
  const view = state.view;
  if (!view) return;
  view.box = box;
  state.rigText = box.dataset.rig;
  drawRig(view.THREE, view, JSON.parse(decodeURIComponent(box.dataset.rig)));
  if (state.through >= view.rig.cameras.length) state.through = view.rig.cameras.length - 1;
  // Gradio redraws the template on a new value, which drops the canvas's inline size
  if (state.through >= 0) view.look(state.through); else { label(view); view.resize(); }
}

function check() {
  const box = element.querySelector('.cp[data-url]');
  if (!box) { dispose(); state.url = null; return; }
  const canvas = box.querySelector('canvas');
  if (box.dataset.url !== state.url || !state.view || state.view.canvas !== canvas) build(box);
  else if (box.dataset.rig !== state.rigText) setRig(box);
}
new MutationObserver(check).observe(element, { childList: true, subtree: true,
  attributes: true, attributeFilter: ['data-rig', 'data-url'] });
check();
element.addEventListener('input', (e) => {
  if (!state.view) return;
  if (e.target.classList.contains('cp-camera')) state.view.look(Number(e.target.value));
  if (e.target.classList.contains('cp-background')) {
    state.background = e.target.checked;
    state.view.material.uniforms.background.value = state.background ? 1 : 0;
    state.view.render();
  }
});
element.addEventListener('click', (e) => {
  if (!state.view) return;
  if (e.target.classList.contains('cp-free')) state.view.free();
  if (e.target.classList.contains('cp-through'))
    state.view.look(Math.max(0, Number(element.querySelector('.cp-camera').value)));
});
"""
)
CSS = f"""
.cp {{ display: flex; flex-direction: column; gap: 8px; }}
.cp.empty {{ height: 160px; align-items: center; justify-content: center; padding: 0 24px;
  background: #1f2229; border-radius: 6px; color: #a8a6a0; font-size: 13px; text-align: center; }}
.cp-stage {{ position: relative; height: {VIEWER_HEIGHT}px; background: #1f2229;
  border-radius: 6px; overflow: hidden; touch-action: none; display: flex;
  justify-content: center; }}
.cp-stage canvas {{ display: block; cursor: grab; }}
.cp-stage canvas:active {{ cursor: grabbing; }}
.cp-label {{ position: absolute; left: 8px; bottom: 8px; padding: 2px 8px; border-radius: 4px;
  font: 12px var(--font-mono); color: #fff; background: rgba(0, 0, 0, .55);
  pointer-events: none; }}
.cp-bar {{ display: flex; align-items: center; gap: 12px; flex-wrap: wrap; font-size: 12px;
  color: var(--body-text-color-subdued); }}
.cp-bar button {{ padding: 4px 12px; border: 1px solid var(--border-color-primary);
  border-radius: 4px; background: var(--background-fill-secondary);
  color: var(--body-text-color); font-size: 12px; }}
.cp-bar .cp-camera {{ width: 160px; accent-color: var(--accent); }}
.cp-bar label {{ display: flex; align-items: center; gap: 6px; color: var(--body-text-color); }}
"""


def viewer() -> gr.HTML:
    """Make the camera preview."""
    return gr.HTML(
        value=None, html_template=TEMPLATE, js_on_load=JS, padding=False, elem_classes=["preview3d"]
    )
