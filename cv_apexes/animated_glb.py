"""Write a sequence of meshes as one looping glTF animation (binary GLB) for the 3D viewer.

Each frame is its own mesh node; a step animation of the node scales shows one at a time (the
others shrink to ``HIDDEN``), which glTF viewers play more reliably than hundreds of morph targets.
A single frame gives a still mesh. Used on Modal by the motion models and locally for point
clouds and Face Anything, so it depends on numpy alone.
"""

import json
from collections.abc import Sequence
from typing import Any

import numpy as np

ARRAY_BUFFER, ELEMENT_BUFFER = 34962, 34963  # glTF buffer view targets
FLOAT, UNSIGNED_BYTE, UNSIGNED_INT = 5126, 5121, 5125
# scale of the hidden frames: Babylon.js (gr.Model3D) drops a node animated to exactly 0 for good
HIDDEN = 1e-5
BODY_COLOR = (0.3, 0.5, 0.85, 1.0)


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted normals of the faces around each vertex, ``(V, 3)`` unit vectors."""
    corners = verts[faces]  # (F, 3, 3)
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(verts)
    for k in range(3):
        np.add.at(normals, faces[:, k], face_normals)
    return normals / np.maximum(np.linalg.norm(normals, axis=-1, keepdims=True), 1e-12)


def animated_glb(
    verts: np.ndarray | Sequence[np.ndarray],
    faces: np.ndarray | Sequence[np.ndarray],
    fps: float,
    colors: Sequence[np.ndarray] | None = None,
    ground: bool = True,
    color: tuple[float, float, float, float] = BODY_COLOR,
) -> bytes:
    """Write a mesh sequence as a looping glTF animation (binary GLB).

    Parameters
    ----------
    verts
        Vertices of each frame in meters, in glTF's frame (y up): ``(T, V, 3)``, or a list of
        ``(V_t, 3)`` when the frames differ in vertex count.
    faces
        ``(F, 3)`` triangle vertex indices shared by all frames, or a list of ``(F_t, 3)``.
    fps
        Frame rate of ``verts``.
    colors
        Optional ``(V_t, 3)`` uint8 RGB per frame. The surface then shows these colors, unlit
        (glTF's ``KHR_materials_unlit``), as a photo would; without, it is ``color`` and lit.
    ground
        Put a gray square on y = 0 under the whole motion, for bodies standing on the ground.
    color
        RGBA of the lit surface.

    Returns
    -------
    bytes
        The GLB file.
    """
    frames = [np.ascontiguousarray(v, dtype=np.float32) for v in verts]
    shared = isinstance(faces, np.ndarray)
    frame_faces = [
        np.ascontiguousarray(f, dtype=np.uint32)
        for f in ([faces] * len(frames) if shared else faces)
    ]
    num_frames = len(frames)
    blob = bytearray()
    views: list[dict] = []
    accessors: list[dict] = []

    def add(
        array: np.ndarray,
        kind: str,
        target: int | None = None,
        bounds: bool = False,
        normalized: bool = False,
    ) -> int:
        if array.dtype == np.uint32:
            component = UNSIGNED_INT
        elif array.dtype == np.uint8:
            component = UNSIGNED_BYTE
        else:
            component = FLOAT
        view = {"buffer": 0, "byteOffset": len(blob), "byteLength": array.nbytes}
        if target is not None:
            view["target"] = target
        blob.extend(array.tobytes())
        blob.extend(b"\0" * (-len(blob) % 4))
        views.append(view)
        accessor = {
            "bufferView": len(views) - 1,
            "componentType": component,
            "count": len(array),
            "type": kind,
        }
        if normalized:
            accessor["normalized"] = True
        if bounds:  # required for positions and animation times
            accessor["min"] = np.atleast_1d(array.min(axis=0)).tolist()
            accessor["max"] = np.atleast_1d(array.max(axis=0)).tolist()
        accessors.append(accessor)
        return len(accessors) - 1

    shared_indices = add(frame_faces[0].reshape(-1), "SCALAR", ELEMENT_BUFFER) if shared else None
    meshes, nodes = [], []
    for t in range(num_frames):
        attributes = {"POSITION": add(frames[t], "VEC3", ARRAY_BUFFER, bounds=True)}
        if colors is None:
            normals = vertex_normals(frames[t], frame_faces[t]).astype(np.float32)
            attributes["NORMAL"] = add(normals, "VEC3", ARRAY_BUFFER)
        else:
            # 4 bytes per vertex: glTF wants vertex attributes aligned to 4 bytes
            rgba = np.full((len(frames[t]), 4), 255, dtype=np.uint8)
            rgba[:, :3] = colors[t][:, :3]
            attributes["COLOR_0"] = add(rgba, "VEC4", ARRAY_BUFFER, normalized=True)
        if shared_indices is None:
            indices = add(frame_faces[t].reshape(-1), "SCALAR", ELEMENT_BUFFER)
        else:
            indices = shared_indices
        primitive = {"attributes": attributes, "indices": indices, "material": 0}
        meshes.append({"primitives": [primitive]})
        nodes.append({"mesh": t, "scale": [1.0 if t == 0 else HIDDEN] * 3})

    if ground:  # a square under the whole motion, facing up
        xz = np.concatenate([f[:, [0, 2]] for f in frames])
        low, high = xz.min(axis=0) - 1.0, xz.max(axis=0) + 1.0
        square = np.array(
            [
                [low[0], 0, low[1]],
                [low[0], 0, high[1]],
                [high[0], 0, high[1]],
                [high[0], 0, low[1]],
            ],
            dtype=np.float32,
        )
        attributes = {
            "POSITION": add(square, "VEC3", ARRAY_BUFFER, bounds=True),
            "NORMAL": add(np.array([[0, 1, 0]] * 4, dtype=np.float32), "VEC3", ARRAY_BUFFER),
        }
        indices = add(np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32), "SCALAR", ELEMENT_BUFFER)
        meshes.append(
            {"primitives": [{"attributes": attributes, "indices": indices, "material": 1}]}
        )
        nodes.append({"mesh": num_frames})

    # frame t is shown from t / fps to (t + 1) / fps: one more key holds the last frame
    samplers, channels = [], []
    if num_frames > 1:
        times = add(np.arange(num_frames + 1, dtype=np.float32) / fps, "SCALAR", bounds=True)
        for t in range(num_frames):
            scale = np.full((num_frames + 1, 3), HIDDEN, dtype=np.float32)
            scale[t] = 1.0
            if t == num_frames - 1:
                scale[num_frames] = 1.0
            output = add(scale, "VEC3")
            samplers.append({"input": times, "output": output, "interpolation": "STEP"})
            channels.append({"sampler": t, "target": {"node": t, "path": "scale"}})

    def material(name: str, rgba: list[float], unlit: bool = False) -> dict:
        pbr = {"baseColorFactor": rgba, "metallicFactor": 0.0, "roughnessFactor": 0.8}
        entry: dict[str, Any] = {"name": name, "pbrMetallicRoughness": pbr, "doubleSided": True}
        if unlit:
            entry["extensions"] = {"KHR_materials_unlit": {}}
        return entry

    surface = (
        material("vertex colors", [1.0] * 4, unlit=True)
        if colors
        else material("surface", list(color))
    )
    gltf = {
        "asset": {"version": "2.0", "generator": "cv-apexes"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "materials": [surface, material("ground", [0.35] * 3 + [1.0])],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": len(blob)}],
    }
    if samplers:  # a single frame is a still mesh
        gltf["animations"] = [{"name": "motion", "samplers": samplers, "channels": channels}]
    if colors:
        gltf["extensionsUsed"] = ["KHR_materials_unlit"]
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    length = 12 + 8 + len(header) + 8 + len(blob)
    return b"".join(
        [
            np.array([0x46546C67, 2, length], dtype="<u4").tobytes(),  # "glTF", version 2
            np.array([len(header), 0x4E4F534A], dtype="<u4").tobytes(),  # JSON chunk
            header,
            np.array([len(blob), 0x004E4942], dtype="<u4").tobytes(),  # BIN chunk
            bytes(blob),
        ]
    )
