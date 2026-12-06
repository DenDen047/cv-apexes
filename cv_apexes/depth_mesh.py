"""Turn a depth map into a colored 3D mesh for the interactive viewer."""

from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

TEXTURE_MAX_SIDE = 2048


def depth_to_glb(
    rgb: np.ndarray,
    depth: np.ndarray,
    f_px: float,
    path: Path,
    max_side: int = 640,
    max_depth_ratio: float = 1.1,
) -> tuple[Path, float]:
    """Write a mesh of the visible surface, textured with the photo, as GLB.

    The photo is the emissive texture of a double-sided material, so the surface looks the same
    as the photo from any side, whatever the viewer's lighting.

    Parameters
    ----------
    rgb
        Image ``(H, W, 3)`` uint8, aligned with ``depth``.
    depth
        Depth along the optical axis in meters ``(H, W)``; infinite or huge values (sky) are cut.
    f_px
        Focal length in pixels of ``depth``; the principal point is the image center.
    path
        Output ``.glb`` file.
    max_side
        The depth map is subsampled so its longer side has at most this many vertices.
    max_depth_ratio
        Triangles whose corner depths differ by more than this ratio are dropped, so that
        depth edges do not become stretched curtains.

    Returns
    -------
    tuple[Path, float]
        ``path``, and a camera distance for the viewer that frames the whole scene.
    """
    height, width = depth.shape
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    d = depth[::step, ::step].astype(np.float32)
    rows, cols = d.shape

    finite = d[np.isfinite(d) & (d > 0)]
    far = min(np.percentile(finite, 99), 20 * np.median(finite))
    valid = np.isfinite(d) & (d > 0) & (d <= far)

    v, u = np.mgrid[0:rows, 0:cols].astype(np.float32) * step
    x = (u - (width - 1) / 2) / f_px * d
    y = (v - (height - 1) / 2) / f_px * d
    # Camera frame (x right, y down, z forward) to glTF (y up, looking down -z).
    vertices = np.stack([x, -y, -d], axis=-1).reshape(-1, 3)

    index = np.arange(rows * cols).reshape(rows, cols)
    corners = [index[:-1, :-1], index[:-1, 1:], index[1:, :-1], index[1:, 1:]]
    top_left, top_right, bottom_left, bottom_right = (c.ravel() for c in corners)
    faces = np.concatenate(
        [
            np.stack([top_left, bottom_left, top_right], axis=1),
            np.stack([top_right, bottom_left, bottom_right], axis=1),
        ]
    )
    flat_valid = valid.ravel()
    face_depth = np.where(flat_valid, d.ravel(), 1.0)[faces]
    keep = flat_valid[faces].all(axis=1)
    keep &= face_depth.max(axis=1) <= max_depth_ratio * face_depth.min(axis=1)

    texture = Image.fromarray(rgb)
    texture.thumbnail((TEXTURE_MAX_SIDE, TEXTURE_MAX_SIDE))
    uv = np.stack([(u + 0.5) / width, 1 - (v + 0.5) / height], axis=-1).reshape(-1, 2)
    material = PBRMaterial(
        baseColorFactor=[0, 0, 0, 255],
        emissiveTexture=texture,
        emissiveFactor=[1.0, 1.0, 1.0],
        metallicFactor=0.0,
        roughnessFactor=1.0,
        doubleSided=True,
    )
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces[keep],
        visual=TextureVisuals(uv=uv, material=material),
        process=False,
    )
    mesh.remove_unreferenced_vertices()
    # Center on the scene so the viewer orbits around it rather than around the camera.
    mesh.apply_translation(-np.median(mesh.vertices, axis=0))
    mesh.export(path)
    return path, 0.42 * float(np.linalg.norm(mesh.extents))
