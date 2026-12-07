"""Turn a depth map or a point map into a 3D mesh for the interactive viewer."""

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
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]].astype(np.float32) * step
    points = np.stack(
        [(u - (width - 1) / 2) / f_px * d, (v - (height - 1) / 2) / f_px * d, d], axis=-1
    )
    valid = np.isfinite(d) & (d > 0)
    return points_to_glb(rgb, points, valid, path, max_depth_ratio, (u, v, width, height))


def points_to_glb(
    rgb: np.ndarray,
    points: np.ndarray,
    valid: np.ndarray,
    path: Path,
    max_depth_ratio: float = 1.1,
    pixels: tuple[np.ndarray, np.ndarray, int, int] | None = None,
    normals: np.ndarray | None = None,
) -> tuple[Path, float]:
    """Write a grid mesh of a camera-frame point map as GLB.

    With ``normals``, the surface is plain gray and lit by them, which shows the shape; without,
    the photo is the emissive texture of a double-sided material, so the surface looks the same
    as the photo from any side, whatever the viewer's lighting.

    Parameters
    ----------
    rgb
        The photo ``(H, W, 3)`` uint8, at any size; it is mapped onto the whole grid.
    points
        Points ``(h, w, 3)`` in meters in the OpenCV camera frame (x right, y down, z forward),
        one per grid vertex, usually a subsampling of a per-pixel map.
    valid
        ``(h, w)``: vertices to keep. Points beyond the 99th percentile of depth, or 20 times its
        median, are cut too, such as the sky.
    path
        Output ``.glb`` file.
    max_depth_ratio
        Triangles whose corner depths differ by more than this ratio are dropped, so that
        depth edges do not become stretched curtains. ``inf`` keeps them.
    pixels
        ``(u, v, width, height)``: pixel coordinates of each vertex in an image of that size, for
        the texture. Default: the grid spans the image evenly.
    normals
        ``(h, w, 3)`` unit normals in the same frame as ``points``, for a shaded surface.

    Returns
    -------
    tuple[Path, float]
        ``path``, and a camera distance for the viewer that frames the whole scene.
    """
    rows, cols = valid.shape
    d = points[..., 2]
    valid = valid & np.isfinite(points).all(axis=-1) & (d > 0)
    finite = d[valid]
    far = min(np.percentile(finite, 99), 20 * np.median(finite))
    valid &= d <= far

    # Camera frame (x right, y down, z forward) to glTF (y up, looking down -z).
    vertices = (points * [1, -1, -1]).reshape(-1, 3).astype(np.float32)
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

    # Keep only the vertices the faces use, and center on the scene so the viewer orbits around
    # it rather than around the camera. Done here rather than on the Trimesh, which would drop
    # the given normals and recompute them, very slowly without scipy.
    faces = faces[keep]
    used, faces = np.unique(faces, return_inverse=True)
    faces = faces.reshape(-1, 3)
    vertices = vertices[used]
    vertices -= np.median(vertices, axis=0)

    if normals is not None:
        # mid gray and fairly glossy: the viewer's light washes out a light, matte gray
        gray = PBRMaterial(
            baseColorFactor=[110, 110, 110, 255],
            metallicFactor=0.0,
            roughnessFactor=0.6,
            doubleSided=True,
        )
        visual = TextureVisuals(material=gray)
        vertex_normals = (normals * [1, -1, -1]).reshape(-1, 3)[used].astype(np.float32)
    else:
        if pixels is None:
            v, u = np.mgrid[0:rows, 0:cols].astype(np.float32)
            pixels = (u, v, cols, rows)
        u, v, width, height = pixels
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
        visual = TextureVisuals(uv=uv[used], material=material)
        vertex_normals = None
    mesh = trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=vertex_normals,
        visual=visual,
        process=False,
    )
    mesh.export(path, include_normals=normals is not None)
    return path, 0.42 * float(np.linalg.norm(mesh.extents))
