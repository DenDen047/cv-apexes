"""Turn a depth map or a point map into a 3D mesh or point cloud for the interactive viewer."""

import math
from pathlib import Path

import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

TEXTURE_MAX_SIDE = 2048
# The point viewer gets at most about this many points (19 bytes each), every k-th row and column
CLOUD_MAX_POINTS = 1_000_000
# Light of the shaded point cloud, from the upper left of the camera, in the camera frame: oblique,
# so that surfaces facing the camera are not all equally bright
LIGHT = np.array([-0.5, -0.6, -0.6]) / np.linalg.norm([-0.5, -0.6, -0.6])


def depth_points(
    depth: np.ndarray, f_px: float, max_side: int = 640
) -> tuple[np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, int, int]]:
    """Subsample a depth map to a camera-frame point grid, for ``points_to_glb``.

    Parameters
    ----------
    depth
        Depth along the optical axis in meters ``(H, W)``.
    f_px
        Focal length in pixels of ``depth``; the principal point is the image center.
    max_side
        The longer side of the grid has at most this many points.

    Returns
    -------
    tuple
        ``points`` ``(h, w, 3)`` in the OpenCV camera frame, ``valid`` ``(h, w)`` and
        ``pixels`` ``(u, v, W, H)``: the pixel of each point in the depth map.
    """
    height, width = depth.shape
    step = max(1, int(np.ceil(max(height, width) / max_side)))
    d = depth[::step, ::step].astype(np.float32)
    v, u = np.mgrid[0 : d.shape[0], 0 : d.shape[1]].astype(np.float32) * step
    points = np.stack(
        [(u - (width - 1) / 2) / f_px * d, (v - (height - 1) / 2) / f_px * d, d], axis=-1
    )
    valid = np.isfinite(d) & (d > 0)
    return points, valid, (u, v, width, height)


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
    points, valid, pixels = depth_points(depth, f_px, max_side)
    return points_to_glb(rgb, points, valid, path, max_depth_ratio, pixels)


def keep_near(points: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Drop non-finite and far points from ``valid``.

    Far is beyond the 99th percentile of depth or 20 times its median, such as the sky.
    """
    d = points[..., 2]
    valid = valid & np.isfinite(points).all(axis=-1) & (d > 0)
    finite = d[valid]
    far = min(np.percentile(finite, 99), 20 * np.median(finite))
    return valid & (d <= far)


def points_to_glb(
    rgb: np.ndarray,
    points: np.ndarray,
    valid: np.ndarray,
    path: Path,
    max_depth_ratio: float = 1.1,
    pixels: tuple[np.ndarray, np.ndarray, int, int] | None = None,
    normals: np.ndarray | None = None,
    center: bool = True,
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
    center
        Center the mesh on its median point, for viewers that orbit around the origin. Without,
        the camera that took the photo stays at the origin.

    Returns
    -------
    tuple[Path, float]
        ``path``, and a camera distance for the viewer that frames the whole scene.
    """
    rows, cols = valid.shape
    d = points[..., 2]
    valid = keep_near(points, valid)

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
    if center:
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


def point_cloud(
    rgb: np.ndarray,
    points: np.ndarray,
    valid: np.ndarray,
    pixels: tuple[np.ndarray, np.ndarray, int, int] | None = None,
    normals: np.ndarray | None = None,
    max_points: int = CLOUD_MAX_POINTS,
) -> dict[str, np.ndarray | float]:
    """Prepare a camera-frame point map for the point viewer, one point per pixel of the grid.

    Parameters
    ----------
    rgb
        The photo ``(H, W, 3)`` uint8, at any size; it gives each point its color.
    points
        Points ``(h, w, 3)`` in meters in the OpenCV camera frame, as for ``points_to_glb``.
    valid
        ``(h, w)``: points to keep; the far ones are cut as in ``points_to_glb``.
    pixels
        ``(u, v, width, height)``: pixel coordinates of each point in an image of that size.
        Default: the grid spans the image evenly.
    normals
        ``(h, w, 3)`` unit normals: gray points lit by them instead of the photo's colors.
    max_points
        Every k-th row and column is kept, for at most about this many points.

    Returns
    -------
    dict
        ``positions`` ``(N, 3)`` float32 in the viewer's frame (y up, the camera at the origin
        looking down -z), ``footprints`` ``(N,)`` float32: the width in meters that one grid cell
        covers at each point, so points of that size just touch, seen from the camera,
        ``colors`` ``(N, 3)`` uint8, ``fov_y``: the photo's vertical field of view in degrees,
        and ``target`` ``(3,)``: the median point, for the viewer to orbit around.
    """
    rows, cols = valid.shape
    valid = keep_near(points, valid)
    if pixels is None:
        v, u = np.mgrid[0:rows, 0:cols].astype(np.float32)
        pixels = (u, v, cols, rows)
    u, v, width, height = pixels
    stride = max(1, math.ceil(math.sqrt(valid.sum() / max_points)))
    grid = (slice(None, None, stride), slice(None, None, stride))
    points, valid, u, v = points[grid], valid[grid], u[grid], v[grid]

    # angle between neighboring points, seen from the camera: per grid cell and per image pixel
    with np.errstate(divide="ignore", invalid="ignore"):  # invalid points have zero depth
        step = np.linalg.norm(points[:, 1:] - points[:, :-1], axis=-1) / points[:, 1:, 2]
    pairs = valid[:, 1:] & valid[:, :-1]
    spacing = float(np.median(step[pairs])) if pairs.any() else 1e-3
    cell_px = float(np.median(u[:, 1:] - u[:, :-1])) if cols > 1 else 1.0
    fov_y = math.degrees(2 * math.atan(spacing / max(cell_px, 1e-6) * height / 2))

    kept = points[valid].astype(np.float32)
    if normals is None:
        h, w = rgb.shape[:2]
        col = np.clip(((u[valid] + 0.5) / width * w).astype(int), 0, w - 1)
        row = np.clip(((v[valid] + 0.5) / height * h).astype(int), 0, h - 1)
        colors = np.ascontiguousarray(rgb[row, col, :3], dtype=np.uint8)
    else:
        shade = np.clip(normals[grid][valid] @ LIGHT, 0, 1)
        colors = np.repeat((30 + 170 * shade).astype(np.uint8)[:, None], 3, axis=1)
    # Camera frame (x right, y down, z forward) to the viewer's (y up, looking down -z)
    positions = np.ascontiguousarray(kept * [1, -1, -1], dtype=np.float32)
    return {
        "positions": positions,
        "footprints": (spacing * kept[:, 2]).astype(np.float32),
        "colors": colors,
        "fov_y": fov_y,
        "target": np.median(positions, axis=0) if len(positions) else np.zeros(3),
    }
