"""Read-only triangle diagnostics for DriftlessMap 2.11. Numbers match its landmark table."""

from dataclasses import dataclass
import numpy as np
from .landmarks import fit_frame
from .triangulation import (
    TriangulationError,
    build_piecewise_affine_registration,
    transform_points_piecewise,
)
from .utils import get_corner_line_from_rect, num_side_pnt_changed


@dataclass(frozen=True)
class Hint:
    number: int  # user-facing, one-based, excluding frame
    side: str
    target: tuple
    remaining: int


def invalid(reg):
    q = reg["quality"]
    return q["folded"] | q["degenerate"]


def near_limit(reg, frame, drag):
    """Only warn about triangles incident to the point currently being dragged.

    Use signed areas in corresponding triangles. Their ratio, normalized by
    the median ratio, drops to zero before a fold on the dragged side.
    Also detect a moving point about to touch the opposite line (in source px).
    These are display thresholds, independent of the native validity gate.
    """
    mask = np.zeros(len(reg["simplices"]), dtype=bool)
    if drag is None:
        return mask
    side, number = drag
    vertex = frame + number - 1
    tri = reg["simplices"]
    active = np.flatnonzero((tri == vertex).any(axis=1) & ~invalid(reg))
    if not len(active):
        return mask
    block = tri[active]
    edge = block[block != vertex].reshape(-1, 2)
    key = "histology" if side == "Section" else "atlas"
    ends = reg[key + "_points"][edge]
    length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    q = reg["quality"]
    height = abs(q[key + "_signed_double_area"][active]) / np.maximum(length, 1e-8)
    ratio = q["normalized_area_ratio"][active]
    # Fourfold area compression matches DriftlessMap's mesh review threshold.
    compressed = ratio > 4 if side == "Section" else ratio < 0.25
    mask[active] = compressed | (height < 2.0)
    return mask


def _rebuild(atlas, section, reg, side_points, topology=None):
    ashape, hshape = reg["atlas_shape"], reg["histology_shape"]
    boxes = fit_frame(atlas, section, ashape, hshape)
    if boxes is None:
        return None
    frame = [num_side_pnt_changed(side_points, *get_corner_line_from_rect(rect)) for rect in boxes]
    return build_piecewise_affine_registration(
        np.vstack([frame[0], atlas]),
        np.vstack([frame[1], section]),
        atlas_shape=ashape,
        histology_shape=hshape,
        simplices=topology,
        allow_unsafe=True,
    )


def _test_vertex(reg, frame, side_points, vertex, side):
    """Leave one pair out, then rehearse a drag using the *original* connectivity."""
    atlas = reg["atlas_points"][frame:].copy()
    section = reg["histology_points"][frame:].copy()
    index = vertex - frame
    other = np.arange(len(atlas)) != index
    loose = _rebuild(atlas[other], section[other], reg, side_points)
    if loose is None:
        return None
    if side == "Section":
        source, dest = atlas, section
        direction = "atlas_to_histology"
    else:
        source, dest = section, atlas
        direction = "histology_to_atlas"
    xy, ok, which = transform_points_piecewise(source[[index]], loose, direction)
    if not ok[0] or invalid(loose)[which[0]] or not np.isfinite(xy).all():
        return None
    candidate = np.rint(xy[0])
    delta = np.linalg.norm(candidate - dest[index])
    if delta < 0.5:
        return None
    dest[index] = candidate
    after = _rebuild(atlas, section, reg, side_points, reg["simplices"].copy())
    if after is None:
        return None
    old = invalid(reg)
    new = invalid(after)
    linked = (reg["simplices"] == vertex).any(axis=1)
    # No extra bad triangles anywhere, including the refitted frame.
    if (new & ~old).any() or (new & linked).any() or new.sum() >= old.sum():
        return None
    q = after["quality"]
    stretch = np.max(q["anisotropy"][linked])
    if not np.isfinite(stretch):
        return None
    rank = (
        int(new.sum()),
        np.count_nonzero(q["severity"][linked] == 2),
        float(stretch),
        float(delta),
    )
    return rank, Hint(int(index + 1), side, tuple(map(int, candidate)), int(new.sum()))


def recommend(reg, frame, side_points, drag=None, default_side="Section"):
    """Prefer the actively moved point, then shared vertices with low residual stretch.

    No change to the engine or its cached mesh. Refuse to draw unverified arrows.
    """
    if frame != 4 * (side_points - 1):
        return None
    vertices = reg["simplices"][invalid(reg)].ravel()
    if not len(vertices):
        return None
    ids, counts = np.unique(vertices[vertices >= frame], return_counts=True)
    best = None
    active = frame + drag[1] - 1 if drag else -1
    side = drag[0] if drag else default_side
    order = sorted(zip(ids, counts), key=lambda p: (p[0] != active, -int(p[1]), p[0]))
    # Bound work per update. Other folded components remain highlighted.
    for v, count in order[:6]:
        if best and best[1].remaining == 0 and count < len(vertices) // 3:
            break
        try:
            trial = _test_vertex(reg, frame, side_points, v, side)
        except (TriangulationError, ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if trial is None:
            continue
        if v == active:
            return trial[1]
        if best is None or trial[0] < best[0]:
            best = trial
    return best[1] if best else None
