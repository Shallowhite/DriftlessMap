"""Prepare an independent annotation template from a portable project payload.

The live document owns the dictionaries, point lists and pixel arrays. Replace
every changed dictionary, sharing only unchanged objects for the archive writer.
"""

from pathlib import PureWindowsPath

from .project_io import default_working_atlas_data, default_working_img_data
from .registration_review import RegistrationReview, registration_fingerprint
from .sections import SECTION_FIELDS
from .utils import get_corner_line_from_rect, num_side_pnt_changed


def _empty_section(source, shapes, packed):
    image = source.get("img_ctrl_data")
    if not image or image.get("current_img") is None:
        raise ValueError("Every section needs an image before creating a blank copy.")
    pixels = image["current_img"]
    meta = dict(image.get("source_metadata") or {})
    provenance = dict(source.get("histology_provenance") or {})
    reference = provenance.get("reference")
    if packed and reference:
        provenance["reference"] = dict(reference, absolute_path=None, relative_path=None)
    else:
        # An embedded raster may be the only surviving source.
        provenance["reference"] = None
    if meta.get("display_name"):
        meta["display_name"] = PureWindowsPath(str(meta["display_name"])).name
    image = dict(image, source_metadata=meta, processing_img=None)

    ctrl = source["atlas_control"]
    plane = ctrl["atlas_display"]
    page = ctrl[plane + "_index"]
    tilt = ctrl["slice_rotation"][("coronal", "sagittal", "horizontal").index(plane)]
    settings = dict(
        source["setting_data"],
        a2h_transferred=False,
        h2a_transferred=False,
        small_atlas_rect=None,
        small_histo_rect=None,
        tri_simplices=None,
        triangulation_topology_point_count=None,
    )
    for side, (height, width) in (("atlas", shapes[plane]), ("histo", pixels.shape[:2])):
        rect = (0, 0, int(width), int(height))
        corners, lines = get_corner_line_from_rect(rect)
        frame = num_side_pnt_changed(2, corners, lines)
        settings.update(
            {
                side + "_rect": rect,
                side + "_corner_points": corners,
                side + "_side_lines": lines,
                side + "_tri_inside_data": [],
                side + "_tri_onside_data": frame,
                side + "_tri_data": list(frame),
            }
        )
    fingerprint = registration_fingerprint(
        [],
        [],
        settings["atlas_tri_onside_data"],
        settings["histo_tri_onside_data"],
        plane,
        page,
        tilt,
        pixels.shape,
        simplices=None,
        source=meta.get("source_selection"),
    )
    review = RegistrationReview()
    state = dict(
        source,
        img_path=None,
        img_ctrl_data=image,
        histology_provenance=provenance,
        setting_data=settings,
        np_onside=2,
        processing_img=None,
        overlay_img=None,
        working_img_data=default_working_img_data(),
        working_atlas_data=default_working_atlas_data(),
        layer_data=None,
        registration_review=review.to_dict(),
        mapping_review_state=None,
        atlas_mark_origin={},
        implant_outlines={},
    )
    summary = dict(
        plane=plane, page=page, pairs=0, review=review.state(fingerprint), registration=fingerprint
    )
    return state, summary


def blank_portable_copy(payload):
    """Keep the ordered sections and atlas poses, opening the first section.

    The caller has already verified all source fingerprints through the normal
    portable save path. The matching volume atlas stays beside the new file.
    """
    atlas = payload.get("atlas_provenance") or {}
    reference = atlas.get("reference")
    if payload.get("current_atlas") != "volume" or not reference:
        raise ValueError("Load a volume atlas before creating a blank copy.")
    index = payload["sections"]
    order = index["order"]
    if not order:
        raise ValueError("Load a section before creating a blank copy.")
    dv, ml, ap = atlas["driftlessmap_shape_vox"]
    shapes = {"coronal": (dv, ml), "sagittal": (dv, ap), "horizontal": (ml, ap)}
    folder = atlas["identifier"]
    ref = dict(reference, absolute_path=None, relative_path=folder)
    sources = payload.get("portable_sources") or {}
    packed = dict(sources.get("sections") or {})
    current = payload["section_id"]
    if sources.get("histology") is not None:
        packed[current] = sources["histology"]
    states = {entry["section_id"]: entry["state"] for entry in index["stored"]}
    states[current] = {k: payload[k] for k in SECTION_FIELDS}
    result = dict(
        payload,
        atlas_path=folder,
        atlas_provenance=dict(atlas, reference=ref),
        object_data=None,
        mapping_records=[],
        implants=[],
        probe_plans=[],
        implant_plans=[],
        craniotomies=[],
        surgery_settings={},
        processing_slice=None,
        tool_data=dict(payload["tool_data"], triangulation_visible=False),
        interface_state={"interface": "v2", "step": "register", "view": "compare"},
    )
    stored = []
    for sid in order:
        state, summary = _empty_section(states[sid], shapes, sid in packed)
        if sid == order[0]:
            result.update(state)
            result["active_registration"] = summary["registration"]
        else:
            stored.append(
                dict(section_id=sid, name=index["names"][sid], state=state, summary=summary)
            )
    result["sections"] = dict(index, active_section_id=order[0], stored=stored)
    active_source = packed.pop(order[0], None)
    result["portable_sources"] = dict(histology=active_source, sections=packed)
    result["portable"] = True
    return result
