"""Tags and notes on things inside a project: files, runs, keyframes, look-alike groups and detected objects.

Every function takes the project first and only ever touches objects that belong to it, so a request can't tag
(or read) something from another project by guessing ids.
"""

from __future__ import annotations

import uuid

from django.db import transaction
from django.db.models import Count, Q

from .models import Project, Tag, clean_tag_name

MAX_PER_CALL = 1000  # objects per tagging request


def _kinds():
    from assets.models import MediaAsset
    from cameras.models import CameraEvent
    from jobs.models import CropGroup, Detection, Job, Keyframe

    # kind -> (model, path to the project, id type, has notes)
    return {
        "asset": (MediaAsset, "project", uuid.UUID, True),
        "job": (Job, "project", uuid.UUID, True),
        "keyframe": (Keyframe, "job__project", int, True),
        "group": (CropGroup, "job__project", int, True),
        "detection": (Detection, "job__project", int, False),
        "event": (CameraEvent, "project", uuid.UUID, True),
    }


KINDS = ("asset", "job", "keyframe", "group", "detection", "event")


class TagError(ValueError):
    pass


def _parse_ids(kind: str, ids) -> list:
    _, _, typ, _ = _kinds()[kind]
    out = []
    for v in ids:
        try:
            out.append(typ(str(v)))
        except (TypeError, ValueError):
            raise TagError(f"Not a valid {kind} id: {v!r}")
    return out


def objects_for(project: Project, kind: str, ids):
    if kind not in KINDS:
        raise TagError(f"Unknown kind {kind!r}. Use one of: {', '.join(KINDS)}.")
    model, path, _, _ = _kinds()[kind]
    ids = _parse_ids(kind, ids)
    if len(ids) > MAX_PER_CALL:
        raise TagError(f"At most {MAX_PER_CALL} items at a time.")
    return model.objects.filter(**{path: project, "pk__in": ids})


def get_or_create_tags(project: Project, names) -> list[Tag]:
    out, seen = [], set()
    for raw in names:
        name = clean_tag_name(raw)
        if not name or name.lower() in seen:
            continue
        seen.add(name.lower())
        tag = Tag.objects.filter(project=project, name__iexact=name).first()
        if tag is None:
            tag = Tag.objects.create(project=project, name=name)
        out.append(tag)
    return out


def split_names(value) -> list[str]:
    """'a, b' or ['a', 'b, c'] -> ['a', 'b', 'c'] (commas separate tags)."""
    if isinstance(value, str):
        value = [value]
    return [n for v in value or [] for n in (clean_tag_name(p) for p in str(v).split(",")) if n]


@transaction.atomic
def apply_tags(project: Project, kind: str, ids, add=(), remove=()) -> dict:
    """Add and/or remove tags on several objects. Returns {object id: [tag names]} for the objects found."""
    objs = list(objects_for(project, kind, ids))
    add_tags = get_or_create_tags(project, split_names(add))
    rm_names = {n.lower() for n in split_names(remove)}
    rm_tags = [t for t in project.tags.all() if t.name.lower() in rm_names]
    model = _kinds()[kind][0]
    through = model.tags.through
    fk = model._meta.model_name + "_id"
    if add_tags and objs:
        through.objects.bulk_create([through(**{fk: o.pk, "tag_id": t.pk}) for o in objs for t in add_tags],
                                    ignore_conflicts=True)
    if rm_tags and objs:
        through.objects.filter(**{f"{fk}__in": [o.pk for o in objs]}, tag__in=rm_tags).delete()
    return tags_of(kind, objs)


def tags_of(kind: str, objs) -> dict:
    model = _kinds()[kind][0]
    through = model.tags.through
    fk = model._meta.model_name + "_id"
    out = {str(o.pk): [] for o in objs}
    for oid, name in (through.objects.filter(**{f"{fk}__in": [o.pk for o in objs]})
                      .order_by("tag__name").values_list(fk, "tag__name")):
        out[str(oid)].append(name)
    return out


def set_notes(project: Project, kind: str, obj_id, notes: str) -> None:
    if kind not in KINDS or not _kinds()[kind][3]:
        raise TagError(f"{kind} has no notes.")
    n = objects_for(project, kind, [obj_id]).update(notes=str(notes)[:20000])
    if not n:
        raise TagError("Not found in this project.")


def tag_counts(project: Project) -> list[dict]:
    """Every tag of the project with how often it is used, per kind."""
    qs = project.tags.annotate(
        n_assets=Count("assets", distinct=True), n_jobs=Count("jobs", distinct=True),
        n_keyframes=Count("keyframes", distinct=True), n_groups=Count("crop_groups", distinct=True),
        n_detections=Count("detections", distinct=True), n_events=Count("camera_events", distinct=True))
    return [{"id": t.pk, "name": t.name, "assets": t.n_assets, "jobs": t.n_jobs, "keyframes": t.n_keyframes,
             "groups": t.n_groups, "detections": t.n_detections, "alerts": t.n_events,
             "total": t.n_assets + t.n_jobs + t.n_keyframes + t.n_groups + t.n_detections + t.n_events} for t in qs]


def rename_tag(project: Project, tag_id: int, new_name: str) -> Tag:
    """Rename a tag; if the new name already exists, the two tags are merged."""
    tag = project.tags.filter(pk=tag_id).first()
    if tag is None:
        raise TagError("Tag not found.")
    name = clean_tag_name(new_name)
    if not name:
        raise TagError("A tag needs a name.")
    other = project.tags.filter(name__iexact=name).exclude(pk=tag.pk).first()
    if other is None:
        tag.name = name
        tag.save(update_fields=["name"])
        return tag
    with transaction.atomic():  # merge into the existing tag
        for kind in KINDS:
            model = _kinds()[kind][0]
            through = model.tags.through
            fk = model._meta.model_name + "_id"
            ids = list(through.objects.filter(tag=tag).values_list(fk, flat=True))
            through.objects.bulk_create([through(**{fk: i, "tag_id": other.pk}) for i in ids], ignore_conflicts=True)
        tag.delete()
    return other


def tag_filter(field_prefix: str, name: str) -> Q:
    """Q for 'has the tag called name' (case-insensitive)."""
    return Q(**{f"{field_prefix}tags__name__iexact": clean_tag_name(name)})
