"""Search across everything a user can open: files, runs, keyframes, look-alike groups and detected objects.

Each word of the query must match somewhere (file name, notes, tag, class name, project name...), so
"plane krasnodar" finds planes in files called krasnodar_*. Matching is case-insensitive and on parts of
words, which suits file names and class names better than stemmed full-text search.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime, time

import uuid

from django.db.models import Count, Exists, Max, OuterRef, Q
from django.utils import timezone

from .access import projects_for
from .models import clean_tag_name

LIMIT = 50


@dataclass
class SearchQuery:
    q: str = ""
    project: str = ""
    tag: str = ""
    cls: str = ""
    min_conf: float | None = None
    kind: str = ""              # image | video
    since: date | None = None
    until: date | None = None

    @property
    def terms(self) -> list[str]:
        return [t for t in self.q.split() if t][:8]

    @property
    def empty(self) -> bool:
        return not (self.terms or self.tag or self.cls or self.min_conf is not None or self.kind
                    or self.since or self.until or self.project)

    @classmethod
    def from_params(cls, get) -> "SearchQuery":
        def as_date(v):
            try:
                return date.fromisoformat(v) if v else None
            except ValueError:
                return None

        try:
            mc = float(get.get("min_conf")) if get.get("min_conf") not in (None, "") else None
            mc = min(max(round(mc, 2), 0.0), 1.0) if mc is not None else None
        except ValueError:
            mc = None
        kind = get.get("kind", "")
        return cls(q=get.get("q", "").strip()[:200], project=get.get("project", ""),
                   tag=clean_tag_name(get.get("tag", "")), cls=get.get("cls", "").strip()[:100],
                   min_conf=mc, kind=kind if kind in ("image", "video") else "",
                   since=as_date(get.get("since")), until=as_date(get.get("until")))


@dataclass
class Section:
    key: str
    title: str
    rows: list = field(default_factory=list)
    total: int = 0


def _terms_q(terms, fields, tag_path: str | None = None) -> Q:
    """Every term must match one of the fields (or a tag name)."""
    q = Q()
    for t in terms:
        any_q = Q()
        for f in fields:
            any_q |= Q(**{f"{f}__icontains": t})
        if tag_path is not None:
            any_q |= Q(**{f"{tag_path}tags__name__icontains": t})
        q &= any_q
    return q


def _dates(qs, field_name: str, s: SearchQuery):
    tz = timezone.get_current_timezone()
    if s.since:
        qs = qs.filter(**{f"{field_name}__gte": datetime.combine(s.since, time.min, tz)})
    if s.until:
        qs = qs.filter(**{f"{field_name}__lte": datetime.combine(s.until, time.max, tz)})
    return qs


def _ids(qs):
    """Distinct ids, so joins through tags don't repeat rows."""
    return qs.values("pk").distinct()


def search(user, s: SearchQuery) -> list[Section]:
    from assets.models import MediaAsset
    from jobs.models import CropGroup, Detection, Job, Keyframe

    projects = projects_for(user)
    if s.project:
        try:
            projects = projects.filter(pk=uuid.UUID(s.project))
        except ValueError:  # not a project id
            projects = projects.none()
    sections = []

    # ---- files
    assets = MediaAsset.objects.filter(project__in=projects)
    assets = assets.filter(_terms_q(s.terms, ["original_name", "notes", "project__name", "mime"], ""))
    if s.tag:
        assets = assets.filter(tags__name__iexact=s.tag)
    if s.kind:
        assets = assets.filter(kind=s.kind)
    if s.cls or s.min_conf is not None:
        det = Detection.objects.all()
        if s.cls:
            det = det.filter(class_name__iexact=s.cls)
        if s.min_conf is not None:
            det = det.filter(conf__gte=s.min_conf)
        assets = assets.filter(Exists(det.filter(job__asset=OuterRef("pk"))))
    assets = _dates(assets, "uploaded_at", s)
    assets = (MediaAsset.objects.filter(pk__in=_ids(assets)).select_related("project")
              .prefetch_related("tags").order_by("-uploaded_at"))
    sec = Section("files", "Files", total=assets.count())
    sec.rows = list(assets[:LIMIT])
    sections.append(sec)

    # ---- runs (the user's notes and tags on them; also by file, model and type)
    runs = Job.objects.filter(project__in=projects).exclude(type=Job.FETCH)
    type_terms = {label.lower(): key for key, label in Job.TYPES}
    run_q = Q()
    for t in s.terms:
        tq = (Q(notes__icontains=t) | Q(asset__original_name__icontains=t) | Q(project__name__icontains=t)
              | Q(model_snapshot__name__icontains=t) | Q(tags__name__icontains=t)
              | Q(asset__tags__name__icontains=t))
        for label, key in type_terms.items():
            if t.lower() in label:
                tq |= Q(type=key)
        run_q &= tq
    runs = runs.filter(run_q)
    if s.tag:
        runs = runs.filter(Q(tags__name__iexact=s.tag) | Q(asset__tags__name__iexact=s.tag))
    if s.kind:
        runs = runs.filter(asset__kind=s.kind)
    if s.cls:
        runs = runs.filter(Exists(Detection.objects.filter(job=OuterRef("pk"), class_name__iexact=s.cls)))
    runs = _dates(runs, "created_at", s)
    runs = (Job.objects.filter(pk__in=_ids(runs)).select_related("project", "asset")
            .prefetch_related("tags").order_by("-created_at"))
    sec = Section("runs", "Analysis runs", total=runs.count())
    sec.rows = list(runs[:LIMIT])
    sections.append(sec)

    # ---- detected objects, summed per run and class
    dets = Detection.objects.filter(job__project__in=projects)
    obj_q = Q()
    for t in s.terms:
        obj_q &= (Q(class_name__icontains=t) | Q(job__asset__original_name__icontains=t)
                  | Q(job__project__name__icontains=t)
                  | Q(pk__in=Detection.objects.filter(tags__name__icontains=t).values("pk"))
                  | Q(job__in=Job.objects.filter(tags__name__icontains=t).values("pk")))
    dets = dets.filter(obj_q)
    if s.tag:
        dets = dets.filter(Q(pk__in=Detection.objects.filter(tags__name__iexact=s.tag).values("pk"))
                           | Q(job__in=Job.objects.filter(Q(tags__name__iexact=s.tag)
                                                          | Q(asset__tags__name__iexact=s.tag)).values("pk")))
    if s.cls:
        dets = dets.filter(class_name__iexact=s.cls)
    if s.min_conf is not None:
        dets = dets.filter(conf__gte=s.min_conf)
    if s.kind:
        dets = dets.filter(job__asset__kind=s.kind)
    dets = _dates(dets, "job__created_at", s)
    if s.terms or s.tag or s.cls or s.min_conf is not None:  # never list every detection of every run
        groups = (dets.values("job", "class_name").annotate(n=Count("id"), best=Max("conf")).order_by("-n"))
        rows = list(groups[:LIMIT + 1])
        jobs = {j.pk: j for j in Job.objects.filter(pk__in=[r["job"] for r in rows]).select_related("asset", "project")}
        sec = Section("objects", "Detected objects", total=groups.count())
        sec.rows = [{**r, "job": jobs.get(r["job"])} for r in rows[:LIMIT]]
        tagged = Detection.objects.filter(pk__in=dets.filter(tags__isnull=False).values("pk"))
        from vision.cropbox import crop_rel

        sec.tagged = list(tagged.select_related("job__asset").prefetch_related("tags").order_by("-conf")[:LIMIT])
        for d in sec.tagged:
            d.crop = crop_rel(d.pk)
    else:
        sec = Section("objects", "Detected objects")
        sec.tagged = []
    sections.append(sec)

    # ---- keyframes
    kfs = Keyframe.objects.filter(job__project__in=projects)
    kf_q = Q()
    for t in s.terms:
        kf_q &= (Q(notes__icontains=t) | Q(classes__icontains=t) | Q(job__asset__original_name__icontains=t)
                 | Q(tags__name__icontains=t))
    kfs = kfs.filter(kf_q)
    if s.tag:
        kfs = kfs.filter(tags__name__iexact=s.tag)
    if s.cls:
        kfs = kfs.filter(classes__contains=[s.cls])
    if s.kind == "image":
        kfs = kfs.none()
    kfs = _dates(kfs, "job__created_at", s)
    if s.terms or s.tag or s.cls:
        kfs = (Keyframe.objects.filter(pk__in=_ids(kfs)).select_related("job__asset", "job__project")
               .prefetch_related("tags").order_by("-job__created_at", "number"))
        sec = Section("keyframes", "Keyframes", total=kfs.count())
        sec.rows = list(kfs[:LIMIT])
    else:
        sec = Section("keyframes", "Keyframes")
    sections.append(sec)

    # ---- look-alike groups
    groups = CropGroup.objects.filter(job__project__in=projects)
    groups = groups.filter(_terms_q(s.terms, ["label", "notes", "class_name", "job__asset__original_name"], ""))
    if s.tag:
        groups = groups.filter(tags__name__iexact=s.tag)
    if s.cls:
        groups = groups.filter(class_name__iexact=s.cls)
    if s.kind == "image":
        groups = groups.none()
    groups = _dates(groups, "job__created_at", s)
    if s.terms or s.tag or s.cls:
        groups = (CropGroup.objects.filter(pk__in=_ids(groups)).select_related("job__asset", "cover")
                  .prefetch_related("tags").order_by("-size"))
        sec = Section("groups", "Look-alike groups", total=groups.count())
        sec.rows = list(groups[:LIMIT])
    else:
        sec = Section("groups", "Look-alike groups")
    sections.append(sec)
    return sections
