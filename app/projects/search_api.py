from datetime import date

from ninja import Query, Router, Schema

from .search import SearchQuery, search

router = Router()


class SearchIn(Schema):
    q: str = ""
    project: str = ""
    tag: str = ""
    cls: str = ""
    min_conf: float | None = None
    kind: str = ""
    since: date | None = None
    until: date | None = None


@router.get("", summary="Search files, runs, keyframes, look-alike groups and detected objects")
def search_api(request, filters: Query[SearchIn]):
    s = SearchQuery.from_params({k: ("" if v is None else str(v)) for k, v in filters.dict().items()})
    if s.empty:
        return {"sections": {}}
    out = {}
    for sec in search(request.user, s):
        if sec.key == "files":
            rows = [{"id": str(a.pk), "project_id": str(a.project_id), "name": a.original_name, "kind": a.kind,
                     "sha256": a.sha256, "tags": [t.name for t in a.tags.all()], "notes": a.notes} for a in sec.rows]
        elif sec.key == "runs":
            rows = [{"id": str(j.pk), "type": j.type, "status": j.status, "asset_id": str(j.asset_id) if j.asset_id
                     else None, "created_at": j.created_at, "tags": [t.name for t in j.tags.all()], "notes": j.notes}
                    for j in sec.rows]
        elif sec.key == "objects":
            rows = [{"job_id": str(r["job"].pk), "class_name": r["class_name"], "count": r["n"], "best_conf": r["best"]}
                    for r in sec.rows if r.get("job")]
        elif sec.key == "keyframes":
            rows = [{"id": k.pk, "job_id": str(k.job_id), "number": k.number, "t_s": k.t_s, "classes": k.classes,
                     "tags": [t.name for t in k.tags.all()], "notes": k.notes} for k in sec.rows]
        else:
            rows = [{"id": g.pk, "job_id": str(g.job_id), "number": g.number, "class_name": g.class_name,
                     "size": g.size, "tags": [t.name for t in g.tags.all()], "notes": g.notes} for g in sec.rows]
        out[sec.key] = {"total": sec.total, "rows": rows}
    return {"sections": out}
