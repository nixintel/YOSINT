// Live status for lists of runs (project page, asset page, batch page). Rows marked
// [data-job="<id>"][data-active] are polled until they finish; their [data-job-badge] and
// [data-job-result] cells are updated in place. Inside [data-reload-when-done] the page reloads
// once a run finishes instead (so pictures and totals appear).
(function () {
  var LABELS = { queued: "Queued", running: "Running", cancelling: "Cancelling", done: "Done", failed: "Failed",
                 cancelled: "Cancelled" };
  var ACTIVE = { queued: 1, running: 1, cancelling: 1 };
  var reloadRoot = document.querySelector("[data-reload-when-done]");

  function summary(type, r) {
    r = r || {};
    if (type === "keyframes") return (r.n_keyframes || 0) + " keyframes" + (r.n_groups ? " · " + r.n_groups + " groups" : "");
    if (type === "panorama") return r.width ? r.width + " × " + r.height + " px · " + r.n_frames_used + " frames" : "";
    if (type === "fetch") return r.name || "";
    if (type === "export") return r.size_bytes ? (r.size_bytes / 1048576).toFixed(1) + " MB" : "";
    return (r.total_detections || 0) + " detections" + (r.n_keyframes ? " · " + r.n_keyframes + " keyframes" : "");
  }

  function rows() { return Array.prototype.slice.call(document.querySelectorAll("[data-job][data-active]")); }

  function poll() {
    var pending = rows();
    if (!pending.length) return;
    var ids = {};
    pending.forEach(function (row) { (ids[row.dataset.job] = ids[row.dataset.job] || []).push(row); });
    var finished = false;
    Promise.all(Object.keys(ids).map(function (id) {
      return fetch("/api/jobs/" + id, { credentials: "same-origin" })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (job) {
          if (!job) return;
          ids[id].forEach(function (row) {
            var badge = row.querySelector("[data-job-badge]");
            if (badge) {
              badge.className = "badge st-" + job.status;
              badge.textContent = LABELS[job.status] || job.status;
            }
            var pct = row.querySelector("[data-job-pct]");
            if (pct) pct.textContent = ACTIVE[job.status] ? Math.round(job.progress * 100) + "%" + (job.message ? " · " + job.message : "") : "";
            if (!ACTIVE[job.status]) {
              row.removeAttribute("data-active");
              finished = true;
              var res = row.querySelector("[data-job-result]");
              if (res) res.textContent = job.status === "done" ? summary(job.type, job.result) : (job.message || "");
            }
          });
        })
        .catch(function () {});
    })).then(function () {
      if (finished && reloadRoot) { location.reload(); return; }
      if (rows().length) setTimeout(poll, 3000);
    });
  }
  if (rows().length) setTimeout(poll, 2000);
})();
