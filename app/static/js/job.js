// Poll a running job and reload the page when it finishes.
(function () {
  var el = document.getElementById("job-live");
  if (!el) return;
  var url = el.dataset.url;
  var bar = el.querySelector(".progress > div");
  var msg = el.querySelector("[data-msg]");
  var pct = el.querySelector("[data-pct]");
  function tick() {
    fetch(url, { credentials: "same-origin" })
      .then(function (r) { return r.json(); })
      .then(function (j) {
        var p = Math.round((j.progress || 0) * 100);
        bar.style.width = p + "%";
        pct.textContent = p + "%";
        msg.textContent = j.message || j.status;
        if (["done", "failed", "cancelled"].indexOf(j.status) !== -1) { location.reload(); return; }
        setTimeout(tick, 1500);
      })
      .catch(function () { setTimeout(tick, 4000); });
  }
  tick();
})();

// Click a detection row's time to seek the result video.
document.querySelectorAll("[data-seek]").forEach(function (a) {
  a.addEventListener("click", function (e) {
    e.preventDefault();
    var v = document.getElementById("result-video");
    if (!v) return;
    v.currentTime = parseFloat(a.dataset.seek);
    v.pause();
    v.scrollIntoView({ behavior: "smooth", block: "center" });
  });
});
