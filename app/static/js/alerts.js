// Nav-bar badge for camera alerts nobody has marked as seen. Polls every 10 s while the tab is visible.
// When the count goes up: a short beep and, if the user allowed it, a desktop notification.
// The first click on the badge asks for notification permission.
(function () {
  var link = document.querySelector("[data-nav-alerts]");
  if (!link) return;
  var countEl = link.querySelector("[data-nav-alerts-count]");
  var KEY = "yosint.alerts.lastCount";
  var last = parseInt(sessionStorage.getItem(KEY) || "-1", 10);
  var title = document.title;

  function beep() {
    try {
      var Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      var ctx = new Ctx(), o = ctx.createOscillator(), g = ctx.createGain();
      o.frequency.value = 880;
      g.gain.setValueAtTime(0.15, ctx.currentTime);
      g.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.4);
      o.connect(g); g.connect(ctx.destination);
      o.start(); o.stop(ctx.currentTime + 0.4);
    } catch (e) { /* browsers block audio until the user has interacted with the page */ }
  }

  function notify(ev, n) {
    if (!("Notification" in window) || Notification.permission !== "granted" || !ev) return;
    var note = new Notification("YOSINT: " + ev.class_names.join(", ") + " on " + ev.camera_name,
                                { body: n + " new alert" + (n === 1 ? "" : "s"), icon: ev.annotated_url, tag: "yosint-alerts" });
    note.onclick = function () { window.focus(); location.href = "/cameras/alert/" + ev.id + "/"; };
  }

  function show(n, latest) {
    link.hidden = n < 1;
    countEl.textContent = n > 99 ? "99+" : String(n);
    document.title = n > 0 ? "(" + n + ") " + title : title;
    if (last >= 0 && n > last) { beep(); notify(latest[0], n - last); }
    last = n;
    sessionStorage.setItem(KEY, String(n));
  }

  function poll() {
    if (document.hidden) { setTimeout(poll, 10000); return; }
    fetch(link.dataset.api, { credentials: "same-origin" })
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (j) { if (j) show(j.count, j.latest || []); })
      .catch(function () {})
      .then(function () { setTimeout(poll, 10000); });
  }

  link.addEventListener("click", function () {
    if ("Notification" in window && Notification.permission === "default") Notification.requestPermission();
  });
  poll();
})();
