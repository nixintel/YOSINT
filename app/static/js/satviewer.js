// Zoomable viewer for satellite / large-image results: the image with detection outlines (SVG, in the
// original image's pixel coordinates) on top. Wheel zooms around the pointer, drag pans, click an
// outline for details, "Show" links in the table zoom to one detection.
(function () {
  var root = document.querySelector("[data-sat-viewer]");
  if (!root) return;
  var W = parseFloat(root.dataset.w), H = parseFloat(root.dataset.h);
  var frame = root.querySelector("[data-frame]"), stage = root.querySelector("[data-stage]");
  var svg = root.querySelector("[data-svg]"), info = root.querySelector("[data-info]");
  var legend = root.querySelector("[data-legend]");
  var dataEl = document.getElementById("sat-overlay");
  var dets = dataEl ? JSON.parse(dataEl.textContent) : [];
  // same colours as the annotated image (Ultralytics palette, by class id)
  var PALETTE = ["#FF3838", "#FF9D97", "#FF701F", "#FFB21D", "#CFD231", "#48F90A", "#92CC17", "#3DDB86",
    "#1A9334", "#00D4BB", "#2C99A8", "#00C2FF", "#344593", "#6473FF", "#0018EC", "#8438FF", "#520085",
    "#CB38FF", "#FF95C8", "#FF37C7"];
  var NS = "http://www.w3.org/2000/svg";

  stage.style.width = W + "px";
  stage.style.height = H + "px";

  var scale = 1, tx = 0, ty = 0, minScale = 0.01, maxScale = 8;
  function apply() { stage.style.transform = "translate(" + tx + "px," + ty + "px) scale(" + scale + ")"; }
  function fit() {
    var fw = frame.clientWidth, fh = frame.clientHeight;
    scale = Math.min(fw / W, fh / H);
    minScale = scale / 2;
    tx = (fw - W * scale) / 2; ty = (fh - H * scale) / 2;
    apply();
  }
  function zoomAt(f, cx, cy) {
    var ns = Math.min(maxScale, Math.max(minScale, scale * f));
    tx = cx - (cx - tx) * ns / scale; ty = cy - (cy - ty) * ns / scale; scale = ns;
    apply();
  }

  // outlines
  var byId = {}, classes = {};
  dets.forEach(function (d) {
    if (!d.poly) return;
    var p = document.createElementNS(NS, "polygon");
    p.setAttribute("points", d.poly.map(function (q) { return q[0] + "," + q[1]; }).join(" "));
    p.setAttribute("stroke", PALETTE[d.c % PALETTE.length]);
    p.dataset.id = d.id; p.dataset.cls = d.n;
    svg.appendChild(p);
    byId[d.id] = { d: d, el: p };
    classes[d.n] = classes[d.n] || { id: d.c, n: 0, on: true };
    classes[d.n].n += 1;
  });

  Object.keys(classes).sort(function (a, b) { return classes[b].n - classes[a].n; }).forEach(function (name) {
    var c = classes[name];
    var l = document.createElement("label");
    l.className = "sat-chip";
    l.innerHTML = '<input type="checkbox" checked> <span class="swatch"></span> ';
    l.querySelector(".swatch").style.background = PALETTE[c.id % PALETTE.length];
    l.appendChild(document.createTextNode(name + " · " + c.n));
    l.querySelector("input").addEventListener("change", function (e) {
      c.on = e.target.checked;
      svg.querySelectorAll("polygon").forEach(function (p) { if (p.dataset.cls === name) p.style.display = c.on ? "" : "none"; });
    });
    legend.appendChild(l);
  });

  function fmt(v, n) { return v === null || v === undefined ? null : Number(v).toFixed(n); }
  var selected = null;
  function select(id, centre) {
    if (selected) selected.el.classList.remove("sel");
    selected = byId[id] || null;
    if (!selected) { info.hidden = true; return; }
    selected.el.classList.add("sel");
    var d = selected.d;
    var size = d.l !== null && d.l !== undefined ? fmt(d.l, 1) + " × " + fmt(d.w, 1) + " m" : null;
    info.textContent = "";
    var t = document.createElement("strong"); t.textContent = d.n + " " + fmt(d.p, 2); info.appendChild(t);
    if (size) info.appendChild(document.createTextNode(" · " + size));
    info.appendChild(document.createTextNode(" · #" + d.id));
    info.hidden = false;
    document.querySelectorAll("[data-row]").forEach(function (r) { r.classList.toggle("sel", r.dataset.row === String(id)); });
    if (centre) {
      var xs = d.poly.map(function (q) { return q[0]; }), ys = d.poly.map(function (q) { return q[1]; });
      var bw = Math.max.apply(null, xs) - Math.min.apply(null, xs), bh = Math.max.apply(null, ys) - Math.min.apply(null, ys);
      var cx = (Math.max.apply(null, xs) + Math.min.apply(null, xs)) / 2, cy = (Math.max.apply(null, ys) + Math.min.apply(null, ys)) / 2;
      scale = Math.min(maxScale, Math.max(minScale, Math.min(frame.clientWidth / (bw * 6 || 1), frame.clientHeight / (bh * 6 || 1))));
      tx = frame.clientWidth / 2 - cx * scale; ty = frame.clientHeight / 2 - cy * scale;
      apply();
    }
  }

  // pan & zoom
  var drag = null, moved = false;
  frame.addEventListener("wheel", function (e) {
    e.preventDefault();
    var r = frame.getBoundingClientRect();
    zoomAt(e.deltaY < 0 ? 1.25 : 0.8, e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  frame.addEventListener("pointerdown", function (e) {
    drag = { x: e.clientX, y: e.clientY, tx: tx, ty: ty }; moved = false;
    frame.setPointerCapture(e.pointerId);
  });
  frame.addEventListener("pointermove", function (e) {
    if (!drag) return;
    var dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
    tx = drag.tx + dx; ty = drag.ty + dy; apply();
  });
  frame.addEventListener("pointerup", function (e) {
    var wasDrag = moved; drag = null;
    if (wasDrag) return;
    var hit = document.elementsFromPoint(e.clientX, e.clientY).find(function (el) { return el.tagName === "polygon"; });
    select(hit ? hit.dataset.id : null, false);
  });
  frame.addEventListener("keydown", function (e) {
    var cx = frame.clientWidth / 2, cy = frame.clientHeight / 2;
    if (e.key === "+" || e.key === "=") zoomAt(1.25, cx, cy);
    else if (e.key === "-") zoomAt(0.8, cx, cy);
    else if (e.key === "0") fit();
  });
  root.querySelectorAll("[data-zoom]").forEach(function (b) {
    b.addEventListener("click", function () {
      var cx = frame.clientWidth / 2, cy = frame.clientHeight / 2;
      if (b.dataset.zoom === "in") zoomAt(1.5, cx, cy);
      else if (b.dataset.zoom === "out") zoomAt(1 / 1.5, cx, cy);
      else fit();
    });
  });
  root.querySelector("[data-outlines]").addEventListener("change", function (e) { svg.style.display = e.target.checked ? "" : "none"; });
  document.querySelectorAll("[data-zoom-to]").forEach(function (a) {
    a.addEventListener("click", function (e) {
      e.preventDefault();
      select(a.dataset.zoomTo, true);
      root.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  window.addEventListener("resize", fit);
  fit();
})();
