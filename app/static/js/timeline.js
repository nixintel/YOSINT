// Video timeline: swimlanes of tracked objects + objects-per-second chart + objects table.
// Data comes from <script id="timeline-data" type="application/json">. Synced to #result-video.
(function () {
  var root = document.getElementById("timeline");
  var dataEl = document.getElementById("timeline-data");
  if (!root || !dataEl) return;
  var data = JSON.parse(dataEl.textContent);
  var video = document.getElementById("result-video");
  var SVGNS = "http://www.w3.org/2000/svg";

  // Categorical slots (dark mode), validated against the panel surface; fixed order, never cycled.
  var SLOTS = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"];
  var OTHER = "#8b919a";
  var LABEL_W = 132, ROW_H = 10, BAR_H = 8, LANE_PAD = 6, AXIS_H = 26, MAX_ROWS = 30, MIN_LANE_H = 34;
  var KF_H = 22;
  function laneHeight(rows) { return Math.max(MIN_LANE_H, rows * ROW_H + 2 * LANE_PAD); }

  var duration = Math.max(data.duration || 0, 0.001);
  var classes = data.classes.slice(); // ranked by detections (fixed for this job)
  var overflow = classes.length > SLOTS.length;
  var named = overflow ? classes.slice(0, SLOTS.length - 1) : classes;
  var colorOf = {};
  classes.forEach(function (c, i) { colorOf[c] = i < named.length ? SLOTS[i] : OTHER; });
  var hidden = {};

  var legendEl = root.querySelector("[data-legend]");
  var laneBox = root.querySelector("[data-lanes]");
  var chartBox = root.querySelector("[data-chart]");
  var tableBody = root.querySelector("[data-table] tbody");
  var tip = root.querySelector("[data-tip]");

  function el(name, attrs, parent) {
    var n = document.createElementNS(SVGNS, name);
    for (var k in attrs) n.setAttribute(k, attrs[k]);
    if (parent) parent.appendChild(n);
    return n;
  }
  function fmt(t) {
    t = Math.max(0, t);
    var m = Math.floor(t / 60), s = t - m * 60;
    return m + ":" + (s < 10 ? "0" : "") + s.toFixed(s % 1 ? 1 : 0);
  }
  function esc(s) { var d = document.createElement("div"); d.textContent = s; return d.innerHTML; }
  function seek(t) {
    if (!video) return;
    video.currentTime = Math.max(0, t);
    video.pause();
  }
  function tickStep(width) {
    var steps = [0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 1800];
    var maxTicks = Math.max(2, Math.floor(width / 70));
    for (var i = 0; i < steps.length; i++) if (duration / steps[i] <= maxTicks) return steps[i];
    return steps[steps.length - 1];
  }
  function showTip(html, evt) {
    tip.innerHTML = html;
    tip.hidden = false;
    var r = root.getBoundingClientRect();
    var x = evt.clientX - r.left + 14, y = evt.clientY - r.top + 14;
    if (x + tip.offsetWidth > r.width) x = evt.clientX - r.left - tip.offsetWidth - 14;
    tip.style.left = x + "px";
    tip.style.top = y + "px";
  }
  function hideTip() { tip.hidden = true; }

  // ---- legend (doubles as the class filter) -------------------------------------------------
  function legendEntries() {
    var entries = named.map(function (c) { return { name: c, color: colorOf[c], classes: [c] }; });
    if (overflow) entries.push({ name: "Other (" + (classes.length - named.length) + ")", color: OTHER,
                                 classes: classes.slice(named.length) });
    return entries;
  }
  function drawLegend() {
    legendEl.innerHTML = "";
    legendEntries().forEach(function (e) {
      var off = e.classes.every(function (c) { return hidden[c]; });
      var b = document.createElement("button");
      b.type = "button";
      b.className = "tl-key" + (off ? " off" : "");
      b.setAttribute("aria-pressed", off ? "false" : "true");
      b.title = off ? "Show " + e.name : "Hide " + e.name;
      b.innerHTML = '<span class="sw" style="background:' + e.color + '"></span>' + esc(e.name);
      b.addEventListener("click", function () {
        e.classes.forEach(function (c) { hidden[c] = !off; });
        render();
      });
      legendEl.appendChild(b);
    });
  }

  // ---- swimlanes ----------------------------------------------------------------------------
  var playheads = [];
  function drawLanes(width) {
    laneBox.innerHTML = "";
    var plotW = width - LABEL_W - 8;
    var x = function (t) { return LABEL_W + (t / duration) * plotW; };
    var lanes = classes.filter(function (c) { return !hidden[c]; }).map(function (c) {
      var objs = data.objects.filter(function (o) { return o["class"] === c; })
        .sort(function (a, b) { return a.start - b.start; });
      var rowsEnd = [];
      objs.forEach(function (o) {
        var r = rowsEnd.findIndex(function (end) { return end < o.start; });
        if (r === -1) {
          if (rowsEnd.length < MAX_ROWS) { r = rowsEnd.length; rowsEnd.push(0); }
          else { r = rowsEnd.indexOf(Math.min.apply(null, rowsEnd)); }
        }
        rowsEnd[r] = o.end;
        o._row = r;
      });
      return { name: c, objs: objs, rows: Math.max(1, rowsEnd.length) };
    }).filter(function (l) { return l.objs.length; });

    if (!lanes.length) {
      laneBox.innerHTML = '<p class="muted small">No objects to show. Try a smaller minimum duration, or show hidden classes.</p>';
      return;
    }
    var kfs = data.keyframes || [];
    var kfH = kfs.length ? KF_H : 0;
    var height = AXIS_H + kfH + lanes.reduce(function (h, l) { return h + laneHeight(l.rows); }, 0);
    var svg = el("svg", { width: width, height: height, role: "img",
                          "aria-label": "Timeline of detected objects; the table below lists the same data" }, laneBox);

    var step = tickStep(plotW);
    var grid = el("g", { "class": "tl-grid" }, svg);
    for (var t = 0; t <= duration + 1e-6; t += step) {
      el("line", { x1: x(t), x2: x(t), y1: 0, y2: height - AXIS_H }, grid);
      var lbl = el("text", { x: x(t), y: height - 8, "text-anchor": "middle", "class": "tl-tick" }, svg);
      lbl.textContent = fmt(t);
    }

    var y = 0;
    lanes.forEach(function (lane, li) {
      var laneH = laneHeight(lane.rows);
      if (li) el("line", { x1: 0, x2: width, y1: y, y2: y, "class": "tl-sep" }, svg);
      var name = el("text", { x: 4, y: y + LANE_PAD + 9, "class": "tl-lane" }, svg);
      name.textContent = lane.name;
      var cnt = el("text", { x: 4, y: y + LANE_PAD + 22, "class": "tl-tick" }, svg);
      cnt.textContent = lane.objs.length + (data.tracked ? " object" + (lane.objs.length === 1 ? "" : "s") : "");
      var color = colorOf[lane.name];
      lane.objs.forEach(function (o) {
        var cy = y + LANE_PAD + o._row * ROW_H;
        var g = el("g", { "class": "tl-obj" }, svg);
        if (o.segments.length > 1) {
          el("line", { x1: x(o.start), x2: x(o.end), y1: cy + BAR_H / 2, y2: cy + BAR_H / 2,
                       stroke: color, "stroke-opacity": 0.45, "stroke-width": 1 }, g);
        }
        o.segments.forEach(function (s) {
          var w = Math.max(3, x(s[1]) - x(s[0]));
          el("rect", { x: x(s[0]), y: cy, width: w, height: BAR_H, rx: 2, fill: color }, g);
        });
        // Hit target: the full span, a little taller than the bar.
        var hit = el("rect", { x: x(o.start) - 2, y: cy - 1, width: Math.max(8, x(o.end) - x(o.start) + 4),
                               height: ROW_H, fill: "transparent", "class": "tl-hit" }, g);
        hit.addEventListener("mousemove", function (evt) {
          showTip((o.thumb ? '<img src="' + o.thumb + '" alt="">' : "") +
            "<strong>" + (data.tracked ? "#" + o.id + " " : "") + esc(o["class"]) + "</strong><br>" +
            fmt(o.start) + " – " + fmt(o.end) + " · visible " + o.duration.toFixed(1) + " s<br>" +
            "best confidence " + o.max_conf.toFixed(2) + " · " + o.detections + " detections" +
            (o.tracks.length > 1 ? "<br>joined tracker IDs " + o.tracks.join(", ") : "") +
            '<br><span class="muted">Click to jump to the start</span>', evt);
        });
        hit.addEventListener("mouseleave", hideTip);
        hit.addEventListener("click", function () { seek(o.start); });
      });
      y += laneH;
    });
    if (kfs.length) drawKeyframes(svg, x, height - AXIS_H - kfH, width);
    el("line", { x1: LABEL_W, x2: width - 8, y1: height - AXIS_H, y2: height - AXIS_H, "class": "tl-axis" }, svg);
    var ph = el("line", { x1: LABEL_W, x2: LABEL_W, y1: 0, y2: height - AXIS_H, "class": "tl-playhead" }, svg);
    playheads.push({ line: ph, x: x });
    svg.addEventListener("click", function (evt) {
      if (evt.target.classList.contains("tl-hit")) return;
      var r = svg.getBoundingClientRect(), px = evt.clientX - r.left;
      if (px >= LABEL_W) seek(((px - LABEL_W) / plotW) * duration);
    });
  }

  // Keyframes (from a keyframes run of the same video) as markers in their own row above the axis.
  function drawKeyframes(svg, x, y, width) {
    el("line", { x1: 0, x2: width, y1: y, y2: y, "class": "tl-sep" }, svg);
    var lbl = el("text", { x: 4, y: y + KF_H / 2 + 4, "class": "tl-lane" }, svg);
    lbl.textContent = "keyframes";
    var cy = y + KF_H / 2, r = 4.5;
    data.keyframes.forEach(function (k) {
      var cx = x(Math.min(k.t, duration));
      var g = el("g", {}, svg);
      el("path", { d: "M" + cx + " " + (cy - r) + "L" + (cx + r) + " " + cy + "L" + cx + " " + (cy + r) + "L" + (cx - r) + " " + cy + "Z",
                   "class": "kf-marker" }, g);
      var hit = el("rect", { x: cx - 6, y: y + 1, width: 12, height: KF_H - 2, fill: "transparent", "class": "tl-hit" }, g);
      hit.addEventListener("mousemove", function (evt) {
        showTip('<img src="' + k.thumb + '" alt="">' + "<strong>Keyframe #" + k.n + "</strong> at " + fmt(k.t) +
          (k.classes && k.classes.length ? "<br>" + esc(k.classes.join(", ")) : "") +
          '<br><span class="muted">Click to jump there</span>', evt);
      });
      hit.addEventListener("mouseleave", hideTip);
      hit.addEventListener("click", function () { seek(k.t); });
    });
  }

  // ---- objects per second -------------------------------------------------------------------
  function seriesList() {
    var list = named.filter(function (c) { return !hidden[c] && data.counts[c]; })
      .map(function (c) { return { name: c, color: colorOf[c], values: data.counts[c] }; });
    if (overflow) {
      var rest = classes.slice(named.length).filter(function (c) { return !hidden[c] && data.counts[c]; });
      if (rest.length) {
        var n = data.counts[rest[0]].length, sum = new Array(n).fill(0);
        rest.forEach(function (c) { data.counts[c].forEach(function (v, i) { sum[i] += v; }); });
        list.push({ name: "Other", color: OTHER, values: sum });
      }
    }
    return list;
  }
  function drawChart(width) {
    chartBox.innerHTML = "";
    var series = seriesList();
    if (!series.length) return;
    var H = 150, top = 8, plotH = H - AXIS_H - top, plotW = width - LABEL_W - 8;
    var n = series[0].values.length;
    var x = function (t) { return LABEL_W + (t / duration) * plotW; };
    var ymax = 1;
    series.forEach(function (s) { s.values.forEach(function (v) { if (v > ymax) ymax = v; }); });
    var ystep = [1, 2, 5, 10, 20, 50, 100].find(function (s) { return ymax / s <= 4; }) || 200;
    ymax = Math.ceil(ymax / ystep) * ystep;
    var yy = function (v) { return top + plotH - (v / ymax) * plotH; };
    var svg = el("svg", { width: width, height: H, role: "img",
                          "aria-label": "Most objects visible at once, per second, by class" }, chartBox);
    var grid = el("g", { "class": "tl-grid" }, svg);
    for (var v = 0; v <= ymax; v += ystep) {
      el("line", { x1: LABEL_W, x2: width - 8, y1: yy(v), y2: yy(v) }, grid);
      var t = el("text", { x: LABEL_W - 6, y: yy(v) + 4, "text-anchor": "end", "class": "tl-tick" }, svg);
      t.textContent = v;
    }
    var title = el("text", { x: 4, y: top + 10, "class": "tl-lane" }, svg);
    title.textContent = "Visible at once";
    var sub = el("text", { x: 4, y: top + 24, "class": "tl-tick" }, svg);
    sub.textContent = "max per second";
    var step = tickStep(plotW);
    for (var s = 0; s <= duration + 1e-6; s += step) {
      var tl = el("text", { x: x(s), y: H - 8, "text-anchor": "middle", "class": "tl-tick" }, svg);
      tl.textContent = fmt(s);
    }
    el("line", { x1: LABEL_W, x2: width - 8, y1: yy(0), y2: yy(0), "class": "tl-axis" }, svg);
    series.forEach(function (s) {
      var d = s.values.map(function (val, i) {
        return (i ? "L" : "M") + x(Math.min(i + 0.5, duration)).toFixed(1) + "," + yy(val).toFixed(1);
      }).join("");
      el("path", { d: d, fill: "none", stroke: s.color, "stroke-width": 2, "stroke-linejoin": "round" }, svg);
    });
    // Direct labels at the line ends when there are few series (legend is always present too).
    if (series.length <= 4) {
      var used = [];
      series.forEach(function (s) {
        var last = s.values.length - 1, ly = yy(s.values[last]);
        while (used.some(function (u) { return Math.abs(u - ly) < 12; })) ly -= 12;
        used.push(ly);
        var t = el("text", { x: width - 10, y: ly - 4, "text-anchor": "end", "class": "tl-tick tl-direct" }, svg);
        t.textContent = s.name;
      });
    }
    var cross = el("line", { y1: top, y2: yy(0), "class": "tl-cross", visibility: "hidden" }, svg);
    var ph = el("line", { x1: LABEL_W, x2: LABEL_W, y1: top, y2: yy(0), "class": "tl-playhead" }, svg);
    playheads.push({ line: ph, x: x });
    var hit = el("rect", { x: LABEL_W, y: 0, width: plotW, height: yy(0), fill: "transparent" }, svg);
    function binAt(evt) {
      var r = svg.getBoundingClientRect();
      return Math.max(0, Math.min(n - 1, Math.floor(((evt.clientX - r.left - LABEL_W) / plotW) * duration)));
    }
    hit.addEventListener("mousemove", function (evt) {
      var i = binAt(evt), cx = x(Math.min(i + 0.5, duration));
      cross.setAttribute("x1", cx); cross.setAttribute("x2", cx); cross.setAttribute("visibility", "visible");
      var rows = series.map(function (s) { return { s: s, v: s.values[i] }; })
        .sort(function (a, b) { return b.v - a.v; })
        .map(function (r) {
          return '<span class="sw" style="background:' + r.s.color + '"></span>' + esc(r.s.name) +
                 ' <span class="tl-val">' + r.v + "</span>";
        });
      showTip("<strong>" + fmt(i) + " – " + fmt(i + 1) + "</strong><br>" + rows.join("<br>") +
              '<br><span class="muted">Click to jump here</span>', evt);
    });
    hit.addEventListener("mouseleave", function () { cross.setAttribute("visibility", "hidden"); hideTip(); });
    hit.addEventListener("click", function (evt) { seek(binAt(evt)); });
  }

  // ---- table (accessible view of the same data) ----------------------------------------------
  function drawTable() {
    if (!tableBody) return;
    var rows = data.objects.filter(function (o) { return !hidden[o["class"]]; })
      .sort(function (a, b) { return a.start - b.start; });
    var html = rows.map(function (o) {
      return "<tr>" +
        "<td>" + (o.thumb ? '<img class="tl-thumb" src="' + o.thumb + '" alt="" loading="lazy">' : "") + "</td>" +
        "<td>" + (data.tracked ? "#" + o.id : "") + "</td>" +
        '<td><span class="sw" style="background:' + colorOf[o["class"]] + '"></span>' + esc(o["class"]) + "</td>" +
        '<td><a href="#" data-t="' + o.start + '">' + fmt(o.start) + "</a> – " +
        '<a href="#" data-t="' + o.end + '">' + fmt(o.end) + "</a></td>" +
        "<td>" + o.duration.toFixed(1) + " s</td>" +
        "<td>" + o.max_conf.toFixed(2) + "</td>" +
        "<td>" + o.detections + "</td>" +
        '<td class="muted">' + (o.tracks.length ? o.tracks.join(", ") : "—") + "</td></tr>";
    }).join("");
    tableBody.innerHTML = html || '<tr><td colspan="8" class="muted">No objects.</td></tr>';
  }
  if (tableBody) {
    tableBody.addEventListener("click", function (e) {
      var a = e.target.closest("a[data-t]");
      if (!a) return;
      e.preventDefault();
      seek(parseFloat(a.dataset.t));
      if (video) video.scrollIntoView({ behavior: "smooth", block: "center" });
    });
  }

  // ---- render + playhead sync -----------------------------------------------------------------
  function render() {
    var width = Math.max(420, root.clientWidth);
    playheads = [];
    drawLegend();
    drawLanes(width);
    drawChart(width);
    drawTable();
    syncPlayhead();
  }
  function syncPlayhead() {
    if (!video) return;
    var t = Math.min(video.currentTime || 0, duration);
    playheads.forEach(function (p) { var px = p.x(t); p.line.setAttribute("x1", px); p.line.setAttribute("x2", px); });
  }
  if (video) {
    video.addEventListener("timeupdate", syncPlayhead);
    video.addEventListener("seeked", syncPlayhead);
    (function loop() { if (!video.paused) syncPlayhead(); requestAnimationFrame(loop); })();
  }
  var resizeTimer;
  window.addEventListener("resize", function () { clearTimeout(resizeTimer); resizeTimer = setTimeout(render, 150); });
  render();
})();
