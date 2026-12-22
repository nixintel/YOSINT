// Watch-zone editor: draw / move / resize a rectangle over a video frame (or a still image from a live
// camera), two-way bound to the zone_left/top/right/bottom inputs (fractions of the frame, 0-1).
// Markup: see _watch_zone.html (video) and cameras/form.html (image, [data-wz-img]).
(function () {
  document.querySelectorAll("[data-wz]").forEach(init);

  function init(box) {
    var form = box.closest("form");
    var video = box.querySelector("video");
    var img = box.querySelector("img[data-wz-img]");
    var canvas = box.querySelector("canvas");
    var ctx = canvas.getContext("2d");
    var scrub = box.querySelector("[data-wz-scrub]");
    var timeEl = box.querySelector("[data-wz-time]");
    var playBtn = box.querySelector("[data-wz-play]");
    var pxEl = form.querySelector("[data-wz-px]");
    var inputs = {};
    ["left", "top", "right", "bottom"].forEach(function (k) { inputs[k] = form.querySelector("[name=zone_" + k + "]"); });
    var vw = parseInt(box.dataset.width || "0", 10), vh = parseInt(box.dataset.height || "0", 10);
    var MIN = 0.01, HANDLE = 9;
    var z = read();
    var drag = null;

    function clamp(v, lo, hi) { return Math.min(hi, Math.max(lo, v)); }
    function round3(v) { return Math.round(v * 1000) / 1000; }
    function read() {
      return { l: parseFloat(inputs.left.value) || 0, t: parseFloat(inputs.top.value) || 0,
               r: isNaN(parseFloat(inputs.right.value)) ? 1 : parseFloat(inputs.right.value),
               b: isNaN(parseFloat(inputs.bottom.value)) ? 1 : parseFloat(inputs.bottom.value) };
    }
    function write() {
      inputs.left.value = round3(z.l).toFixed(3);
      inputs.top.value = round3(z.t).toFixed(3);
      inputs.right.value = round3(z.r).toFixed(3);
      inputs.bottom.value = round3(z.b).toFixed(3);
      showPx();
    }
    function showPx() {
      if (!pxEl || !vw) return;
      var x1 = Math.round(z.l * vw), y1 = Math.round(z.t * vh), x2 = Math.round(z.r * vw), y2 = Math.round(z.b * vh);
      var full = z.l <= 0 && z.t <= 0 && z.r >= 1 && z.b >= 1;
      pxEl.textContent = full ? "Whole frame (" + vw + " × " + vh + " px)"
        : "x " + x1 + "–" + x2 + ", y " + y1 + "–" + y2 + " px (" + (x2 - x1) + " × " + (y2 - y1) + ", " +
          Math.round((z.r - z.l) * (z.b - z.t) * 100) + "% of the frame)";
    }
    function size() {
      var dpr = window.devicePixelRatio || 1;
      canvas.width = Math.round(canvas.clientWidth * dpr);
      canvas.height = Math.round(canvas.clientHeight * dpr);
      draw();
    }
    function draw() {
      var W = canvas.width, H = canvas.height, dpr = window.devicePixelRatio || 1;
      ctx.clearRect(0, 0, W, H);
      var x = z.l * W, y = z.t * H, w = (z.r - z.l) * W, h = (z.b - z.t) * H;
      ctx.fillStyle = "rgba(0,0,0,0.55)";  // shade everything outside the zone
      ctx.fillRect(0, 0, W, y);
      ctx.fillRect(0, y + h, W, H - y - h);
      ctx.fillRect(0, y, x, h);
      ctx.fillRect(x + w, y, W - x - w, h);
      ctx.strokeStyle = "#ffd23f";
      ctx.lineWidth = 2 * dpr;
      ctx.strokeRect(x, y, w, h);
      ctx.fillStyle = "#ffd23f";
      var s = HANDLE * dpr;
      [[x, y], [x + w, y], [x, y + h], [x + w, y + h]].forEach(function (p) {
        ctx.fillRect(p[0] - s / 2, p[1] - s / 2, s, s);
      });
    }
    function pos(evt) {
      var r = canvas.getBoundingClientRect();
      return { x: clamp((evt.clientX - r.left) / r.width, 0, 1), y: clamp((evt.clientY - r.top) / r.height, 0, 1),
               px: evt.clientX - r.left, py: evt.clientY - r.top, w: r.width, h: r.height };
    }
    function hitCorner(p) {
      var corners = { tl: [z.l, z.t], tr: [z.r, z.t], bl: [z.l, z.b], br: [z.r, z.b] };
      for (var k in corners) {
        if (Math.abs(corners[k][0] * p.w - p.px) <= HANDLE + 3 && Math.abs(corners[k][1] * p.h - p.py) <= HANDLE + 3) return k;
      }
      return null;
    }
    function isFull() { return z.l <= 0.001 && z.t <= 0.001 && z.r >= 0.999 && z.b >= 0.999; }
    // Inside a real zone = move it. A whole-frame zone can't move, so dragging there draws a new box.
    function inside(p) { return !isFull() && p.x > z.l && p.x < z.r && p.y > z.t && p.y < z.b; }

    canvas.addEventListener("pointerdown", function (evt) {
      evt.preventDefault();
      canvas.setPointerCapture(evt.pointerId);
      var p = pos(evt), corner = hitCorner(p);
      if (corner) drag = { mode: "resize", corner: corner };
      else if (inside(p)) drag = { mode: "move", ox: p.x - z.l, oy: p.y - z.t, w: z.r - z.l, h: z.b - z.t };
      else { drag = { mode: "new", x0: p.x, y0: p.y }; z = { l: p.x, t: p.y, r: p.x, b: p.y }; }
    });
    canvas.addEventListener("pointermove", function (evt) {
      var p = pos(evt);
      if (!drag) {
        canvas.style.cursor = hitCorner(p) ? "nwse-resize" : inside(p) ? "move" : "crosshair";
        return;
      }
      if (drag.mode === "new") {
        z = { l: Math.min(drag.x0, p.x), t: Math.min(drag.y0, p.y), r: Math.max(drag.x0, p.x), b: Math.max(drag.y0, p.y) };
      } else if (drag.mode === "move") {
        var l = clamp(p.x - drag.ox, 0, 1 - drag.w), t = clamp(p.y - drag.oy, 0, 1 - drag.h);
        z = { l: l, t: t, r: l + drag.w, b: t + drag.h };
      } else {
        if (drag.corner[1] === "l") z.l = Math.min(p.x, z.r - MIN); else z.r = Math.max(p.x, z.l + MIN);
        if (drag.corner[0] === "t") z.t = Math.min(p.y, z.b - MIN); else z.b = Math.max(p.y, z.t + MIN);
      }
      draw();
      write();
    });
    function end() {
      if (!drag) return;
      if (z.r - z.l < MIN || z.b - z.t < MIN) z = { l: 0, t: 0, r: 1, b: 1 };  // a click, not a drag
      drag = null;
      draw();
      write();
    }
    canvas.addEventListener("pointerup", end);
    canvas.addEventListener("pointercancel", end);

    Object.keys(inputs).forEach(function (k) {
      inputs[k].addEventListener("change", function () {
        var n = read();
        n.l = clamp(n.l, 0, 1); n.t = clamp(n.t, 0, 1); n.r = clamp(n.r, 0, 1); n.b = clamp(n.b, 0, 1);
        if (n.r - n.l < MIN || n.b - n.t < MIN) { write(); return; }  // reject an invalid box, restore
        z = n;
        draw();
        write();
      });
    });
    box.querySelector("[data-wz-reset]").addEventListener("click", function (e) {
      e.preventDefault();
      z = { l: 0, t: 0, r: 1, b: 1 };
      draw();
      write();
    });

    if (!video && img) {  // a still frame: take its size once it has loaded (its src may change later)
      var onImg = function () {
        if (!img.naturalWidth) return;
        vw = img.naturalWidth; vh = img.naturalHeight;
        box.querySelector(".wz-stage").classList.remove("empty");
        size();
        showPx();
      };
      img.addEventListener("load", onImg);
      if (img.complete) onImg();
    }
    if (video) {
      // scrubbing
      function fmt(t) { var m = Math.floor(t / 60), s = (t - m * 60).toFixed(1); return m + ":" + (s < 10 ? "0" : "") + s; }
      video.addEventListener("loadedmetadata", function () {
        scrub.max = video.duration;
        if (!vw) { vw = video.videoWidth; vh = video.videoHeight; }
        video.currentTime = Math.min(1, video.duration / 2);
        size();
        showPx();
      });
      video.addEventListener("timeupdate", function () {
        scrub.value = video.currentTime;
        timeEl.textContent = fmt(video.currentTime) + " / " + fmt(video.duration || 0);
      });
      scrub.addEventListener("input", function () { video.pause(); video.currentTime = parseFloat(scrub.value); });
      playBtn.addEventListener("click", function (e) {
        e.preventDefault();
        if (video.paused) { video.play(); playBtn.textContent = "Pause"; } else { video.pause(); playBtn.textContent = "Play"; }
      });
      video.addEventListener("pause", function () { playBtn.textContent = "Play"; });
    }
    if (window.ResizeObserver) new ResizeObserver(size).observe(canvas); else window.addEventListener("resize", size);
    size();
    write();
  }
})();
