// Analysis forms ([data-analyse]): swap class options when the model changes, show a rough time
// estimate, and switch between the analysis tabs.
(function () {
  var dataEl = document.getElementById("model-classes");
  var classesData = dataEl ? JSON.parse(dataEl.textContent) : {};

  function fmt(s) {
    if (s < 60) return Math.max(1, Math.round(s)) + " s";
    if (s < 3600) return Math.round(s / 60) + " min";
    return (s / 3600).toFixed(1) + " h";
  }

  document.querySelectorAll("form[data-analyse]").forEach(function (form) {
    var modelSel = form.querySelector("[name=model_id]");
    var classSel = form.querySelector("[data-classes]");
    var etaEl = form.querySelector("[data-eta]");
    var clear = form.querySelector("[data-classes-clear]");

    var firstFill = true;
    function fillClasses() {
      if (!classSel) return;
      var keep = {}, keepIds = {};
      Array.prototype.forEach.call(classSel.selectedOptions, function (o) { keep[o.textContent] = true; });
      if (firstFill && classSel.dataset.selected) {  // initial selection from the server (class ids)
        classSel.dataset.selected.split(",").forEach(function (id) { if (id !== "") keepIds[id] = true; });
      }
      firstFill = false;
      classSel.innerHTML = "";
      (classesData[modelSel.value] || []).forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0]; o.textContent = pair[1]; o.selected = !!(keep[pair[1]] || keepIds[String(pair[0])]);
        classSel.appendChild(o);
      });
    }
    // "from player" buttons: copy the main video player's current time into a field
    form.querySelectorAll("[data-set-time]").forEach(function (btn) {
      btn.addEventListener("click", function (e) {
        e.preventDefault();
        var player = document.querySelector(".media-view video");
        var input = form.querySelector("[name=" + btn.dataset.setTime + "]");
        if (player && input) {
          input.value = player.currentTime.toFixed(2);
          input.dispatchEvent(new Event("change", { bubbles: true }));
        }
      });
    });
    // panorama: how many frames the chosen range and interval will sample
    var countEl = form.querySelector("[data-pano-count]");
    function updateCount() {
      if (!countEl) return;
      var dur = parseFloat(form.dataset.duration || "0");
      var start = parseFloat(form.querySelector("[name=start_s]").value || "0");
      var end = parseFloat(form.querySelector("[name=end_s]").value || "0") || dur;
      var step = parseFloat(form.querySelector("[name=interval_s]").value || "1");
      var maxF = parseInt(form.querySelector("[name=max_frames]").value || "30", 10);
      if (!(end > start) || !(step > 0)) { countEl.textContent = ""; return; }
      var n = Math.floor((end - start) / step + 1e-6) + 1;
      countEl.textContent = "This samples " + n + " frame" + (n === 1 ? "" : "s") +
        (n > maxF ? "; an even spread of " + maxF + " will be used." : ".");
    }
    form.addEventListener("input", updateCount);
    form.addEventListener("change", updateCount);
    updateCount();
    // satellite: how many tiles the image will be cut into (mirrors vision/tiling.py tile_grid)
    var tilesEl = form.querySelector("[data-sat-tiles]");
    function starts(len, size, stride) {
      if (len <= size) return 1;
      var n = Math.floor((len - size) / stride) + 1;
      return (len - size) % stride ? n + 1 : n;
    }
    function satPasses() {
      var w = parseInt(form.dataset.width || "0", 10), h = parseInt(form.dataset.height || "0", 10);
      if (!w || !h) return null;
      var tiling = form.querySelector("[name=tiling]").checked;
      var full = form.querySelector("[name=full_image_pass]").checked;
      var size = parseInt(form.querySelector("[name=tile_size]").value || "1024", 10);
      var ov = parseFloat(form.querySelector("[name=tile_overlap]").value || "0");
      var stride = Math.max(1, Math.round(size * (1 - ov)));
      var nx = starts(w, size, stride), ny = starts(h, size, stride);
      var tiles = tiling && nx * ny > 1 ? nx * ny : 0;
      var rotEl = form.querySelector("[name=rotation_passes]");
      var rot = rotEl && rotEl.checked;
      if (tilesEl) {
        tilesEl.textContent = (!tiling ? "No tiling: the whole " + w + " × " + h + " px image is shrunk to one pass."
          : tiles ? "This image (" + w + " × " + h + " px) makes " + nx + " × " + ny + " = " + tiles + " tiles" + (full ? ", plus one whole-image pass." : ".")
          : "The image fits in one tile.") + (rot ? " Repeated at 4 angles." : "");
      }
      function passes(nx, ny) {
        var t = tiling && nx * ny > 1 ? nx * ny : 0;
        return t + ((!tiling || full || !t) ? 1 : 0);
      }
      var upright = passes(nx, ny);
      if (!rot) return upright;
      // a quarter turn swaps width and height, which can change the tile count
      return 2 * upright + 2 * passes(starts(h, size, stride), starts(w, size, stride));
    }
    form.addEventListener("input", satPasses);
    form.addEventListener("change", satPasses);
    satPasses();

    function updateEta() {
      if (!etaEl) return;
      var bench = parseFloat(form.dataset.bench || "0");
      if (!bench) { etaEl.textContent = "unknown (no worker benchmark yet)"; return; }
      var imgsz = parseFloat(form.querySelector("[name=imgsz]").value || "640");
      var strideEl = form.dataset.stride ? form.querySelector("[name=" + form.dataset.stride + "]") : null;
      var stride = strideEl ? Math.max(1, parseFloat(strideEl.value || "1")) : 1;
      var frames = form.dataset.width ? (satPasses() || 1) : parseFloat(form.dataset.frames || "1");
      var fps = bench * Math.pow(640 / imgsz, 2);
      etaEl.textContent = (form.dataset.etaPrefix || "≈ ") + fmt(frames / stride / fps) + " (plus loading and saving)";
    }
    if (modelSel) modelSel.addEventListener("change", fillClasses);

    // satellite: picking another model re-tunes the settings that depend on it. Image size and tile size
    // follow the size the model was trained at; tiling is recommended when the image is clearly bigger
    // than one tile. Everything stays editable afterwards.
    var infoEl = document.getElementById("sat-model-info");
    var hintEl = form.querySelector("[data-sat-model-hint]");
    var noteEl = form.querySelector("[data-sat-model-note]");
    if (infoEl && hintEl && modelSel) {
      var satInfo = JSON.parse(infoEl.textContent);
      var setNum = function (name, v) {
        var el = form.querySelector("[name=" + name + "]");
        if (!el) return;
        el.value = v;
        el.dispatchEvent(new Event("change", { bubbles: true }));  // range-input syncs the slider
      };
      var showHint = function () {
        var info = satInfo[modelSel.value];
        if (info) hintEl.textContent = info.hint;
        return info;
      };
      showHint();
      modelSel.addEventListener("change", function () {
        var info = showHint();
        if (!info) return;
        var size = info.imgsz;
        setNum("imgsz", size);
        setNum("tile_size", size);
        var w = parseInt(form.dataset.width || "0", 10), h = parseInt(form.dataset.height || "0", 10);
        var long = Math.max(w, h), tile = !!long && long > 1.5 * size;
        if (long) {
          form.querySelector("[name=tiling]").checked = tile;
          form.querySelector("[name=full_image_pass]").checked = tile;
        }
        if (noteEl) {
          noteEl.hidden = false;
          noteEl.textContent = "Adjusted for " + info.name + ": image size and tile size " + size + " px" +
            (long ? (tile ? "; tiling on, since the image (" + long + " px) is much bigger than one tile."
                          : "; tiling off, since the image (" + long + " px) is close to one tile.") : ".") +
            " You can still change them.";
        }
        form.dispatchEvent(new Event("change"));  // refresh tile count and time estimate
      });
    }
    form.addEventListener("change", updateEta);
    form.addEventListener("input", updateEta);
    if (clear) clear.addEventListener("click", function (e) {
      e.preventDefault();
      Array.prototype.forEach.call(classSel.options, function (o) { o.selected = false; });
    });
    fillClasses();
    updateEta();
  });

  // tabs
  var tabs = document.querySelectorAll("[data-tab]");
  function show(name) {
    tabs.forEach(function (t) { t.classList.toggle("active", t.dataset.tab === name); t.setAttribute("aria-selected", t.dataset.tab === name); });
    document.querySelectorAll("[data-panel]").forEach(function (p) { p.hidden = p.dataset.panel !== name; });
  }
  tabs.forEach(function (t) {
    t.addEventListener("click", function (e) {
      e.preventDefault();
      show(t.dataset.tab);
      history.replaceState(null, "", "?tab=" + t.dataset.tab);
      window.dispatchEvent(new Event("resize"));  // let the watch-zone canvas size itself once visible
    });
  });
  if (tabs.length) {
    var want = new URLSearchParams(location.search).get("tab");
    show(Array.prototype.some.call(tabs, function (t) { return t.dataset.tab === want; }) ? want : tabs[0].dataset.tab);
  }
})();
