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

    function fillClasses() {
      if (!classSel) return;
      var keep = {};
      Array.prototype.forEach.call(classSel.selectedOptions, function (o) { keep[o.textContent] = true; });
      classSel.innerHTML = "";
      (classesData[modelSel.value] || []).forEach(function (pair) {
        var o = document.createElement("option");
        o.value = pair[0]; o.textContent = pair[1]; o.selected = !!keep[pair[1]];
        classSel.appendChild(o);
      });
    }
    function updateEta() {
      if (!etaEl) return;
      var bench = parseFloat(form.dataset.bench || "0");
      if (!bench) { etaEl.textContent = "unknown (no worker benchmark yet)"; return; }
      var imgsz = parseFloat(form.querySelector("[name=imgsz]").value || "640");
      var strideEl = form.dataset.stride ? form.querySelector("[name=" + form.dataset.stride + "]") : null;
      var stride = strideEl ? Math.max(1, parseFloat(strideEl.value || "1")) : 1;
      var frames = parseFloat(form.dataset.frames || "1");
      var fps = bench * Math.pow(640 / imgsz, 2);
      etaEl.textContent = (form.dataset.etaPrefix || "≈ ") + fmt(frames / stride / fps) + " (plus loading and saving)";
    }
    if (modelSel) modelSel.addEventListener("change", fillClasses);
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
