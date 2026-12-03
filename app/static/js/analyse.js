// Analyse form: swap class options when the model changes, and show a rough time estimate.
(function () {
  var form = document.getElementById("analyse-form");
  if (!form) return;
  var classesData = JSON.parse(document.getElementById("model-classes").textContent);
  var modelSel = form.querySelector("[name=model_id]");
  var classSel = form.querySelector("[name=classes]");
  var etaEl = document.getElementById("eta");

  function fillClasses() {
    var keep = {};
    Array.prototype.forEach.call(classSel.selectedOptions, function (o) { keep[o.textContent] = true; });
    classSel.innerHTML = "";
    (classesData[modelSel.value] || []).forEach(function (pair) {
      var o = document.createElement("option");
      o.value = pair[0]; o.textContent = pair[1]; o.selected = !!keep[pair[1]];
      classSel.appendChild(o);
    });
  }

  function fmt(s) {
    if (s < 60) return Math.max(1, Math.round(s)) + " s";
    if (s < 3600) return Math.round(s / 60) + " min";
    return (s / 3600).toFixed(1) + " h";
  }
  function updateEta() {
    if (!etaEl) return;
    var bench = parseFloat(form.dataset.bench || "0");
    if (!bench) { etaEl.textContent = "unknown (no worker benchmark yet)"; return; }
    var imgsz = parseFloat(form.querySelector("[name=imgsz]").value || "640");
    var strideEl = form.querySelector("[name=vid_stride]");
    var stride = strideEl ? parseFloat(strideEl.value || "1") : 1;
    var frames = parseFloat(form.dataset.frames || "1");
    var fps = bench * Math.pow(640 / imgsz, 2);
    etaEl.textContent = "≈ " + fmt(frames / stride / fps) + " (plus loading and encoding)";
  }

  modelSel.addEventListener("change", fillClasses);
  form.addEventListener("change", updateEta);
  form.addEventListener("input", updateEta);
  document.getElementById("classes-clear").addEventListener("click", function (e) {
    e.preventDefault();
    Array.prototype.forEach.call(classSel.options, function (o) { o.selected = false; });
  });
  fillClasses();
  updateEta();
})();
