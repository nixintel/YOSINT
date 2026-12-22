// Drag-and-drop + client-side extension check for the upload form.
// The server re-validates everything; this is only for fast feedback.
(function () {
  document.querySelectorAll("form[data-upload]").forEach(function (form) {
    var input = form.querySelector("input[type=file]");
    var zone = form.querySelector(".dropzone");
    var info = form.querySelector("[data-upload-info]");
    var allowed = (input.getAttribute("accept") || "").split(",").map(function (s) { return s.trim().toLowerCase(); });

    function check() {
      var bad = [];
      Array.prototype.forEach.call(input.files, function (f) {
        var ext = "." + f.name.split(".").pop().toLowerCase();
        if (allowed.indexOf(ext) === -1) bad.push(f.name);
      });
      if (bad.length) {
        info.textContent = "Not supported: " + bad.join(", ");
        info.className = "small badge err";
      } else {
        info.textContent = input.files.length ? input.files.length + " file(s) selected" : "";
        info.className = "small muted";
      }
      return bad.length === 0;
    }
    input.addEventListener("change", check);
    form.addEventListener("submit", function (e) {
      if (!check()) { e.preventDefault(); return; }
      var btn = form.querySelector("button[type=submit]");
      btn.disabled = true; btn.textContent = "Uploading…";
    });
    if (zone) {
      ["dragenter", "dragover"].forEach(function (ev) {
        zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.add("drag"); });
      });
      ["dragleave", "drop"].forEach(function (ev) {
        zone.addEventListener(ev, function (e) { e.preventDefault(); zone.classList.remove("drag"); });
      });
      zone.addEventListener("drop", function (e) { input.files = e.dataTransfer.files; check(); });
    }
  });
})();

// "Add videos from links": disable the button once sent, so a double click doesn't download twice.
(function () {
  document.querySelectorAll("form[data-url-import]").forEach(function (form) {
    form.addEventListener("submit", function () {
      var btn = form.querySelector("button[type=submit]");
      btn.disabled = true; btn.textContent = "Starting…";
    });
  });
})();
