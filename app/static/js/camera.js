// Live cameras.
//  [data-camera-form]  "Test connection": posts the form's connection fields and shows the frame it got,
//                      which also becomes the picture for drawing the watch zone. Hides the login fields
//                      for YouTube/Twitch URLs, which never use them.
//  [data-cam-live]     camera page: refresh the preview every second and poll the camera's status.
(function () {
  var meta = document.querySelector("meta[name=csrf-token]");
  var csrf = meta ? meta.content : "";

  document.querySelectorAll("form[data-camera-form]").forEach(function (form) {
    var btn = form.querySelector("[data-test-btn]");
    var msg = form.querySelector("[data-test-msg]");
    var out = form.querySelector("[data-test-result]");
    var wzImg = form.querySelector("img[data-wz-img]");
    var urlEl = form.elements.namedItem("url");
    var login = form.querySelector("[data-login-fields]");
    var siteHint = form.querySelector("[data-site-hint]");
    var SITE = /^(https?:\/\/)?((www|m)\.)?(youtube\.com|youtu\.be|twitch\.tv)([\/?#]|$)/i;
    var USB = /^\/dev\/video\d{1,3}$/;
    function toggleSite() {
      var v = urlEl ? urlEl.value.trim() : "";
      var site = SITE.test(v), usb = USB.test(v);
      if (login) login.hidden = site || usb;  // neither ever uses a login
      if (siteHint) siteHint.hidden = !site;
    }
    form.querySelectorAll("[data-usb-pick]").forEach(function (b) {  // "use this webcam" buttons
      b.addEventListener("click", function (e) {
        e.preventDefault();
        if (urlEl) { urlEl.value = b.dataset.usbPick; toggleSite(); }
      });
    });
    if (urlEl) { urlEl.addEventListener("input", toggleSite); toggleSite(); }
    // "Alert when": show the movement settings only for movement alerts
    function toggleTrigger() {
      var checked = form.querySelector("input[name=trigger]:checked");
      var motion = !!checked && checked.value === "motion";
      form.querySelectorAll("[data-motion-fields], [data-motion-only]").forEach(function (el) { el.hidden = !motion; });
      form.querySelectorAll("[data-trigger-hint]").forEach(function (el) {
        el.hidden = el.dataset.triggerHint !== (motion ? "motion" : "objects");
      });
    }
    form.querySelectorAll("input[name=trigger]").forEach(function (el) { el.addEventListener("change", toggleTrigger); });
    toggleTrigger();
    if (!btn) return;
    btn.addEventListener("click", function (e) {
      e.preventDefault();
      var fd = new FormData();
      ["url", "username", "password", "query_token", "headers", "camera_id"].forEach(function (k) {
        var el = form.elements.namedItem(k);
        if (el && el.value) fd.append(k, el.value);
      });
      var clear = form.elements.namedItem("clear_secrets");
      if (clear && clear.checked) fd.append("clear_secrets", "on");
      btn.disabled = true;
      msg.textContent = "Connecting…";
      msg.className = "small muted";
      out.innerHTML = "";
      fetch(form.dataset.testUrl, { method: "POST", body: fd, credentials: "same-origin",
                                    headers: { "X-CSRFToken": csrf, "X-Requested-With": "fetch" } })
        .then(function (r) { return r.json(); })
        .then(function (j) {
          if (j.ok && !j.image) {  // e.g. a USB webcam: only the streams service can open it
            msg.textContent = j.message || "Found.";
            msg.className = "small secret-state";
          } else if (j.ok) {
            msg.textContent = j.title ? "Connected to \u201c" + j.title + "\u201d. This is the stream now."
                                      : "Connected. This is what the camera sees now.";
            msg.className = "small secret-state";
            var img = document.createElement("img");
            img.src = j.image;
            img.alt = "Frame from the camera";
            out.appendChild(img);
            if (wzImg) wzImg.src = j.image;  // draw the watch zone on it
          } else {
            msg.textContent = j.error || "Could not connect.";
            msg.className = "small secret-state bad";
          }
        })
        .catch(function () { msg.textContent = "The test request failed."; msg.className = "small secret-state bad"; })
        .then(function () { btn.disabled = false; });
    });
  });

  var live = document.querySelector("[data-cam-live]");
  if (live) {
    var img = live.querySelector("img[data-cam-preview]");
    var placeholder = live.querySelector("[data-cam-placeholder]");
    var badge = document.querySelector("[data-cam-state]");
    var rates = document.querySelector("[data-cam-rates]");
    var errBox = document.querySelector("[data-cam-error]");
    var newAlert = document.querySelector("[data-cam-new-alert]");
    var latest = live.dataset.latestEvent || "";
    var failures = 0;

    var refresh = function () {
      if (document.hidden || !img) { setTimeout(refresh, 1000); return; }
      var next = new Image();
      next.onload = function () {
        img.src = next.src;
        img.hidden = false;
        if (placeholder) placeholder.hidden = true;
        failures = 0;
        setTimeout(refresh, 1000);
      };
      next.onerror = function () {  // no frame yet (connecting) or turned off: back off a little
        failures += 1;
        setTimeout(refresh, Math.min(10000, 1000 * failures));
      };
      next.src = live.dataset.previewUrl + "?t=" + Date.now();
    };
    if (live.dataset.enabled === "1") refresh();

    var peak = document.querySelector("[data-motion-peak]");
    var showPeak = function (pct) {  // movement cameras: how big the biggest movement was, against the threshold
      if (!peak) return;
      peak.hidden = pct === null || pct === undefined;
      if (peak.hidden) return;
      var th = parseFloat(peak.dataset.threshold);
      var fmt = function (v) { return v < 0.1 ? v.toFixed(3) : v < 1 ? v.toFixed(2) : v.toFixed(1); };
      peak.textContent = "Largest movement in the last minute: " + fmt(pct) + " % of the zone. Alerts at " + fmt(th) +
        " % or more" + (pct >= th ? "." : ": to catch movement this size, lower \u201cSmallest movement\u201d below " + fmt(pct) + " %.");
      peak.className = "small motion-peak" + (pct >= th ? " over" : "");
    };

    var poll = function () {
      fetch(live.dataset.statusUrl, { credentials: "same-origin" })
        .then(function (r) { return r.ok ? r.json() : null; })
        .then(function (s) {
          if (!s) return;
          if (badge) { badge.className = "badge cam-" + s.state; badge.textContent = s.label; }
          if (rates) rates.textContent = s.state === "live" ? s.fps_in + " fps in · " + s.fps_analysed + " analysed/s" : "";
          if (errBox) { errBox.hidden = !(s.error && (s.state === "error" || s.state === "connecting" || s.state === "offline")); errBox.textContent = s.error || ""; }
          if (newAlert && s.latest_event && s.latest_event !== latest) newAlert.hidden = false;
          showPeak(s.motion_peak_pct);
        })
        .catch(function () {})
        .then(function () { setTimeout(poll, 3000); });
    };
    setTimeout(poll, 1500);
  }
})();
