// Tags and notes, on any page:
//  [data-tagbox]  chips for one object; type in its input and press Enter (or comma) to add, × to remove
//  [data-tagbar]  bulk tagging of items ticked with data-tag-pick="<id>" data-tag-kind="<kind>"
//  [data-notes]   notes form saved in the background
(function () {
  var meta = document.querySelector("meta[name=csrf-token]");
  var csrf = meta ? meta.content : "";

  function post(url, fields) {
    var fd = new FormData();
    Object.keys(fields).forEach(function (k) {
      [].concat(fields[k]).forEach(function (v) { fd.append(k, v); });
    });
    return fetch(url, {
      method: "POST", body: fd, credentials: "same-origin",
      headers: { "X-CSRFToken": csrf, "X-Requested-With": "fetch", "Accept": "application/json" }
    }).then(function (r) {
      return r.json().catch(function () { return {}; }).then(function (j) {
        if (!r.ok) throw new Error(j.error || j.detail || "Could not save (" + r.status + ")");
        return j;
      });
    });
  }

  function chip(box, name) {
    var span = document.createElement("span");
    span.className = "tag";
    var a = document.createElement("a");
    a.href = box.dataset.search + encodeURIComponent(name);
    a.title = "Find everything tagged " + name;
    a.textContent = name;
    span.appendChild(a);
    if (box.hasAttribute("data-editable")) {
      var x = document.createElement("button");
      x.type = "button"; x.className = "tag-x"; x.textContent = "×";
      x.dataset.untag = name;
      x.setAttribute("aria-label", "Remove tag " + name);
      span.appendChild(x);
    }
    return span;
  }

  function render(box, names) {
    box.querySelectorAll(".tag").forEach(function (t) { t.remove(); });
    var input = box.querySelector("[data-tag-input]");
    names.forEach(function (n) { box.insertBefore(chip(box, n), input); });
  }

  function update(kind, items, projectTags) {
    Object.keys(items || {}).forEach(function (id) {
      document.querySelectorAll('[data-tagbox][data-kind="' + kind + '"][data-id="' + id + '"]')
        .forEach(function (b) { render(b, items[id]); });
    });
    var dl = document.getElementById("project-tags");
    if (dl && projectTags) {
      dl.innerHTML = "";
      projectTags.forEach(function (n) { var o = document.createElement("option"); o.value = n; dl.appendChild(o); });
    }
  }

  // ---- single object
  document.addEventListener("keydown", function (e) {
    var input = e.target.closest && e.target.closest("[data-tag-input]");
    if (!input || (e.key !== "Enter" && e.key !== ",")) return;
    e.preventDefault();
    var name = input.value.trim();
    if (!name) return;
    var box = input.closest("[data-tagbox]");
    input.disabled = true;
    post(box.dataset.url, { kind: box.dataset.kind, id: box.dataset.id, add: name })
      .then(function (j) { input.value = ""; update(box.dataset.kind, j.items, j.project_tags); })
      .catch(function (err) { alert(err.message); })
      .finally(function () { input.disabled = false; input.focus(); });
  });
  document.addEventListener("click", function (e) {
    var x = e.target.closest && e.target.closest("[data-untag]");
    if (!x) return;
    e.preventDefault();
    var box = x.closest("[data-tagbox]");
    post(box.dataset.url, { kind: box.dataset.kind, id: box.dataset.id, remove: x.dataset.untag })
      .then(function (j) { update(box.dataset.kind, j.items, j.project_tags); })
      .catch(function (err) { alert(err.message); });
  });

  // ---- bulk
  document.querySelectorAll("[data-tagbar]").forEach(function (bar) {
    var kind = bar.dataset.kind;
    var sel = '[data-tag-pick][data-tag-kind="' + kind + '"]';
    var count = bar.querySelector("[data-tagbar-count]");
    var input = bar.querySelector("[data-tagbar-input]");
    var addBtn = bar.querySelector("[data-tagbar-add]");
    var rmBtn = bar.querySelector("[data-tagbar-remove]");
    var msg = bar.querySelector("[data-tagbar-msg]");
    function picked() { return Array.prototype.slice.call(document.querySelectorAll(sel + ":checked")); }
    function refresh() {
      var n = picked().length;
      count.textContent = n;
      addBtn.disabled = rmBtn.disabled = !n || !input.value.trim();
      document.querySelectorAll(sel).forEach(function (c) {
        var card = c.closest("[data-pick-card]");
        if (card) card.classList.toggle("ticked", c.checked);
      });
    }
    document.addEventListener("change", function (e) { if (e.target.matches && e.target.matches(sel)) refresh(); });
    input.addEventListener("input", refresh);
    bar.querySelector("[data-tagbar-all]").addEventListener("click", function (e) {
      e.preventDefault();
      document.querySelectorAll(sel).forEach(function (c) { c.checked = true; c.dispatchEvent(new Event("change", { bubbles: true })); });
    });
    bar.querySelector("[data-tagbar-none]").addEventListener("click", function (e) {
      e.preventDefault();
      document.querySelectorAll(sel).forEach(function (c) { c.checked = false; c.dispatchEvent(new Event("change", { bubbles: true })); });
    });
    function go(field) {
      var ids = picked().map(function (c) { return c.dataset.tagPick; });
      var name = input.value.trim();
      if (!ids.length || !name) return;
      var data = { kind: kind, id: ids };
      data[field] = name;
      msg.textContent = "Saving…";
      post(bar.dataset.url, data).then(function (j) {
        update(kind, j.items, j.project_tags);
        msg.textContent = (field === "add" ? "Tagged " : "Untagged ") + Object.keys(j.items).length + " with '" + name + "'.";
      }).catch(function (err) { msg.textContent = err.message; });
    }
    addBtn.addEventListener("click", function () { go("add"); });
    rmBtn.addEventListener("click", function () { go("remove"); });
    input.addEventListener("keydown", function (e) { if (e.key === "Enter") { e.preventDefault(); go("add"); } });
    refresh();
  });

  // ---- notes
  document.querySelectorAll("[data-notes]").forEach(function (form) {
    var msg = form.querySelector("[data-notes-msg]");
    var area = form.querySelector("textarea");
    area.addEventListener("input", function () { msg.textContent = "unsaved"; });
    form.addEventListener("submit", function (e) {
      e.preventDefault();
      msg.textContent = "Saving…";
      post(form.action, { kind: form.elements.kind.value, id: form.elements.namedItem("id").value, notes: area.value })
        .then(function () { msg.textContent = "Saved"; })
        .catch(function (err) { msg.textContent = err.message; });
    });
  });
})();
