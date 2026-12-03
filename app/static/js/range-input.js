// Paired slider + number box. Markup:
// <div class="range-input" data-decimals="2" data-snap="32">
//   <input type="range" min=.. max=.. step=..> <input type="number" name=.. min=.. max=.. step=..>
// </div>
// Both stay in sync; typed values are clamped to [min, max], rounded to `decimals` and
// snapped to multiples of `snap` (used for YOLO image sizes). The server validates again.
(function () {
  function init(box) {
    var range = box.querySelector("input[type=range]");
    var num = box.querySelector("input[type=number]");
    var min = parseFloat(num.min), max = parseFloat(num.max);
    var decimals = parseInt(box.dataset.decimals || "0", 10);
    var snap = parseFloat(box.dataset.snap || "0");

    function normalise(v) {
      v = parseFloat(v);
      if (isNaN(v)) v = parseFloat(range.value);
      if (snap) v = Math.round(v / snap) * snap;
      v = Math.min(max, Math.max(min, v));
      return v.toFixed(decimals);
    }
    range.addEventListener("input", function () {
      num.value = normalise(range.value);
      num.dispatchEvent(new Event("change", { bubbles: true }));
    });
    num.addEventListener("change", function () {
      var v = normalise(num.value);
      num.value = v;
      range.value = v;
    });
    num.addEventListener("keydown", function (e) {
      if (e.key === "Enter") { e.preventDefault(); num.dispatchEvent(new Event("change", { bubbles: true })); }
    });
    num.value = normalise(num.value);
    range.value = num.value;
  }
  document.querySelectorAll(".range-input").forEach(init);
})();
