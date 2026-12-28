const tip = document.getElementById("tip");
function show(el, x, y) {
  const b = document.createElement("b");
  b.textContent = el.dataset.v;
  const lines = el.dataset.l.split("|").map((t) => {
    const s = document.createElement("span");
    s.textContent = t;
    return s;
  });
  tip.replaceChildren(b, ...lines);
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  tip.style.left = Math.max(8, Math.min(x + 14, innerWidth - r.width - 8)) + "px";
  tip.style.top = (y + 18 + r.height > innerHeight ? y - r.height - 12 : y + 18) + "px";
}
for (const el of document.querySelectorAll("[data-v]")) {
  el.addEventListener("pointermove", (e) => show(el, e.clientX, e.clientY));
  el.addEventListener("pointerleave", () => (tip.hidden = true));
  el.addEventListener("focus", () => {
    if (!el.matches(":focus-visible")) return;
    const r = el.getBoundingClientRect();
    show(el, r.left + r.width / 2, r.top + r.height / 2);
  });
  el.addEventListener("blur", () => (tip.hidden = true));
}
addEventListener("keydown", (e) => e.key === "Escape" && (tip.hidden = true));
