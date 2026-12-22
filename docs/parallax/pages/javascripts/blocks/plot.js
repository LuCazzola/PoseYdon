// parallax component `plot`: drawn from a ```parallax block with `kind: plot`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/plot.css.
// With `y`: a curve y = expr(x) on two axes. Without `y`: a number line, where `marks` are dots;
// a mark whose `x` is an expression of the parameter moves with the slider and shows its value.
import { h, codeLinks } from "./kit.js";
import { compile } from "../parallax.js";

const s = (tag, attrs, ...kids) => h(tag, { svg: true, ...attrs }, ...kids);

// The digits a value shows: as many as the slider's step has.
const digits = (param) => (String(param?.step ?? "").split(".")[1] || "").length || (param ? 1 : 0);

function chart(d) {
  const W = 640, H = 320, box = { l: 58, r: 18, t: 16, b: 46 };
  const f = compile(d.expr);
  const sx = (x) => box.l + ((x - d.x.min) / (d.x.max - d.x.min)) * (W - box.l - box.r);
  const sy = (y) => H - box.b - ((y - d.y.min) / (d.y.max - d.y.min)) * (H - box.t - box.b);
  const curve = s("path", { class: "s1" });
  const svg = h("svg", { class: "parallax-fig", viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img",
    "aria-label": d.title || `${d.y.label} against ${d.x.label}` },
  s("line", { class: "grid", x1: box.l, y1: sy(d.y.max), x2: W - box.r, y2: sy(d.y.max) }),
  s("line", { class: "axis", x1: box.l, y1: sy(d.y.min), x2: W - box.r, y2: sy(d.y.min) }),
  s("line", { class: "axis", x1: box.l, y1: sy(d.y.min), x2: box.l, y2: sy(d.y.max) }),
  s("text", { class: "note", x: box.l, y: H - 26, "text-anchor": "middle" }, String(d.x.min)),
  s("text", { class: "note", x: W - box.r, y: H - 26, "text-anchor": "end" }, String(d.x.max)),
  s("text", { x: (box.l + W - box.r) / 2, y: H - 8, "text-anchor": "middle" }, d.x.label),
  s("text", { class: "note", x: box.l - 8, y: sy(d.y.min), "text-anchor": "end" }, String(d.y.min)),
  s("text", { class: "note", x: box.l - 8, y: sy(d.y.max) + 5, "text-anchor": "end" }, String(d.y.max)),
  s("text", { x: 14, y: (box.t + H - box.b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(box.t + H - box.b) / 2})` }, d.y.label),
  curve);
  const update = (value) => {
    let path = "", pen = false;
    for (let i = 0; i <= 200; i++) {
      const x = d.x.min + (i / 200) * (d.x.max - d.x.min);
      const y = f({ x, ...(d.param ? { [d.param.name]: value } : {}) });
      if (!Number.isFinite(y)) { pen = false; continue; }
      const clamped = Math.max(d.y.min, Math.min(d.y.max, y));
      path += `${pen ? "L" : "M"}${sx(x).toFixed(1)},${sy(clamped).toFixed(1)}`;
      pen = true;
    }
    curve.setAttribute("d", path);
  };
  return { svg, update, output: true };
}

function numberLine(d) {
  // The axis runs past both ends, so a dot at `min` or `max` sits whole on it.
  const W = 440, H = 90, L = 60, R = 410, y = 45;
  const sx = (x) => L + ((Math.max(d.x.min, Math.min(d.x.max, x)) - d.x.min) / (d.x.max - d.x.min)) * (R - L);
  const svg = h("svg", { class: "px-line-fig", viewBox: `0 0 ${W} ${H}`, width: "100%", role: "img",
    "aria-label": d.title || d.x.label || d.marks.map((m) => m.label).join(", ") },
  s("line", { class: "px-axis", x1: 30, y1: y, x2: W - 20, y2: y }));
  const moving = [];
  for (const mark of d.marks) {
    const free = typeof mark.x === "string";
    const dot = s("circle", { class: free ? "px-mark is-moving" : "px-mark", "data-tone": mark.tone || (free ? "lead-2" : "lead-1"), cy: y, r: free ? 10 : 8 });
    const label = s("text", { class: free ? "px-mark-value" : "px-mark-label", "data-tone": dot.getAttribute("data-tone"), y: free ? y - 21 : y + 33, "text-anchor": "middle" }, mark.label);
    svg.append(dot, label);
    if (free) moving.push({ f: compile(mark.x), dot, label, text: mark.label });
    else { dot.setAttribute("cx", sx(mark.x)); label.setAttribute("x", sx(mark.x)); }
  }
  // The moving marks after the fixed ones, so they lie on top.
  moving.forEach((m) => svg.append(m.dot, m.label));
  const update = (value) => {
    for (const m of moving) {
      const x = m.f({ [d.param?.name ?? "x"]: value });
      m.dot.setAttribute("cx", sx(x).toFixed(1));
      m.label.setAttribute("x", sx(x).toFixed(1));
      m.label.textContent = `${m.text} = ${x.toFixed(digits(d.param))}`;
    }
  };
  return { svg, update, output: false };
}

export default function draw(d) {
  const line = !d.y;
  const { svg, update, output } = line ? numberLine(d) : chart(d);
  const figure = h("figure", { class: `px px-plot${line ? " px-plot-line" : ""}` }, svg);
  if (d.param) {
    const start = d.param.value ?? d.param.min;
    const out = output ? h("output", {}, String(start)) : "";
    const range = h("input", { type: "range", min: d.param.min, max: d.param.max, step: d.param.step ?? "any", value: start });
    range.addEventListener("input", () => { if (out) out.textContent = range.value; update(Number(range.value)); });
    figure.append(h("label", { class: "px-slider" }, d.param.label || d.param.name, range, out));
    update(Number(start));
  } else update(0);
  figure.append(codeLinks(d) || "", d.title ? h("figcaption", {}, d.title) : "");
  return figure;
}
