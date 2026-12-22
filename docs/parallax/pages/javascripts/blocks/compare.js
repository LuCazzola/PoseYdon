// parallax component `compare`: drawn from a ```parallax block with `kind: compare`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/compare.css.
// Two panes on one stage; the slider uncovers `before` from the left over `after`. Each pane holds
// an image (made by a script), a short text, or an inline svg sketch; its `tone` tints its ground.
import { h, siteRoot, toneOf } from "./kit.js";

function content(p) {
  if (p.image) return h("img", { src: new URL(p.image, siteRoot()).href, alt: p.label });
  if (p.svg) {
    const box = h("div", { class: "px-sketch" });
    box.innerHTML = p.svg;
    const svg = box.querySelector("svg");
    if (svg) { svg.classList.add("parallax-fig"); svg.setAttribute("aria-hidden", "true"); }
    return box;
  }
  return h("div", { class: "px-text" }, p.text);
}

export default function draw(d) {
  const tones = { before: toneOf(d.before.tone) || "lead-1", after: toneOf(d.after.tone) || "lead-2" };
  const pane = (side) => h("div", { class: `px-pane px-${side}`, "data-tone": tones[side] }, content(d[side]));
  const labels = h("div", { class: "px-ends" },
    h("span", { "data-tone": tones.before }, d.before.label), h("span", { "data-tone": tones.after }, d.after.label));
  const stage = h("div", { class: "px-stage", "data-tone": tones.after, role: "img", "aria-label": `${d.before.label} on the left, ${d.after.label} on the right` },
    pane("after"), pane("before"), h("span", { class: "px-divider", "aria-hidden": "true" }));
  const range = h("input", { type: "range", min: 0, max: 100, value: 50, "aria-label": `From ${d.before.label} to ${d.after.label}` });
  range.addEventListener("input", () => stage.style.setProperty("--px-split", `${range.value}%`));
  const made = d.script ? h("p", { class: "px-code" }, "Made by ", h("code", {}, d.script)) : "";
  return h("figure", { class: "px px-compare" }, labels, stage, range,
    d.note ? h("p", { class: "px-compare-note" }, d.note) : "", made, d.title ? h("figcaption", {}, d.title) : "");
}
