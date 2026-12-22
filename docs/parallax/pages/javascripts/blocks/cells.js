// parallax component `cells`: drawn from a ```parallax block with `kind: cells`;
// checked by tools/blocks.py. Its look is stylesheets/blocks/cells.css.
import { h, codeLinks, toneOf } from "./kit.js";

// Cells: a row of cells marked by what they hold. Two forms.
// - `groups`: one row in named groups (the fields of a record, the numbers of a vector). A click
//   on a group's cells or on its chip selects it: its cells stay full, the rest fade, and the
//   panel under the chips says what it holds.
// - `cases`: rows per case, each cell a letter of the `legend`. With `steps`, the cells form under
//   a slider and a run button: stripes over the cells fade as the steps go down (`noise: fade`),
//   or the cells form one by one (`noise: cells`). A mark with `fixed` is never noisy; a mark with
//   `ramp` shades a run of its cells from one tone to the other, eased.
export default function draw(d) {
  return d.groups ? groups(d) : cases(d);
}

const caption = (d) => (d.title ? h("figcaption", {}, d.title) : "");
const still = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function groups(d) {
  const strip = h("div", { class: "px-cells-strip", role: "group", "aria-label": d.title || "A row of cells in groups" });
  const chips = h("div", { class: "px-cells-chips", role: "group", "aria-label": "Groups" });
  const detail = h("p", { class: "px-cells-detail", "aria-live": "polite" });
  const select = (group) => {
    for (const cell of strip.children) cell.classList.toggle("is-active", cell.dataset.part === group.id);
    for (const chip of chips.children) chip.setAttribute("aria-pressed", String(chip.dataset.part === group.id));
    // The name links to the code that fills the group, when the repository is on GitHub.
    const link = codeLinks({ code: [].concat(group.code || [])[0] })?.querySelector("a");
    const name = h("code", { class: "px-cells-name" }, group.label);
    detail.replaceChildren(link ? h("a", { href: link.href }, name) : name, group.text ? ` · ${group.text}` : "");
  };
  for (const group of d.groups) {
    for (let i = 0; i < group.width; i++) {
      const cell = h("button", { type: "button", class: "px-cell", "data-part": group.id, "data-tone": toneOf(group.tone), "aria-label": `${group.label}, ${i + 1} of ${group.width}` });
      cell.addEventListener("click", () => select(group));
      strip.append(cell);
    }
    const chip = h("button", { type: "button", "data-part": group.id, "data-tone": toneOf(group.tone) }, `${group.label} · ${group.width}`);
    chip.addEventListener("click", () => select(group));
    chips.append(chip);
  }
  const figure = h("figure", { class: "px px-cells-fig", "data-form": "groups" }, strip, chips, detail, caption(d));
  figure.addEventListener("parallax:highlight", (event) => { const g = d.groups.find((x) => x.id === event.detail); if (g) select(g); });
  select(d.groups.find((g) => g.id === d.selected) || d.groups[0]);
  return figure;
}

const smooth = (u) => 0.5 * (1 + Math.sin(Math.PI * (u - 0.5)));  // a sine ease, 0 to 1

function cases(d) {
  const legend = d.legend;
  const steps = Number(d.steps) || 0;
  const noise = d.noise === "cells" ? "cells" : "fade";
  const bar = d.cases.length > 1 ? h("div", { class: "px-switch px-modes", role: "group", "aria-label": "Cases" }) : null;
  const text = h("p", { class: "px-cells-text", "aria-live": "polite" });
  const rows = h("div", { class: "px-cells" });
  let current = d.cases.find((c) => c.label === d.selected) || d.cases[0], left = steps, timer = null;
  let out = null, range = null, run = null;

  // One cell: its tone (or the two tones of a ramp, the second laid over the first at the eased
  // share), and the stripes of the noise still in it.
  const cell = (mark, letter, share, formed) => {
    const [from, to] = [].concat(mark.ramp || []);
    const el = h("span", { class: "px-cell", "data-tone": toneOf(mark.ramp ? from : mark.tone), title: mark.label || letter });
    if (mark.ramp) el.append(h("span", { class: "px-cell-mix", "data-tone": toneOf(to), style: `opacity:${share.toFixed(3)}` }));
    if (steps && !mark.fixed) el.append(h("span", { class: "px-cell-noise", style: `opacity:${noise === "fade" ? (left / steps).toFixed(2) : formed ? 0 : 1}` }));
    return el;
  };
  const paint = () => {
    rows.replaceChildren(...[].concat(current.rows || []).map((row) => {
      const pattern = [...String(row.cells)];
      const strip = h("div", { class: "px-cells-strip" }, ...pattern.map((letter, i) => {
        const mark = legend[letter] || {};
        let start = i, end = i;  // the run of this letter, for a ramp
        while (start > 0 && pattern[start - 1] === letter) start--;
        while (end < pattern.length - 1 && pattern[end + 1] === letter) end++;
        const share = end > start ? smooth((i - start) / (end - start)) : 0;
        const formed = (i * 7919) % pattern.length >= Math.round((left / steps) * pattern.length);
        return cell(mark, letter, share, formed);
      }));
      return h("div", { class: "px-cells-row" }, row.label ? h("span", { class: "px-cells-label" }, row.label) : "", strip);
    }));
    text.textContent = current.text || "";
    if (out) out.textContent = `${left} of ${steps} steps`;
    if (range) range.value = left;
  };
  const stop = () => { clearInterval(timer); timer = null; if (run) run.textContent = d.run || "Run"; };
  const controls = [];
  if (steps) {
    out = h("output", {});
    range = h("input", { type: "range", min: 0, max: steps, value: steps, "aria-label": d.slider || "steps left" });
    range.addEventListener("input", () => { left = Number(range.value); paint(); });
    run = h("button", { type: "button", class: "px-run" }, d.run || "Run");
    // Run walks the steps down in about 3 s and reads Pause meanwhile; with reduced motion it
    // jumps to the end.
    run.addEventListener("click", () => {
      if (timer) return stop();
      if (still()) { left = 0; return paint(); }
      left = steps;
      paint();
      run.textContent = "Pause";
      const by = Math.max(1, Math.round(steps / 50));
      timer = setInterval(() => { left = Math.max(0, left - by); paint(); if (!left) stop(); }, 60);
    });
    controls.push(h("div", { class: "px-cells-controls" }, run, h("label", { class: "px-slider" }, d.slider || "steps left", range, out)));
  }
  for (const item of bar ? d.cases : []) {
    const button = h("button", { type: "button", "aria-pressed": String(item === current) }, item.label);
    button.addEventListener("click", () => {
      current = item;
      left = steps;  // a new case starts from full noise; a run goes on
      for (const b of bar.children) b.setAttribute("aria-pressed", String(b === button));
      paint();
    });
    bar.append(button);
  }
  const key = d.key === "words" ? "" : h("p", { class: "px-cells-key" }, ...Object.values(legend).flatMap((mark, i) => [
    i ? " · " : "", h("span", { class: "px-swatch", "data-tone": toneOf([].concat(mark.ramp || mark.tone)[0]) }), ` ${mark.label}`]));
  paint();
  return h("figure", { class: "px px-cells-fig", "data-form": "cases" }, bar || "", text, rows, ...controls, key, caption(d));
}
