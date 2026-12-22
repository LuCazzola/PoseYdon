// parallax component `flow`: drawn from a ```parallax block with `kind: flow`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/flow.css.
//
// Steps in order, in one of six arrangements (`layout`):
//   row      equal tiles side by side; the selected step's panel under them; `above`/`below` bars
//   down     a numbered list
//   cards    each step a card that shows its text; `forward`/`back` connectors, `ends` pills; in a
//            story each card is a reading anchor (data-step) that the story lights (parallax:highlight)
//   ring     a loop on a circle around `centre`; with `play`, a marker travels it and lights the step it passes
//   two-way  the way out left to right, the way back (`way: back`) right to left under it, `turn` between
//   tree     the first step at the top, the others hung under it on one line, each with its `value`
// A flow whose steps say nothing (no `text`, `code` or `fields`) is still: no buttons, no panel;
// a step with a `link` is then a link. `variants` switch which steps show (`only`).
import { h, codeChips, pageLink, SVG } from "./kit.js";

const reduced = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export default function draw(d) {
  const layout = d.layout || "row";
  const steps = d.steps;
  const says = steps.some((s) => s.text || s.code || s.fields);
  const pick = says && layout !== "cards";  // cards show their text in place: nothing to select
  const figure = h("figure", { class: `px px-flow${layout === "ring" ? " px-ring" : ""}`, "data-layout": layout,
    "data-still": pick ? null : "" });
  const detail = pick ? h("div", { class: "px-flow-detail", "aria-live": "polite" }) : null;
  // [step, element] for each step. Two steps may share an id when no variant shows both (one stage,
  // told per variant): the one shown is the one meant.
  const items = [];
  const visible = ([, el]) => !el.closest("[hidden]");
  const entry = (id) => items.find((it) => it[0].id === id && visible(it)) || items.find((it) => it[0].id === id);
  let current = null;

  // A step's element: a button when the flow has something to show for it, else a link or a box.
  const part = (step, cls, ...children) => {
    const attrs = { class: cls, "data-part": step.id, "data-tone": step.tone };
    const el = pick ? h("button", { type: "button", "aria-pressed": "false", ...attrs }, ...children)
      : step.link ? h("a", { href: pageLink(step.link).href, ...attrs }, ...children)
        : h("div", attrs, ...children);
    if (pick) el.addEventListener("click", () => { stopPlay(); select(step.id); });
    items.push([step, el]);
    return el;
  };
  const label = (step) => h("span", { class: "px-flow-label" }, String(step.label));
  const note = (step) => (step.note != null ? h("span", { class: "px-flow-note" }, String(step.note)) : "");
  const number = () => h("span", { class: "px-flow-n", "aria-hidden": "true" });

  const select = (id) => {
    const found = entry(id);
    if (!found || !pick) return;
    const step = found[0];
    reveal(step);
    current = id;
    for (const [{ id: key }, el] of items) {
      el.classList.toggle("is-active", key === id);
      el.setAttribute("aria-pressed", String(key === id));
    }
    detail.dataset.tone = step.tone || "";
    detail.replaceChildren(...panel(step));
  };

  // ---- variants: which steps show --------------------------------------------------------
  const variants = [].concat(d.variants || []).map((v) => (typeof v === "object" && v ? v : { label: String(v) }));
  let shown = null;
  const vnote = h("p", { class: "px-flow-vnote" });
  const switcher = h("div", { class: "px-switch", role: "group", "aria-label": d.variants_label || "Variant" });
  function show(name) {
    shown = name;
    for (const [step, el] of items) {
      (el.closest("li") || el).toggleAttribute("hidden", only(step).length > 0 && !only(step).includes(name));
    }
    for (const button of switcher.children) button.setAttribute("aria-pressed", String(button.dataset.variant === name));
    vnote.textContent = variants.find((v) => v.label === name)?.note || "";
    vnote.hidden = !vnote.textContent;
    renumber();
    if (current && !items.some((it) => it[0].id === current && visible(it))) select(items.find(visible)[0].id);
    figure.dispatchEvent(new CustomEvent("parallax:variant", { bubbles: true, detail: name }));
  }
  // A step that only another variant has: selecting it (a story does) switches to that variant.
  function reveal(step) {
    if (shown != null && only(step).length && !only(step).includes(shown)) show(only(step)[0]);
  }
  function renumber() {
    let n = 0;
    for (const el of figure.querySelectorAll(".px-flow-n")) {
      if (!el.closest("[hidden]")) el.textContent = `${++n}${layout === "cards" ? "." : ""}`;
    }
  }

  // ---- the arrangement ------------------------------------------------------------------
  let body, stopPlay = () => {};
  if (layout === "ring") ({ body, stopPlay } = ring(d, steps, part, items, pick, select));
  else if (layout === "two-way") body = twoWay(d, steps, part, label, note);
  else if (layout === "tree") body = tree(steps, part, label, note);
  else if (layout === "cards") body = cards(d, steps, part, number);
  else {
    body = h("ol", { class: "px-flow-list" });
    for (const step of steps) {
      const el = part(step, "px-flow-step", number(), layout === "down" ? h("span", { class: "px-flow-words" }, label(step), note(step)) : label(step),
        layout === "down" ? "" : note(step));
      body.append(h("li", { "data-only": only(step).join("|") || null }, el));
    }
  }

  const head = [];
  if (variants.length) {
    for (const v of variants) {
      const button = h("button", { type: "button", "data-variant": v.label, "aria-pressed": "false" }, v.label);
      button.addEventListener("click", () => show(v.label));
      switcher.append(button);
    }
    head.push(h("div", { class: "px-flow-variants" }, d.variants_label ? h("span", { class: "px-flow-vlabel" }, String(d.variants_label)) : "", switcher), vnote);
  }
  figure.append(...head, bar(d.above), body, bar(d.below), detail || "", d.title ? h("figcaption", {}, String(d.title)) : "");

  // The story that holds the figure names the section being read (parallax:highlight): the step
  // of that id is selected, or, in cards, lit as the one being read.
  figure.addEventListener("parallax:highlight", (event) => {
    const id = event.detail;
    if (pick) { if (entry(id)) { stopPlay(); select(id); } return; }
    const found = entry(id);
    if (found) reveal(found[0]);
    for (const [{ id: key }, el] of items) el.classList.toggle("is-active", key === id);
  });

  if (variants.length) show(variants[0].label);
  else renumber();
  if (pick) select(entry(d.selected) ? d.selected : items.find(visible)[0].id);
  return figure;
}

const only = (step) => [].concat(step.only || []).map(String);

// The panel of the selected step: its label and text; beside them its code, its `fields` and its link.
function panel(step) {
  const main = h("div", { class: "px-flow-dmain" }, h("strong", { class: "px-flow-dtitle" }, String(step.label)),
    step.text ? h("p", {}, String(step.text)) : "");
  const side = h("div", { class: "px-flow-dside" });
  const code = codeChips(step);
  if (code.length) side.append(h("div", {}, h("b", {}, "Code"), h("span", { class: "px-flow-mono" }, ...code.flatMap((c, i) => (i ? [" · ", c] : [c])))));
  for (const [key, value] of Object.entries(step.fields || {})) {
    side.append(h("div", {}, h("b", {}, key), h("span", { class: "px-flow-mono" }, String(value))));
  }
  if (step.link) {
    const page = pageLink(step.link);
    const name = page.title ? (page.chapter ? `Chapter ${page.chapter}: ${page.title}` : page.title) : String(step.link).replace(/^#/, "");
    side.append(h("a", { class: "px-flow-more", href: page.href }, `${name} →`));
  }
  return side.children.length ? [main, side] : [main];
}

// A bar over or under the steps: what frames them all (a config that names them, a check that judges them).
function bar(item) {
  if (!item) return "";
  const page = item.link ? pageLink(item.link) : null;
  const name = page ? (page.chapter ? `chapter ${page.chapter}` : page.title || String(item.link)) : null;
  return h("div", { class: "px-flow-bar" },
    h("span", {}, h("b", {}, String(item.label)), " · ", ...codeChips(item).flatMap((c) => [c, " "]), item.text ? String(item.text) : ""),
    page ? h("a", { class: "px-flow-bar-link", href: page.href }, name) : "");
}

// cards: the steps as cards down the column, each with its number, its label in the code face,
// its `tag` and its text; with `forward`/`back`, a twin arrow between every two; `ends` before and after.
function cards(d, steps, part, number) {
  const list = h("ol", { class: "px-flow-cards", "data-links": d.forward || d.back ? "" : null });
  const link = () => h("li", { class: "px-flow-link", "aria-hidden": "true" },
    d.forward ? h("span", { class: "px-flow-fwd" }, h("span", {}, String(d.forward)), h("i", {})) : "",
    d.back ? h("span", { class: "px-flow-bwd" }, h("i", {}), h("span", {}, String(d.back))) : "");
  const end = (e) => (e ? h("li", { class: "px-flow-end" }, h("strong", {}, String(e.label ?? e)), e.note ? h("span", {}, String(e.note)) : "") : "");
  const ends = [].concat(d.ends || []);
  const links = Boolean(d.forward || d.back);
  if (ends[0]) list.append(end(ends[0]), links ? link() : "");
  steps.forEach((step, i) => {
    const card = part(step, "px-flow-card",
      h("span", { class: "px-flow-head" }, number(), h("code", {}, String(step.label)),
        step.tag != null ? h("span", { class: "px-flow-tag" }, String(step.tag)) : ""),
      step.text ? h("span", { class: "px-flow-text" }, String(step.text)) : "");
    card.dataset.step = step.id;  // a reading anchor of the story that holds it, with what its figure says then
    if (step.caption != null) card.dataset.caption = String(step.caption);
    if (step.state != null) card.dataset.state = String(step.state);
    const li = h("li", { "data-only": only(step).join("|") || null }, card);
    list.append(li);
    // The connector after a card belongs to it, so it hides with it.
    if (links && (i < steps.length - 1 || ends[1])) li.append(link());
  });
  if (ends[1]) list.append(end(ends[1]));
  return list;
}

// two-way: the way out on top, left to right; the way back under it, right to left. Each step's
// `via` labels the arrow into it (one line over the arrow, a second under it).
function twoWay(d, steps, part, label, note) {
  const out = steps.filter((s) => s.way !== "back"), back = steps.filter((s) => s.way === "back");
  const row = (list, cls, arrow) => {
    const el = h("div", { class: `px-flow-row ${cls}` });
    list.forEach((step, i) => {
      if (i) {
        const via = [].concat(step.via || []).map(String);
        el.append(h("span", { class: "px-flow-via", "aria-hidden": "true" }, h("span", {}, via[0] || ""), h("b", {}, arrow), h("span", {}, via[1] || "")));
      }
      el.append(part(step, "px-flow-box", label(step), note(step)));
    });
    return el;
  };
  const words = (text, cls) => (text ? h("div", { class: `px-flow-way ${cls}` }, String(text)) : "");
  return h("div", { class: "px-flow-two", style: `--n: ${Math.max(out.length, 1)}` },
    words(d.forward, "is-out"), row(out, "is-out", "→"),
    d.turn ? h("div", { class: "px-flow-turn" }, h("span", {}, "↓", h("span", {}, String(d.turn)), "↓")) : "",
    back.length ? row(back, "is-back", "←") : "", words(d.back, "is-back"));
}

// tree: the first step is the root; the others hang under it, one under the other, on one line.
function tree(steps, part, label, note) {
  const [root, ...rest] = steps;
  const value = (step) => (step.value != null ? h("span", { class: "px-flow-value" }, String(step.value)) : "");
  const branches = h("ol", { class: "px-flow-branches" });
  for (const step of rest) {
    branches.append(h("li", { "data-only": only(step).join("|") || null },
      part(step, "px-flow-branch", h("span", { class: "px-flow-words" }, label(step), note(step)), value(step))));
  }
  return h("div", { class: "px-flow-tree" }, part(root, "px-flow-root", h("span", { class: "px-flow-words" }, label(root), note(root)), value(root)), branches);
}

// ring: the steps stand on a circle, the first at the top, clockwise, the centre's words inside.
// With `play`, a marker goes round (about 16 s a lap) and lights the step whose arc it is on,
// until the reader picks a step; with reduced motion it stays on the first.
function ring(d, steps, part, items, pick, select) {
  const n = steps.length, cx = 220, cy = 170, r = 120;
  const svg = h("svg", { svg: true, class: "px-flow-ring", viewBox: "0 0 440 340", role: "img",
    "aria-label": `${d.title || "A loop"}: ${steps.map((s) => s.label).join(", ")}, and round again.` });
  const s = (tag, attrs, ...kids) => { const el = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v); el.append(...kids); return el; };
  svg.append(s("circle", { class: "px-flow-track", cx, cy, r }));
  const dot = d.play ? s("circle", { class: "px-flow-marker", r: 7, cx, cy: cy - r }) : null;
  if (dot) svg.append(dot);
  const at = (i) => { const a = -Math.PI / 2 + (i * 2 * Math.PI) / n; return [cx + Math.cos(a) * r, cy + Math.sin(a) * r]; };
  steps.forEach((step, i) => {
    const [x, y] = at(i);
    const g = s("g", { class: "px-flow-node", "data-part": step.id, "data-tone": step.tone || "" },
      s("rect", { x: x - 62, y: y - 22, width: 124, height: 44, rx: 10 }),
      s("text", { class: "px-flow-nlabel", x, y: step.note != null ? y - 2 : y + 4.5, "text-anchor": "middle" }, String(step.label)),
      step.note != null ? s("text", { class: "px-flow-nnote", x, y: y + 13, "text-anchor": "middle" }, String(step.note)) : "");
    if (pick) {
      g.setAttribute("role", "button");
      g.setAttribute("tabindex", "0");
      g.setAttribute("aria-label", String(step.label));
      g.addEventListener("click", () => { stop(); select(step.id); });
      g.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); stop(); select(step.id); } });
    }
    items.push([step, g]);
    svg.append(g);
  });
  if (d.centre) svg.append(s("text", { class: "px-flow-centre", x: cx, y: d.centre_note ? cy - 4 : cy + 5, "text-anchor": "middle" }, String(d.centre)));
  if (d.centre_note) svg.append(s("text", { class: "px-flow-cnote", x: cx, y: cy + 16, "text-anchor": "middle" }, String(d.centre_note)));
  // The step whose arc (half a step either side of it) holds the marker is lit.
  let last = -1;
  const light = (angle) => {
    const lit = Math.floor(((angle + Math.PI / n) % (2 * Math.PI)) / ((2 * Math.PI) / n)) % n;
    if (lit === last) return;
    last = lit;
    if (pick) select(steps[lit].id);
    else for (const [{ id: key }, el] of items) el.classList.toggle("is-active", key === steps[lit].id);
  };
  let frame = 0;
  const stop = () => { cancelAnimationFrame(frame); frame = -1; };
  if (d.play) {
    light(0);
    if (!reduced()) {
      const start = performance.now();
      const tick = (now) => {
        if (frame < 0) return;
        const angle = (((now - start) / 1000) * 0.4) % (2 * Math.PI);  // 0.4 rad/s: a lap in about 16 s
        dot.setAttribute("cx", (cx + Math.sin(angle) * r).toFixed(1));
        dot.setAttribute("cy", (cy - Math.cos(angle) * r).toFixed(1));
        light(angle);
        frame = requestAnimationFrame(tick);
      };
      frame = requestAnimationFrame(tick);
    }
  }
  return { body: svg, stopPlay: stop };
}
