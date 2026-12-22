// Draws the ```parallax blocks of the User Guide (flow, states, plot, compare, tabs, media) and
// runs its stories: a figure that stays in view while the prose scrolls, each section lighting
// its part. No library. A block that cannot be drawn stays on the page as its text, so the page
// reads without JavaScript too. tools/blocks.py checks the same blocks and reads the same YAML
// subset; test/test_blocks.py holds the two readers to the same answer.

const KEY = /^([A-Za-z_][\w-]*):(?:\s+(.*))?$/;

export function scalar(text) {
  if (text.length >= 2 && text[0] === text[text.length - 1] && "\"'".includes(text[0])) return text.slice(1, -1);
  if (text.startsWith("[") && text.endsWith("]")) {
    const inner = text.slice(1, -1).trim();
    return inner ? inner.split(",").map((part) => scalar(part.trim())) : [];
  }
  if (text === "true" || text === "false") return text === "true";
  if (/^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  return text;
}

export function parse(source) {
  const raw = source.split("\n");
  if (raw.length && raw[raw.length - 1] === "") raw.pop();
  const rows = raw.map((line, i) => [line.match(/^ */)[0].length, line.trim(), i + 1]);
  let pos = 0;
  const fail = (message) => { throw new Error(message); };
  const skip = () => {
    while (pos < rows.length && (!rows[pos][1] || rows[pos][1].startsWith("#"))) pos++;
    return pos < rows.length;
  };
  const isItem = (row) => row[1] === "-" || row[1].startsWith("- ");
  const literal = (indent) => {
    const lines = [];
    while (pos < rows.length && (!rows[pos][1] || rows[pos][0] > indent)) lines.push(raw[pos++]);
    while (lines.length && !lines[lines.length - 1].trim()) lines.pop();
    const cut = Math.min(...lines.filter((l) => l.trim()).map((l) => l.match(/^ */)[0].length), Infinity);
    return lines.map((l) => l.slice(Number.isFinite(cut) ? cut : 0)).join("\n");
  };
  const valueAfter = (rest, indent) => {
    if (rest === "|") return literal(indent);
    if (rest) {
      if (skip() && rows[pos][0] > indent) fail(`line ${rows[pos][2]}: this line is indented under a value that is already complete`);
      return scalar(rest);
    }
    return skip() && rows[pos][0] > indent ? node(rows[pos][0]) : null;
  };
  const mapping = (indent) => {
    const out = {};
    while (skip() && rows[pos][0] === indent) {
      const match = KEY.exec(rows[pos][1]);
      if (!match) fail(`line ${rows[pos][2]}: expected \`key: value\``);
      if (match[1] in out) fail(`line ${rows[pos][2]}: the key \`${match[1]}\` is given twice`);
      pos++;
      out[match[1]] = valueAfter((match[2] || "").trim(), indent);
    }
    if (skip() && rows[pos][0] > indent) fail(`line ${rows[pos][2]}: unexpected indentation`);
    return out;
  };
  const node = (indent) => {
    if (!isItem(rows[pos])) return mapping(indent);
    const items = [];
    while (skip() && rows[pos][0] === indent && isItem(rows[pos])) {
      const rest = rows[pos][1].slice(1).trim();
      if (KEY.test(rest)) {
        rows[pos][0] = indent + 2;
        rows[pos][1] = rest;
        items.push(mapping(indent + 2));
      } else {
        pos++;
        items.push(valueAfter(rest, indent));
      }
    }
    if (skip() && rows[pos][0] > indent) fail(`line ${rows[pos][2]}: unexpected indentation`);
    return items;
  };
  if (!skip()) fail("the block is empty");
  const data = node(rows[pos][0]);
  if (skip()) fail(`line ${rows[pos][2]}: this line is indented less than the block's first line`);
  return data;
}

// ---- y as an expression of x and one parameter: numbers, + - * / ** ^, brackets, a few functions.
const FUNCTIONS = { min: Math.min, max: Math.max, abs: Math.abs, sqrt: Math.sqrt, exp: Math.exp, log: Math.log,
  sin: Math.sin, cos: Math.cos, floor: Math.floor, ceil: Math.ceil, pow: Math.pow };

export function compile(text) {
  const tokens = text.match(/\d+\.?\d*|\.\d+|[A-Za-z_]\w*|\*\*|[-+*/^(),]/g) || [];
  let at = 0;
  const take = (token) => (tokens[at] === token ? (at++, true) : false);
  const sum = () => {
    let left = product();
    for (;;) {
      if (take("+")) { const a = left, b = product(); left = (env) => a(env) + b(env); }
      else if (take("-")) { const a = left, b = product(); left = (env) => a(env) - b(env); }
      else return left;
    }
  };
  const product = () => {
    let left = unary();
    for (;;) {
      if (take("*")) { const a = left, b = unary(); left = (env) => a(env) * b(env); }
      else if (take("/")) { const a = left, b = unary(); left = (env) => a(env) / b(env); }
      else return left;
    }
  };
  const unary = () => {
    if (take("-")) { const a = unary(); return (env) => -a(env); }
    const base = atom();
    if (take("**") || take("^")) { const power = unary(); return (env) => Math.pow(base(env), power(env)); }
    return base;
  };
  const atom = () => {
    const token = tokens[at++];
    if (token === "(") { const inner = sum(); take(")"); return inner; }
    if (/^[\d.]/.test(token || "")) { const value = Number(token); return () => value; }
    if (take("(")) {
      const args = [];
      if (!take(")")) { do args.push(sum()); while (take(",")); take(")"); }
      const fn = FUNCTIONS[token] || (() => NaN);
      return (env) => fn(...args.map((arg) => arg(env)));
    }
    return (env) => (token in env ? env[token] : NaN);
  };
  return sum();
}

// ---- drawing -----------------------------------------------------------------------------
const SVG = "http://www.w3.org/2000/svg";

function h(tag, attrs = {}, ...children) {
  const el = tag === "svg" || attrs.svg ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) if (name !== "svg" && value != null) el.setAttribute(name, value);
  el.append(...children.filter((child) => child != null && child !== ""));
  return el;
}

function siteRoot() {
  return new URL("../", import.meta.url);  // this file is <site>/javascripts/parallax.js
}

function codeLinks(item) {
  const repo = document.querySelector("a.md-source")?.href?.replace(/\/$/, "");
  const paths = [].concat(item.code || []);
  if (!paths.length) return null;
  const links = paths.map((path) => {
    const code = h("code", {}, path);
    return repo && repo.includes("github.com") ? h("a", { href: `${repo}/blob/HEAD/${path}` }, code) : code;
  });
  return h("p", { class: "px-code" }, "Code: ", ...links.flatMap((link, i) => (i ? [", ", link] : [link])));
}

// A picture made of parts (the steps of a flow, the states of a state picture). One part is
// selected: by a click, or by the story that holds the figure (the event parallax:highlight).
function partsFigure(kind, d, parts, extras) {
  const figure = h("figure", { class: `px px-${kind}`, "data-direction": d.direction || "right" });
  const detail = h("div", { class: "px-detail", "aria-live": "polite" });
  const list = h("ol", { class: "px-chain" });
  const buttons = parts.map((part) => {
    const button = h("button", { type: "button", class: "px-part", "data-part": part.id }, part.label);
    button.addEventListener("click", () => select(part.id));
    list.append(h("li", {}, button));
    return button;
  });
  const select = (id) => {
    const part = parts.find((p) => p.id === id);
    if (!part) return;
    buttons.forEach((button) => button.classList.toggle("is-active", button.dataset.part === id));
    detail.replaceChildren(h("strong", {}, part.label), part.text ? h("p", {}, part.text) : "", codeLinks(part) || "");
    extras.onSelect?.(id);
  };
  figure.addEventListener("parallax:highlight", (event) => select(event.detail));
  figure.append(...(extras.before || []), list, ...(extras.after || []), detail, d.title ? h("figcaption", {}, d.title) : "");
  select(parts[0].id);
  return { figure, list, buttons, select };
}

function flow(d) {
  const variants = d.variants || [];
  const switcher = variants.length ? h("div", { class: "px-switch", role: "group", "aria-label": "Variant" }) : null;
  const rails = d.forward || d.back
    ? [h("div", { class: "px-rails" }, d.forward ? h("span", { class: "px-forward" }, d.forward) : "", d.back ? h("span", { class: "px-back" }, d.back) : "")]
    : [];
  let shown = variants[0], ready = false;
  // A step that only another variant has: selecting it (a story does) switches to that variant.
  const reveal = (id) => {
    const only = [].concat(d.steps.find((step) => step.id === id)?.only || []);
    if (ready && only.length && !only.includes(shown)) show(only[0]);
  };
  const made = partsFigure("flow", d, d.steps, { before: [switcher, ...rails].filter(Boolean), onSelect: reveal });
  const show = (variant) => {
    shown = variant;
    d.steps.forEach((step, i) => {
      made.buttons[i].parentElement.hidden = Boolean(step.only) && ![].concat(step.only).includes(variant);
    });
    [...(switcher?.children || [])].forEach((b) => b.setAttribute("aria-pressed", String(b.textContent === variant)));
  };
  for (const name of variants) {
    const button = h("button", { type: "button" }, name);
    button.addEventListener("click", () => show(name));
    switcher.append(button);
  }
  ready = true;
  if (variants.length) show(variants[0]);
  return made.figure;
}

function states(d) {
  const moves = h("ul", { class: "px-moves" });
  const rows = d.transitions.map((move) => {
    const label = (id) => d.states.find((s) => s.id === id)?.label || id;
    const row = h("li", {}, `${label(move.from)} → ${label(move.to)}`, move.label ? h("span", {}, move.label) : "");
    moves.append(row);
    return row;
  });
  return partsFigure("states", d, d.states, {
    after: [moves],
    onSelect: (id) => rows.forEach((row, i) => row.classList.toggle("is-active", d.transitions[i].from === id)),
  }).figure;
}

function plot(d) {
  const W = 640, H = 320, box = { l: 58, r: 18, t: 16, b: 46 };
  const f = compile(d.expr);
  const sx = (x) => box.l + ((x - d.x.min) / (d.x.max - d.x.min)) * (W - box.l - box.r);
  const sy = (y) => H - box.b - ((y - d.y.min) / (d.y.max - d.y.min)) * (H - box.t - box.b);
  const s = (tag, attrs, ...kids) => h(tag, { svg: true, ...attrs }, ...kids);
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
  const draw = (value) => {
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
  const figure = h("figure", { class: "px px-plot" }, svg);
  if (d.param) {
    const start = d.param.value ?? d.param.min;
    const out = h("output", {}, String(start));
    const range = h("input", { type: "range", min: d.param.min, max: d.param.max, step: d.param.step ?? "any", value: start });
    range.addEventListener("input", () => { out.textContent = range.value; draw(Number(range.value)); });
    figure.append(h("label", { class: "px-slider" }, d.param.label || d.param.name, range, out));
    draw(Number(start));
  } else draw(0);
  figure.append(codeLinks(d) || "", d.title ? h("figcaption", {}, d.title) : "");
  return figure;
}

function compare(d) {
  const pane = (side) => {
    const p = d[side];
    const content = p.image ? h("img", { src: new URL(p.image, siteRoot()).href, alt: p.label }) : h("div", { class: "px-text" }, p.text);
    return h("div", { class: `px-pane px-${side}` }, content, h("span", { class: "px-tag" }, p.label));
  };
  const stage = h("div", { class: "px-stage" }, pane("before"), pane("after"));
  const range = h("input", { type: "range", min: 0, max: 100, value: 50, "aria-label": `From ${d.before.label} to ${d.after.label}` });
  range.addEventListener("input", () => stage.style.setProperty("--px-split", `${range.value}%`));
  const made = d.script ? h("p", { class: "px-code" }, "Made by ", h("code", {}, d.script)) : "";
  return h("figure", { class: "px px-compare" }, stage, range, made, d.title ? h("figcaption", {}, d.title) : "");
}

function tabs(d) {
  const bar = h("div", { class: "px-switch", role: "tablist" });
  const panes = d.tabs.map((tab, i) => {
    const pane = h("pre", { role: "tabpanel" }, h("code", { class: tab.lang ? `language-${tab.lang}` : null }, String(tab.text)));
    const button = h("button", { type: "button", role: "tab" }, tab.label);
    button.addEventListener("click", () => panes.forEach((other, j) => {
      other.pane.hidden = i !== j;
      other.button.setAttribute("aria-pressed", String(i === j));
    }));
    bar.append(button);
    return { pane, button };
  });
  const figure = h("figure", { class: "px px-tabs" }, bar, ...panes.map((p) => p.pane), d.title ? h("figcaption", {}, d.title) : "");
  panes[0].button.click();
  return figure;
}

function media(d) {
  const url = new URL(d.src, siteRoot()).href;
  const clip = /\.(mp4|webm)$/i.test(d.src)
    ? h("video", { src: url, controls: "", muted: "", loop: "", playsinline: "", preload: "metadata", "aria-label": d.caption })
    : h("img", { src: url, alt: d.caption, loading: "lazy" });
  return h("figure", { class: "px px-media" }, clip, h("figcaption", {}, d.caption, " ", h("span", { class: "px-code" }, "Made by ", h("code", {}, d.script), ".")));
}

const KINDS = { flow, states, plot, compare, tabs, media };

function drawBlocks() {
  for (const pre of document.querySelectorAll("pre.parallax-block")) {
    try {
      const data = parse(pre.textContent);
      if (!KINDS[data.kind]) throw new Error(`unknown kind ${data.kind}`);
      pre.replaceWith(KINDS[data.kind](data));
    } catch (error) {
      pre.title = `parallax: ${error.message}`;  // the text stays readable; check_docs.py names the fault
    }
  }
}

// A story: the section being read is the last one whose heading has passed a line a little
// below the middle of the screen. It is worked out from the scroll position on each frame; a
// band watched by an IntersectionObserver skips sections on a fast scroll and sticks between two.
const READING_LINE = 0.58;

function runStories() {
  const stories = [...document.querySelectorAll(".parallax-story")].map((story) => ({
    figure: story.querySelector(".parallax-figure"),
    sections: [...story.querySelectorAll(".parallax-steps :is(h2, h3, h4)[id]")],
    active: null,
  })).filter((story) => story.figure && story.sections.length);
  if (!stories.length) return;
  const update = () => {
    const line = window.innerHeight * READING_LINE;
    for (const story of stories) {
      let current = story.sections[0];
      for (const section of story.sections) if (section.getBoundingClientRect().top <= line) current = section;
      if (current.id === story.active) continue;
      story.active = current.id;
      story.sections.forEach((section) => section.classList.toggle("is-active", section === current));
      for (const part of story.figure.querySelectorAll("[data-part]")) part.classList.toggle("is-active", part.dataset.part === current.id);
      for (const target of story.figure.querySelectorAll("figure.px")) target.dispatchEvent(new CustomEvent("parallax:highlight", { detail: current.id }));
    }
  };
  let queued = false;
  const onScroll = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; update(); });
  };
  window.addEventListener("scroll", onScroll, { passive: true });
  window.addEventListener("resize", onScroll, { passive: true });
  update();
}

/* Ideas: a filter by top folder over the cards that tools/ideas.py writes. */
function filterIdeas() {
  const box = document.querySelector(".px-ideas");
  if (!box) return;
  const cards = [...box.querySelectorAll(".px-idea")];
  const counts = new Map();
  for (const card of cards) for (const top of card.dataset.where.split(" ").filter(Boolean)) counts.set(top, (counts.get(top) || 0) + 1);
  if (counts.size < 2) return;
  const bar = h("div", { class: "px-ideas-filter", role: "group", "aria-label": "Filter by folder" });
  const choose = (top) => {
    for (const card of cards) card.hidden = top !== "all" && !card.dataset.where.split(" ").includes(top);
    for (const button of bar.children) button.setAttribute("aria-pressed", String(button.dataset.top === top));
  };
  for (const [top, n] of [["all", cards.length], ...[...counts].sort()]) {
    const button = h("button", { type: "button", "data-top": top, "aria-pressed": String(top === "all") }, `${top} · ${n}`);
    button.addEventListener("click", () => choose(top));
    bar.append(button);
  }
  box.before(bar);
}

/* The User Guide's pages are its chapters: a number before each in the menu, in nav order, and
   "Chapter N" over the title of the page you read. */
function numberChapters() {
  const links = [...document.querySelectorAll(".md-sidebar--primary .md-nav__link[href]")]
    .filter((a) => /(^|\/)user-guide\//.test(new URL(a.href, location.href).pathname));
  const seen = new Map();
  for (const a of links) {
    const path = new URL(a.href, location.href).pathname;
    if (!seen.has(path)) seen.set(path, seen.size + 1);
    if (a.querySelector(".px-badge")) continue;
    a.prepend(h("span", { class: "px-badge", "aria-hidden": "true" }, String(seen.get(path))));
  }
  const number = seen.get(location.pathname.replace(/index\.html$/, ""));
  const title = document.querySelector(".md-content h1");
  if (number && title && !title.previousElementSibling?.classList.contains("px-kick")) title.before(h("div", { class: "px-kick" }, `Chapter ${number}`));
}

if (typeof document !== "undefined") {
  drawBlocks();
  runStories();
  filterIdeas();
  numberChapters();
}
