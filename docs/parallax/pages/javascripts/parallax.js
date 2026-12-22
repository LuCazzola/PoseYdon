// Draws the ```parallax blocks of the User Guide (flow, states, plot, compare, tabs, media) and
// runs its stories (story.js). No library. A block that cannot be drawn stays on the page as its text, so the page
// reads without JavaScript too. tools/blocks.py checks the same blocks and reads the same YAML
// subset; test/test_blocks.py holds the two readers to the same answer.

import * as KINDS from "./blocks/index.js";
import { h, siteRoot } from "./blocks/kit.js";
import { runStories } from "./story.js";

const KEY = /^([A-Za-z_][\w-]*):(?:\s+(.*))?$/;

export function scalar(text) {
  if (text.length >= 2 && text[0] === text[text.length - 1] && "\"'".includes(text[0])) return text.slice(1, -1);
  if (text.startsWith("[") && text.endsWith("]")) {
    const inner = text.slice(1, -1).trim();
    return inner ? splitList(inner).map((part) => scalar(part.trim())) : [];
  }
  if (text === "true" || text === "false") return text === "true";
  if (/^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  return text;
}

// The entries of an inline list: split at commas, except inside a quoted entry ("a, b").
function splitList(inner) {
  const parts = [];
  let part = "", quote = "";
  for (const ch of inner) {
    if (quote) { if (ch === quote) quote = ""; }
    else if ((ch === '"' || ch === "'") && !part.trim()) quote = ch;
    else if (ch === ",") { parts.push(part); part = ""; continue; }
    part += ch;
  }
  return [...parts, part];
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

/* The User Guide's pages are its chapters: a number before each in the menu, in nav order, and
   "Chapter N" over the title of the page you read; the home chapter (the one that opens on the
   logo) also names the guide: "User Guide · Chapter 1". */
const pagePath = (url) => new URL(url, location.href).pathname.replace(/index\.html$/, "");

function numberChapters() {
  const links = [...document.querySelectorAll(".md-sidebar--primary .md-nav__link[href]")]
    .filter((a) => !a.closest(".md-nav--secondary") && /(^|\/)user-guide\//.test(pagePath(a.href)));
  const seen = new Map();
  for (const a of links) {
    const path = pagePath(a.href);
    if (!seen.has(path)) seen.set(path, seen.size + 1);
    if (a.querySelector(".px-badge")) continue;
    a.prepend(h("span", { class: "px-badge", "aria-hidden": "true" }, String(seen.get(path))));
  }
  const section = links[0]?.closest(".md-nav__item--section");
  section?.classList.add("px-guide");  // the menu's guide: its label over the chapters, a line under them
  const number = seen.get(pagePath(location.href));
  const title = document.querySelector(".md-content h1");
  if (!number || !title || title.dataset.kicker || title.previousElementSibling?.classList.contains("px-kick")) return;
  const guide = section?.querySelector(":scope > .md-nav__link")?.textContent.trim();
  const home = document.querySelector(".md-content img.px-logo") && guide;
  title.before(h("div", { class: "px-kick" }, home ? `${guide} · Chapter ${number}` : `Chapter ${number}`));
}

/* A chapter, or any page whose title or sections carry data-kicker. The opening (the Code: or
   Source: line, the kicker, the title, the lead and the paragraphs before the first figure)
   becomes one header. The opening figure goes across under it (a flow in a line, or a figure in
   <div class="px-wide">: dark, or white with px-light), else in a dark card beside it; the home
   chapter's logo makes a white band of the header instead. Then each section takes one of three
   layouts: its text beside a card that holds its figures (a row), its text over a figure across
   (every figure in px-wide), or, with no figure, its kicker and title beside its text. The start
   page (px-start) is one narrow column instead: the logo over the header, each section's title
   over its text. */
const FIGURE = "figure.px, .mermaid, div:has(> svg.parallax-fig), div.highlight, div.px-wide, div.px-custom, table, .md-typeset__scrollwrap";
const DRAWING = "div:has(> svg.parallax-fig)";

function layoutChapter() {
  const body = document.querySelector(".md-content .md-typeset");
  if (!body || !body.querySelector(":scope > :is(h1, h2)[data-kicker], :scope > .parallax-story")) return;
  // The start page (index.md at the site's root, reached from the logo): one narrow column.
  const start = pagePath(location.href) === pagePath(siteRoot().href);
  body.classList.toggle("px-start", start);
  const children = [...body.children];
  let first = children.findIndex((el) => el.matches("h2, .parallax-story, .parallax-end"));
  if (first < 0) first = children.length;
  const opening = children.slice(0, first);
  const title = opening.find((el) => el.matches("h1"));
  const code = opening.find((el) => el.matches("p") && /^(Code|Source):/.test(el.textContent.trim()));
  const kick = opening.find((el) => el.matches(".px-kick"));
  const logo = opening.find((el) => el.matches("p:has(> img.px-logo)"));
  // A page without sections (such as Ideas) has no opening figure: its figures follow the header.
  const hero = first < children.length ? opening.find((el) => el !== logo && el.matches(FIGURE)) : null;
  if (code) {  // the paths read as chips side by side: the commas between them go
    code.classList.add("px-codeline");
    for (const node of [...code.childNodes]) if (node.nodeType === 3 && node.previousSibling?.nodeName === "CODE" && node.nextSibling?.nodeName === "CODE" && /^[\s,]*$/.test(node.textContent)) node.textContent = " ";
  }
  const follows = (el) => !hero || el.compareDocumentPosition(hero) & Node.DOCUMENT_POSITION_FOLLOWING;
  const rest = opening.filter((el) => ![code, kick, title, logo, hero].includes(el) && !el.matches(FIGURE) && follows(el));
  const head = h("header", { class: "px-head" });
  if (opening.length) opening[0].before(head);
  head.append(...[code, kick, title, ...rest].filter(Boolean));
  if (logo) {
    const band = h("section", { class: "px-intro" });
    head.before(band);
    band.append(logo, head);
  } else if (hero?.matches(".px-wide, figure.px-flow:not(.px-ring)")) {
    hero.classList.add(hero.matches(".px-light") ? "px-figb" : "px-hero");
  } else if (hero) {
    const row = h("section", { class: "px-row px-open" });
    const card = h("div", { class: "px-figb px-hero" });
    head.before(row);
    card.append(hero);
    row.append(head, card);
  }
  let section = null, rows = 0;
  const sections = [];
  for (const el of children.slice(first)) {
    if (el.matches("h2")) sections.push(section = [el]);
    else if (el.matches(".parallax-story, .parallax-end")) section = null;  // a story lays itself out
    else if (section && !el.matches(".md-source-file, footer")) section.push(el);
  }
  for (const parts of sections) {
    const [heading] = parts;
    const figures = parts.filter((el) => el.matches(FIGURE));
    const box = h("section", { class: "px-sec", "data-box": heading.dataset.box });
    heading.before(box);
    if (start) {  // the start page is one narrow column: each section's title over its text
      box.classList.add("px-plain");
      box.append(...parts);
      continue;
    }
    if (!figures.length) {  // no figure: the kicker and the title stand beside the text
      box.classList.add("px-aside");
      const side = h("div", { class: "px-aside-head" });
      const text = h("div", { class: "px-txt" });
      side.append(heading);
      text.append(...parts.slice(1));
      box.append(side, text);
      continue;
    }
    if (figures.every((el) => el.matches(".px-wide"))) {  // a figure across stands under the text
      box.classList.add("px-plain");
      box.append(...parts);
      continue;
    }
    // The figure goes right, then left, in turn; `data-figure="left"` or `"right"` on the
    // section's title sets the side.
    box.classList.add("px-row");
    const side = heading.dataset.figure || (rows % 2 ? "left" : "right");
    rows++;
    if (side === "left") box.classList.add("px-flip");
    const text = h("div", { class: "px-txt" });
    const card = h("div", { class: "px-figb" });
    // One drawing and one code block share the card side by side; a table is its own card.
    if (figures.length === 2 && figures.some((el) => el.matches(DRAWING)) && figures.some((el) => el.matches("div.highlight"))) card.classList.add("px-pair");
    if (figures.every((el) => el.matches("table, .md-typeset__scrollwrap"))) card.classList.add("px-bare");
    for (const el of parts) (figures.includes(el) ? card : text).append(el);
    box.append(text, card);
  }
}

/* A drawing whose frames take turns, outside a story: in an svg.parallax-fig with data-play="<ms>",
   the px-pose shapes show one after the other (shapes that share a data-part show together).
   With reduced motion the first frame stays. */
function playFrames() {
  const still = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
  for (const svg of document.querySelectorAll("svg.parallax-fig[data-play]")) {
    if (svg.closest(".parallax-story")) continue;
    const shapes = [...svg.querySelectorAll(".px-pose")];
    const key = (shape, i) => shape.dataset.part || String(i);
    const frames = [...new Set(shapes.map(key))];
    let at = 0;
    const show = () => shapes.forEach((shape, i) => shape.classList.toggle("is-active", key(shape, i) === frames[at]));
    show();
    if (still || frames.length < 2) continue;
    setInterval(() => { at = (at + 1) % frames.length; show(); }, Math.max(200, Number(svg.dataset.play) || 900));
  }
}

/* The Ideas entry of the menu shows how many ideas are open: the count of cards on its page. */
async function countIdeas() {
  const link = [...document.querySelectorAll(".md-sidebar--primary a.md-nav__link[href]")].find((a) => /(^|\/)ideas(\/|\.html)?$/.test(new URL(a.href, location.href).pathname.replace(/index\.html$/, "")));
  if (!link || link.querySelector(".px-count")) return;
  try {
    // The page holds one `cards` block (tools/ideas.py writes it): its cards are the ideas.
    const page = new DOMParser().parseFromString(await (await fetch(link.href)).text(), "text/html");
    const block = [...page.querySelectorAll("pre.parallax-block")].map((pre) => { try { return parse(pre.textContent); } catch { return null; } }).find((d) => d?.kind === "cards");
    const n = block ? [].concat(block.cards || []).length : 0;
    if (n) link.append(h("span", { class: "px-count" }, String(n)));
  } catch { /* offline or blocked: the menu stays without the count */ }
}

/* The menu: the section that holds the User Guide stays open; every other section folds to one
   link to its first page, and opens when the page you read is in it. */
function foldMenu() {
  for (const item of document.querySelectorAll(".md-nav--primary > .md-nav__list > .md-nav__item--section")) {
    const links = [...item.querySelectorAll("nav a.md-nav__link[href]")];
    if (!links.length || links.some((a) => /(^|\/)user-guide\//.test(new URL(a.href, location.href).pathname))) continue;
    if (item.querySelector(".md-nav__link--active")) continue;
    item.classList.add("px-folded");
    const label = item.querySelector(":scope > .md-nav__link");
    if (label) label.replaceWith(h("a", { class: "md-nav__link", href: links[0].getAttribute("href") }, label.textContent.trim()));
  }
}

/* On a wide screen the menu stays at the left edge. The wheel over it scrolls the menu alone: at
   the menu's end, or when the menu is short, the page stays still. */
function holdMenu() {
  const wrap = document.querySelector(".md-sidebar--primary .md-sidebar__scrollwrap");
  if (!wrap) return;
  const wide = matchMedia("(min-width: 76.25em)");
  wrap.addEventListener("wheel", (event) => {
    if (!wide.matches || event.ctrlKey) return;
    const down = event.deltaY > 0;
    const end = down ? wrap.scrollTop + wrap.clientHeight >= wrap.scrollHeight - 1 : wrap.scrollTop <= 0;
    if (end) event.preventDefault();
  }, { passive: false });
}

/* The top bar is hidden on a wide screen, so the menu carries its tools under the logo: a search
   field that opens the theme's own search (as Ctrl K and / do), and the light/dark switch, which
   presses the theme's own switch in the hidden bar, so the choice is kept from page to page. */
function menuTools() {
  const title = document.querySelector(".md-sidebar--primary .md-nav--primary > .md-nav__title");
  if (!title || title.parentElement.querySelector(".px-tools")) return;
  const tools = h("div", { class: "px-tools" });
  const search = document.querySelector(".md-header .md-search__button");
  if (search) {
    const open = h("button", { type: "button", class: "px-tools__search", "aria-label": "Search" },
      h("span", {}, "Search"), h("kbd", {}, "Ctrl K"));
    open.addEventListener("click", () => search.click());
    tools.append(open);
  }
  const palette = document.querySelector(".md-header [data-md-component='palette']");
  if (palette) {
    const shown = () => palette.querySelector("label:not([hidden])");
    const toggle = h("button", { type: "button", class: "px-tools__scheme" });
    const show = () => {
      const label = shown();
      toggle.replaceChildren(...(label ? [...label.querySelectorAll("svg")].map((svg) => svg.cloneNode(true)) : []));
      toggle.setAttribute("aria-label", label?.title || "Light or dark");
      toggle.title = label?.title || "";
    };
    toggle.addEventListener("click", () => { shown()?.click(); setTimeout(show, 50); });
    palette.addEventListener("change", () => setTimeout(show, 50));
    show();
    tools.append(toggle);
  }
  if (tools.children.length) title.after(tools);
  // The theme scrolls the menu to the page's entry. When that entry shows with the menu at its
  // top, the menu stays at its top, so the logo keeps its space.
  const wrap = document.querySelector(".md-sidebar--primary .md-sidebar__scrollwrap");
  const settle = () => {
    const active = [...(wrap?.querySelectorAll(".md-nav__link--active") || [])].find((a) => a.getClientRects().length);
    if (active && active.getBoundingClientRect().bottom - wrap.getBoundingClientRect().top + wrap.scrollTop <= wrap.clientHeight) wrap.scrollTop = 0;
  };
  if (!wrap) return;
  // The theme's own scroll comes a moment after the page loads: undo it once, unless the reader
  // has already moved the menu.
  const once = () => settle();
  wrap.addEventListener("scroll", once, { once: true });
  for (const kind of ["wheel", "touchstart", "keydown"]) wrap.addEventListener(kind, () => wrap.removeEventListener("scroll", once), { once: true });
  setTimeout(() => wrap.removeEventListener("scroll", once), 2000);
  requestAnimationFrame(settle);
}

if (typeof document !== "undefined") {
  drawBlocks();
  runStories();
  numberChapters();
  layoutChapter();
  playFrames();
  foldMenu();
  holdMenu();
  menuTools();
  countIdeas();
}
