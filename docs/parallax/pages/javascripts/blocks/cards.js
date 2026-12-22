// parallax component `cards`: drawn from a ```parallax block with `kind: cards`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/cards.css.
import { h, codeLinks, toneOf } from "./kit.js";

// Cards: a few parts side by side, each with a title, its choices as chips (the chosen ones
// filled) and a line of text. A tone colours one edge of the card.
//   layout: grid (side by side), list (one column, the title on the line of its text),
//           stack (one column, the title over its text)
//   edge:   top | left | none: where the tone shows (grid: top, list and stack: left)
//   titles: code: the titles in the code face
//   from:   chapters: one card per page that follows this one in its menu section, as a link
//   filter: tags | folder: pills over the cards, one per tag (or per top folder of the tags)
//   clamp:  N: a text longer than N characters is cut, with a button that shows the rest
export default function draw(d) {
  const layout = ["list", "stack"].includes(d.layout) ? d.layout : "grid";
  const edge = ["top", "left", "none"].includes(d.edge) ? d.edge : layout === "grid" ? "top" : "left";
  const grid = h("div", { class: "px-cards", "data-layout": d.from ? "chapters" : layout, "data-edge": d.from ? "none" : edge,
    "data-titles": d.titles === "code" ? "code" : null, "data-clamp": d.clamp ? "" : null });
  const figure = h("figure", { class: "px px-cards-fig" });
  const cards = d.from === "chapters" ? chapters() : [].concat(d.cards || []).map((item) => card(item, layout, Number(d.clamp) || 0));
  grid.append(...cards.map(([el]) => el));
  figure.append(d.filter ? filterBar(d.filter, cards) : "", grid, d.title ? h("figcaption", {}, d.title) : "");
  return figure;
}

// Text with `code` spans, as Markdown writes them.
function inline(text) {
  return String(text).split(/(`[^`]+`)/).filter(Boolean)
    .map((part) => (part.length > 2 && part[0] === "`" && part.at(-1) === "`" ? h("code", {}, part.slice(1, -1)) : part));
}

function card(item, layout, clamp) {
  const el = h("article", { class: "px-card", "data-tone": toneOf(item.tone), id: item.id || null });
  const picked = new Set([].concat(item.picked || []).map(String));
  const chips = [].concat(item.chips || []).map((chip) => h("span", { class: "px-chip", "data-picked": String(picked.has(String(chip))) }, String(chip)));
  const tags = [].concat(item.tags || []).map(String);
  const title = item.title != null ? h("strong", { class: "px-card-title" }, String(item.title)) : null;
  const text = item.text != null ? h("p", { class: "px-card-text" }) : null;
  if (item.badge != null || item.meta != null) {
    el.append(h("div", { class: "px-card-head" }, item.badge != null ? h("span", { class: "px-card-badge" }, String(item.badge)) : "",
      item.meta != null ? h("span", { class: "px-card-meta" }, String(item.meta)) : ""));
  }
  if (layout === "list" && title && text) text.append(title, h("span", { class: "px-card-sep" }, " · "));
  else if (title) el.append(title);
  if (chips.length) el.append(h("div", { class: "px-chips" }, ...chips));
  if (tags.length) el.append(h("div", { class: "px-card-tags" }, ...tags.map((tag) => h("code", {}, tag))));
  if (text) {
    const full = String(item.text);
    const body = h("span", {});
    text.append(body);
    el.append(text);
    // A long text is cut at a word near `clamp`; one button opens and closes it.
    if (clamp && full.length > clamp + 20) {
      const cut = full.slice(0, clamp);
      const short = `${cut.slice(0, cut.lastIndexOf(" ") > 0 ? cut.lastIndexOf(" ") : clamp)} …`;
      const more = h("button", { type: "button", class: "px-card-more", "aria-expanded": "false" });
      const show = (open) => {
        body.replaceChildren(...inline(open ? full : short));
        more.setAttribute("aria-expanded", String(open));
        more.textContent = open ? "Show less" : "Read the whole text";
      };
      more.addEventListener("click", () => show(more.getAttribute("aria-expanded") !== "true"));
      show(false);
      el.append(more);
    } else body.append(...inline(full));
  }
  const code = codeLinks(item);
  if (code) el.append(code);
  // A link to the card's anchor (#id) arrived before the card was drawn: go to it now, opened.
  if (item.id && decodeURIComponent(location.hash.slice(1)) === item.id) {
    el.querySelector(".px-card-more")?.click();
    requestAnimationFrame(() => el.scrollIntoView({ block: "start" }));
  }
  return [el, tags];
}

// The pages that follow this one in its section of the menu, each a card that links to it:
// its number in the section, its title, and the `description` of its front matter (read from
// the page itself, so the card says what the page says of itself). The next page stands out.
function chapters() {
  const here = location.pathname.replace(/index\.html$/, "");
  const path = (a) => new URL(a.href, location.href).pathname.replace(/index\.html$/, "");
  const mine = [...document.querySelectorAll(".md-sidebar--primary a.md-nav__link[href]")].find((a) => path(a) === here);
  const list = mine?.closest("ul.md-nav__list");
  if (!list) return [];
  const links = [...list.querySelectorAll(":scope > li > a.md-nav__link[href]")];
  const at = links.indexOf(mine.closest("li").querySelector(":scope > a.md-nav__link"));
  return links.slice(at + 1).map((a, i) => {
    const name = [...a.childNodes].filter((n) => !n.classList?.contains("px-badge")).map((n) => n.textContent).join("").trim();
    const text = h("span", { class: "px-card-text" });
    const el = h("a", { class: "px-card", href: a.href, "data-next": i === 0 ? "true" : null },
      h("span", { class: "px-card-number", "aria-hidden": "true" }, String(at + 2 + i)),
      h("span", { class: "px-card-body" }, h("strong", { class: "px-card-title" }, name), text));
    fetch(a.href).then((r) => r.text()).then((html) => {
      const meta = new DOMParser().parseFromString(html, "text/html").querySelector('meta[name="description"]');
      if (meta?.content) text.textContent = meta.content;
    }).catch(() => { /* offline: the card keeps its title */ });
    return [el, []];
  });
}

// Pills over the cards: `all`, then one per value with the number of cards that have it.
function filterBar(by, cards) {
  const valuesOf = (tags) => [...new Set(by === "folder" ? tags.map((t) => t.replace(/^[./]+/, "").split("/")[0]) : tags)];
  const values = cards.map(([, tags]) => valuesOf(tags));
  const counts = new Map();
  for (const list of values) for (const v of list) counts.set(v, (counts.get(v) || 0) + 1);
  const bar = h("div", { class: "px-switch", role: "group", "aria-label": by === "folder" ? "Filter by folder" : "Filter by tag" });
  const choose = (value) => {
    cards.forEach(([el], i) => { el.hidden = value !== "all" && !values[i].includes(value); });
    for (const button of bar.querySelectorAll("button")) button.setAttribute("aria-pressed", String(button.dataset.value === value));
  };
  for (const [value, n] of [["all", cards.length], ...[...counts].sort(([a], [b]) => a.localeCompare(b))]) {
    const button = h("button", { type: "button", "data-value": value, "aria-pressed": String(value === "all") }, `${value} · ${n}`);
    button.addEventListener("click", () => choose(value));
    bar.append(button);
  }
  // The label sits inside the group, so it stays on the line of the first pills.
  if (by === "folder") bar.prepend(h("span", { class: "px-cards-filter-label" }, "Where"));
  return h("div", { class: "px-cards-filter" }, bar);
}
