// Shared by the components in this folder: one helper to make elements, the code links, the
// picture made of parts that flow and states share, and the tones.
// ---- drawing -----------------------------------------------------------------------------
export const SVG = "http://www.w3.org/2000/svg";

export function h(tag, attrs = {}, ...children) {
  const el = tag === "svg" || attrs.svg ? document.createElementNS(SVG, tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(attrs)) if (name !== "svg" && value != null) el.setAttribute(name, value);
  el.append(...children.filter((child) => child != null && child !== ""));
  return el;
}

export function siteRoot() {
  return new URL("../../", import.meta.url);  // this file is <site>/javascripts/blocks/kit.js
}

// The paths an item cites (`code`), one <code> each, a link to the file when the repository is on GitHub.
export function codeChips(item) {
  const repo = document.querySelector("a.md-source")?.href?.replace(/\/$/, "");
  return [].concat(item.code || []).map((path) => {
    const code = h("code", {}, path);
    return repo && repo.includes("github.com") ? h("a", { href: `${repo}/blob/HEAD/${path}` }, code) : code;
  });
}

export function codeLinks(item) {
  const links = codeChips(item);
  if (!links.length) return null;
  return h("p", { class: "px-code" }, "Code: ", ...links.flatMap((link, i) => (i ? [", ", link] : [link])));
}

// A page named as a block names it: `#anchor`, or a path from the pages folder
// (`user-guide/setup.md#install`). Gives its address, and its title and chapter number as the
// menu shows them (the chapter: its place among the User Guide's pages), when the menu has it.
export function pageLink(path) {
  if (/^(#|[a-z][\w+.-]*:)/i.test(path)) return { href: path, title: null, chapter: null };
  const [file, hash] = String(path).split("#");
  const stem = file.replace(/\.md$/, "");
  const flat = Boolean(document.querySelector(".md-nav__link[href$='.html']"));  // use_directory_urls: false
  const index = stem === "index" || stem.endsWith("/index");
  const page = flat ? `${stem}.html` : index ? stem.slice(0, -5) : `${stem}/`;
  const url = new URL(page, siteRoot());
  const key = (p) => p.replace(/index\.html$/, "").replace(/\.html$/, "/");
  const links = [...document.querySelectorAll(".md-sidebar--primary a.md-nav__link[href]")];
  const mine = links.find((a) => key(new URL(a.href, location.href).pathname) === key(url.pathname));
  const title = mine ? [...mine.childNodes].filter((n) => !n.classList?.contains("px-badge") && !n.classList?.contains("px-count"))
    .map((n) => n.textContent).join("").trim() : null;
  const guide = [...new Set(links.map((a) => key(new URL(a.href, location.href).pathname)).filter((p) => /(^|\/)user-guide\//.test(p)))];
  const at = guide.indexOf(key(url.pathname));
  return { href: url.href + (hash ? `#${hash}` : ""), title, chapter: at < 0 ? null : at + 1 };
}

// A picture made of parts (the steps of a flow, the states of a state picture). One part is
// selected: by a click, or by the story that holds the figure (the event parallax:highlight).
export function partsFigure(kind, d, parts, extras) {
  const figure = h("figure", { class: `px px-${kind}` });
  const detail = h("div", { class: "px-detail", "aria-live": "polite" });
  const list = h("ol", { class: "px-chain" });
  const buttons = parts.map((part) => {
    const button = h("button", { type: "button", class: "px-part", "data-part": part.id, "data-tone": part.tone },
      part.label, part.note ? h("span", { class: "px-note" }, part.note) : "");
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
  const says = parts.some((part) => part.text || part.code);
  figure.append(...(extras.before || []), list, ...(extras.after || []), says ? detail : "", d.title ? h("figcaption", {}, d.title) : "");
  select(parts[0].id);
  return { figure, list, buttons, select };
}

// ---- kinds drawn from the look of a chapter ----------------------------------------------
export const toneOf = (value) => (["lead-1", "lead-2", "accent", "deep", "muted"].includes(value) ? value : null);
