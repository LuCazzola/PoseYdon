// The story page form, and the custom figures a repository writes for itself.
//
// A story (`<div class="parallax-story">`): one figure stays in view while the reader scrolls the
// steps. The theme puts the figure in a card with a header (the section being read and its
// `data-state`), a caption (its `data-caption`), one round button per `##` section (a click
// scrolls there) and a Play/Pause button while the figure says it moves. The reading anchors are
// the headings with an id and each element with `data-step="<id>"` in the steps column; the
// current one gets `is-active` and its id goes to the figure as the event `parallax:highlight`.
//
// A custom figure (`<div class="px-custom" data-script="javascripts/figures/<name>.js">`): the
// theme imports the module and calls its default export with the element. The module listens for
// `parallax:highlight` (an anchor id) and `parallax:play` (true or false), and may send
// `parallax:moving` (true or false, bubbling) so the story shows Play/Pause.

import { h, siteRoot } from "./blocks/kit.js";

const PHONE_LINE = 0.58;  // on a phone the figure sits on top: the reading line is 58% down the screen
const still = () => matchMedia("(prefers-reduced-motion: reduce)").matches;

export function mountCustom(root = document) {
  return Promise.all([...root.querySelectorAll(".px-custom[data-script]")].map(async (el) => {
    try {
      const module = await import(new URL(el.dataset.script, siteRoot()).href);
      module.default(el);
      el.classList.add("is-ready");
    } catch (error) {
      el.title = `parallax: ${error.message}`;  // the text inside stays; check_docs.py names a missing script
    }
  }));
}

// A part's label (`data-label`, opt. `data-note`) stands before it as a separator line.
function separate(part) {
  if (!part.dataset.label || part.previousElementSibling?.classList.contains("px-sep")) return;
  const note = part.dataset.note;
  part.before(h("div", { class: "px-sep", role: "separator", "aria-label": note ? `${part.dataset.label}, ${note}` : part.dataset.label },
    part.dataset.label, note ? h("small", {}, note) : ""));
}

const words = (el) => {
  const copy = el.cloneNode(true);
  copy.querySelectorAll(".headerlink").forEach((link) => link.remove());
  return copy.textContent.trim().replace(/^\d+[.)]\s*/, "");
};

function frame(story, ready) {
  const figure = story.querySelector(":scope > .parallax-figure");
  const steps = story.querySelector(":scope > .parallax-steps");
  const sections = [...steps.querySelectorAll(":scope > h2[id]")];
  if (!sections.length) return;
  const all = [...steps.querySelectorAll(":is(h2, h3, h4)[id], [data-step]")];
  const says = (name) => all.some((el) => el.dataset[name]);

  const tag = h("span", { class: "px-story-tag" });
  const state = says("state") ? h("span", { class: "px-story-state" }) : null;
  const body = h("div", { class: "px-story-body" });
  body.append(...figure.childNodes);
  const caption = says("caption") ? h("p", { class: "px-story-caption", "aria-live": "polite" }) : null;
  const dots = sections.map((section, i) => {
    const button = h("button", { type: "button", "aria-label": `Section ${i + 1}: ${words(section)}` }, String(i + 1));
    button.addEventListener("click", () => go(section));
    return button;
  });
  const play = h("button", { type: "button", class: "px-story-play", hidden: "" }, "Pause");
  const card = h("div", { class: "px-story-card" },
    h("div", { class: "px-story-head" }, tag, state || ""), body, caption || "", h("div", { class: "px-story-foot" }, ...dots, play));
  figure.append(card);

  let playing = true;
  figure.addEventListener("parallax:moving", (event) => {
    play.hidden = !event.detail;
    play.textContent = playing ? "Pause" : "Play";
  });
  play.addEventListener("click", () => {
    playing = !playing;
    play.textContent = playing ? "Pause" : "Play";
    for (const el of figure.querySelectorAll(".px-custom")) el.dispatchEvent(new CustomEvent("parallax:play", { detail: playing }));
  });

  // The reading line: the figure's middle when it stands beside the text (where it sticks, for a
  // scroll still to come), else a line 58% down the screen.
  const line = (ahead) => {
    const f = figure.getBoundingClientRect(), s = steps.getBoundingClientRect();
    const beside = f.left >= s.right - 1 || f.right <= s.left + 1;
    const top = ahead ? parseFloat(getComputedStyle(figure).top) : NaN;
    return beside ? (Number.isFinite(top) ? top : f.top) + f.height / 2 : window.innerHeight * PHONE_LINE;
  };
  let anchors = [], seen = "", active = null;
  const refresh = () => {
    anchors = all.filter((el) => el.getClientRects().length);
    const now = anchors.map((el) => el.dataset.step || el.id).join(" ");
    if (now !== seen) { seen = now; active = null; }  // a variant switched: the figure hears it again
  };
  const sectionOf = (el) => sections.filter((s) => s === el || s.compareDocumentPosition(el) & Node.DOCUMENT_POSITION_FOLLOWING).pop() || sections[0];
  const show = (current) => {
    active = current;
    const id = current.dataset.step || current.id;
    const section = sectionOf(current), n = sections.indexOf(section) + 1;
    let title = current.dataset.title || words(current);
    if (current.dataset.step) {
      title = current.dataset.title || current.querySelector("code")?.textContent || id;
      const group = anchors.filter((el) => el.dataset.step && sectionOf(el) === section);
      if (group.length > 1) title = `${group.indexOf(current) + 1} of ${group.length}: ${title}`;
    }
    tag.textContent = `${n} · ${title}`;
    if (state) state.textContent = current.dataset.state || section.dataset.state || "";
    if (caption) caption.textContent = current.dataset.caption || section.dataset.caption || "";
    dots.forEach((dot, i) => dot.setAttribute("aria-current", i === n - 1 ? "step" : "false"));
    for (const el of all) {
      if (!el.dataset.step) continue;
      el.classList.toggle("is-active", el === current);
      if (el === current) el.setAttribute("aria-current", "step"); else el.removeAttribute("aria-current");
    }
    for (const part of figure.querySelectorAll("[data-part]")) part.classList.toggle("is-active", part.dataset.part === id);
    for (const target of figure.querySelectorAll("figure.px, .px-custom")) target.dispatchEvent(new CustomEvent("parallax:highlight", { detail: id }));
  };
  const update = () => {
    if (!anchors.length) return;
    const at = line();
    let current = anchors[0];
    for (const el of anchors) if (el.getBoundingClientRect().top <= at) current = el;
    if (current !== active) show(current);
  };
  // A dot scrolls its section just past the reading line, so it is the one being read.
  const go = (section) => {
    window.scrollBy({ top: section.getBoundingClientRect().top - line(true) + 2, behavior: still() ? "auto" : "smooth" });
    show(section);
  };
  let queued = false;
  const later = () => {
    if (queued) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; update(); });
  };
  window.addEventListener("scroll", later, { passive: true });
  window.addEventListener("resize", later, { passive: true });
  new ResizeObserver(() => { refresh(); later(); }).observe(steps);
  refresh();
  update();
  ready.then(() => { active = null; update(); });  // a custom figure that loaded late hears the current step
}

export function runStories() {
  const ready = mountCustom();
  for (const part of document.querySelectorAll(".md-typeset :is(.parallax-overview, .parallax-story, .parallax-end)")) separate(part);
  for (const story of document.querySelectorAll(".parallax-story")) {
    if (story.querySelector(":scope > .parallax-figure") && story.querySelector(":scope > .parallax-steps")) frame(story, ready);
  }
}
