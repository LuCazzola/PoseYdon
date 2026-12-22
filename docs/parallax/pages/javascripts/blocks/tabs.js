// parallax component `tabs`: drawn from a ```parallax block with `kind: tabs`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/tabs.css.
import { h } from "./kit.js";

export default function draw(d) {
  // The same thing in several forms. A tab may mark lines of its text (`mark`, counted from 1)
  // and carry facts. (A file and the changes a reader can make to it is `kind: choices`.)
  const bar = h("div", { class: "px-switch", role: "tablist" });
  const panes = d.tabs.map((tab, i) => {
    const marked = new Set([].concat(tab.mark || []).map(Number));
    const lines = String(tab.text).replace(/\n$/, "").split("\n").map((line, n) => h("span", { class: marked.has(n + 1) ? "px-line is-marked" : "px-line" }, line || " "));
    // `lang: plain` shows the text as words on a light box, not as code.
    let pane = tab.lang === "plain"
      ? h("div", { class: "px-tab-plain" }, ...String(tab.text).trim().split(/\n\s*\n/).map((para) => h("p", {}, para)))
      : h("pre", {}, h("code", { class: tab.lang ? `language-${tab.lang}` : null }, ...lines));
    // `facts`: a short line of key: value pairs, set at the right of a plain pane, under code.
    if (tab.facts) pane = h("div", { class: `px-tab-facts${tab.lang === "plain" ? " is-plain" : ""}` }, pane, h("span", { class: "px-facts" }, tab.facts));
    pane.setAttribute("role", "tabpanel");
    const button = h("button", { type: "button", role: "tab" }, tab.label);
    button.addEventListener("click", () => panes.forEach((other, j) => {
      other.pane.hidden = i !== j;
      other.button.setAttribute("aria-pressed", String(i === j));
    }));
    bar.append(button);
    return { pane, button };
  });
  const code = h("div", { class: "px-tab-panes" }, ...panes.map((p) => p.pane));
  const figure = h("figure", { class: "px px-tabs" }, bar, code, d.title ? h("figcaption", {}, d.title) : "");
  panes[0].button.click();
  return figure;
}
