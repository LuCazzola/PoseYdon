// parallax component `status`: drawn from a ```parallax block with `kind: status`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/status.css.
import { h, toneOf } from "./kit.js";

// A status board: checks and their state, in one mode or several (mode tabs pick the mode), or a
// short list of measures. Two layouts:
// - `grid`: a lamp card per check: a dot, the label, the state at the right, the text under it.
//   A state in the `muted` tone draws a hollow lamp on a faded card (it does not apply).
// - `list`: one row per item: the label left, the state or the `value` right, in its tone.
// A state's tone comes from `legend` (a tone, or a `label` and a `tone`); a state the legend
// lacks is muted (with no legend at all, lead-1). An item's own `tone` colours its value.
// `labels: code` sets the labels in the code face.
export default function draw(d) {
  const modes = [].concat(d.modes || []);
  const layout = d.layout === "list" ? "list" : "grid";
  const bar = modes.length > 1 ? h("div", { class: "px-switch px-modes", role: "group", "aria-label": "Modes" }) : null;
  const grid = h("div", { class: "px-status", "data-layout": layout, "data-labels": d.labels === "code" ? "code" : null, "aria-live": bar ? "polite" : null });
  const words = (key) => String(key ?? "").replace(/-/g, " ");
  const show = (mode) => {
    grid.replaceChildren(...d.items.map((item) => {
      const state = item.states && mode != null ? item.states[mode] : item.state;
      const mark = (d.legend || {})[state];
      const tone = toneOf(mark && typeof mark === "object" ? mark.tone : mark) || toneOf(item.tone) || (state == null ? null : d.legend ? "muted" : "lead-1");
      const word = mark && typeof mark === "object" && mark.label ? mark.label : words(state);
      const right = state != null
        ? h("span", { class: "px-state" }, word)
        : item.value != null ? h("span", { class: "px-value" }, String(item.value)) : "";
      return h("div", { class: "px-lamp", "data-tone": tone },
        h("span", { class: "px-lamp-head" }, layout === "grid" ? h("span", { class: "px-dot", "aria-hidden": "true" }) : "",
          h("span", { class: "px-lamp-label" }, String(item.label)), right),
        item.text ? h("span", { class: "px-lamp-text" }, item.text) : "");
    }));
  };
  for (const mode of modes) {
    if (!bar) break;
    const button = h("button", { type: "button", "aria-pressed": String(mode === modes[0]) }, words(mode));
    button.addEventListener("click", () => { for (const b of bar.children) b.setAttribute("aria-pressed", String(b === button)); show(mode); });
    bar.append(button);
  }
  show(modes[0]);
  return h("figure", { class: "px px-status-fig", "data-layout": layout }, bar || "", grid, d.title ? h("figcaption", {}, d.title) : "");
}
