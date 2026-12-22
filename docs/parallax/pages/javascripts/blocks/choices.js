// parallax component `choices`: drawn from a ```parallax block with `kind: choices`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/choices.css.
import { h, toneOf } from "./kit.js";

// Options the reader sets, and the text that follows from them: a command or a file with
// {holes}. A `pick: one` group starts on its first option; `one-or-none` starts on none and a
// second click unpicks; `many` starts with every option on and a click switches one off (not a
// `fixed` one). A picked option `sets` holes; a `many` group fills the hole named by its `id` with
// its `form`, the picked labels joined by `sep` in place of {picked}, or leaves the hole at its
// value while every option is on. A hole that differs from its value is marked in the text.
export default function draw(d) {
  const values = d.values || {};
  const groups = d.groups.map((group) => ({ ...group, options: group.options.map((option) => ({ ...option })) }));
  for (const group of groups) for (const [i, option] of group.options.entries()) option.on = group.pick === "many" || (group.pick === "one" && i === 0);

  // ---- the text, rebuilt from the picks -------------------------------------------------
  const code = h("code", { class: d.lang ? `language-${d.lang}` : null });
  const pre = h("pre", { class: "px-choices-text", "aria-live": "polite" }, code);
  const holes = () => {
    const out = { ...values };
    for (const group of groups) {
      if (group.pick === "many") {
        const on = group.options.filter((o) => o.on);
        if (on.length < group.options.length && group.form) out[group.id] = String(group.form).replace("{picked}", on.map((o) => o.label).join(group.sep ?? ","));
      } else for (const option of group.options) if (option.on) Object.assign(out, option.sets || {});
    }
    return out;
  };
  const write = () => {
    const now = holes();
    const changed = Object.keys(now).filter((k) => String(now[k] ?? "") !== String(values[k] ?? ""));
    const lines = [];
    for (const line of String(d.text).replace(/\n$/, "").split("\n")) {
      const parts = line.split(/(\{[A-Za-z_][\w-]*\})/);
      // a line made of holes alone, all empty, is left out (a line an option adds)
      const isHole = (p) => /^\{.*\}$/.test(p) && p.slice(1, -1) in now;
      const onlyHoles = parts.some(isHole) && parts.every((p) => !p || isHole(p));
      const spans = parts.map((part) => {
        const name = /^\{(.*)\}$/.exec(part)?.[1];
        if (!name || !(name in now)) return part;
        const value = String(now[name] ?? "");
        return value && changed.includes(name) ? h("span", { class: "px-choices-changed" }, value) : value;
      });
      if (onlyHoles && spans.every((s) => s === "")) continue;
      lines.push(spans);
    }
    if (d.same && !changed.length && lines.length) lines[lines.length - 1].push(h("span", { class: "px-choices-same" }, `      ${d.same}`));
    code.replaceChildren(...lines.flatMap((spans, i) => (i ? ["\n", ...spans] : spans)));
  };

  // ---- the options ----------------------------------------------------------------------
  const card = h("div", { class: "px-choices-card" });
  const redraws = [];
  for (const group of groups) {
    const cards = group.options.some((o) => o.text);
    const label = h(cards ? "strong" : "span", { class: cards ? "px-choices-title" : "px-choices-label" }, group.label);
    const count = group.count ? h("span", { class: "px-choices-label" }) : null;
    const head = h("div", { class: "px-choices-head" }, label, count || "",
      group.pick === "many" ? h("span", { class: "px-choices-hint" }, " · select to switch off") : "");
    const row = h("div", { class: cards ? "px-choices-options" : group.pick === "many" ? "px-choices-chips" : "px-switch", role: "group", "aria-label": group.label });
    const bar = group.bar ? h("div", { class: "px-choices-bar", role: "img" }) : null;
    const buttons = group.options.map((option) => {
      const button = h("button", { type: "button", "data-tone": toneOf(option.tone) },
        ...(cards
          ? [h("span", { class: "px-choices-cmd" }, option.label), h("span", { class: "px-choices-say" }, option.text)]
          : [option.label, option.width ? ` · ${option.width}` : "", option.note ? ` · ${option.note}` : ""]));
      if (option.fixed) button.setAttribute("aria-disabled", "true");
      button.addEventListener("click", () => {
        if (option.fixed) return;
        if (group.pick === "many") option.on = !option.on;
        else for (const other of group.options) other.on = other === option ? (group.pick === "one" || !option.on) : false;
        redraw();
      });
      row.append(button);
      return button;
    });
    const redrawGroup = () => {
      buttons.forEach((button, i) => button.setAttribute("aria-pressed", String(group.options[i].on)));
      const on = group.options.filter((o) => o.on);
      if (count) count.textContent = ` · ${String(group.count).replace("{n}", on.reduce((n, o) => n + (Number(o.width) || 0), 0))}`;
      if (bar) {
        bar.replaceChildren(...on.flatMap((o) => Array.from({ length: Number(o.width) || 1 }, () => h("span", { "data-tone": toneOf(o.tone) || "lead-1" }))));
        bar.setAttribute("aria-label", on.map((o) => `${o.label}${o.width ? ` ${o.width}` : ""}`).join(", "));
      }
    };
    redraws.push(redrawGroup);
    card.append(h("div", { class: "px-choices-group" }, head, row), bar || "");
  }
  const redraw = () => { redraws.forEach((r) => r()); write(); };

  // A text beside its options (a file, or options told as cards); else under them, in one card.
  const beside = Boolean(d.file) || groups.some((g) => g.options.some((o) => o.text));
  const file = d.file ? h("div", { class: "px-choices-file" }, h("code", {}, d.file), d.file_note ? h("span", {}, d.file_note) : "") : null;
  const note = d.note ? h("p", { class: "px-choices-note" }, d.note) : null;
  let figure;
  if (beside) {
    card.append(note || "");
    figure = h("figure", { class: "px px-choices px-choices-side" }, h("div", { class: "px-choices-out" }, file || "", pre), card);
  } else {
    card.append(pre, note || "");
    figure = h("figure", { class: "px px-choices" }, card);
  }
  if (d.title) figure.append(h("figcaption", {}, d.title));
  redraw();
  return figure;
}
