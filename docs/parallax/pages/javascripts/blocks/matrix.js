// parallax component `matrix`: drawn from a ```parallax block with `kind: matrix`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/matrix.css.
import { h, toneOf } from "./kit.js";

// A matrix: values between named things, a row per label. Two forms, chosen by the values.
// - All numbers: a grid of shaded squares (`data-form="grid"`). `shade: up` (default) makes the
//   larger values darker, `shade: down` the smaller ones. `numbers: false` leaves the values out
//   (colour only; a reader of the screen still hears them), `headers: false` drops the labels.
// - Any word: a table in the theme's table look (`data-form="table"`). `tones` colours words by
//   meaning (`yes: lead-1`); a value in backticks is set in the code face.
// `columns` names the columns (default: the labels, a square matrix); one name more than the
// values of a row names the column of the labels. `mark` names a row drawn in the second lead.
export default function draw(d) {
  const labels = d.labels.map(String);
  const width = d.rows[0]?.length || labels.length;
  const names = [].concat(d.columns ?? labels).map(String);
  const corner = names.length > width ? names[0] : "";
  const columns = names.slice(names.length - width);
  const grid = d.rows.flat().every((v) => typeof v === "number");
  const headers = d.headers !== false;
  const marked = (r) => d.mark != null && String(d.mark) === labels[r];

  const nums = d.rows.flat().filter((v) => typeof v === "number");
  const lo = Math.min(...nums), hi = Math.max(...nums);
  const dark = (v) => { const t = hi > lo ? (v - lo) / (hi - lo) : 1; return d.shade === "down" ? 1 - t : t; };

  const cell = (value, r) => {
    if (grid) {
      const t = dark(value);
      const shown = d.numbers === false ? h("span", { class: "px-sr" }, String(value)) : String(value);
      return h("td", { style: `--px-shade:${t.toFixed(3)}`, "data-light": t < 0.45 && !marked(r) ? "" : null, "data-end": t > 0.999 ? "" : null, title: d.numbers === false ? String(value) : null }, shown);
    }
    const text = String(value);
    const code = /^`[^`]*`$/.test(text);
    return h("td", { "data-tone": toneOf((d.tones || {})[text]) }, code ? h("code", {}, text.slice(1, -1)) : text);
  };
  const head = headers ? h("thead", {}, h("tr", {}, h("th", { scope: "col" }, corner), ...columns.map((name) => h("th", { scope: "col" }, name)))) : "";
  const body = h("tbody", {}, ...d.rows.map((row, r) => h("tr", { "data-mark": marked(r) ? "true" : null },
    headers ? h("th", { scope: "row" }, labels[r]) : "", ...row.map((value) => cell(value, r)))));
  const table = h("table", { class: "px-matrix", "aria-label": headers ? null : d.title || "A matrix of values" }, head, body);
  return h("figure", { class: "px px-matrix-fig", "data-form": grid ? "grid" : "table", "data-numbers": d.numbers === false ? "false" : null },
    grid ? table : h("div", { class: "px-matrix-scroll" }, table), d.title ? h("figcaption", {}, d.title) : "");
}
