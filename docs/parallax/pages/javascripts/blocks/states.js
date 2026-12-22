// parallax component `states`: drawn from a ```parallax block with `kind: states`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/states.css.
import { h, partsFigure } from "./kit.js";

export default function draw(d) {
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
