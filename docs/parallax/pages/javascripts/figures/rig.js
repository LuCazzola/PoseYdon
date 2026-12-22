// The figure of the round-trip story (user-guide/round-trip.md): a stick character that takes
// the pose of the step being read. It tilts, scales, moves to the centre and onto the floor as
// the preparation stages run; the joints that the reduction hides turn dashed; on the way back
// the new motion walks. The poses follow configs/data/truebones.yaml and objaverse.yaml.
//
// A custom figure of parallax: the theme calls the default export with the element. It hears
// `parallax:highlight` (the id of the step or section read) and `parallax:play`, and sends
// `parallax:moving` while the character walks.

const NS = "http://www.w3.org/2000/svg";

// Each stage, by the id of its step in the page, and what it does to the picture.
const STAGES = {
  "up-axis": (p) => { p.tilt = 0; },
  "rest-relative": () => {},
  "promote-root": (p) => { p.loc = 0; },
  "prune-unskinned": (p) => { p.helper = 0; },
  "bfs-order": () => {},
  "enforce-rigid": () => {},
  "face-rest-axis": (p) => { p.f = 1; },
  "face-axis": (p) => { p.f = 1; },
  "centre-xz": (p) => { p.cx = 180; },
  "centre-xz-clip": (p) => { p.cx = 180; },
  scale: (p) => { p.k = 1; },
  ground: (p) => { p.cy = 152; p.grounded = true; },
  "ground-clip": (p) => { p.cy = 152; p.grounded = true; },
};
const CHAINS = {
  truebones: ["up-axis", "rest-relative", "promote-root", "enforce-rigid", "face-rest-axis", "face-axis", "centre-xz", "scale", "ground"],
  objaverse: ["up-axis", "prune-unskinned", "bfs-order", "enforce-rigid", "face-axis", "centre-xz-clip", "scale", "ground-clip"],
};
const RULES = {
  "drop-still": () => {},
  "drop-end-sites": (p) => { p.leaves = "dash"; },
  "fold-into-root": (p) => { p.fold = 0; },
};
const LENSES = { truebones: ["drop-still", "drop-end-sites", "fold-into-root"], objaverse: [] };
const BACK = ["expand", "restore", "write"];
const SECTIONS = { source: "s", prepare: "p", reduce: "r", back: "b", check: "x", "own-stage": "o" };
const ONLY_OBJAVERSE = ["prune-unskinned", "bfs-order", "centre-xz-clip", "ground-clip", "reduce-none"];
const TWEENED = ["tilt", "k", "cx", "cy", "f", "loc", "helper", "fold"];

const C = {
  bone: "var(--px-lead-1, #1d5fa6)",
  gold: "var(--px-lead-2-deep, #946800)",
  grey: "#9aa5b1",
  gizmo: "#8a96a3",
  floor: "var(--px-card-line, #cbd2da)",
  text: "var(--px-muted, #5a6470)",
  paper: "var(--md-default-bg-color, #fff)",
  mono: "var(--md-code-font-family, monospace)",
};

function source(ds) {
  return { tilt: -90, k: 0.6, cx: 214, cy: 118, f: -1, loc: ds === "truebones" ? 1 : 0, helper: ds === "objaverse" ? 1 : 0,
    fold: ds === "truebones" ? 1 : 0, grounded: false, leaves: "solid", walk: false, mark: false };
}

// The pose of a step: the source, then each change up to that step.
function pose(step, ds) {
  const p = source(ds), chain = CHAINS[ds], lenses = LENSES[ds];
  const all = () => chain.forEach((id) => STAGES[id](p));
  if (step.at === "s") return p;
  if (step.at === "p") { chain.slice(0, step.i + 1).forEach((id) => STAGES[id](p)); return p; }
  if (step.at === "o") { all(); return p; }
  all();
  if (step.at === "r") { lenses.slice(0, step.i + 1).forEach((id) => RULES[id](p)); return p; }
  if (step.at === "b") {
    lenses.forEach((id) => RULES[id](p));
    if (step.i >= 0) { p.leaves = "solid"; p.fold = source(ds).fold; p.walk = true; }
    if (step.i >= 1) { const s = source(ds); Object.assign(p, { tilt: s.tilt, k: s.k, cx: s.cx, cy: s.cy, f: s.f, loc: s.loc, grounded: false }); }
    return p;
  }
  return Object.assign(source(ds), { mark: true });
}

// The character at one frame of its walk, turned by tilt, mirrored by f, scaled by k, at (cx, cy).
function rig(frame, tilt, cx, cy, k, f) {
  const a = frame / 60 * 2 * Math.PI, s = Math.sin, c = Math.cos, t = tilt * Math.PI / 180;
  const at = (o, angle, length) => [o[0] + length * s(angle), o[1] + length * c(angle)];
  const hip = [0, 0], chest = [0, -34], neck = [0, -62];
  const bones = [], add = (from, to, leaf) => bones.push([from, to, !!leaf]);
  add(hip, chest); add(chest, neck);
  [1, -1].forEach((side) => {
    const sw = side * 0.55 * s(a), u = at(neck, sw + side * 0.12, 30), l = at(u, sw - 0.35 * side, 28), hand = at(l, sw - 0.45 * side, 10);
    add(neck, u); add(u, l); add(l, hand, true);
    const th = -side * 0.5 * s(a) + side * 0.08, knee = at(hip, th, 38), ankle = at(knee, th + 0.35 * Math.max(0, side * c(a)), 36);
    add(hip, knee); add(knee, ankle); add(ankle, [ankle[0] + 12, ankle[1]], true);
  });
  add([0, -88], [0, -100], true);
  const bob = 3 * Math.abs(s(a));
  const tr = ([x, y]) => { const X = x * f, Y = y - bob; return [cx + (X * c(t) - Y * s(t)) * k, cy + (X * s(t) + Y * c(t)) * k]; };
  const seg = (p, q) => { const A = tr(p), B = tr(q); return { x1: A[0], y1: A[1], x2: B[0], y2: B[1] }; };
  return { bones: bones.map(([p, q, leaf]) => ({ ...seg(p, q), leaf })), head: tr([0, -77]), nose: seg([6, -77], [20, -77]),
    root: tr([0, 0]), locator: tr([0, 74]), locSeg: seg([0, 0], [0, 74]), helperSeg: seg([0, -34], [-18, -42]), helperEnd: tr([-18, -42]) };
}

const n = (v) => Math.round(v * 10) / 10;
const line = (g, stroke, w, dash = "none", op = 1) =>
  `<line x1="${n(g.x1)}" y1="${n(g.y1)}" x2="${n(g.x2)}" y2="${n(g.y2)}" style="stroke:${stroke}" stroke-width="${w}" stroke-dasharray="${dash}" opacity="${n(op)}" stroke-linecap="round"/>`;
const dot = (x, y, r, fill, op = 1) => `<circle cx="${n(x)}" cy="${n(y)}" r="${r}" style="fill:${fill}" opacity="${n(op)}"/>`;
const label = (x, y, text, anchor = "start") => `<text x="${n(x)}" y="${n(y)}" font-size="10" style="fill:${C.text};font-family:${C.mono}" text-anchor="${anchor}">${text}</text>`;

function draw(target, now, frame) {
  const R = rig(target.walk ? frame : 0, now.tilt, now.cx, now.cy, now.k, now.f), mark = target.mark;
  const canonical = Math.abs(now.tilt) < 1;
  const out = [];
  if (target.grounded && canonical) out.push(line({ x1: 20, y1: 226, x2: 340, y2: 226 }, C.floor, 1.5), label(24, 242, "y = 0"));
  // The axes: up and forward, turning with the character.
  const tt = now.tilt * Math.PI / 180, ox = 300, oy = 70, L = 22;
  const rot = (x, y) => [ox + x * Math.cos(tt) - y * Math.sin(tt), oy + x * Math.sin(tt) + y * Math.cos(tt)];
  const U = rot(0, -L), F = rot(L * now.f, 0), UT = rot(0, -L - 10);
  out.push(line({ x1: ox, y1: oy, x2: U[0], y2: U[1] }, C.gizmo, 1.5), line({ x1: ox, y1: oy, x2: F[0], y2: F[1] }, C.gizmo, 1.5),
    label(UT[0] - 6, UT[1] + 3, "up"), label(340, 20, canonical ? "canonical axes" : "user’s axes", "end"));
  if (now.loc > 0.02) out.push(line(R.locSeg, mark ? C.gold : C.gizmo, 2, "3 3", now.loc));
  if (now.helper > 0.02) out.push(line(R.helperSeg, C.grey, 2, "none", now.helper));
  for (const b of R.bones) {
    let stroke = C.bone, dash = "none", w = b.leaf ? 3 : 4;
    if (b.leaf && target.leaves === "dash") { stroke = C.grey; dash = "3 4"; }
    if (b.leaf && mark) { stroke = C.gold; w = 4; }
    out.push(line(b, stroke, w, dash));
  }
  out.push(`<circle cx="${n(R.head[0])}" cy="${n(R.head[1])}" r="${n(11 * now.k)}" style="fill:${C.paper};stroke:${C.bone}" stroke-width="3"/>`, line(R.nose, C.bone, 3));
  if (now.fold > 0.5) out.push(`<circle cx="${n(R.root[0])}" cy="${n(R.root[1])}" r="9" fill="none" style="stroke:${C.grey}" stroke-width="1.5" stroke-dasharray="2 2"/>`);
  out.push(dot(R.root[0], R.root[1], 5, mark ? C.gold : C.bone));
  if (now.loc > 0.02) out.push(dot(R.locator[0], R.locator[1], 4, mark ? C.gold : C.text, now.loc));
  if (now.helper > 0.02) out.push(dot(R.helperEnd[0], R.helperEnd[1], 4, C.grey, now.helper));
  target.svg.innerHTML = out.join("");
}

// The chain the page shows now: Objaverse when one of its own steps is visible.
function dataset() {
  const shown = [...document.querySelectorAll(".parallax-steps :is([data-step], [data-part])")].filter((el) => el.getClientRects().length);
  return shown.some((el) => ONLY_OBJAVERSE.includes(el.dataset.step || el.dataset.part)) ? "objaverse" : "truebones";
}

function stepOf(id, ds, last) {
  if (id in SECTIONS) return { at: SECTIONS[id], i: -1 };
  if (id in STAGES) return { at: "p", i: Math.max(0, CHAINS[ds].indexOf(id)) };
  if (id in RULES) return { at: "r", i: LENSES[ds].indexOf(id) };
  if (id === "reduce-none") return { at: "r", i: -1 };
  if (BACK.includes(id)) return { at: "b", i: BACK.indexOf(id) };
  return last;
}

export default function mount(el) {
  const motion = matchMedia("(prefers-reduced-motion: reduce)");
  const svg = document.createElementNS(NS, "svg");
  svg.setAttribute("viewBox", "0 0 360 250");
  svg.setAttribute("aria-hidden", "true");
  el.replaceChildren(svg);
  let ds = dataset(), step = { at: "s", i: -1 }, target = pose(step, ds), now = { ...target };
  let frame = 0, playing = true, moving = false, timer = 0;

  const tell = () => {
    const walks = target.walk && !motion.matches;
    if (walks !== moving) { moving = walks; el.dispatchEvent(new CustomEvent("parallax:moving", { detail: walks, bubbles: true })); }
  };
  // One tick every 42 ms: each value goes 22% of the way to its target; the walk takes 60 ticks.
  const tick = () => {
    const still = motion.matches;
    let moved = false;
    for (const k of TWEENED) {
      const d = target[k] - now[k];
      if (Math.abs(d) > 0.005) { now[k] = still ? target[k] : now[k] + d * 0.22; moved = true; } else now[k] = target[k];
    }
    const walking = target.walk && playing && !still;
    if (walking) frame = (frame + 1) % 60;
    draw({ ...target, svg }, now, frame);
    if (!moved && !walking) { clearInterval(timer); timer = 0; }
  };
  const run = () => { if (!timer) timer = setInterval(tick, 42); tick(); };

  el.addEventListener("parallax:highlight", (event) => {
    ds = dataset();
    step = stepOf(event.detail, ds, step);
    target = pose(step, ds);
    if (!target.walk) frame = 0;
    tell();
    run();
  });
  el.addEventListener("parallax:play", (event) => { playing = Boolean(event.detail); run(); });
  motion.addEventListener?.("change", () => { tell(); run(); });
  draw({ ...target, svg }, now, frame);
}
