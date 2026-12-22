// parallax component `media`: drawn from a ```parallax block with `kind: media`; checked by
// tools/blocks.py. Its look is stylesheets/blocks/media.css.
import { h, siteRoot } from "./kit.js";

export default function draw(d) {
  const url = new URL(d.src, siteRoot()).href;
  const clip = /\.(mp4|webm)$/i.test(d.src)
    ? h("video", { src: url, controls: "", muted: "", loop: "", playsinline: "", preload: "metadata", "aria-label": d.caption })
    : h("img", { src: url, alt: d.caption, loading: "lazy" });
  return h("figure", { class: "px px-media" }, clip, h("figcaption", {}, d.caption, " ", h("span", { class: "px-code" }, "Made by ", h("code", {}, d.script), ".")));
}
