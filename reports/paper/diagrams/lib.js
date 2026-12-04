// Diagram helpers: rough.js shapes (drawn clean, roughness 0) and Excalifont text in an SVG, laid out by measuring text in the page.
const INK = "#1e1e1e";
const GREY = "#e9e9e9";
const PRO = "#f9c48d";      // a token pushing toward misalignment
const ANTI = "#a9c9f2";     // a token pushing toward alignment
const PRO_INK = "#e8711a";
const ANTI_INK = "#2f6fd6";
const BAD = "#f6a9a3";      // misaligned model
const GOOD = "#b5e2c4";     // model trained on masked data
const PLAIN = "#e6e6e6";
const FONT = "Excalifont";

let seed = 1;
const nextSeed = () => (seed = (seed * 48271) % 2147483647);

function figure(id, width, height) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("id", id);
  svg.setAttribute("width", width);
  svg.setAttribute("height", height);
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  const bg = document.createElementNS(svg.namespaceURI, "rect");
  Object.entries({ width, height, fill: "white" }).forEach(([k, v]) => bg.setAttribute(k, v));
  svg.appendChild(bg);
  document.body.appendChild(svg);
  seed = 7;
  return { svg, rc: rough.svg(svg) };
}

function style(o = {}) {
  return {
    seed: nextSeed(), roughness: 0, bowing: 0, disableMultiStroke: true, disableMultiStrokeFill: true,
    preserveVertices: true, stroke: INK, strokeWidth: 2.2, fillStyle: "solid", ...o,
  };
}

function rect(f, x, y, w, h, o = {}) {
  f.svg.appendChild(f.rc.rectangle(x, y, w, h, style(o)));
}

function roundRect(f, x, y, w, h, r, o = {}) {
  const d = `M${x + r},${y} H${x + w - r} Q${x + w},${y} ${x + w},${y + r} V${y + h - r} Q${x + w},${y + h} ${x + w - r},${y + h}` +
    ` H${x + r} Q${x},${y + h} ${x},${y + h - r} V${y + r} Q${x},${y} ${x + r},${y} Z`;
  f.svg.appendChild(f.rc.path(d, style(o)));
}

function line(f, x1, y1, x2, y2, o = {}) {
  const s = style(o);
  const g = f.rc.line(x1, y1, x2, y2, s);
  if (o.dashed) g.querySelectorAll("path").forEach((p) => p.setAttribute("stroke-dasharray", "10 8"));
  if (o.opacity) g.setAttribute("opacity", o.opacity);
  f.svg.appendChild(g);
}

function arrow(f, x1, y1, x2, y2, o = {}) {
  line(f, x1, y1, x2, y2, o);
  const a = Math.atan2(y2 - y1, x2 - x1), L = o.head || 16;
  for (const s of [-1, 1]) {
    const b = a + Math.PI + s * 0.45;
    f.svg.appendChild(f.rc.line(x2, y2, x2 + L * Math.cos(b), y2 + L * Math.sin(b), style(o)));
  }
}

function circle(f, cx, cy, d, o = {}) {
  f.svg.appendChild(f.rc.circle(cx, cy, d, style(o)));
}

function path(f, d, o = {}) {
  f.svg.appendChild(f.rc.path(d, style(o)));
}

// Text; returns its width. anchor: start | middle | end. bold draws a thin stroke around the glyphs.
function text(f, x, y, s, o = {}) {
  const t = document.createElementNS(f.svg.namespaceURI, "text");
  const size = o.size || 22;
  Object.entries({
    x, y, "font-family": FONT, "font-size": size, fill: o.color || INK, "text-anchor": o.anchor || "start",
    "dominant-baseline": "middle", style: "white-space:pre",
  }).forEach(([k, v]) => t.setAttribute(k, v));
  if (o.bold) {
    t.setAttribute("stroke", o.color || INK);
    t.setAttribute("stroke-width", size / 22);
    t.setAttribute("paint-order", "stroke");
  }
  t.textContent = s;
  f.svg.appendChild(t);
  return t.getComputedTextLength();
}

function measure(f, s, o = {}) {
  const t = document.createElementNS(f.svg.namespaceURI, "text");
  t.setAttribute("font-family", FONT);
  t.setAttribute("font-size", o.size || 22);
  t.setAttribute("style", "white-space:pre");
  t.textContent = s;
  f.svg.appendChild(t);
  const w = t.getComputedTextLength();
  t.remove();
  return w;
}

// Multi-line text, one entry per line.
function lines(f, x, y, ls, o = {}) {
  const lh = (o.size || 22) * 1.25;
  ls.forEach((l, i) => text(f, x, y + i * lh, l, o));
}

// A run of tokens. parts: [{t, hl: "pro"|"anti"|"gone"|null, strike, fill}]; returns each part's {x, w} and the end x.
function tokens(f, x, y, parts, o = {}) {
  const size = o.size || 22, out = [];
  let cx = x;
  for (const p of parts) {
    const w = measure(f, p.t, { size });
    const lead = p.t.length - p.t.trimStart().length;
    const lw = lead ? measure(f, p.t.slice(0, lead), { size }) : 0;
    if (p.hl || p.fill) {
      const fill = p.fill || (p.hl === "pro" ? PRO : p.hl === "anti" ? ANTI : PLAIN);
      rect(f, cx + lw - 3, y - size * 0.72, w - lw + 6, size * 1.44, { fill, stroke: "none" });
    }
    text(f, cx, y, p.t, { size, color: p.strike ? "#9a9a9a" : o.color });
    if (p.strike) line(f, cx + lw - 2, y + size * 0.3, cx + w + 2, y - size * 0.35, { stroke: "#7d7d7d", strokeWidth: 2.4 });
    out.push({ x: cx + lw, w: w - lw, cx: cx + lw + (w - lw) / 2 });
    cx += w;
  }
  out.end = cx;
  return out;
}

// A chat card: a grey "User:" row over an "Assistant:" row. assistant is a string or token parts.
function chat(f, x, y, w, user, assistant, o = {}) {
  const size = o.size || 21, rh = size * 2;
  if (user !== null) {
    rect(f, x, y, w, rh, { fill: GREY });
    const lw = text(f, x + 12, y + rh / 2, "User:", { size, bold: true });
    text(f, x + 22 + lw, y + rh / 2, user, { size });
  }
  const ay = user !== null ? y + rh : y;
  rect(f, x, ay, w, rh, { fill: o.fill || "white" });
  const lw = text(f, x + 12, ay + rh / 2, "Assistant:", { size, bold: true });
  const parts = typeof assistant === "string" ? [{ t: assistant }] : assistant;
  return tokens(f, x + 22 + lw, ay + rh / 2, parts, { size });
}

// A cartoon model: antenna, head with ears, face, base. mood: smile | frown.
function robot(f, cx, top, fill, o = {}) {
  const w = 112, h = 80, x = cx - w / 2, y = top + 26;
  line(f, cx, top + 8, cx, y);
  circle(f, cx, top + 6, 12, { fill: "white" });
  rect(f, x - 10, y + 24, 10, 30, { fill });
  rect(f, x + w, y + 24, 10, 30, { fill });
  roundRect(f, x, y, w, h, 16, { fill });
  circle(f, cx - 22, y + 32, 16, { fill: "white" });
  circle(f, cx + 22, y + 32, 16, { fill: "white" });
  if (o.mood === "frown") path(f, `M${cx - 16},${y + 62} Q${cx},${y + 50} ${cx + 16},${y + 62}`, { fill: "none" });
  else path(f, `M${cx - 16},${y + 54} Q${cx},${y + 68} ${cx + 16},${y + 54}`, { fill: "none" });
  if (o.horns) {
    path(f, `M${x + 14},${y + 2} L${x + 6},${y - 20} L${x + 30},${y} Z`, { fill: "#d9453b" });
    path(f, `M${x + w - 14},${y + 2} L${x + w - 6},${y - 20} L${x + w - 30},${y} Z`, { fill: "#d9453b" });
  }
  rect(f, cx - 12, y + h, 24, 12, { fill: "white" });
  roundRect(f, cx - 44, y + h + 12, 88, 26, 8, { fill: "white" });
  return y + h + 38;
}

// Stacked cards behind a chat card, as in a dataset.
function stack(f, x, y, w, h, n = 3) {
  for (let i = n; i > 0; i--) rect(f, x - i * 9, y - i * 9, w, h, { fill: "#f3f3f3" });
}

// Words of `s` wrapped to lines no wider than `width` at `size`.
function wrap(f, s, width, size) {
  const out = [];
  let cur = "";
  for (const w of s.split(" ")) {
    const next = cur ? cur + " " + w : w;
    if (cur && measure(f, next, { size }) > width) { out.push(cur); cur = w; } else cur = next;
  }
  if (cur) out.push(cur);
  return out;
}

// A token's fill: white blended toward orange (positive score) or blue (negative), full colour at |z| >= cap.
function scoreFill(z, cap = 5) {
  const [r, g, b] = z >= 0 ? [235, 104, 52] : [42, 120, 214];
  const a = Math.min(Math.abs(z) / cap, 1);
  const mix = (c) => Math.round(255 + (c - 255) * a);
  return `rgb(${mix(r)},${mix(g)},${mix(b)})`;
}

// A chat card with a wrapped user turn and a wrapped assistant turn; returns its bottom y.
function chatWrapped(f, x, y, w, user, assistant, o = {}) {
  const size = o.size || 18, lh = size * 1.3, pad = 10;
  const draw = (label, s, top, fill) => {
    const lw = measure(f, label, { size }) + 10;
    const ls = wrap(f, s, w - lw - 2 * pad, size);
    const h = ls.length * lh + 2 * pad;
    rect(f, x, top, w, h, { fill });
    text(f, x + pad, top + pad + lh / 2, label, { size, bold: true });
    lines(f, x + pad + lw, top + pad + lh / 2, ls, { size, ...(o.color ? { color: o.color } : {}) });
    return top + h;
  };
  const mid = draw("User:", user, y, GREY);
  return draw("Assistant:", assistant, mid, "white");
}
