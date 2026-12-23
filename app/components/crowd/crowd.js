// Every test customer as one dot, sorted by predicted risk. The flagging line is chosen
// in Python from the two cost sliders. Under the dots, on the same axis, is what each
// possible line would cost. All counts come from Python; nothing is recomputed here.

const NS = "http://www.w3.org/2000/svg";
const RISK_MAX = 0.9;
const BAD = "#ee604e", GOOD = "#3d93d8", MISSED_ALPHA = 0.85, LEFT_ALPHA = 0.42;
const still = matchMedia("(prefers-reduced-motion: reduce)");
const views = new WeakMap();

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

const percent = (v) => `${Math.round(v * 100)}%`;
const count = (v) => v.toLocaleString("en");

// Stack the dots in columns, defaulters at the bottom, so each column also reads as
// "how many people at this risk level really defaulted".
function layout(view) {
  const { people } = view.data;
  const w = view.plot.clientWidth;
  const height = w < 560 ? 250 : 380;
  let pitch = 7, columns, tallest;
  do {
    pitch -= 0.1;
    columns = new Map();
    people.forEach(([risk, defaulted]) => {
      const c = Math.floor(((risk / 1000 / RISK_MAX) * w) / pitch);
      if (!columns.has(c)) columns.set(c, [0, 0]);
      columns.get(c)[defaulted] += 1;
    });
    tallest = Math.max(...[...columns.values()].map(([a, b]) => a + b));
  } while (tallest * pitch > height && pitch > 1.2);
  const dots = [];
  for (const [c, [paid, bad]] of columns) {
    for (let i = 0; i < paid + bad; i++) {
      dots.push({ x: (c + 0.5) * pitch, y: (i + 0.5) * pitch, bad: i < bad });
    }
  }
  view.w = w;
  view.top = 40;
  view.floor = view.top + tallest * pitch;
  view.curveTop = view.floor + 84;
  view.curveFloor = view.curveTop + (w < 560 ? 120 : 140);
  view.h = view.curveFloor + 30;
  view.dots = dots;
  view.r = Math.max(pitch * 0.41, 0.55);
  view.x = (p) => (p / RISK_MAX) * w;
}

function paintDots(view, line, rise) {
  const { canvas, dots, w, h, floor, r } = view;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
    canvas.style.height = `${h}px`;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const at = view.x(line);
  const groups = [[BAD, 1, (d) => d.bad && d.x >= at], [GOOD, 1, (d) => !d.bad && d.x >= at],
                  [BAD, MISSED_ALPHA, (d) => d.bad && d.x < at],
                  [GOOD, LEFT_ALPHA, (d) => !d.bad && d.x < at]];
  for (const [color, alpha, wanted] of groups) {
    ctx.fillStyle = color;
    ctx.globalAlpha = alpha;
    ctx.beginPath();
    for (const d of dots) {
      if (!wanted(d)) continue;
      const k = Math.min(Math.max(rise * 1.7 - (d.x / w) * 0.7, 0), 1);
      const y = floor - d.y * (1 - (1 - k) ** 3);
      if (k <= 0) continue;
      ctx.moveTo(d.x + r, y);
      ctx.arc(d.x, y, r, 0, 7);
    }
    ctx.fill();
  }
  ctx.globalAlpha = 1;
}

function drawOver(view) {
  const { svg, data, w, h, x, floor, curveTop, curveFloor } = view;
  const narrow = w < 560;
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`);
  const most = data.flag_everyone > data.flag_nobody ? data.flag_everyone : data.flag_nobody;
  const ceiling = Math.min(most, data.flag_everyone * 2.2) * 1.12;
  const y = (c) => curveFloor - (Math.min(c, ceiling) / ceiling) * (curveFloor - curveTop);
  view.y = y;
  svg.replaceChildren();
  svg.append(el("line", { class: "grid", x1: 0, x2: w, y1: floor + 1, y2: floor + 1 }),
    el("line", { class: "grid", x1: 0, x2: w, y1: curveFloor, y2: curveFloor }));
  view.marker = el("g");
  view.marker.append(
    el("line", { class: "line", x1: 0, x2: 0, y1: 20, y2: curveFloor }),
    el("text", { class: "flag-label halo", x: 10, y: 28 }, ""));
  svg.append(view.marker);
  for (const t of [0, 0.2, 0.4, 0.6, 0.8]) {
    for (const base of [floor, curveFloor]) {
      svg.append(el("text", { class: "tick halo", x: x(t), y: base + 20,
        "text-anchor": t ? "middle" : "start" }, percent(t)));
    }
  }
  svg.append(el("text", { x: w, y: floor + 20, "text-anchor": "end" },
    narrow ? "risk" : "predicted risk"));

  const lower = Math.min(data.flag_everyone, data.flag_nobody);
  for (const [label, cost] of [["Flag everyone", data.flag_everyone],
                               ["Flag nobody", data.flag_nobody]]) {
    if (cost > ceiling) continue;
    svg.append(el("line", { class: "reference", x1: 0, x2: w, y1: y(cost), y2: y(cost) }),
      el("text", { class: "halo", x: w, y: y(cost) + (cost === lower ? 18 : -7),
        "text-anchor": "end" },
        `${label}: ${cost.toFixed(2)}`));
  }
  const points = data.curve.filter((c) => c[0] <= RISK_MAX && c[1] <= ceiling);
  svg.append(el("path", { class: "curve",
    d: points.map((c, i) => `${i ? "L" : "M"}${x(c[0]).toFixed(1)} ${y(c[1]).toFixed(1)}`).join("") }));

  view.best = el("circle", { class: "best", r: 6 });
  view.cross = el("line", { class: "cross", y1: 20, y2: curveFloor, visibility: "hidden" });
  svg.append(view.cross, view.best, el("text", { class: "title halo", x: 0,
    y: curveTop - 24 }, "Cost per customer at each line"));
}

function costAt(data, line) {
  return data.curve.reduce((a, b) => (Math.abs(b[0] - line) < Math.abs(a[0] - line) ? b : a));
}

function placeLine(view, line) {
  const { data, marker, best, x, y } = view;
  marker.setAttribute("transform", `translate(${x(line)} 0)`);
  marker.querySelector("text").textContent = `Flagged: above ${percent(line)}`;
  const row = costAt(data, line);
  best.setAttribute("cx", x(line));
  best.setAttribute("cy", y(row[1]));
}

function moveLine(view, target) {
  cancelAnimationFrame(view.frame);
  const from = view.line, first = view.rise < 1;
  if (still.matches) {
    view.line = target;
    view.rise = 1;
    paintDots(view, target, 1);
    placeLine(view, target);
    return;
  }
  const start = performance.now(), length = first ? 1500 : 650, risen = view.rise;
  const tick = (now) => {
    const raw = Math.min((now - start) / length, 1), k = 1 - (1 - raw) ** 3;
    view.line = from + (target - from) * k;
    view.rise = first ? risen + (1 - risen) * raw : 1;
    paintDots(view, view.line, view.rise);
    placeLine(view, view.line);
    if (raw < 1) view.frame = requestAnimationFrame(tick);
  };
  view.frame = requestAnimationFrame(tick);
}

function inspect(view, line) {
  const { tip, data, w, x, cross } = view;
  const [at, cost, caught, alarms, missed] = costAt(data, line);
  view.probe = at;
  cross.setAttribute("x1", x(at));
  cross.setAttribute("x2", x(at));
  cross.setAttribute("visibility", "visible");
  const rows = [["Defaulters caught", count(caught)], ["Defaulters missed", count(missed)],
                ["False alarms", count(alarms)], ["Cost per customer", cost.toFixed(2)]];
  const title = document.createElement("strong");
  title.textContent = `If the line were ${percent(at)}`;
  tip.replaceChildren(title, ...rows.map(([label, value]) => {
    const row = document.createElement("span"), b = document.createElement("b");
    b.textContent = value;
    row.append(label, b);
    return row;
  }));
  tip.hidden = false;
  const left = x(at) + 16;
  tip.style.left = `${left + 226 > w ? Math.max(x(at) - 242, 0) : left}px`;
}

function mount(parent) {
  const root = parent.querySelector(".crowd");
  const view = { root, plot: root.querySelector(".plot"), canvas: root.querySelector(".dots"),
    svg: root.querySelector(".over"), tip: root.querySelector(".tip"),
    frame: 0, line: 0.5, rise: 0, seen: false };
  const { plot, tip } = view;
  const leave = () => { tip.hidden = true; view.cross?.setAttribute("visibility", "hidden"); };
  const limit = (v) => Math.min(Math.max(v, 0.01), RISK_MAX - 0.01);
  plot.addEventListener("pointermove", (e) => {
    const box = plot.getBoundingClientRect();
    inspect(view, limit(((e.clientX - box.left) / box.width) * RISK_MAX));
  });
  plot.addEventListener("pointerleave", leave);
  plot.addEventListener("blur", leave);
  plot.addEventListener("keydown", (e) => {
    const step = { ArrowLeft: -0.01, ArrowRight: 0.01 }[e.key];
    if (!step) return;
    e.preventDefault();
    inspect(view, limit((tip.hidden ? view.data.threshold : view.probe) + step));
  });
  view.resize = new ResizeObserver(() => {
    if (!view.data || plot.clientWidth === view.w) return;
    layout(view);
    drawOver(view);
    paintDots(view, view.line, view.rise);
    placeLine(view, view.line);
  });
  view.resize.observe(plot);
  // Hold the entrance until the reader scrolls to it.
  view.watch = new IntersectionObserver((entries) => {
    if (view.seen || !entries.some((e) => e.isIntersecting)) return;
    view.seen = true;
    moveLine(view, view.data.threshold);
  }, { threshold: 0.15 });
  view.watch.observe(plot);
  return view;
}

export default function ({ data, parentElement }) {
  let view = views.get(parentElement);
  if (!view || !view.root.isConnected) {
    view = mount(parentElement);
    views.set(parentElement, view);
  }
  view.data = data;
  const show = (key, text) => { view.root.querySelector(`[data-key=${key}]`).textContent = text; };
  show("recall", percent(data.recall));
  show("flagged", percent(data.flagged_rate));
  show("precision", percent(data.precision));
  show("saving", percent(Math.abs(data.saving)));
  view.root.querySelector(".lead dt").textContent = data.saving >= 0
    ? "cheaper than the best rule without a model" : "dearer than the best rule without a model";
  layout(view);
  drawOver(view);
  paintDots(view, view.line, view.rise);
  placeLine(view, view.line);
  if (view.seen) moveLine(view, data.threshold);
  return () => {
    cancelAnimationFrame(view.frame);
    view.resize.disconnect();
    view.watch.disconnect();
    views.delete(parentElement);
  };
}
