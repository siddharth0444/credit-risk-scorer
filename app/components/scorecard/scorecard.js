// The customer as a credit card, next to the model's verdict.
// Python sends the numbers; this file only draws them and animates between customers.

const COLORS = { Low: [58, 214, 176], Medium: [255, 196, 77], High: [255, 150, 84],
                 "Very high": [255, 104, 92] };
const SCALE_MAX = 0.9;
const NS = "http://www.w3.org/2000/svg";
const still = matchMedia("(prefers-reduced-motion: reduce)");
const views = new WeakMap();

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// A guilloche rosette, the line pattern used on banknotes. Each sixth of the circle
// is one month, clockwise from the top. On-time months stay smooth; the longer a
// payment is overdue, the more that month's lines tear.
function engrave(canvas, late, color, turn) {
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;
  if (canvas.width !== Math.round(w * dpr)) {
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const cx = w * 0.68, cy = h * 0.47, radius = h * 0.6;
  const rings = 46, steps = 540;
  const tear = new Float32Array(steps + 1);
  for (let s = 0; s <= steps; s++) {
    const a = (s / steps) * 6;                    // position measured in months
    for (let m = 0; m < 6; m++) {
      let d = Math.abs(a - (m + 0.5));
      d = Math.min(d, 6 - d);
      tear[s] += late[m] * Math.exp(-((d / 0.42) ** 2));
    }
  }
  ctx.lineWidth = 0.75;
  for (let i = 0; i < rings; i++) {
    const f = i / (rings - 1);
    const base = radius * (0.16 + 0.84 * f);
    ctx.beginPath();
    for (let s = 0; s <= steps; s++) {
      const t = (s / steps) * Math.PI * 2;
      const wave = 0.13 * Math.sin(12 * t + f * 7 + turn) + 0.07 * Math.sin(18 * t - f * 11 - turn);
      const rip = tear[s] * (0.05 * Math.sin(47 * t + i * 1.9) + 0.045 * Math.sin(83 * t - i * 2.7)
                             + 0.05 * f);
      const r = base * (1 + wave + rip);
      const x = cx + r * Math.sin(t), y = cy - r * Math.cos(t);
      s ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    const lift = 0.5 + 0.5 * Math.sin(f * Math.PI);
    ctx.strokeStyle = `rgb(${color.join(" ")} / ${0.2 + 0.42 * lift})`;
    ctx.stroke();
  }
  // Keep the text on the left readable.
  const fade = ctx.createLinearGradient(0, 0, w * 0.62, 0);
  fade.addColorStop(0, "rgb(9 24 32 / 0.92)");
  fade.addColorStop(0.45, "rgb(9 24 32 / 0.5)");
  fade.addColorStop(1, "rgb(9 24 32 / 0)");
  ctx.fillStyle = fade;
  ctx.fillRect(0, 0, w, h);
  const floor = ctx.createLinearGradient(0, h * 0.55, 0, h);
  floor.addColorStop(0, "rgb(9 24 32 / 0)");
  floor.addColorStop(1, "rgb(9 24 32 / 0.88)");
  ctx.fillStyle = floor;
  ctx.fillRect(0, h * 0.55, w, h * 0.45);
}

// Where this customer sits among all test customers.
function drawScale(view) {
  const { data, scale } = view;
  const w = scale.clientWidth;
  if (!w) return;
  const top = 26, plot = 62, h = top + plot + 22;
  const x = (p) => (p / SCALE_MAX) * w;
  const most = Math.max(...data.histogram);
  const bin = SCALE_MAX / data.histogram.length;
  const svg = el("svg", { height: h, viewBox: `0 0 ${w} ${h}`, role: "img",
    "aria-label": `Predicted risk of ${data.population.toLocaleString("en")} test customers, `
      + `with this customer at ${Math.round(data.probability * 100)}% and the flagging line at `
      + `${Math.round(data.threshold * 100)}%` });
  const here = Math.min(Math.floor(data.probability / bin), data.histogram.length - 1);
  data.histogram.forEach((n, i) => {
    const bh = Math.max((n / most) * plot, n ? 1.5 : 0), left = x(i * bin) + 1;
    const hit = el("rect", { class: "hit", x: left - 1, y: top, width: x(bin), height: plot });
    const range = `${Math.round(i * bin * 100)}-${Math.round((i + 1) * bin * 100)}%`;
    hit.append(el("title", {}, `${n.toLocaleString("en")} customers at ${range} risk`));
    svg.append(hit, el("rect", { class: i === here ? "bar here" : "bar", x: left, y: top + plot - bh,
      width: Math.max(x(bin) - 2, 1), height: bh, rx: Math.min(2, bh / 2),
      "pointer-events": "none" }));
  });
  svg.append(el("line", { class: "base", x1: 0, x2: w, y1: top + plot + 0.5, y2: top + plot + 0.5 }));
  for (const t of [0, 0.2, 0.4, 0.6, 0.8]) {
    svg.append(el("text", { class: "axis", x: x(t), y: h - 4,
      "text-anchor": t ? "middle" : "start" }, `${t * 100}%`));
  }
  const tx = x(data.threshold);
  svg.append(el("line", { class: "policy", x1: tx, x2: tx, y1: 14, y2: top + plot }));
  // Label the line on the side away from the customer, if there is room for it.
  const rule = Math.round(data.threshold * 100);
  const label = w < 420 ? `${rule}% line` : `Flag above ${rule}%`;
  const toRight = data.probability < data.threshold || tx < (w < 420 ? 56 : 96);
  svg.append(el("text", { class: "policy-label", x: tx + (toRight ? 6 : -6), y: 12,
    "text-anchor": toRight ? "start" : "end" }, label));
  const needle = el("g", { class: "needle" });
  const px = view.shown.p;
  const flip = x(data.probability) > w - 110;
  needle.append(el("line", { x1: 0, x2: 0, y1: 18, y2: top + plot }),
    el("circle", { cx: 0, cy: 20, r: 6 }),
    el("text", { x: data.probability < data.threshold || flip ? -11 : 11, y: 24,
      "text-anchor": data.probability < data.threshold || flip ? "end" : "start" },
      x(data.probability) < 100 && data.probability < data.threshold ? "" : "This customer"));
  needle.setAttribute("transform", `translate(${x(px)} 0)`);
  svg.append(needle);
  scale.replaceChildren(svg);
  view.needle = needle;
  view.x = x;
}

function paint(view) {
  const { shown, root, canvas } = view;
  root.querySelector(".odds-value").textContent = Math.round(shown.p * 100);
  view.needle?.setAttribute("transform", `translate(${view.x(shown.p)} 0)`);
  engrave(canvas, shown.late, shown.color.map(Math.round), shown.turn);
}

function animateTo(view, target) {
  cancelAnimationFrame(view.frame);
  const from = structuredClone(view.shown);
  const mix = (a, b, k) => a + (b - a) * k;
  if (still.matches) { view.shown = target; paint(view); return; }
  const start = performance.now(), length = 950;
  const tick = (now) => {
    const raw = Math.min((now - start) / length, 1), k = 1 - (1 - raw) ** 4;
    view.shown = {
      p: mix(from.p, target.p, k),
      late: from.late.map((v, i) => mix(v, target.late[i], k)),
      color: from.color.map((v, i) => mix(v, target.color[i], k)),
      turn: mix(from.turn, target.turn, k),
    };
    paint(view);
    if (raw < 1) view.frame = requestAnimationFrame(tick);
  };
  view.frame = requestAnimationFrame(tick);
}

function mount(parent) {
  const root = parent.querySelector(".scorecard");
  const card = root.querySelector(".card");
  const view = { root, card, canvas: root.querySelector(".engraving"),
    scale: root.querySelector(".scale"), frame: 0,
    shown: { p: 0, late: [0, 0, 0, 0, 0, 0], color: COLORS.Low, turn: -2.4 } };
  card.addEventListener("pointermove", (e) => {
    if (still.matches || e.pointerType === "touch") return;
    const box = card.getBoundingClientRect();
    const dx = (e.clientX - box.left) / box.width - 0.5;
    const dy = (e.clientY - box.top) / box.height - 0.5;
    card.style.setProperty("--tilt-y", `${dx * 12}deg`);
    card.style.setProperty("--tilt-x", `${-dy * 10}deg`);
  });
  card.addEventListener("pointerleave", () => {
    card.style.setProperty("--tilt-y", "0deg");
    card.style.setProperty("--tilt-x", "0deg");
  });
  view.resize = new ResizeObserver(() => { if (view.data) { drawScale(view); paint(view); } });
  view.resize.observe(root);
  return view;
}

export default function ({ data, parentElement }) {
  let view = views.get(parentElement);
  if (!view || !view.root.isConnected) {
    view = mount(parentElement);
    views.set(parentElement, view);
  }
  const { root, card } = view;
  view.data = data;
  const line = Math.round(data.threshold * 100);
  root.dataset.band = data.band;
  root.querySelector(".card-customer").textContent = data.customer;
  root.querySelector(".card-limit b").textContent = `NT$ ${data.limit.toLocaleString("en")}`;
  root.querySelector(".card-months").replaceChildren(...data.months.map((m) => {
    const li = document.createElement("li");
    if (m.late) li.className = "late";
    li.textContent = m.late ? `${m.name} +${m.late}` : m.name;
    return li;
  }));
  const lateMonths = data.months.filter((m) => m.late)
    .map((m) => `${m.name}, ${m.late} month${m.late > 1 ? "s" : ""} late`);
  card.setAttribute("aria-label", `${data.customer}. Credit limit NT$ `
    + `${data.limit.toLocaleString("en")}. ${lateMonths.join("; ") || "No late payments."}`);
  root.querySelector(".band span").textContent = `${data.band} risk`;

  const decision = root.querySelector(".decision");
  decision.classList.toggle("flagged", data.flagged);
  const strong = document.createElement("b");
  strong.textContent = data.flagged ? "Flag for action. " : "No action needed. ";
  decision.replaceChildren(strong, `The risk is ${data.flagged ? "above" : "below"} the `
    + `bank’s ${line}% line.`);
  root.querySelector(".scale-note").textContent =
    `Riskier than ${Math.round(data.percentile * 100)}% of the `
    + `${data.population.toLocaleString("en")} customers in the test set, shown as bars.`;

  drawScale(view);
  const color = COLORS[data.band];
  animateTo(view, { p: data.probability, late: data.months.map((m) => Math.min(m.late, 4) / 2),
    color, turn: view.shown.turn + 1.2 });
  return () => {
    cancelAnimationFrame(view.frame);
    view.resize.disconnect();
    views.delete(parentElement);
  };
}
