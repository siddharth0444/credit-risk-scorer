// The three evidence charts, drawn as SVG at the width they are given.

const NS = "http://www.w3.org/2000/svg";
const RED = "#dd4f36", BLUE = "#1079b8", GRAY = "#a9bcc4";
const percent = (v, digits = 0) => `${(v * 100).toFixed(digits)}%`;

function el(tag, attrs = {}, text) {
  const node = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  if (text !== undefined) node.textContent = text;
  return node;
}

// Redraw a chart whenever its box changes width.
function responsive(box, draw) {
  let last = 0;
  new ResizeObserver(() => {
    const width = box.clientWidth;
    if (!width || width === last) return;
    last = width;
    box.replaceChildren(draw(width));
  }).observe(box);
}

// A mark that shows its numbers on hover, on touch and on keyboard focus.
function mark(tip, title, lines, children) {
  const g = el("g", { class: "mark", tabindex: 0, role: "img",
    "aria-label": `${title}. ${lines.join(". ")}` });
  g.append(...children);
  const show = () => {
    const strong = document.createElement("strong");
    strong.textContent = title;
    tip.replaceChildren(strong, ...lines.map((line) => {
      const row = document.createElement("div");
      row.textContent = line;
      return row;
    }));
    tip.hidden = false;
    const at = g.querySelector(".anchor").getBoundingClientRect(), box = tip.getBoundingClientRect();
    const left = Math.min(Math.max(at.left + at.width / 2 - box.width / 2, 8),
                          document.documentElement.clientWidth - box.width - 8);
    const above = at.top - box.height - 8;
    tip.style.transform = `translate(${left}px, ${above > 8 ? above : at.bottom + 8}px)`;
  };
  const hide = () => { tip.hidden = true; };
  g.addEventListener("pointerenter", show);
  g.addEventListener("focus", show);
  g.addEventListener("pointerleave", hide);
  g.addEventListener("blur", hide);
  return g;
}

const dot = (x, y, fill) => [el("circle", { class: "hit", cx: x, cy: y, r: 13 }),
                             el("circle", { class: "dot anchor", cx: x, cy: y, r: 7, fill })];

export function calibration(box, rows, tip) {
  responsive(box, (w) => {
    const h = 330, left = 62, right = 16, top = 8, bottom = 50, most = 0.8;
    const x = (v) => left + (v / most) * (w - left - right);
    const y = (v) => h - bottom - (v / most) * (h - top - bottom);
    const svg = el("svg", { height: h, viewBox: `0 0 ${w} ${h}` });
    for (const t of [0, 0.2, 0.4, 0.6, 0.8]) {
      svg.append(el("line", { class: "grid", x1: left, x2: w - right, y1: y(t), y2: y(t) }),
        el("line", { class: "grid", x1: x(t), x2: x(t), y1: top, y2: h - bottom }),
        el("text", { x: left - 8, y: y(t) + 4, "text-anchor": "end" }, percent(t)),
        el("text", { x: x(t), y: h - bottom + 20, "text-anchor": "middle" }, percent(t)));
    }
    svg.append(el("line", { class: "reference", x1: x(0), y1: y(0), x2: x(most), y2: y(most) }),
      el("text", { x: (left + w - right) / 2, y: h - 6, "text-anchor": "middle" },
        "Risk the model predicted"),
      el("text", { transform: `translate(11 ${(top + h - bottom) / 2}) rotate(-90)`,
        "text-anchor": "middle" }, "Share who really defaulted"));
    for (const r of rows) {
      svg.append(mark(tip, `Predicted ${percent(r.predicted, 1)}`,
        [`Defaulted ${percent(r.observed, 1)}`, `${r.customers} customers`],
        dot(x(r.predicted), y(r.observed), BLUE)));
    }
    return svg;
  });
}

export function models(box, rows, tip) {
  responsive(box, (w) => {
    const step = 50, h = rows.length * step, left = Math.min(168, w * 0.45), room = 52;
    const x = (v) => left + ((v - 0.5) / 0.3) * (w - left - room);
    const svg = el("svg", { height: h, viewBox: `0 0 ${w} ${h}` });
    rows.forEach((r, i) => {
      const y = i * step + step / 2, width = Math.max(x(r.auc) - left, 0), last = i === rows.length - 1;
      const bar = width ? el("path", { class: "anchor", fill: last ? BLUE : GRAY,
        d: `M${left} ${y - 10}h${width - 4}q4 0 4 4v12q0 4 -4 4h${4 - width}z` })
        : el("rect", { class: "anchor", x: left, y: y - 10, width: 1, height: 20, fill: GRAY });
      svg.append(mark(tip, r.label, [`ROC-AUC ${r.auc.toFixed(3)}`],
        [el("rect", { class: "hit", x: 0, y: y - 20, width: w, height: 40 }), bar]),
        el("text", { class: "name", x: left - 10, y: y + 5, "text-anchor": "end" }, r.label),
        el("text", { class: "value", x: left + width + 8, y: y + 5 }, r.auc.toFixed(3)));
    });
    return svg;
  });
}

export function fairness(box, rows, tip) {
  responsive(box, (w) => {
    const step = 32, left = 112, right = 18, h = rows.length * step + 30, from = 0.2, to = 0.8;
    const x = (v) => left + ((v - from) / (to - from)) * (w - left - right);
    const svg = el("svg", { height: h, viewBox: `0 0 ${w} ${h}` });
    for (const t of [0.2, 0.4, 0.6, 0.8]) {
      svg.append(el("line", { class: "grid", x1: x(t), x2: x(t), y1: 0, y2: h - 28 }),
        el("text", { x: x(t), y: h - 8, "text-anchor": "middle" }, percent(t)));
    }
    rows.forEach((r, i) => {
      const y = i * step + step / 2, size = `${r.customers.toLocaleString("en")} customers`;
      svg.append(el("line", { class: "grid", x1: left, x2: w - right, y1: y, y2: y }),
        el("text", { class: "name", x: left - 10, y: y + 5, "text-anchor": "end" }, r.group),
        mark(tip, r.group, [`${percent(r.alarms)} false alarms`, size], dot(x(r.alarms), y, BLUE)),
        mark(tip, r.group, [`${percent(r.caught)} of defaulters caught`, size],
          dot(x(r.caught), y, RED)));
    });
    return svg;
  });
}
