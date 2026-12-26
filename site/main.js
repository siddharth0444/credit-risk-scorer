// Wires the page together: inputs on the left, the model in the middle, drawings out.

import drawScorecard from "./scorecard.js";
import drawCrowd from "./crowd.js";
import { decisiveFactor, policy, reasonCodes, riskBand } from "./model.js";
import * as charts from "./charts.js";
import { pack, unpack } from "./share.js";

const $ = (id) => document.getElementById(id);
const percent = (v) => `${Math.round(v * 100)}%`;
const MODEL_LABELS = {
  "Baseline (predict average)": "Guess the average",
  "Logistic regression": "Logistic regression",
  "Gradient boosting (default settings)": "Gradient boosting",
  "Gradient boosting (tuned)": "Boosting, tuned",
};

// The two components expect the shadow root their markup sits in. Browsers without
// declarative shadow DOM leave the <template> in place, so attach it here.
function shadow(id) {
  const host = $(id), template = host.querySelector("template");
  if (!host.shadowRoot) host.attachShadow({ mode: "open" }).append(template.content);
  return host.shadowRoot;
}

function describe(values, months) {
  const late = months.filter((_, i) => values[i + 1] >= 1);
  if (!late.length) return "Never late";
  return late[0] === months[0] ? "Late right now" : `Late in ${late[0]}`;
}

function change(decisive, threshold) {
  if (!decisive) return "No single factor would.";
  const { factor, probability, changes } = decisive;
  // A decimal where rounding would make the risk look equal to the line.
  const tie = percent(probability) === percent(threshold);
  const risk = tie ? `${(probability * 100).toFixed(1)}%` : percent(probability);
  const above = probability >= threshold;
  return changes
    ? `If “${factor}” were typical, the risk would be ${risk} and they would ${above ? "" : "not "}`
      + "be flagged."
    : `No single factor would. The closest is “${factor}”: if it were typical, the risk would still `
      + `be ${risk}, ${above ? "above" : "below"} the ${percent(threshold)} line.`;
}

function start(data) {
  const scorecard = shadow("scorecard"), crowd = shadow("crowd");
  const scores = data.people.map(([p]) => p);
  const people = data.people.map(([p, defaulted]) => [Math.round(p * 1000), defaulted]);
  const state = { example: data.examples.at(-1), values: [], rules: null };

  // --- Building the inputs ---
  const field = (tag, index, label, props) => {
    const node = Object.assign(document.createElement(tag), props);
    node.setAttribute("aria-label", label);
    node.dataset.index = index;
    return node;
  };
  data.months.forEach((month, i) => {
    const status = field("select", 1 + i, `${month} repayment status`);
    status.append(...data.statuses.map(([code]) => new Option("", code)));
    const number = (index, label, min) => field("input", index, `${month} ${label}`,
      { type: "number", step: "any", required: true, inputMode: "numeric", min });
    const row = $("history").insertRow();
    const name = document.createElement("td");
    name.textContent = month;
    row.append(name);
    for (const node of [status, number(7 + i, "balance", ""), number(13 + i, "amount paid", 0)]) {
      row.insertCell().append(node);
    }
  });
  $("limit").dataset.index = 0;
  $("limit").required = true;
  $("limit").step = "any";
  const inputs = [$("limit"), ...$("history").querySelectorAll("select, input")];

  // Phones have no room for "Revolving (minimum paid)", so drop the explanation there.
  const narrow = matchMedia("(max-width: 520px)");
  const nameStatuses = () => {
    for (const option of $("history").querySelectorAll("option")) {
      const [, label] = data.statuses.find(([code]) => String(code) === option.value);
      option.textContent = narrow.matches ? label.split(/ \(| \/ /)[0] : label;
    }
  };
  narrow.addEventListener("change", nameStatuses);
  nameStatuses();

  data.examples.forEach((example) => {
    const label = document.createElement("label"), radio = document.createElement("input");
    Object.assign(radio, { type: "radio", name: "customer", value: example.id });
    radio.addEventListener("change", () => load(example));
    label.append(radio, describe(example.values, data.months));
    $("picker").append(label);
  });

  // --- Drawing ---
  function showScore() {
    const { probability, reasons } = reasonCodes(data, state.values);
    const { threshold } = state.rules;
    const edited = state.values.some((v, i) => v !== state.example.values[i]);
    $("reset").hidden = !edited;
    drawScorecard({ parentElement: scorecard, data: {
      customer: `Customer ${state.example.id}${edited ? ", edited" : ""}`,
      limit: state.values[0],
      months: data.months.map((name, i) => ({ name, late: Math.max(state.values[i + 1], 0) }))
        .reverse(),
      probability,
      band: riskBand(data.bands, probability),
      threshold,
      flagged: probability >= threshold,
      percentile: scores.filter((s) => s < probability - 5e-6).length / scores.length,
      population: scores.length,
      histogram: data.histogram,
    } });
    showReasons(reasons);
    $("decisive").textContent = change(decisiveFactor({ probability, reasons }, threshold), threshold);
  }

  function showReasons(reasons) {
    const points = reasons.map((r) => r.contribution * 100);
    const low = Math.min(...points, 0), span = Math.max(Math.max(...points, 0) - low, 10);
    $("reasons").style.setProperty("--zero", `${(-low / span) * 100}%`);
    $("reasons").replaceChildren(...reasons.map((r, i) => {
      const li = document.createElement("li"), name = document.createElement("span");
      const value = document.createElement("b"), track = document.createElement("div");
      const fill = document.createElement("div"), size = Math.abs(points[i]);
      name.textContent = r.factor;
      value.textContent = size < 0.5 ? "0" : `${points[i] > 0 ? "+" : "−"}${Math.round(size)}`;
      track.className = "track";
      fill.className = `fill ${points[i] > 0 ? "up" : "down"}`;
      fill.style.width = `${(size / span) * 100}%`;
      track.append(fill);
      li.append(name, value, track);
      return li;
    }));
  }

  function showPolicy() {
    const missed = Number($("missed").value), alarm = Number($("alarm").value);
    $("missed-value").textContent = missed.toFixed(1);
    $("alarm-value").textContent = alarm.toFixed(1);
    state.rules = policy(data.outcomes, missed, alarm);
    drawCrowd({ parentElement: crowd, data: { ...state.rules, people } });
  }

  function load(example, values = example.values) {
    state.example = example;
    state.values = [...values];
    for (const radio of $("picker").querySelectorAll("input")) {
      radio.checked = radio.value === String(example.id);
    }
    for (const node of inputs) node.value = state.values[node.dataset.index];
    showScore();
  }

  // --- Listening ---
  for (const node of inputs) {
    node.addEventListener("input", () => {
      if (!node.checkValidity()) return;  // keep the last valid score while typing
      state.values[node.dataset.index] = Number(node.value);
      showScore();
    });
  }
  $("reset").addEventListener("click", () => { load(state.example); $("limit").focus(); });
  $("share").addEventListener("click", async () => {
    const link = new URL(pack({ id: state.example.id, values: state.values,
      original: state.example.values, missed: Number($("missed").value),
      alarm: Number($("alarm").value) }), location.href).href;
    try {
      await navigator.clipboard.writeText(link);
      $("share").textContent = "Link copied";
    } catch {  // no permission: put the link where it can be copied by hand
      history.replaceState(null, "", link);
      $("share").textContent = "Link is in the address bar";
    }
    setTimeout(() => { $("share").textContent = "Copy link"; }, 2500);
  });
  for (const id of ["missed", "alarm"]) {
    $(id).addEventListener("input", () => { showPolicy(); showScore(); });
  }

  // Start from a shared link if there is one, now or when one is pasted into this tab.
  function restore() {
    const shared = unpack(location.hash, data);
    $("missed").value = shared?.missed ?? data.costs.missed;
    $("alarm").value = shared?.alarm ?? data.costs.alarm;
    showPolicy();
    load(shared?.example ?? state.example, shared?.values);
  }
  addEventListener("hashchange", restore);
  restore();

  // --- Evidence ---
  const ninth = data.calibration[8], caught = data.fairness.map((r) => r.caught);
  $("calibration-title").textContent =
    `When it says ${percent(ninth.predicted)}, about ${percent(ninth.observed)} default`;
  $("test-auc").textContent = data.test_auc.toFixed(3);
  const [aucLow, aucHigh] = data.ranges.roc_auc, [savingLow, savingHigh] = data.ranges.saving;
  $("auc-range").textContent = `${aucLow.toFixed(3)} to ${aucHigh.toFixed(3)}`;
  $("saving-range").textContent = `${percent(savingLow)} to ${percent(savingHigh)}`;
  $("caught-range").textContent =
    `${percent(Math.min(...caught))} and ${percent(Math.max(...caught))}`;
  $("trees").textContent = data.model.roots.length;
  charts.calibration($("calibration"), data.calibration, $("tip"));
  charts.models($("models"), data.models.map((m) => ({ ...m, label: MODEL_LABELS[m.name] })),
    $("tip"));
  charts.fairness($("fairness"), data.fairness, $("tip"));
}

try {
  const response = await fetch("data.json");
  if (!response.ok) throw new Error(`data.json: ${response.status}`);
  start(await response.json());
} catch (error) {
  console.error(error);
  $("failed").hidden = false;
}
