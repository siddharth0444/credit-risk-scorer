// The trained model, running in the browser. A port of features.py, explain.py and
// evaluation.py; tests/test_site.py checks that it gives the same answers as Python.

const sum = (values) => values.reduce((a, b) => a + b, 0);
const mean = (values) => sum(values) / values.length;

// `customer` holds the raw inputs in model order: limit, six statuses, six balances,
// six payments. Month 1 is September, the latest.
export function addFeatures(customer) {
  const limit = customer[0];
  const status = customer.slice(1, 7), bills = customer.slice(7, 13), paid = customer.slice(13, 19);
  const owed = bills.map((b) => Math.max(b, 0));
  // A payment in month k settles the statement issued the month before (month k + 1).
  const ratio = paid.slice(0, 5).map((amount, k) => {
    const prior = bills[k + 1];
    return Math.min(Math.max(prior > 0 ? amount / prior : 1, 0), 1.5);
  });
  return [...customer,
    status.filter((s) => s >= 1).length,
    Math.max(...status, 0),
    status.filter((s) => s === -1).length,
    status.filter((s) => s === -2).length,
    status.filter((s) => s === 0).length,
    owed[0] / limit,
    mean(owed) / limit,
    Math.max(...owed) / limit,
    ratio[0],
    mean(ratio),
    (bills[0] - bills[5]) / limit,
  ];
}

export function predict(model, customer) {
  const x = addFeatures(customer);
  const { feature, threshold, left, right, value } = model;
  let score = model.baseline;
  for (const root of model.roots) {
    let node = root;
    while (feature[node] >= 0) node = x[feature[node]] <= threshold[node] ? left[node] : right[node];
    score += value[node];
  }
  return 1 / (1 + Math.exp(-score));
}

// Set one group of inputs at a time to a typical customer who paid, and score again.
export function reasonCodes(data, customer) {
  const probability = predict(data.model, customer);
  const reasons = data.groups.map(({ name, columns }) => {
    const typical = [...customer];
    for (const c of columns) typical[c] = data.reference[c];
    return { factor: name, contribution: probability - predict(data.model, typical) };
  });
  reasons.sort((a, b) => Math.abs(b.contribution) - Math.abs(a.contribution));
  return { probability, reasons };
}

// The factor that comes closest to changing the decision if it were typical, or null.
export function decisiveFactor({ probability, reasons }, threshold) {
  const flagged = probability >= threshold, sign = flagged ? 1 : -1;
  const best = reasons.reduce((a, b) => (sign * b.contribution > sign * a.contribution ? b : a));
  if (sign * best.contribution <= 0) return null;
  const typical = probability - best.contribution;
  return { factor: best.factor, probability: typical, changes: (typical >= threshold) !== flagged };
}

export function riskBand(bands, probability) {
  return (bands.find(([upper]) => probability < upper) ?? bands.at(-1))[1];
}

// The cheapest threshold on the training predictions, and what it does to the test
// customers. Rows are [threshold, caught, false alarms, missed].
export function policy(outcomes, costMissed, costAlarm) {
  const cost = ([, , alarms, missed], n) => (costMissed * missed + costAlarm * alarms) / n;
  const { train, test, train_size: trainSize, test_size: n } = outcomes;
  let best = 0;
  train.forEach((row, i) => { if (cost(row, trainSize) < cost(train[best], trainSize)) best = i; });
  const [threshold, caught, alarms, missed] = test[best];
  const defaulters = caught + missed;
  const nobody = (costMissed * defaulters) / n, everyone = (costAlarm * (n - defaulters)) / n;
  return {
    threshold,
    recall: caught / defaulters,
    flagged_rate: (caught + alarms) / n,
    precision: caught + alarms ? caught / (caught + alarms) : 0,
    flag_nobody: nobody,
    flag_everyone: everyone,
    saving: 1 - cost(test[best], n) / Math.min(nobody, everyone),
    curve: test.map((row) => [row[0], cost(row, n), row[1], row[2], row[3]]),
  };
}
