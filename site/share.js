// A customer, their edits and the two costs, packed into the part of the address after #.

const ALARM = [0.5, 5], MISSED = [1, 20];
const between = (v, [low, high]) => Number.isFinite(v) && v >= low && v <= high;
const numbers = (text) => (text ?? "").split(",").map((v) => (v.trim() ? Number(v) : NaN));

export function pack({ id, values, original, missed, alarm }) {
  const parts = new URLSearchParams({ customer: id, costs: `${missed},${alarm}` });
  if (values.some((v, i) => v !== original[i])) parts.set("history", values.join(","));
  return `#${parts.toString().replaceAll("%2C", ",")}`;
}

// Returns null unless every part is something the page itself could have produced.
export function unpack(hash, data) {
  const parts = new URLSearchParams(hash.replace(/^#/, ""));
  const example = data.examples.find((e) => String(e.id) === parts.get("customer"));
  const costs = numbers(parts.get("costs"));
  if (!example || costs.length !== 2) return null;
  const [missed, alarm] = costs;
  if (!between(missed, MISSED) || !between(alarm, ALARM)) return null;
  if (!parts.has("history")) return { example, values: [...example.values], missed, alarm };

  const values = numbers(parts.get("history"));
  const codes = data.statuses.map(([code]) => code);
  const valid = values.length === example.values.length && values.every(Number.isFinite)
    && between(values[0], [10_000, 1_000_000])
    && values.slice(1, 7).every((v) => codes.includes(v))
    && values.slice(13).every((v) => v >= 0);
  return valid ? { example, values, missed, alarm } : null;
}
