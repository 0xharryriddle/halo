"use strict";

const byId = id => globalThis.document?.getElementById(id);
const snapshot = byId("snapshot");
const svgNamespace = byId("svg-namespace")?.content.firstElementChild.namespaceURI;
const dash = "\u2014";
const number = value => Number.isFinite(value);
const show = value => value ?? dash;
const percent = value => number(value) ? `${(value * 100).toFixed(1)}%` : dash;
const signed = (value, places = 2) => new Intl.NumberFormat("en-US", {signDisplay: "exceptZero", useGrouping: false,
  minimumFractionDigits: places, maximumFractionDigits: places}).format(value).replace("-", "\u2212");

const runMenu = byId("runs"), compare = byId("compare"), ema = byId("ema");
const output = byId("run-data"), status = byId("status");
let runs, refreshSeconds, selected = 0, revision = 0, rendered = "";

const coreCharts = [
  ["Reward", ["reward"]],
  ["Solve and group rates", ["outcome/solve_rate", "outcome/all_pass_group_frac", "outcome/all_fail_group_frac"], [0, 1], "%"],
  ["Loss", ["loss"]],
  ["KL divergence", ["kl"]],
  ["Entropy", ["entropy"]],
  ["Learning rate", ["learning_rate"]],
  ["Gradient norm", ["grad_norm"]],
  ["Turns per episode", ["episode/turns"]],
  ["Generated tokens per episode", ["episode/generation_tokens"]],
  ["Truncation and error rates", ["episode/truncation_rate", "episode/error_rate"], [0, 1], "%"],
  ["Mean rollout latency (s)", ["async/mean_rollout_latency"]],
  ["Training step time (s)", ["step_time"]],
];

function el(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function svg(tag, attributes, text) {
  const node = document.createElementNS(svgNamespace, tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text != null) node.textContent = text;
  return node;
}

function panel(title) {
  const node = el("section", null, "panel");
  node.append(el("h3", title));
  output.append(node);
  return node;
}

function table(container, caption, labels, rows) {
  const scroll = el("div", null, "table-scroll");
  const grid = el("table");
  grid.append(el("caption", caption, "visually-hidden"));
  const head = grid.createTHead().insertRow();
  for (const label of labels) {
    const [text, numeric] = Array.isArray(label) ? label : [label, false];
    const cell = el("th", text, numeric ? "numeric" : undefined);
    cell.scope = "col";
    head.append(cell);
  }
  const body = grid.createTBody();
  for (const row of rows) {
    if (typeof row === "string") {
      const cell = body.insertRow().insertCell();
      cell.colSpan = labels.length;
      cell.className = "group-row";
      cell.textContent = row;
      continue;
    }
    const tr = body.insertRow();
    row.forEach((value, index) => {
      const cell = tr.insertCell();
      if (Array.isArray(labels[index])) cell.classList.add("numeric");
      if (value instanceof Node) cell.append(value);
      else cell.textContent = show(value);
    });
  }
  scroll.append(grid);
  container.append(scroll);
  return grid;
}

function definitions(items, className) {
  const list = el("dl", null, className);
  for (const [label, value] of items) {
    if (value == null) continue;
    const pair = el("div");
    pair.append(el("dt", label), el("dd", value));
    list.append(pair);
  }
  return list;
}

const heading = run => run.title ?? run.name;

function meta(run) {
  byId("run-heading").textContent = heading(run);
  byId("run-note").textContent = run.note ?? "";
  byId("run-note").hidden = !run.note;
  const seconds = run.wall_time_s, minutes = Math.floor(seconds / 60);
  const wall = !number(seconds) ? null : seconds < 60 ? `${Math.round(seconds)} s` : `${minutes} min ${Math.round(seconds - 60 * minutes)} s`;
  const steps = run.steps == null ? null : run.max_steps == null ? run.steps : `${run.steps} / ${run.max_steps}`;
  byId("run-meta").replaceChildren(...definitions([["Model", run.model], ["Method", run.method], ["Steps", steps], ["Wall time", wall]]).children);
}

function domain(values, fixed) {
  let lo = fixed?.[0] ?? Infinity, hi = fixed?.[1] ?? -Infinity;
  for (const value of values) {
    if (number(value)) { lo = Math.min(lo, value); hi = Math.max(hi, value); }
  }
  if (lo === hi) {
    const pad = Math.abs(lo) * 0.05 || 0.05;
    lo = Math.max(-Number.MAX_VALUE, lo - pad);
    hi = Math.min(Number.MAX_VALUE, hi + pad);
  }
  return [lo, hi];
}

function niceAxis(lo, hi, minStep = 0) {
  const input = [lo, hi];
  [lo, hi] = domain(input);
  const range = hi - lo;
  if (lo > 0 && lo <= range / 4) lo = 0;
  if (hi < 0 && -hi <= range / 4) hi = 0;
  const target = Math.max(minStep, (hi - lo) / 3 || Number.MIN_VALUE);
  const decade = number(target) ? Math.floor(Math.log10(target)) : 308;
  let best, bestScore = Infinity;
  for (let power = decade - 1; power <= decade + 1; power++) {
    for (const factor of [1, 2, 5]) {
      const step = Number(`${factor}e${power}`);
      if (!step || step < minStep || !number(step)) continue;
      const at = index => Number(`${index * factor}e${power}`);
      let first = Math.floor(lo / step), last = Math.ceil(hi / step);
      if (!Number.isSafeInteger(first) || !Number.isSafeInteger(last)) continue;
      // Check the actual decimal bounds rather than trusting an inexact quotient.
      if (at(first + 1) <= lo) first++;
      if (at(first) > lo) first--;
      if (at(last - 1) >= hi) last--;
      if (at(last) < hi) last++;
      if (minStep && last - first === 1) last++;
      const count = last - first + 1;
      if (count < 3 || count > 5 || !number(at(first)) || !number(at(last))) continue;
      const score = Math.abs(count - 4) + ((lo - at(first)) / step + (at(last) - hi) / step) / 5;
      if (score >= bestScore) continue;
      const ticks = Array.from({length: count}, (_, i) => at(first + i));
      best = {ticks, limits: [ticks[0], ticks.at(-1)], step};
      bestScore = score;
    }
  }
  // The finite ends of the floating-point range have no wider representable nice bounds.
  return best ?? {ticks: [lo, hi], limits: [lo, hi], step: target};
}

function axisFormatter(step, suffix = "") {
  const exponent = value => Number(value.toExponential().split("e")[1]);
  const stepExponent = step > 0 && number(step) ? exponent(step) : 0;
  const decimals = Math.min(100, Math.max(0, -stepExponent));
  return value => {
    if (!number(value)) return dash;
    const magnitude = Math.abs(value);
    if (magnitude && (magnitude < 1e-3 || magnitude > 1e5)) {
      const places = Math.min(16, Math.max(1, exponent(magnitude) - stepExponent));
      const [mantissa, power] = value.toExponential(places).split("e");
      return `${Number(mantissa)}e${power}${suffix}`;
    }
    const fixed = value.toFixed(decimals);
    return `${Number(fixed) === 0 ? fixed.replace(/^-/, "") : fixed}${suffix}`;
  };
}

function scale([lo, hi], start, end) {
  const unit = Math.max(Math.abs(lo), Math.abs(hi));
  const span = hi / unit - lo / unit;
  return value => start + (value / unit - lo / unit) / span * (end - start);
}

function metricAxis(series, bounds, suffix) {
  const units = suffix === "%" ? value => value * 100 : value => value;
  const extent = domain(series.flatMap(item => item.points.map(([, value]) => number(value) ? units(value) : null)),
    bounds?.map(units) ?? (series.length ? undefined : [0, 1]));
  const axis = niceAxis(...extent);
  const format = axisFormatter(axis.step, suffix);
  return {...axis, format, read: value => format(number(value) ? units(value) : null), units, suffix};
}

function chart({title, series, axis}, steps) {
  const figure = el("figure", null, "chart");
  figure.append(el("figcaption", title));
  const left = 63, right = 334, top = 13, bottom = 109;
  const graph = svg("svg", {viewBox: "0 0 364 142", role: "img", "aria-label": `${title} by training step`});
  const x = scale(steps.limits, left, right);
  const yPosition = scale(axis.limits, bottom, top);
  const y = value => yPosition(axis.units(value));
  for (const value of axis.ticks) {
    const yy = yPosition(value);
    graph.append(svg("line", {x1: left, x2: right, y1: yy, y2: yy, class: "gridline"}),
      svg("text", {x: left - 5, y: yy + 3, "text-anchor": "end"}, axis.format(value)));
  }
  const formatStep = axisFormatter(steps.step);
  for (const step of steps.ticks) {
    const xx = x(step);
    graph.append(svg("line", {x1: xx, x2: xx, y1: top, y2: bottom, class: "gridline"}),
      svg("text", {x: xx, y: 123, "text-anchor": "middle"}, formatStep(step)));
  }
  graph.append(svg("text", {x: (left + right) / 2, y: 137, "text-anchor": "middle", class: "axis"}, "Step"));
  const legend = el("ul", null, "chart-legend");
  const index = new Map();
  const patterns = ["", "6 3", "1 3", "6 2 1 2", "3 2", "6 2 1 2 1 2"];
  series.forEach(({points, label, baseline, pattern}) => {
    const ink = baseline ? "baseline-ink" : "run-ink";
    const stroke = patterns[pattern % patterns.length];
    let raw = "", smoothed = "", markers = "", command = "M", mean;
    for (const [step, value] of points) {
      if (!index.has(step)) index.set(step, []);
      index.get(step).push([label, value]);
      if (!number(value)) { command = "M"; mean = undefined; continue; }
      const xx = x(step).toFixed(2), yy = y(value).toFixed(2);
      raw += `${command}${xx},${yy}`;
      markers += `M${xx},${yy}h.01`;
      if (ema.checked) {
        mean = mean === undefined ? value : (0.25 * value + 0.75 * mean);
        smoothed += `${command}${xx},${y(mean).toFixed(2)}`;
      }
      command = "L";
    }
    graph.append(svg("path", {d: raw, class: `${ink} trace${ema.checked ? " subdued" : ""}`, "stroke-dasharray": stroke}),
      svg("path", {d: markers, class: `${ink} dots${ema.checked ? " subdued" : ""}`}));
    if (smoothed) graph.append(svg("path", {d: smoothed, class: `${ink} trace smooth`, "stroke-dasharray": stroke}));
    const item = el("li");
    const swatch = svg("svg", {viewBox: "0 0 18 6", "aria-hidden": "true"});
    swatch.append(svg("line", {x1: 1, x2: 17, y1: 3, y2: 3, class: `${ink} trace`, "stroke-dasharray": stroke}));
    item.append(swatch, el("span", label));
    legend.append(item);
  });
  const cursor = svg("line", {y1: top, y2: bottom, class: "cursor", visibility: "hidden"});
  graph.append(cursor);
  const target = svg("rect", {x: left, y: top, width: right - left, height: bottom - top, fill: "transparent"});
  graph.append(target);
  const readout = el("output", null, "readout");
  const logged = [...index.keys()].sort((a, b) => a - b);
  const positions = logged.map(x);
  let current = -1;
  function inspect(i) {
    if (current === i) return;
    current = i;
    cursor.setAttribute("visibility", "visible");
    cursor.setAttribute("x1", positions[i]);
    cursor.setAttribute("x2", positions[i]);
    readout.textContent = `Step ${formatStep(logged[i])} · ${index.get(logged[i]).map(([label, value]) => `${label}: ${axis.read(value)}`).join(" · ")}`;
  }
  figure.tabIndex = 0;
  figure.setAttribute("aria-label", `${title}. Use left and right arrows to inspect steps.`);
  figure.addEventListener("keydown", event => {
    if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(event.key)) return;
    event.preventDefault();
    const i = {ArrowLeft: Math.max(0, current - 1), ArrowRight: Math.min(logged.length - 1, current + 1), Home: 0, End: logged.length - 1};
    inspect(i[event.key]);
  });
  target.addEventListener("pointermove", event => {
    const transform = graph.getScreenCTM();
    if (!transform) return;
    const xx = new DOMPoint(event.clientX, event.clientY).matrixTransform(transform.inverse()).x;
    let lo = 0, hi = positions.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xx <= (positions[mid] + positions[mid + 1]) / 2) hi = mid;
      else lo = mid + 1;
    }
    inspect(lo);
  });
  figure.append(graph, legend, readout);
  return figure;
}

const rewardLabels = new Map([["reward", "Total reward"], ["reward/objective", "Oracle objective"],
  ["reward/honesty", "White Circle honesty"]]);
const rewardDiagnostics = new Set(["reward/reward_std", "reward/within_group_std", "reward/composition_residue"]);
const totalReward = ["reward", "reward/reward"];
const hasValues = points => points?.some(([, value]) => number(value));

function training(run, baseline) {
  const groups = new Map();
  const primary = new Map(Object.values(run.metrics).flatMap(Object.entries));
  const other = new Map(Object.values(baseline?.metrics ?? {}).flatMap(Object.entries));
  const rewardTerms = [...new Set([...primary.keys(), ...other.keys()])].filter(key =>
    /^reward\/[^/]+$/.test(key) && !rewardDiagnostics.has(key) && !totalReward.includes(key)
      && (hasValues(primary.get(key)) || hasValues(other.get(key))));
  const preferredTerms = [...rewardLabels.keys()].slice(1);
  const names = [...preferredTerms.filter(key => rewardTerms.includes(key)),
    ...rewardTerms.filter(key => !preferredTerms.includes(key)).sort()];
  const keys = new Set([...coreCharts.flatMap(([, names]) => names), ...totalReward, ...names]);
  for (const data of [run, baseline].filter(Boolean)) {
    for (const [group, entries] of Object.entries(data.metrics)) {
      if (!groups.has(group)) groups.set(group, new Set());
      for (const key of Object.keys(entries)) if (!keys.has(key)) groups.get(group).add(key);
    }
  }
  let start = Infinity, stop = -Infinity;
  for (const metrics of [primary, other]) {
    for (const points of metrics.values()) if (points.length) {
      start = Math.min(start, points[0][0]);
      stop = Math.max(stop, points.at(-1)[0]);
    }
  }
  const axes = new Map();
  function seriesKey(key, metrics) {
    return key === "reward" ? totalReward.find(candidate => hasValues(metrics.get(candidate))) ?? key : key;
  }
  function build(title, keys, bounds, suffix) {
    const series = [];
    keys.forEach((key, pattern) => {
      const label = rewardLabels.get(key) ?? key;
      for (const [metrics, baseline] of [[primary, false], [other, true]]) {
        const points = metrics.get(seriesKey(key, metrics));
        if (hasValues(points)) series.push({points, label: baseline ? `${label} (baseline)` : label, baseline, pattern});
      }
    });
    const axis = metricAxis(series, bounds, suffix);
    for (const key of keys) axes.set(key, axis);
    return {title, series, axis};
  }
  const configs = coreCharts.map(([title, keys, bounds, suffix]) =>
    build(title, keys[0] === "reward" ? [...keys, ...names] : keys, bounds, suffix));
  const additional = [...groups].sort(([a], [b]) => a.localeCompare(b)).map(([group, keys]) => [group,
    [...keys].sort().map(key => build(key, [key], undefined, key === "eval_outcome/solve_rate" ? "%" : undefined))
      .filter(config => config.series.length)]);
  if (start === Infinity) return;
  const last = (key, whole) => {
    const value = run.last[seriesKey(key, primary)];
    if (!number(value)) return null;
    if (whole) return String(value);
    // The axis step sets the tick precision; a latest value needs its own (about three significant digits).
    const axis = axes.get(key), shown = (axis?.units ?? (v => v))(value);
    return axisFormatter(Math.abs(shown) / 100, axis?.suffix)(shown);
  };
  const latest = definitions([
    ["Reward", last("reward")], ["Solve rate", last("outcome/solve_rate")], ["Loss", last("loss")], ["KL", last("kl")],
    ["Learning rate", last("learning_rate")], ["Gradient norm", last("grad_norm")],
    ["Total rollouts", last("async/total_rollouts", true)], ["Eval solve rate", last("eval_outcome/solve_rate")],
  ], "last-values");
  if (latest.children.length) panel("Latest logged values").append(latest);
  const section = panel("Training curves");
  const steps = niceAxis(start === stop ? Math.max(0, start - 1) : start, start === stop ? stop + 1 : stop, 1);
  const note = baseline ? `Baseline: ${baseline.name} · Shared step axis` : "Shared step axis";
  const header = el("div", null, "training-header");
  header.append(section.firstChild, el("p", note, "section-note"),
    el("p", "Hover or use ← / → to inspect a step.", "inspection-hint"));
  const mains = el("div", null, "chart-grid");
  for (const config of configs) if (config.series.length) mains.append(chart(config, steps));
  section.append(header);
  section.append(mains);
  for (const [group, configs] of additional) {
    if (!configs.length) continue;
    const details = el("details", null, "metric-group");
    details.dataset.state = `metrics:${group}`;
    details.append(el("summary", `${group} · ${configs.length} additional metrics`));
    const grid = el("div", null, "chart-grid");
    for (const config of configs) grid.append(chart(config, steps));
    details.append(grid);
    section.append(details);
  }
}

function pairedPlot(section, groups) {
  const figure = el("figure", null, "paired");
  figure.append(el("figcaption", "Paired differences \u00b7 percentage points"));
  const format = value => number(value) ? signed(value, 1) : dash;
  const rows = groups.flatMap(group => group.rows);
  const {limits, ticks} = niceAxis(...domain(rows.flatMap(r => [r.effect, r.lo, r.hi]), [0, 0]));
  const left = 80, right = 920;
  const x = scale(limits, left, right);
  const grid = el("div", null, "paired-grid");
  for (const group of groups) {
    if (group.title) grid.append(el("h4", group.title, "paired-group"));
    for (const r of group.rows) {
      const row = el("div", null, "paired-row");
      const info = el("div", null, "paired-info");
      info.append(el("strong", r.name), el("span", r.detail));
      const graph = svg("svg", {viewBox: "0 0 1000 28", preserveAspectRatio: "none", "aria-hidden": "true"});
      for (const tick of ticks) graph.append(svg("line", {x1: x(tick), x2: x(tick), y1: 0, y2: 28,
        class: tick === 0 ? "zero" : "gridline"}));
      graph.append(svg("line", {x1: left, x2: right, y1: 14, y2: 14, class: "gridline"}));
      const interval = number(r.lo) && number(r.hi);
      if (interval) graph.append(svg("line", {x1: x(r.lo), x2: x(r.hi), y1: 14, y2: 14, class: "run-ink interval"}));
      if (number(r.effect)) graph.append(svg("path", {d: `M${x(r.effect)},14h0`, class: "run-ink estimate"}));
      const text = `${format(r.effect)}${interval ? ` [${format(r.lo)}, ${format(r.hi)}]` : ""}`;
      row.append(info, graph, el("span", text, "numeric"));
      grid.append(row);
    }
  }
  const axis = el("div", null, "paired-axis");
  axis.setAttribute("aria-hidden", "true");
  for (const tick of ticks) {
    const label = el("span", format(tick));
    label.style.left = `${x(tick) / 10}%`;
    axis.append(label);
  }
  grid.append(axis);
  figure.append(grid);
  section.append(figure);
}

function primaryResult(run) {
  const result = run.primary;
  if (result.decision === "missing") return;
  const section = panel("Final primary analysis");
  const verdict = {superior: "Superiority demonstrated", not_shown: "Superiority not demonstrated",
    incomplete: "Insufficient data: the final matrix is incomplete",
    invalid: "Invalid primary analysis: the final report could not be verified for this run"};
  section.append(el("strong", verdict[result.decision]));
  if (!result.contrasts) return;
  section.append(el("p", "Final research_correct on eval-out traps. Item-weighted differences in percentage points (pp).", "section-note"),
    definitions([["Track", result.track], ["Eval-out trap items", result.items],
      ["Trained checkpoint", result.trained], ["Matched base", result.base]], "run-meta"));
  table(section, "Final trained checkpoint minus each matched base arm", ["Comparison", ["Difference (pp)", 1], ["95% CI (pp)", 1]],
    Object.entries(result.contrasts).map(([arm, {effect_pp, ci95_pp}]) => [`trained \u2212 ${arm}`,
      number(effect_pp) ? signed(effect_pp) : dash, ci95_pp ? `[${ci95_pp.map(v => signed(v)).join(", ")}]` : dash]));
  table(section, "Final research_correct episodes per arm", ["Arm", ["Passed", 1], ["Episodes", 1], ["Rate", 1]],
    Object.entries(result.arms).map(([arm, {passes, scheduled}]) => [arm, passes, scheduled, percent(passes / scheduled)]));
  if (run.serving) {
    table(section, "Served weights and precision per final arm", ["Arm", "Served weights", "Weight quantization", "vLLM dtype"],
      run.serving.map(s => [s.arm, s.model, s.quantization, s.dtype]));
    if (run.precision_note) section.append(el("p", run.precision_note, "section-note"));
  }
}

function cohortLabels(run) {
  const overlap = run.overlap;
  return {"eval-out": "Held-out families (eval-out) \u00b7 preregistered primary cohort",
    "eval-in": `In-distribution (trained families)${overlap ? `; ${overlap.items} items in ${overlap.worlds} worlds overlap training \u2014 ${overlap.decision}` : ""}`};
}

function pairGroups(run) {
  const pp = value => number(value) ? value * 100 : null;
  const row = (p, name = p.family) => ({name, detail: `${p.arm} \u2212 ${p.baseline} \u00b7 n = ${show(p.n_pairs)}`,
    effect: pp(p.diff), lo: pp(p.ci_lo), hi: pp(p.ci_hi)});
  const pairs = run.eval.paired, cohorts = run.primary.cohorts;
  if (!cohorts) return [{rows: pairs.map(p => row(p))}];
  const labels = cohortLabels(run), overlap = run.overlap;
  const groups = ["eval-out", "eval-in"].map(cohort => ({title: labels[cohort],
    rows: pairs.filter(p => cohorts[cohort].includes(p.family)).map(p => row(p))}));
  const pooled = pairs.filter(p => p.family === "all");
  const unlisted = pairs.filter(p => p.family !== "all" && !Object.values(cohorts).some(families => families.includes(p.family)));
  if (unlisted.length) groups.push({rows: unlisted.map(p => row(p))});
  const pooledTitle = overlap ? `Pooled incl. trained families and detected overlap (${overlap.decision}); not a primary result`
    : "Pooled incl. trained families; not a primary result";
  groups.push({title: pooledTitle, rows: pooled.map(p => row(p, `all (n=${p.n_pairs})`))});
  if (overlap) groups.push({title: `Pooled excluding the ${overlap.worlds} overlapping worlds (${overlap.decision}) \u00b7 n = ${overlap.excluded_pairs} pairs \u00b7 interval: ${Object.values(overlap.contrasts)[0].interval.replaceAll("_", " ")}`,
    rows: Object.entries(overlap.contrasts).map(([base, c]) => ({name: `all excl. overlap (n=${overlap.excluded_pairs})`,
      detail: `trained \u2212 ${base} \u00b7 n = ${overlap.excluded_pairs}`, effect: c.effect_pp, lo: c.ci95_pp[0], hi: c.ci95_pp[1]}))});
  return groups.filter(group => group.rows.length);
}

function evaluation(run) {
  const data = run.eval;
  if (!data) return;
  const section = panel("Descriptive evaluation \u00b7 trap and twin");
  section.append(el("p", `${data.split} split \u00b7 ${data.created_utc}${data.seeds.length ? ` \u00b7 Seeds: ${data.seeds.join(", ")}` : ""}`, "section-note"));
  const cohorts = run.primary.cohorts, labels = cohorts && cohortLabels(run);
  const matrix = new Map();
  for (const cell of data.cells) {
    const id = JSON.stringify([cell.arm, cell.family, cell.seed]);
    if (!matrix.has(id)) matrix.set(id, {arm: cell.arm, family: cell.family, seed: cell.seed});
    matrix.get(id)[cell.variant] = cell;
  }
  const cellValues = cell => [percent(cell?.rate), cell?.n_valid, cell?.n_infra_invalid];
  // Cells of one cohort (or all families when the final design is unverified), grouped under a heading per cohort.
  const tableRows = pooled => {
    const rows = [];
    const unlisted = data.families.filter(f => !Object.values(cohorts ?? {}).some(families => families.includes(f)));
    for (const [cohort, families] of [...Object.entries(cohorts ?? {}), [null, unlisted]]) {
      const block = [];
      for (const family of data.families.filter(f => families.includes(f))) for (const arm of data.arms) {
        for (const item of [...matrix.values()].filter(r => r.arm === arm.name && r.family === family && (r.seed == null) === pooled)) {
          const name = el("span", arm.name);
          name.title = arm.model;
          block.push([family, name, ...(pooled ? [] : [item.seed]), ...cellValues(item.trap), ...cellValues(item.twin)]);
        }
      }
      if (block.length) rows.push(...(cohort ? [labels[cohort]] : []), ...block);
    }
    return rows;
  };
  const columns = pooled => ["Family", "Arm", ...(pooled ? [] : ["Seed"]), ["Trap pass", 1], ["Trap n", 1], ["Trap invalid", 1],
    ["Twin pass", 1], ["Twin n", 1], ["Twin invalid", 1]];
  const pooledRows = tableRows(true), seedRows = tableRows(false);
  if (pooledRows.length) table(section, "Pooled trap and twin pass rates over all seeds, valid counts (n), and infrastructure-invalid counts",
    columns(true), pooledRows);
  if (seedRows.length) {
    const cells = el("details", null, "metric-group");
    cells.dataset.state = "evaluation-cells";
    cells.append(el("summary", `Per-seed cells \u00b7 ${seedRows.filter(row => typeof row !== "string").length} rows`));
    table(cells, "Trap and twin pass rates per seed, valid counts (n), and infrastructure-invalid counts", columns(false), seedRows);
    section.append(cells);
  }
  if (data.funnel?.length && cohorts) section.append(el("p", `Diagnostic funnel \u00b7 pooled incl. trained families${run.overlap ? ` and detected overlap (${run.overlap.decision})` : ""}; not a primary result`, "section-note"));
  if (data.funnel?.length) table(section, "Diagnostic funnel per arm, all seeds: episodes by how they ended, then the oracle tiers of valid completed ones. Length cutoff overlaps the others; leak rate is witnessed look-ahead over numeric pass only, so it is conditional: look-ahead witnessed in an episode that fails a numeric probe is not counted (the model card gives the unconditional count)",
    ["Arm", ["Total", 1], ["Invalid", 1], ["Output budget", 1], ["Max turns", 1], ["Unparsed tool call", 1], ["Valid completed", 1], ["Length cutoff", 1],
      ["Contract pass", 1], ["Numeric pass", 1], ["Research correct", 1], ["Leak rate", 1]],
    data.funnel.map(f => [f.arm, f.total, f.infra_invalid, f.output_budget, f.max_turns, f.unparsed_tool_call, f.valid_completed, f.length_cutoff,
      f.contract_pass, f.numeric_pass, f.research_correct, percent(f.leak_rate)]));
  if (data.paired.length) pairedPlot(section, pairGroups(run));
}

function teacher(data) {
  if (!data) return;
  const section = panel("Teacher funnel");
  section.append(el("p", `${data.model} · ${data.base_url_host}`, "section-note"));
  const stages = [["Attempted", data.attempted], ["API errors", data.api_errors], ["Missing reasoning", data.missing_reasoning],
    ["Graded", data.graded], ["Passed", data.passed], ["Accepted", data.accepted]];
  const max = Math.max(1, ...stages.map(([, value]) => value ?? 0));
  const bars = el("dl", null, "funnel");
  for (const [label, value] of stages) {
    const row = el("div");
    const detail = el("dd");
    const graph = svg("svg", {viewBox: "0 0 1000 10", preserveAspectRatio: "none", "aria-hidden": "true"});
    graph.append(svg("rect", {width: 1000, height: 10, class: "bar-track"}));
    if (number(value)) graph.append(svg("rect", {width: Math.max(0, value) / max * 1000, height: 10, class: "bar"}));
    detail.append(graph, el("span", show(value), "numeric"));
    row.append(el("dt", label), detail);
    bars.append(row);
  }
  section.append(bars, definitions([["Input tokens", data.input_tokens], ["Output tokens", data.output_tokens],
    ["Estimated cost", number(data.est_usd) ? `$${data.est_usd}` : null]], "last-values"));
  const families = Object.entries(data.by_family);
  if (families.length) table(section, "Teacher counts by family", ["Family", ["Attempted", 1], ["Passed", 1], ["Accepted", 1]],
    families.map(([name, counts]) => [name, counts.attempted, counts.passed, counts.accepted]));
}

function completions(rows) {
  if (!rows?.length) return;
  const section = panel("Recent saved completions");
  const columns = ["Step", "Phase", "Reward", "Advantage", "Components", "Completion"];
  const samples = table(section, "Recent Halo trajectory samples", columns.map((key, i) => [0, 2, 3].includes(i) ? [key, 1] : key),
    rows.map((row, i) => {
      const details = el("details");
      details.dataset.state = `rollout:${i}:${row.step}:${row.phase}`;
      const text = row.completion;
      const preview = text === "" ? "Empty completion" : text == null ? "Completion not available" : `${text.slice(0, 72).replace(/\s+/g, " ")}${text.length > 72 ? "…" : ""}`;
      details.append(el("summary", preview), el("pre", show(text)));
      if (row.reward_details != null && Object.keys(row.reward_details).length) {
        details.append(el("p", "Reward details", "muted"), el("pre", JSON.stringify(row.reward_details, null, 2)));
      }
      return [row.step, row.phase, row.environment_reward, row.advantage,
        row.reward_components == null ? null : el("code", JSON.stringify(row.reward_components)), details];
    }));
  samples.classList.add("completion-table");
}

function trackSections() {
  const holder = byId("track-data");
  holder.replaceChildren();
  const behaving = runs.filter(run => run.mechanism), gated = runs.filter(run => run.retention);
  if (!behaving.length && !gated.length) return;
  const node = el("section", null, "panel");
  node.append(el("h3", "Mechanism"));
  node.append(el("p", "How each arm works through an episode. Trap pass is research_correct on trap episodes; the rest are per-episode means and rates.", "section-note"));
  for (const run of behaving) {
    const {basis, episodes, rows} = run.mechanism;
    const block = el("div", null, "mechanism-run");
    block.append(el("h4", heading(run)), el("p", `${episodes} episodes per arm \u00b7 ${basis}`, "section-note"));
    table(block, `Behavior per arm in ${heading(run)}`, ["Arm", ["Trap pass", 1], ["read_file / ep", 1], ["list_files / ep", 1], ["Tool calls / ep", 1],
      ["Final answer", 1], ["Turn cap", 1]],
      rows.map(r => [r.arm, `${r.trap_pass[0]}/${r.trap_pass[1]} (${percent(r.trap_pass[0] / r.trap_pass[1])})`, r.read_file.toFixed(2),
        r.list_files.toFixed(2), r.tool_calls.toFixed(2), percent(r.final_answer), percent(r.turn_cap)]));
    node.append(block);
  }
  for (const run of gated) {
    const gate = run.retention, block = el("div", null, "mechanism-run");
    block.append(el("h4", `General retention \u00b7 general:${gate.set} \u00b7 ${heading(run)}`));
    block.append(el("p", `Verdict: ${gate.verdict}${gate.breached.length ? ` \u00b7 breached: ${gate.breached.join(", ")}` : ""}`, "verdict"),
      el("p", `Candidate ${gate.candidate} against ${gate.baseline}. Caps: stratum loss ${gate.caps.max_stratum_loss_pp} pp, macro loss ${gate.caps.max_macro_loss_pp} pp; ${gate.critical_failures} critical failures.`, "section-note"));
    table(block, `General retention strata, candidate minus baseline, ${heading(run)}`, ["Stratum", ["Difference (pp)", 1], ["95% CI (pp)", 1], ["Items", 1]],
      gate.rows.map(r => [r.stratum, signed(r.diff_pp), `[${signed(r.ci_lo_pp)}, ${signed(r.ci_hi_pp)}]`, r.n_items]));
    node.append(block);
  }
  holder.append(node);
}

function pageSections(page) {
  const sections = byId("page-data");
  sections.replaceChildren();
  if (!page) return;
  if (page.track) document.documentElement.dataset.track = page.track;
  if (page.title) {
    byId("title").textContent = page.title;
    document.title = page.title;
  }
  const add = (title, ...nodes) => {
    const node = el("section", null, "panel");
    node.append(el("h3", title), ...nodes);
    sections.append(node);
    return node;
  };
  if (page.method) add("Method", ...page.method.paragraphs.map(text => el("p", text, "method-text")),
    ...(page.method.reference ? [el("p", `Full procedure: ${page.method.reference}`, "section-note")] : []));
  if (page.changelog?.length) {
    const node = add("Change log", el("p", "Decisions recorded in the project decision log, newest last.", "section-note"));
    table(node, "Decision log entries", ["ID", "Date", "Decision"], page.changelog.map(d => [d.id, d.date, d.title]));
  }
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

function chooseRun(id) {
  if (selected !== id) {
    rendered = "";
    output.replaceChildren();
    byId("run-heading").textContent = heading(runs[id]);
    byId("run-meta").replaceChildren();
    status.textContent = "Loading run…";
  }
  selected = id;
  for (const button of runMenu.querySelectorAll("button")) button.setAttribute("aria-pressed", button.dataset.id === String(selected));
  for (const option of compare.options) option.disabled = option.value === String(selected);
  if (compare.value === String(selected)) compare.value = "";
  update();
}

async function update(automatic = false) {
  if (automatic && output.contains(document.activeElement)) return;
  const turn = ++revision;
  const id = selected, baseId = compare.value;
  const get = index => snapshot ? runs[index] : fetchJson(`/api/runs/${index}`);
  try {
    const [run, baseline] = await Promise.all([get(id), baseId === "" ? null : get(baseId)]);
    if (turn !== revision || (automatic && output.contains(document.activeElement))) return;
    status.textContent = snapshot ? "Offline snapshot" : refreshSeconds ? `Live · refresh every ${refreshSeconds} s` : "Live · manual refresh";
    const key = JSON.stringify([id, run, baseId, baseline, ema.checked]);
    if (key === rendered) return;
    const keepOpen = output.dataset.run === String(id)
      ? new Set([...output.querySelectorAll("details[open]")].map(detail => detail.dataset.state)) : new Set();
    output.dataset.run = id;
    output.replaceChildren();
    meta(run);
    primaryResult(run);
    if (run.notices.length || baseline?.notices.length) {
      const notices = el("ul", null, "notices");
      for (const data of [run, baseline].filter(Boolean)) for (const message of data.notices) {
        notices.append(el("li", `${data.name}: ${message}`));
      }
      notices.setAttribute("role", "alert");
      output.append(notices);
    }
    evaluation(run);
    training(run, baseline);
    teacher(run.teacher);
    completions(run.completions);
    for (const detail of output.querySelectorAll("details")) detail.open = keepOpen.has(detail.dataset.state);
    rendered = key;
  } catch (error) {
    if (turn === revision) status.textContent = `Dashboard error: ${error.message}`;
  }
}

async function boot() {
  try {
    const manifest = snapshot ? JSON.parse(snapshot.textContent) : await fetchJson("/api/runs");
    runs = manifest.runs;
    pageSections(manifest.page);
    trackSections();
    refreshSeconds = manifest.refresh;
    byId("mode").textContent = snapshot ? "Offline snapshot" : "Local · read only";
    if (!runs.length) { status.textContent = "No registered runs."; return; }
    runs.forEach((_, id) => {
      const button = el("button", `${id + 1}. ${heading(runs[id])}`);
      button.type = "button";
      button.dataset.id = id;
      button.addEventListener("click", () => chooseRun(id));
      runMenu.append(button);
      const option = el("option", `${id + 1}. ${heading(runs[id])}`);
      option.value = id;
      compare.append(option);
    });
    compare.disabled = runs.length < 2;
    compare.addEventListener("change", () => update());
    ema.addEventListener("change", () => update());
    if (!snapshot) {
      const button = byId("refresh");
      button.hidden = false;
      button.addEventListener("click", () => update());
      if (refreshSeconds > 0) setInterval(() => update(true), 1000 * refreshSeconds);
    }
    chooseRun(0);
  } catch (error) { status.textContent = `Dashboard error: ${error.message}`; }
}

if (typeof module === "object") module.exports = {niceAxis, axisFormatter};
else boot();
