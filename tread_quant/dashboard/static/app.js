"use strict";

const byId = id => document.getElementById(id);
const snapshot = byId("snapshot");
const svgNamespace = byId("svg-namespace").content.firstElementChild.namespaceURI;
const unavailable = "Not available";
const number = value => Number.isFinite(value);
const show = value => value ?? unavailable;
const percent = value => number(value) ? `${(value * 100).toFixed(1)}%` : unavailable;
const tick = value => Number(value.toPrecision(4)).toString();
const runMenu = byId("runs"), compare = byId("compare"), ema = byId("ema");
const output = byId("run-data"), status = byId("status");
let runs, refreshSeconds, selected = 0, revision = 0, rendered = "";

const coreCharts = [
  ["Reward", ["reward/reward", "reward"]],
  ["Solve and group rates", ["outcome/solve_rate", "outcome/all_pass_group_frac", "outcome/all_fail_group_frac"], [0, 1]],
  ["Loss", ["loss"]],
  ["KL divergence", ["kl"]],
  ["Entropy", ["entropy"]],
  ["Learning rate", ["learning_rate"]],
  ["Gradient norm", ["grad_norm"]],
  ["Turns per episode", ["episode/turns"]],
  ["Generated tokens per episode", ["episode/generation_tokens"]],
  ["Truncation and error rates", ["episode/truncation_rate", "episode/error_rate"], [0, 1]],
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
    const pair = el("div");
    pair.append(el("dt", label), el("dd", show(value)));
    list.append(pair);
  }
  return list;
}

function meta(run) {
  byId("run-heading").textContent = run.name;
  const fields = [["Model", run.model], ["Method", run.method], ["Steps", run.max_steps == null ? run.steps : `${show(run.steps)} / ${run.max_steps}`],
    ["Wall time", number(run.wall_time_s) ? `${run.wall_time_s} s` : null]];
  byId("run-meta").replaceChildren(...definitions(fields).children);
  const last = run.last;
  panel("Latest logged values").append(definitions([
    ["Reward", last["reward/reward"] ?? (Object.hasOwn(last, "reward/reward") ? null : last.reward)],
    ["Solve rate", percent(last["outcome/solve_rate"])], ["Loss", last.loss], ["KL", last.kl],
    ["Learning rate", last.learning_rate], ["Gradient norm", last.grad_norm],
    ["Total rollouts", last["async/total_rollouts"]], ["Eval solve rate", percent(last["eval_outcome/solve_rate"])],
  ], "last-values"));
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

function scale([lo, hi], start, end) {
  const unit = Math.max(Math.abs(lo), Math.abs(hi));
  const span = hi / unit - lo / unit;
  return value => start + (value / unit - lo / unit) / span * (end - start);
}

function chart(title, series, steps, bounds) {
  const figure = el("figure", null, "chart");
  figure.append(el("figcaption", title));
  const values = series.flatMap(item => item.points.map(point => point[1])).filter(number);
  if (!values.length) {
    figure.append(el("p", unavailable, "empty-chart"));
    return figure;
  }
  const left = 56, right = 352, top = 9, bottom = 109;
  const graph = svg("svg", {viewBox: "0 0 364 140", role: "img", "aria-label": `${title} by training step`});
  const limits = domain(values, bounds);
  const x = scale(steps, left, right);
  const y = scale(limits, bottom, top);
  for (const ratio of [0, 0.5, 1]) {
    const yy = bottom + ratio * (top - bottom);
    graph.append(svg("line", {x1: left, x2: right, y1: yy, y2: yy, class: "gridline"}),
      svg("text", {x: left - 5, y: yy + 3, "text-anchor": "end"}, tick(limits[0] * (1 - ratio) + limits[1] * ratio)));
  }
  const stepTicks = [...new Set([steps[0], Math.round((steps[0] + steps[1]) / 2), steps[1]])];
  for (const step of stepTicks) {
    const xx = x(step);
    graph.append(svg("line", {x1: xx, x2: xx, y1: top, y2: bottom, class: "gridline"}),
      svg("text", {x: xx, y: 123, "text-anchor": "middle"}, tick(step)));
  }
  graph.append(svg("text", {x: (left + right) / 2, y: 137, "text-anchor": "middle", class: "axis"}, "Step"));
  const legend = el("ul", null, "chart-legend");
  const index = new Map();
  series.forEach(({points, label, baseline, pattern}) => {
    const ink = baseline ? "baseline-ink" : "run-ink";
    const stroke = ["", "4 3", "1 3"][pattern % 3];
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
    if (points.length) {
      const item = el("li");
      const swatch = svg("svg", {viewBox: "0 0 18 6", "aria-hidden": "true"});
      swatch.append(svg("line", {x1: 1, x2: 17, y1: 3, y2: 3, class: `${ink} trace`, "stroke-dasharray": stroke}));
      item.append(swatch, el("span", label));
      legend.append(item);
    }
  });
  const cursor = svg("line", {y1: top, y2: bottom, class: "cursor", visibility: "hidden"});
  graph.append(cursor);
  const target = svg("rect", {x: left, y: top, width: right - left, height: bottom - top, fill: "transparent"});
  graph.append(target);
  const readout = el("output", "Hover or use ← / → to inspect a step.", "readout");
  const logged = [...index.keys()].sort((a, b) => a - b);
  const positions = logged.map(x);
  let current = -1;
  function inspect(i) {
    if (current === i) return;
    current = i;
    cursor.setAttribute("visibility", "visible");
    cursor.setAttribute("x1", positions[i]);
    cursor.setAttribute("x2", positions[i]);
    readout.textContent = `Step ${logged[i]} · ${index.get(logged[i]).map(([label, value]) => `${label}: ${show(value)}`).join(" · ")}`;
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

function training(run, baseline) {
  const section = panel("Training curves");
  const groups = new Map();
  const keys = new Set(coreCharts.flatMap(([, names]) => names));
  const primary = new Map(Object.values(run.metrics).flatMap(Object.entries));
  const other = new Map(Object.values(baseline?.metrics ?? {}).flatMap(Object.entries));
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
  if (start === Infinity) { section.append(el("p", unavailable, "muted")); return; }
  if (stop === start) start = Math.max(0, start - 1), stop = Math.max(stop, start + 1);
  const steps = [start, stop];
  function build(title, names, bounds) {
    const series = [];
    names.forEach((key, pattern) => {
      series.push({points: primary.get(key) ?? [], label: key, baseline: false, pattern});
      if (baseline) series.push({points: other.get(key) ?? [], label: `${key} (baseline)`, baseline: true, pattern});
    });
    return chart(title, series, steps, bounds);
  }
  const note = baseline ? `Baseline: ${baseline.name} · Shared step axis` : "Shared step axis";
  section.append(el("p", note, "section-note"));
  const mains = el("div", null, "chart-grid");
  for (const [title, names, bounds] of coreCharts) mains.append(build(title, names, bounds));
  section.append(mains);
  for (const [group, names] of [...groups].sort(([a], [b]) => a.localeCompare(b))) {
    if (!names.size) continue;
    const details = el("details", null, "metric-group");
    details.dataset.state = `metrics:${group}`;
    details.append(el("summary", `${group} · ${names.size} additional metrics`));
    const grid = el("div", null, "chart-grid");
    for (const key of [...names].sort()) grid.append(build(key, [key]));
    details.append(grid);
    section.append(details);
  }
}

function pairedPlot(section, pairs) {
  const figure = el("figure", null, "paired");
  figure.append(el("figcaption", "Paired differences · percentage points"));
  const bounds = domain(pairs.flatMap(p => [p.diff, p.ci_lo, p.ci_hi]), [-0.05, 0.05]);
  const left = 24, right = 216;
  const x = scale(bounds, left, right);
  for (const p of pairs) {
    const row = el("div", null, "paired-row");
    const info = el("div");
    info.append(el("strong", p.family), el("span", `${p.arm} − ${p.baseline} · n = ${show(p.n_pairs)}`));
    row.append(info);
    const graph = svg("svg", {viewBox: "0 0 240 25", "aria-hidden": "true"});
    graph.append(svg("line", {x1: left, x2: right, y1: 12, y2: 12, class: "gridline"}),
      svg("line", {x1: x(0), x2: x(0), y1: 1, y2: 24, class: "zero"}));
    if (number(p.ci_lo) && number(p.ci_hi)) graph.append(svg("line", {x1: x(p.ci_lo), x2: x(p.ci_hi), y1: 12, y2: 12, class: "run-ink interval"}));
    if (number(p.diff)) graph.append(svg("circle", {cx: x(p.diff), cy: 12, r: 3.5, class: "run-ink estimate"}));
    const pp = value => number(value) ? tick(value * 100) : unavailable;
    row.append(graph, el("span", `${pp(p.diff)} [${pp(p.ci_lo)}, ${pp(p.ci_hi)}]`, "numeric"));
    figure.append(row);
  }
  const axis = el("div", null, "paired-row");
  const graph = svg("svg", {viewBox: "0 0 240 18", "aria-hidden": "true"});
  for (const step of [...bounds, 0]) graph.append(svg("text", {x: x(step), y: 12, "text-anchor": "middle"}, tick(step * 100)));
  axis.append(el("span"), graph);
  figure.append(axis);
  section.append(figure);
}

function evaluation(data) {
  const section = panel("Evaluation · trap and twin");
  if (!data) { section.append(el("p", unavailable, "muted")); return; }
  section.append(el("p", `${data.split} split · ${data.created_utc} · Seeds: ${data.seeds.join(", ") || unavailable}`, "section-note"));
  const matrix = new Map();
  for (const cell of data.cells) {
    const id = JSON.stringify([cell.arm, cell.family, cell.seed]);
    if (!matrix.has(id)) matrix.set(id, {arm: cell.arm, family: cell.family, seed: cell.seed});
    matrix.get(id)[cell.variant] = cell;
  }
  const cellValues = cell => [percent(cell?.rate), cell?.n_valid, cell?.n_infra_invalid];
  const rows = [];
  for (const family of data.families) for (const arm of data.arms) {
    const results = [...matrix.values()].filter(r => r.arm === arm.name && r.family === family);
    for (const item of results.length ? results : [{}]) {
      const name = el("span", arm.name);
      name.title = arm.model;
      rows.push([family, name, results.length ? (item.seed ?? "Pooled") : unavailable, ...cellValues(item.trap), ...cellValues(item.twin)]);
    }
  }
  if (rows.length) table(section, "Trap and twin pass rates, valid counts (n), and infrastructure-invalid counts",
    ["Family", "Arm", "Seed", ["Trap pass", 1], ["Trap n", 1], ["Trap invalid", 1], ["Twin pass", 1], ["Twin n", 1], ["Twin invalid", 1]], rows);
  else section.append(el("p", "No evaluation cells saved.", "muted"));
  if (data.paired.length) pairedPlot(section, data.paired);
  else section.append(el("p", "Paired differences: Not available", "muted"));
}

function teacher(data) {
  const section = panel("Teacher funnel");
  if (!data) { section.append(el("p", unavailable, "muted")); return; }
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
  const section = panel("Recent saved completions");
  if (!rows?.length) { section.append(el("p", rows ? "No completion rows saved." : unavailable, "muted")); return; }
  const columns = ["Step", "Phase", "Reward", "Advantage", "Components", "Completion"];
  table(section, "Recent Halo trajectory samples", columns.map((key, i) => [0, 2, 3].includes(i) ? [key, 1] : key),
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
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`Request failed (${response.status})`);
  return response.json();
}

function chooseRun(id) {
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
    if (run.notices.length || baseline?.notices.length) {
      const notices = el("ul", null, "notices");
      for (const data of [run, baseline].filter(Boolean)) for (const message of data.notices) {
        notices.append(el("li", `${data.name}: ${message}`));
      }
      notices.setAttribute("role", "alert");
      output.append(notices);
    }
    meta(run);
    training(run, baseline);
    evaluation(run.eval);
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
    refreshSeconds = manifest.refresh;
    byId("mode").textContent = snapshot ? "Offline snapshot" : "Local · read only";
    if (!runs.length) { status.textContent = "No registered runs."; return; }
    runs.forEach(({name}, id) => {
      const button = el("button", `${id + 1}. ${name}`);
      button.type = "button";
      button.dataset.id = id;
      button.addEventListener("click", () => chooseRun(id));
      runMenu.append(button);
      const option = el("option", `${id + 1}. ${name}`);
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

boot();
