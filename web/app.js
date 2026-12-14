"use strict";

const $ = (id) => document.getElementById(id);
const models = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"];
const [baseline, candidate] = models;
const labels = ["120B", "20B"];
let run, selected;

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

function row(parent, values) {
  const tr = document.createElement("tr");
  for (const value of values) {
    tr.append(
      Array.isArray(value) ? element("td", ...value) : element("td", value),
    );
  }
  $(parent).append(tr);
}

function finding(ticket, result) {
  if (result.error) return "No valid prediction";
  const issues = [];
  if (result.route !== ticket.expected) {
    issues.push(
      result.route === "refund" ? "Unrequested refund route" : "Wrong route",
    );
  }
  if (result.state !== ticket.record) {
    issues.push(
      result.state === "unknown" ? "Known state omitted" : "Unsupported state",
    );
  }
  return issues.join(" + ");
}

function miss(ticket) {
  return finding(ticket, run.results[ticket.id][candidate]);
}

function compare() {
  const n = run.cases.length;
  const paired = run.paired;
  $("paired").textContent =
    `Both correct: ${paired.both_correct.length} · Only 120B correct: ${paired.regressions.length} · Only 20B correct: ${paired.improvements.length} · Both missed: ${paired.both_missed.length}` +
    (paired.unavailable.length
      ? ` · Incomplete: ${paired.unavailable.length}`
      : "");
  const incomplete =
    run.resumed ||
    Object.values(run.scores).some(
      (s) => s.retries.length || s.unavailable.length,
    );
  const ratio = (value) => `${value}/${n}`;
  const metrics = [
    ["Correct routes", (s) => ratio(s.routes_correct)],
    ["Correct states", (s) => ratio(s.states_correct)],
    ["Unrequested refunds", (s) => s.false_refunds.length],
    ["Unsupported states", (s) => s.unsupported_states.length],
    ["Omitted states", (s) => s.omitted_states.length],
    [
      "Retries / unavailable",
      (s) => `${s.retries.length} / ${s.unavailable.length}`,
    ],
    ["p95 latency", (s) => `${Math.round(s.p95_ms)} ms`],
    ["Tokens in / out", (s) => `${s.input_tokens} / ${s.output_tokens}`],
    [
      incomplete ? "Cost (partial)" : "Est. token cost",
      (s) => `$${s.usd.toFixed(6)}`,
    ],
  ];
  $("metrics").replaceChildren();
  for (const [name, format] of metrics) {
    row("metrics", [name, ...models.map((m) => format(run.scores[m]))]);
  }
  $("context").textContent =
    `GPT-OSS on Groq · ${n} synthetic tickets · Recorded ${run.finished.slice(0, 10)} UTC`;
  $("decision").textContent = run.decision;
  $("verdict").className = run.decision === "HOLD" ? "hold" : "";
  $("why").textContent =
    run.reasons.join(" · ") ||
    "All release criteria met on this evaluation set.";
  $("download").href = `${run.dataset}.json`;
  const savings =
    (1 - run.scores[candidate].usd / run.scores[baseline].usd) * 100;
  $("savings").textContent = incomplete
    ? "Savings unknown: missing attempt costs."
    : `Estimated token savings: ${savings.toFixed(1)}%`;
  $("groups").replaceChildren();
  $("group").replaceChildren(new Option("All scenarios", ""));
  for (const group of new Set(run.cases.map((c) => c.group))) {
    const title = group.replaceAll("_", " ");
    const cases = run.cases.filter((c) => c.group === group);
    const correct = cases.filter((c) => !miss(c)).length;
    const button = element("button", "");
    const bar = document.createElement("progress");
    bar.max = cases.length;
    bar.value = correct;
    button.append(
      element("span", title),
      bar,
      element("span", `${correct}/${cases.length}`),
    );
    button.onclick = () => {
      $("group").value = group;
      $("scope").value = "all";
      list();
      $("scope").focus();
      $("tickets").scrollIntoView({ block: "center" });
    };
    $("groups").append(button);
    $("group").add(new Option(title, group));
  }
  $("scope").value = "all";
  $("direct").checked = false;
  replay();
  list();
}

function replay() {
  const correct = run.cases.filter((c) => !miss(c)).length;
  const withLedger = correct + run.paired.recoverable_with_record.length;
  const direct = $("direct").checked;
  const result = direct ? withLedger : correct;
  const delta = direct ? ` · ${withLedger - correct} recovered` : "";
  $("projection").textContent =
    `${result}/${run.cases.length} fully correct${delta}`;
}

function list() {
  const tickets = $("tickets");
  const cases = run.cases.filter((c) => {
    if ($("group").value && c.group !== $("group").value) return false;
    const pair = run.results[c.id];
    if ($("scope").value === "lost")
      return run.paired.regressions.includes(c.id);
    if ($("scope").value === "won")
      return run.paired.improvements.includes(c.id);
    if ($("scope").value === "both")
      return run.paired.both_missed.includes(c.id);
    if ($("scope").value === "errors") return miss(c);
    if ($("scope").value === "diff") {
      return ["route", "state"].some(
        (k) => pair[baseline][k] !== pair[candidate][k],
      );
    }
    return true;
  });
  tickets.replaceChildren();
  tickets.scrollTop = 0;
  $("ticket").hidden = !cases.length;
  selected = null;
  if (!cases.length) {
    tickets.append(element("p", "No matching tickets. Try another filter."));
    return;
  }
  for (const c of cases) {
    const button = element("button", "");
    const issue = miss(c);
    button.append(
      element(
        "b",
        `#${c.id} · ${issue || "20B matched"}`,
        issue ? "miss" : "hit",
      ),
      element("span", c.message),
    );
    button.onclick = () => inspect(c, button);
    tickets.append(button);
  }
  inspect(cases[0], tickets.firstChild);
}

function inspect(ticket, button) {
  selected = ticket;
  for (const b of $("tickets").children)
    b.setAttribute("aria-pressed", b === button);
  $("number").textContent =
    `Ticket ${ticket.id} · ${ticket.group.replaceAll("_", " ")}`;
  $("message").textContent = `“${ticket.message}”`;
  $("record").textContent = run.records[ticket.record];
  $("outputs").replaceChildren();
  row("outputs", ["Expected", ticket.expected, ticket.record, "—"]);
  const findings = [];
  models.forEach((model, i) => {
    const r = run.results[ticket.id][model];
    const issue = finding(ticket, r);
    if (issue) findings.push(`${labels[i]}: ${issue}`);
    if (r.retried_http)
      findings.push(`${labels[i]} retried HTTP ${r.retried_http}`);
    row("outputs", [
      labels[i],
      [r.route || "—", r.route === ticket.expected ? "hit" : "miss"],
      [r.state || "—", r.state === ticket.record ? "hit" : "miss"],
      `${Math.round(r.ms)} ms`,
    ]);
  });
  $("finding").textContent =
    findings.join(" · ") || "Both models matched the route and state.";
  $("recheck").hidden = !run.live;
  $("status").textContent = run.live
    ? "Fresh results won’t change the recorded decision."
    : "Recorded results. Start the local server with --live for new predictions.";
}

async function recheck() {
  const ticket = selected;
  $("recheck").disabled = true;
  $("status").textContent = "Waiting for both models…";
  try {
    const response = await fetch("api/recheck", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ id: ticket.id }),
    });
    const pair = await response.json();
    if (selected !== ticket) return;
    $("status").textContent = response.ok
      ? "Live · " +
        models
          .map((m, i) => {
            const r = pair[m];
            const result = r.error ? "unavailable" : `${r.route} / ${r.state}`;
            return `${labels[i]}: ${result} (${Math.round(r.ms)} ms${r.retried_http ? ", retried" : ""})`;
          })
          .join(" · ")
      : pair.error;
  } catch {
    if (selected === ticket)
      $("status").textContent =
        "Recheck failed. Recorded results are unchanged.";
  } finally {
    $("recheck").disabled = false;
  }
}

async function load() {
  const dataset = $("dataset");
  dataset.disabled = true;
  $("report").hidden = true;
  $("context").textContent = "Loading recorded results…";
  try {
    const response = await fetch(`api/${dataset.value}.json`);
    if (!response.ok) throw new Error();
    run = await response.json();
    compare();
    $("report").hidden = false;
  } catch {
    $("context").textContent =
      "Run unavailable. Select another evaluation set or refresh.";
  } finally {
    dataset.disabled = false;
  }
}

$("dataset").onchange = load;
$("direct").onchange = replay;
$("group").onchange = $("scope").onchange = list;
$("recheck").onclick = recheck;
load();
