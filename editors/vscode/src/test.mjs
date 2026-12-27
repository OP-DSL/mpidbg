import assert from "node:assert/strict";
import { createRequire } from "node:module";

const require = createRequire(import.meta.url);
const {
  escapeHtml,
  normalizeFocusExpr,
  renderStackTreeHtml,
  renderSparklinesHtml,
  renderMessageQueuesHtml,
} = require("../out/panels.js");

const nonce = "testnonce1234";

// 1. HTML escaping / XSS safety + focus expression normalization
assert.equal(
  escapeHtml(`<script>"x"&'y'</script>`),
  "&lt;script&gt;&quot;x&quot;&amp;&#39;y&#39;&lt;/script&gt;"
);
assert.equal(normalizeFocusExpr("0"), "[0]");
assert.equal(normalizeFocusExpr("1-3, 5"), "[1-3, 5]");
assert.equal(normalizeFocusExpr("$all"), "$all");
assert.equal(normalizeFocusExpr("[0-2]"), "[0-2]");
assert.equal(normalizeFocusExpr("$all - [0]"), "$all - [0]");
assert.equal(normalizeFocusExpr("comm('row')[0]"), "comm('row')[0]");

// 2. Parallel Stack Tree rendering with divergence badge and safe escaping
const treeHtml = renderStackTreeHtml(
  {
    active: true,
    worldSize: 4,
    focusedName: "$all",
    focusedRanks: "[0-3]",
    stoppedRanks: "[0-3]",
    runningRanks: "[]",
    faultingRanks: "[]",
    exitedRanks: "[]",
    groups: [
      { name: "$all", ranks: "[0-3]", count: 4 },
      { name: "$stopped", ranks: "[0-3]", count: 4 },
    ],
    roots: [0],
    nodes: [
      {
        id: 0,
        depth: 0,
        func: "main<T>",
        file: "/src/app.c",
        fullname: "/src/app.c",
        lines: [10],
        callerLine: null,
        ranks: "[0-3]",
        rankList: [0, 1, 2, 3],
        rankCount: 4,
        stoppedHere: "[]",
        stoppedCount: 0,
        isUserFrame: true,
        children: [1],
      },
      {
        id: 1,
        depth: 1,
        func: "MPI_Barrier",
        file: "/src/app.c",
        fullname: "/src/app.c",
        lines: [20],
        callerLine: 10,
        ranks: "[0-2]",
        rankList: [0, 1, 2],
        rankCount: 3,
        stoppedHere: "[0-2]",
        stoppedCount: 3,
        isUserFrame: false,
        children: [],
      },
    ],
    divergencePoints: [
      {
        nodeId: 0,
        func: "main<T>",
        file: "/src/app.c",
        ranks: "[0-3]",
        isUserFrame: true,
        branches: [],
      },
    ],
    errors: [],
  },
  nonce
);
assert.ok(treeHtml.includes(`nonce-${nonce}`), "missing CSP nonce");
assert.ok(treeHtml.includes("main&lt;T&gt;"), "function name must be escaped");
assert.ok(treeHtml.includes("1 divergence point(s)"), "missing divergence banner");
assert.ok(treeHtml.includes('data-expr="[0-2]"'), "missing focus button for branch");
assert.ok(treeHtml.includes('id="focus-form"'), "missing arbitrary focus form");
assert.ok(treeHtml.includes('id="focus-input"'), "missing arbitrary focus input");
assert.ok(treeHtml.includes('id="rank-select"'), "missing single-rank selector");
for (const r of [0, 1, 2, 3]) {
  assert.ok(treeHtml.includes(`<option value="[${r}]">r${r}</option>`), `missing rank option r${r}`);
}
assert.ok(!treeHtml.includes("<T>"), "raw angle brackets leaked into HTML");

// 3. Cross-Rank Sparklines rendering with SVG bars & Focus Outliers button
const sparkHtml = renderSparklinesHtml(
  {
    active: true,
    worldSize: 4,
    focusedName: "$all",
    focusedRanks: "[0-3]",
    totalOutliers: "[2]",
    entries: [
      {
        expr: "residual",
        count: 4,
        mean: 25,
        stddev: 43.3,
        min: 0.01,
        minRank: 0,
        max: 100.0,
        maxRank: 2,
        sparkline: "▁▁█▁",
        bins: [
          { bin: 0, count: 1, min: 0.01, max: 0.01, nonFinite: false },
          { bin: 1, count: 1, min: 0.02, max: 0.02, nonFinite: false },
          { bin: 2, count: 1, min: 100.0, max: 100.0, nonFinite: false },
          { bin: 3, count: 0, min: null, max: null, nonFinite: true },
        ],
        nanRanks: "[3]",
        infRanks: "[]",
        outlierRanks: "[2]",
        outlierCount: 1,
        isDivergent: true,
        buckets: [
          { ranks: "[0-1]", value: "0.01" },
          { ranks: "[2]", value: "100" },
        ],
      },
    ],
  },
  ["residual"],
  nonce
);
assert.ok(sparkHtml.includes("Focus Outliers"), "missing Focus Outliers button");
assert.ok(sparkHtml.includes("<svg "), "missing inline sparkline SVG");
assert.ok(sparkHtml.includes("#f14c4c"), "missing NaN/Inf bar color");
assert.ok(sparkHtml.includes("residual"), "missing expression name");

// 4. MPI Message Queues rendering with SVG deadlock wait-for cycle
const msgqHtml = renderMessageQueuesHtml(
  {
    active: true,
    enabled: true,
    worldSize: 2,
    hasDeadlock: true,
    summary: "wait-for cycle 0 -> 1 -> 0",
    deadlockedRanks: "[0-1]",
    blockedRanks: "[0-1]",
    cycles: [
      [
        { from: 0, to: 1, reason: "MPI_Recv <- 1 tag 0" },
        { from: 1, to: 0, reason: "MPI_Recv <- 0 tag 0" },
      ],
    ],
    dependents: [],
    waitsOnExited: [],
    mismatchedCollectives: [],
    collectiveParamMismatches: [],
    incompleteCollectives: [],
    collectiveSiteMismatches: [],
    ranks: [
      {
        rank: 0,
        blockedIn: "MPI_Recv",
        ops: [
          {
            class: "recv",
            status: "pending",
            comm: "MPI_COMM_WORLD",
            peer: 1,
            tag: 0,
            bytes: 4,
            count: 1,
            wait: "all",
            detail: "",
          },
        ],
      },
    ],
    errors: [],
    formattedText: "",
  },
  nonce
);
assert.ok(msgqHtml.includes("DEADLOCK:"), "missing deadlock banner");
assert.ok(msgqHtml.includes("Focus [0-1]"), "missing focus deadlocked button");
assert.ok(msgqHtml.includes("MPI wait-for deadlock graph"), "missing deadlock graph SVG");
assert.ok(msgqHtml.includes("<marker id=\"mpidbg-arrow\""), "missing SVG arrow marker");
assert.ok(msgqHtml.includes("MPI_COMM_WORLD"), "missing queue table row");
assert.ok(msgqHtml.includes('class="card table-card"'), "missing table-card wrapper");
assert.ok(msgqHtml.includes('class="mq-table"'), "missing mq-table class");
assert.ok(msgqHtml.includes("width: max-content;"), "missing max-content table width");
assert.ok(msgqHtml.includes("min-width: 100%;"), "missing min-width 100% table rule");
assert.ok(msgqHtml.includes("white-space: nowrap;"), "missing nowrap cell rule");
assert.ok(msgqHtml.includes('data-expr="[0]"'), "missing clickable rank pill for r0");

console.log("editors/vscode panel rendering tests PASSED");
