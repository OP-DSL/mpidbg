export interface PsetGroupDto {
  name: string;
  ranks: string;
  count: number;
}

export interface StackTreeNodeDto {
  id: number;
  depth: number;
  func: string;
  file?: string | null;
  fullname?: string | null;
  lines: number[];
  callerLine?: number | null;
  ranks: string;
  rankList: number[];
  rankCount: number;
  stoppedHere: string;
  stoppedCount: number;
  isUserFrame: boolean;
  children: number[];
}

export interface DivergenceBranchDto {
  nodeId: number;
  ranks: string;
  func: string;
  file?: string | null;
  callerLine?: number | null;
  leafSummary: string;
}

export interface DivergencePointDto {
  nodeId: number;
  func: string;
  file?: string | null;
  ranks: string;
  isUserFrame: boolean;
  branches: DivergenceBranchDto[];
}

export interface StackTreeResponse {
  active: boolean;
  worldSize: number;
  focusedName: string;
  focusedRanks: string;
  stoppedRanks: string;
  runningRanks: string;
  faultingRanks: string;
  exitedRanks: string;
  groups: PsetGroupDto[];
  roots: number[];
  nodes: StackTreeNodeDto[];
  divergencePoints: DivergencePointDto[];
  errors: string[];
}

export interface SparklineBinDto {
  bin: number;
  count: number;
  min?: number | null;
  max?: number | null;
  nonFinite: boolean;
}

export interface ValueBucketDto {
  ranks: string;
  value: string;
}

export interface SparklineEntryDto {
  expr: string;
  count: number;
  mean?: number | null;
  stddev?: number | null;
  min?: number | null;
  minRank?: number | null;
  max?: number | null;
  maxRank?: number | null;
  sparkline: string;
  bins: SparklineBinDto[];
  nanRanks: string;
  infRanks: string;
  outlierRanks: string;
  outlierCount: number;
  isDivergent: boolean;
  buckets: ValueBucketDto[];
}

export interface SparklinesResponse {
  active: boolean;
  worldSize: number;
  focusedName: string;
  focusedRanks: string;
  totalOutliers: string;
  entries: SparklineEntryDto[];
}

export interface WaitEdgeDto {
  from: number;
  to: number;
  reason: string;
}

export interface DependentDto {
  rank: number;
  waitsOn: number[];
}

export interface MismatchedCollectiveDto {
  call: string;
  ranks: string;
}

export interface SiteMismatchDto {
  short: string;
  text: string;
}

export interface MsgOpDto {
  class: string;
  status: string;
  comm: string;
  peer: number;
  tag: number;
  bytes: number;
  count: number;
  wait: string;
  detail: string;
}

export interface RankQueueDto {
  rank: number;
  blockedIn?: string | null;
  ops: MsgOpDto[];
}

export interface MessageQueuesResponse {
  active: boolean;
  enabled: boolean;
  worldSize: number;
  hasDeadlock: boolean;
  summary: string;
  deadlockedRanks: string;
  blockedRanks: string;
  cycles: WaitEdgeDto[][];
  dependents: DependentDto[];
  waitsOnExited: DependentDto[];
  mismatchedCollectives: MismatchedCollectiveDto[];
  collectiveParamMismatches: string[];
  incompleteCollectives: string[];
  collectiveSiteMismatches: SiteMismatchDto[];
  ranks: RankQueueDto[];
  errors: string[];
  formattedText: string;
}

export function escapeHtml(raw: string): string {
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

/** Wraps bare rank/range shorthands (`0`, `1-3`, `0, 2, 5-7`, `0..7:2`) in `[...]`. */
export function normalizeFocusExpr(raw: string): string {
  const trimmed = raw.trim();
  if (/^\d[\d\s,.:-]*$/.test(trimmed)) {
    return `[${trimmed}]`;
  }
  return trimmed;
}

function formatNum(v: number | null | undefined): string {
  if (v === null || v === undefined || !Number.isFinite(v)) {
    return "—";
  }
  const abs = Math.abs(v);
  if (abs === 0) {
    return "0";
  }
  if (abs >= 1e5 || abs < 1e-3) {
    return v.toExponential(3);
  }
  return Number(v.toPrecision(5)).toString();
}

function shortFile(file?: string | null): string {
  if (!file) {
    return "";
  }
  const parts = file.split("/");
  return parts[parts.length - 1] || file;
}

function wrapPage(nonce: string, title: string, bodyHtml: string, scriptJs: string): string {
  const csp = [
    "default-src 'none'",
    `style-src 'nonce-${nonce}'`,
    `script-src 'nonce-${nonce}'`,
  ].join("; ");

  return `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta http-equiv="Content-Security-Policy" content="${csp}">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>${escapeHtml(title)}</title>
<style nonce="${nonce}">
  :root {
    color-scheme: light dark;
  }
  body {
    font-family: var(--vscode-font-family, sans-serif);
    font-size: var(--vscode-font-size, 12px);
    color: var(--vscode-foreground);
    background: var(--vscode-sideBar-background, transparent);
    margin: 0;
    padding: 8px;
  }
  .muted { opacity: 0.72; }
  .small { font-size: 11px; }
  .mono { font-family: var(--vscode-editor-font-family, monospace); }
  .bar {
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
    margin-bottom: 8px;
    align-items: center;
  }
  button, .pill {
    font-family: inherit;
    font-size: 11px;
    border-radius: 3px;
    border: 1px solid var(--vscode-button-border, var(--vscode-contrastBorder, rgba(128,128,128,0.35)));
    background: var(--vscode-button-secondaryBackground, rgba(128,128,128,0.18));
    color: var(--vscode-button-secondaryForeground, var(--vscode-foreground));
    padding: 2px 6px;
    cursor: pointer;
  }
  button:hover, .pill:hover {
    background: var(--vscode-button-secondaryHoverBackground, rgba(128,128,128,0.3));
  }
  button.primary {
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
    border-color: transparent;
  }
  button.danger {
    background: rgba(210, 60, 60, 0.22);
    border-color: rgba(220, 75, 75, 0.65);
    color: var(--vscode-errorForeground, #f48771);
  }
  .pill.active {
    background: var(--vscode-button-background);
    color: var(--vscode-button-foreground);
    border-color: transparent;
  }
  .card {
    border: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.28));
    border-radius: 4px;
    padding: 6px 8px;
    margin-bottom: 6px;
    background: var(--vscode-editorWidget-background, rgba(128,128,128,0.06));
  }
  .banner {
    border-radius: 4px;
    padding: 6px 8px;
    margin-bottom: 8px;
    border-left: 3px solid var(--vscode-editorWarning-foreground, #cca700);
    background: rgba(204, 167, 0, 0.12);
  }
  .banner.error {
    border-left-color: var(--vscode-errorForeground, #f14c4c);
    background: rgba(241, 76, 76, 0.14);
  }
  .banner.ok {
    border-left-color: var(--vscode-testing-iconPassed, #73c991);
    background: rgba(115, 201, 145, 0.12);
  }
  .tree-row {
    display: flex;
    align-items: center;
    gap: 6px;
    padding: 2px 4px;
    border-radius: 3px;
    white-space: nowrap;
  }
  .tree-row:hover {
    background: var(--vscode-list-hoverBackground, rgba(128,128,128,0.14));
  }
  .rank-bar-wrap {
    width: 44px;
    height: 6px;
    background: rgba(128,128,128,0.22);
    border-radius: 3px;
    overflow: hidden;
    flex-shrink: 0;
  }
  .rank-bar-fill {
    height: 100%;
    background: var(--vscode-progressBar-background, #0e70c0);
  }
  .rank-bar-fill.stopped {
    background: var(--vscode-editorWarning-foreground, #cca700);
  }
  .badge {
    font-size: 10px;
    padding: 0 4px;
    border-radius: 3px;
    background: rgba(128,128,128,0.2);
  }
  .badge.warn {
    background: rgba(204, 167, 0, 0.25);
    color: var(--vscode-editorWarning-foreground, #cca700);
  }
  .badge.err {
    background: rgba(241, 76, 76, 0.25);
    color: var(--vscode-errorForeground, #f48771);
  }
  .link {
    cursor: pointer;
    text-decoration: underline dotted;
    overflow: hidden;
    text-overflow: ellipsis;
  }
  .table-card {
    overflow-x: auto;
    padding: 0;
  }
  table.mq-table {
    width: max-content;
    min-width: 100%;
    border-collapse: collapse;
    font-size: 11px;
  }
  table.mq-table th, table.mq-table td {
    white-space: nowrap;
    text-align: left;
    padding: 4px 8px;
    vertical-align: middle;
    border-bottom: 1px solid var(--vscode-panel-border, rgba(128,128,128,0.28));
    border-right: 1px solid rgba(128,128,128,0.14);
  }
  table.mq-table th:last-child, table.mq-table td:last-child {
    border-right: none;
  }
  table.mq-table thead th {
    background: rgba(128,128,128,0.12);
    font-weight: 600;
  }
  table.mq-table tbody tr:last-child td {
    border-bottom: none;
  }
  table.mq-table tbody tr:hover td {
    background: var(--vscode-list-hoverBackground, rgba(128,128,128,0.12));
  }
  input[type="text"], select {
    font-family: var(--vscode-editor-font-family, monospace);
    font-size: 11px;
    padding: 2px 6px;
    border-radius: 3px;
  }
  input[type="text"] {
    flex: 1;
    min-width: 80px;
    background: var(--vscode-input-background);
    color: var(--vscode-input-foreground);
    border: 1px solid var(--vscode-input-border, rgba(128,128,128,0.4));
  }
  select {
    background: var(--vscode-dropdown-background, var(--vscode-input-background));
    color: var(--vscode-dropdown-foreground, var(--vscode-input-foreground));
    border: 1px solid var(--vscode-dropdown-border, var(--vscode-input-border, rgba(128,128,128,0.4)));
  }
  svg.graph {
    width: 100%;
    max-width: 320px;
    height: auto;
    display: block;
    margin: 4px auto;
  }
</style>
</head>
<body>
${bodyHtml}
<script nonce="${nonce}">
${scriptJs}
</script>
</body>
</html>`;
}

const COMMON_SCRIPT = `
const vscode = acquireVsCodeApi();
document.addEventListener('click', (ev) => {
  const el = ev.target.closest('[data-action]');
  if (!el) return;
  const action = el.getAttribute('data-action');
  if (action === 'focus') {
    vscode.postMessage({ type: 'focus', expr: el.getAttribute('data-expr') || '$all' });
  } else if (action === 'open') {
    vscode.postMessage({
      type: 'openSource',
      path: el.getAttribute('data-path') || '',
      line: Number(el.getAttribute('data-line') || '1')
    });
  } else if (action === 'removeExpr') {
    vscode.postMessage({ type: 'removeExpr', expr: el.getAttribute('data-expr') || '' });
  } else if (action === 'refresh') {
    vscode.postMessage({ type: 'refresh' });
  }
});
const exprForm = document.getElementById('expr-form');
if (exprForm) {
  exprForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const input = document.getElementById('expr-input');
    const val = (input && input.value || '').trim();
    if (val) {
      vscode.postMessage({ type: 'addExpr', expr: val });
      input.value = '';
    }
  });
}
const focusForm = document.getElementById('focus-form');
if (focusForm) {
  focusForm.addEventListener('submit', (ev) => {
    ev.preventDefault();
    const input = document.getElementById('focus-input');
    const val = (input && input.value || '').trim();
    if (val) {
      vscode.postMessage({ type: 'focus', expr: val });
    }
  });
}
const rankSelect = document.getElementById('rank-select');
if (rankSelect) {
  rankSelect.addEventListener('change', () => {
    const val = (rankSelect.value || '').trim();
    if (val) {
      vscode.postMessage({ type: 'focus', expr: val });
    }
  });
}
`;

export function renderStackTreeHtml(data: StackTreeResponse | null, nonce: string): string {
  if (!data || !data.active) {
    return wrapPage(
      nonce,
      "Parallel Stack Tree",
      `<div class="muted">No active <code>mpidbg</code> debug session. Start a launch or attach configuration to inspect the merged parallel stack tree.</div>`,
      COMMON_SCRIPT
    );
  }

  const nodeMap = new Map<number, StackTreeNodeDto>();
  for (const n of data.nodes) {
    nodeMap.set(n.id, n);
  }
  const divNodeIds = new Set(data.divergencePoints.map((d) => d.nodeId));

  const groupPills = data.groups
    .map((g) => {
      const active = g.name === data.focusedName ? "active" : "";
      return `<button class="pill ${active}" data-action="focus" data-expr="${escapeHtml(g.name)}" title="${escapeHtml(g.ranks)}">${escapeHtml(g.name)} (${g.count})</button>`;
    })
    .join("");

  let rowsHtml = "";
  const visited = new Set<number>();
  const world = Math.max(1, data.worldSize);

  const renderNode = (id: number) => {
    if (visited.has(id)) {
      return;
    }
    visited.add(id);
    const n = nodeMap.get(id);
    if (!n) {
      return;
    }
    const indent = Math.min(n.depth, 10) * 12;
    const pct = Math.max(3, Math.round((n.rankCount / world) * 100));
    const line = n.lines.length > 0 ? n.lines[0] : 1;
    const lineText =
      n.lines.length === 0
        ? ""
        : n.lines.length === 1
          ? `:${n.lines[0]}`
          : `:${n.lines[0]}-${n.lines[n.lines.length - 1]}`;
    const srcPath = n.fullname || n.file || "";
    const fileLabel = n.file ? `${shortFile(n.file)}${lineText}` : "";
    const divBadge = divNodeIds.has(n.id) ? `<span class="badge warn">branch</span>` : "";
    const stopBadge = n.stoppedCount > 0 ? `<span class="badge">stop:${n.stoppedCount}</span>` : "";
    const funcClass = n.isUserFrame ? "mono" : "mono muted";
    const locHtml = srcPath
      ? `<span class="link small muted" data-action="open" data-path="${escapeHtml(srcPath)}" data-line="${line}">${escapeHtml(fileLabel || srcPath)}</span>`
      : `<span class="small muted">${escapeHtml(fileLabel)}</span>`;
    rowsHtml += `<div class="tree-row" style="padding-left:${4 + indent}px">
      <div class="rank-bar-wrap" title="${escapeHtml(n.ranks)} (${n.rankCount}/${data.worldSize})">
        <div class="rank-bar-fill ${n.stoppedCount > 0 ? "stopped" : ""}" style="width:${pct}%"></div>
      </div>
      <button class="pill" data-action="focus" data-expr="${escapeHtml(n.ranks)}" title="Focus ranks ${escapeHtml(n.ranks)}">${n.rankCount}</button>
      <span class="${funcClass}">${escapeHtml(n.func)}</span>
      ${locHtml}
      ${divBadge}
      ${stopBadge}
    </div>`;
    for (const cid of n.children) {
      renderNode(cid);
    }
  };

  for (const rid of data.roots) {
    renderNode(rid);
  }

  const divBanner =
    data.divergencePoints.length > 0
      ? `<div class="banner"><strong>${data.divergencePoints.length} divergence point(s)</strong> across ${data.worldSize} ranks. Click a rank count pill to focus that branch.</div>`
      : "";

  const errBanner =
    data.errors.length > 0
      ? `<div class="banner error small">${data.errors.map(escapeHtml).join("<br>")}</div>`
      : "";

  const rankSelectHtml =
    data.worldSize > 0 && data.worldSize <= 128
      ? `<select id="rank-select" title="Jump to single rank">
          <option value="">Rank…</option>
          ${Array.from({ length: data.worldSize }, (_, r) => {
            const expr = `[${r}]`;
            const selected = data.focusedRanks === expr ? " selected" : "";
            return `<option value="${expr}"${selected}>r${r}</option>`;
          }).join("")}
        </select>`
      : "";

  const focusFormHtml = `<form id="focus-form" class="bar">
    <input id="focus-input" type="text" placeholder="Rank or pset (e.g. 0, 1-3, [0,2], $all, comm('row')[0])" value="${escapeHtml(data.focusedName)}" />
    ${rankSelectHtml}
    <button type="submit" class="primary">Focus</button>
  </form>`;

  const body = `
    ${focusFormHtml}
    <div class="small muted" style="margin-bottom:6px">
      World: <strong>${data.worldSize}</strong> · Focus: <code>${escapeHtml(data.focusedName)}</code> ${escapeHtml(data.focusedRanks)} ·
      Stopped: ${escapeHtml(data.stoppedRanks)} · Faulting: ${escapeHtml(data.faultingRanks)}
    </div>
    <div class="bar">${groupPills}</div>
    ${divBanner}
    ${errBanner}
    <div class="card" style="overflow-x:auto">${rowsHtml || `<div class="muted small">(no stopped stack traces)</div>`}</div>
  `;
  return wrapPage(nonce, "Parallel Stack Tree", body, COMMON_SCRIPT);
}

export function renderSparklineSvg(entry: SparklineEntryDto): string {
  const bins = entry.bins;
  const width = 220;
  const height = 28;
  if (!bins || bins.length === 0) {
    return "";
  }
  const maxBin = Math.max(1, ...bins.map((b) => b.bin + 1));
  const barW = Math.max(2, width / maxBin);
  const lo = entry.min ?? 0;
  const hi = entry.max ?? lo;
  const span = Math.abs(hi - lo);
  const hasOutliers = entry.outlierCount > 0;
  const rects = bins
    .map((b) => {
      const x = (b.bin * width) / maxBin;
      if (b.nonFinite) {
        return `<rect x="${x.toFixed(1)}" y="2" width="${Math.max(2, barW - 1).toFixed(1)}" height="${height - 4}" fill="#f14c4c" rx="1"><title>bin ${b.bin}: NaN/Inf</title></rect>`;
      }
      const val = b.max ?? b.min ?? lo;
      const frac = span <= 1e-12 * Math.max(1, Math.abs(hi)) ? 0.5 : Math.max(0.08, Math.min(1, (val - lo) / span));
      const h = frac * (height - 4);
      const y = height - 2 - h;
      const fill = hasOutliers && frac > 0.9 ? "#cca700" : "var(--vscode-charts-blue, #3794ff)";
      return `<rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${Math.max(2, barW - 1).toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" rx="1"><title>bin ${b.bin}: ${escapeHtml(formatNum(val))}</title></rect>`;
    })
    .join("");
  return `<svg width="${width}" height="${height}" viewBox="0 0 ${width} ${height}" aria-label="sparkline for ${escapeHtml(entry.expr)}">${rects}</svg>`;
}

export function renderSparklinesHtml(
  data: SparklinesResponse | null,
  customExprs: string[],
  nonce: string
): string {
  const formHtml = `<form id="expr-form" class="bar">
    <input id="expr-input" type="text" placeholder="Add expression (e.g. residual, err)" />
    <button type="submit" class="primary">Watch</button>
  </form>`;

  if (!data || !data.active) {
    return wrapPage(
      nonce,
      "Cross-Rank Sparklines",
      `${formHtml}<div class="muted">No active <code>mpidbg</code> debug session.</div>`,
      COMMON_SCRIPT
    );
  }

  const chips = customExprs
    .map(
      (e) =>
        `<span class="pill">${escapeHtml(e)} <a data-action="removeExpr" data-expr="${escapeHtml(e)}" style="cursor:pointer;margin-left:3px">×</a></span>`
    )
    .join("");

  const outlierBanner =
    data.totalOutliers && data.totalOutliers !== "[]"
      ? `<div class="banner" style="display:flex;justify-content:space-between;align-items:center;gap:6px">
          <span>Outliers detected: <strong>${escapeHtml(data.totalOutliers)}</strong></span>
          <button class="danger" data-action="focus" data-expr="${escapeHtml(data.totalOutliers)}">Focus Outliers</button>
        </div>`
      : "";

  const cards = data.entries
    .map((entry) => {
      const badges: string[] = [];
      if (entry.nanRanks && entry.nanRanks !== "[]") {
        badges.push(`<span class="badge err">NaN ${escapeHtml(entry.nanRanks)}</span>`);
      }
      if (entry.infRanks && entry.infRanks !== "[]") {
        badges.push(`<span class="badge err">Inf ${escapeHtml(entry.infRanks)}</span>`);
      }
      if (entry.outlierCount > 0) {
        badges.push(
          `<button class="badge warn" data-action="focus" data-expr="${escapeHtml(entry.outlierRanks)}">outlier ${escapeHtml(entry.outlierRanks)}</button>`
        );
      }
      const statsLine =
        entry.count > 0
          ? `min=${formatNum(entry.min)} (r${entry.minRank ?? "?"}) · mean=${formatNum(entry.mean)} · σ=${formatNum(entry.stddev)} · max=${formatNum(entry.max)} (r${entry.maxRank ?? "?"})`
          : "non-numeric";
      const bucketsHtml =
        entry.buckets.length > 1
          ? `<div class="small muted mono" style="margin-top:3px">${entry.buckets
              .slice(0, 6)
              .map((b) => `${escapeHtml(b.ranks)}: ${escapeHtml(b.value)}`)
              .join(" · ")}</div>`
          : "";
      return `<div class="card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:4px">
          <strong class="mono">${escapeHtml(entry.expr)}</strong>
          <div>${badges.join(" ")}</div>
        </div>
        <div style="margin:3px 0">${renderSparklineSvg(entry)} <span class="mono">${escapeHtml(entry.sparkline)}</span></div>
        <div class="small muted mono">${escapeHtml(statsLine)}</div>
        ${bucketsHtml}
      </div>`;
    })
    .join("");

  const body = `
    ${formHtml}
    ${chips ? `<div class="bar">${chips}</div>` : ""}
    <div class="small muted" style="margin-bottom:6px">Focus: <code>${escapeHtml(data.focusedName)}</code> ${escapeHtml(data.focusedRanks)}</div>
    ${outlierBanner}
    ${cards || `<div class="muted small">(no numeric or divergent variables at this stop)</div>`}
  `;
  return wrapPage(nonce, "Cross-Rank Sparklines", body, COMMON_SCRIPT);
}

export function renderWaitGraphSvg(data: MessageQueuesResponse): string {
  const rankSet = new Set<number>();
  const edgeList: Array<{ from: number; to: number; reason: string; deadlocked: boolean }> = [];
  for (const cycle of data.cycles) {
    for (const e of cycle) {
      rankSet.add(e.from);
      rankSet.add(e.to);
      edgeList.push({ from: e.from, to: e.to, reason: e.reason, deadlocked: true });
    }
  }
  for (const dep of data.dependents) {
    rankSet.add(dep.rank);
    for (const t of dep.waitsOn) {
      rankSet.add(t);
      edgeList.push({ from: dep.rank, to: t, reason: "waits on cycle", deadlocked: true });
    }
  }
  if (rankSet.size === 0 || edgeList.length === 0) {
    return "";
  }
  const nodes = Array.from(rankSet).sort((a, b) => a - b);
  const cx = 140;
  const cy = 90;
  const radius = nodes.length <= 2 ? 64 : 62;
  const pos = new Map<number, { x: number; y: number }>();
  nodes.forEach((r, i) => {
    const angle = (2 * Math.PI * i) / nodes.length - Math.PI / 2;
    pos.set(r, {
      x: cx + radius * Math.cos(angle),
      y: cy + radius * Math.sin(angle),
    });
  });

  const arrows = edgeList
    .map((e) => {
      const a = pos.get(e.from);
      const b = pos.get(e.to);
      if (!a || !b) {
        return "";
      }
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy) || 1;
      const ux = dx / dist;
      const uy = dy / dist;
      const x1 = a.x + ux * 16;
      const y1 = a.y + uy * 16;
      const x2 = b.x - ux * 18;
      const y2 = b.y - uy * 18;
      const stroke = e.deadlocked ? "#f14c4c" : "#3794ff";
      return `<line x1="${x1.toFixed(1)}" y1="${y1.toFixed(1)}" x2="${x2.toFixed(1)}" y2="${y2.toFixed(1)}" stroke="${stroke}" stroke-width="2" marker-end="url(#mpidbg-arrow)"><title>r${e.from} -&gt; r${e.to}: ${escapeHtml(e.reason)}</title></line>`;
    })
    .join("");

  const circles = nodes
    .map((r) => {
      const p = pos.get(r)!;
      return `<g>
        <circle cx="${p.x.toFixed(1)}" cy="${p.y.toFixed(1)}" r="15" fill="rgba(241,76,76,0.22)" stroke="#f14c4c" stroke-width="1.8" />
        <text x="${p.x.toFixed(1)}" y="${(p.y + 4).toFixed(1)}" text-anchor="middle" font-size="11" fill="var(--vscode-foreground, #eee)" font-family="monospace">r${r}</text>
      </g>`;
    })
    .join("");

  return `<svg class="graph" viewBox="0 0 280 180" aria-label="MPI wait-for deadlock graph">
    <defs>
      <marker id="mpidbg-arrow" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
        <polygon points="0 0, 8 3, 0 6" fill="#f14c4c" />
      </marker>
    </defs>
    ${arrows}
    ${circles}
  </svg>`;
}

export function renderMessageQueuesHtml(data: MessageQueuesResponse | null, nonce: string): string {
  if (!data || !data.active) {
    return wrapPage(
      nonce,
      "MPI Message Queues",
      `<div class="muted">No active <code>mpidbg</code> debug session.</div>`,
      COMMON_SCRIPT
    );
  }

  const verdict = data.hasDeadlock
    ? `<div class="banner error" style="display:flex;justify-content:space-between;align-items:center;gap:6px">
        <span><strong>DEADLOCK:</strong> ${escapeHtml(data.summary)}</span>
        <button class="danger" data-action="focus" data-expr="${escapeHtml(data.deadlockedRanks)}">Focus ${escapeHtml(data.deadlockedRanks)}</button>
      </div>`
    : `<div class="banner ok"><strong>OK:</strong> ${escapeHtml(data.summary)}</div>`;

  const notices: string[] = [];
  if (!data.enabled) {
    notices.push(`<div class="banner small">Launch with <code>"msgq": true</code> to enable the PMPI message-queue &amp; collective tracker.</div>`);
  }
  for (const m of data.mismatchedCollectives) {
    notices.push(`<div class="banner error small"><strong>Collective mismatch:</strong> <code>${escapeHtml(m.call)}</code> on ${escapeHtml(m.ranks)}</div>`);
  }
  for (const m of data.collectiveParamMismatches) {
    notices.push(`<div class="banner error small"><strong>Parameter mismatch:</strong> ${escapeHtml(m)}</div>`);
  }
  for (const m of data.incompleteCollectives) {
    notices.push(`<div class="banner error small"><strong>Incomplete collective:</strong> ${escapeHtml(m)}</div>`);
  }
  for (const s of data.collectiveSiteMismatches) {
    notices.push(`<div class="banner error small"><strong>Call-site mismatch:</strong> ${escapeHtml(s.short || s.text)}</div>`);
  }

  const graphSvg = renderWaitGraphSvg(data);

  const tableRows = data.ranks
    .map((rq) => {
      const rankBtn = `<button class="pill mono" data-action="focus" data-expr="[${rq.rank}]" title="Focus rank ${rq.rank}">r${rq.rank}</button>`;
      if (rq.ops.length === 0) {
        return `<tr><td>${rankBtn}</td><td class="muted">${escapeHtml(rq.blockedIn || "—")}</td><td class="muted" colspan="4">no pending ops</td></tr>`;
      }
      return rq.ops
        .map(
          (op) => `<tr>
            <td>${rankBtn}</td>
            <td class="mono">${escapeHtml(rq.blockedIn || "—")}</td>
            <td>${escapeHtml(op.class)}</td>
            <td class="mono">${op.peer < 0 ? "ANY" : op.peer}</td>
            <td class="mono">${op.tag < 0 ? "ANY" : op.tag}</td>
            <td class="mono small">${escapeHtml(op.comm)} (${op.bytes}B)</td>
          </tr>`
        )
        .join("");
    })
    .join("");

  const body = `
    ${verdict}
    ${notices.join("")}
    ${graphSvg ? `<div class="card">${graphSvg}</div>` : ""}
    <div class="card table-card">
      <table class="mq-table">
        <thead><tr><th>Rank</th><th>Blocked In</th><th>Class</th><th>Peer</th><th>Tag</th><th>Comm / Size</th></tr></thead>
        <tbody>${tableRows || `<tr><td colspan="6" class="muted">No queue data</td></tr>`}</tbody>
      </table>
    </div>
    ${data.errors.length > 0 ? `<div class="banner error small">${data.errors.map(escapeHtml).join("<br>")}</div>` : ""}
  `;
  return wrapPage(nonce, "MPI Message Queues", body, COMMON_SCRIPT);
}
