import * as crypto from "crypto";
import * as vscode from "vscode";
import {
  MessageQueuesResponse,
  SparklinesResponse,
  StackTreeResponse,
  normalizeFocusExpr,
  renderMessageQueuesHtml,
  renderSparklinesHtml,
  renderStackTreeHtml,
} from "./panels";

interface StateChangedBody {
  worldSize: number;
  focusedName: string;
  focusedRanks: string;
  stoppedRanks: string;
  runningRanks: string;
  faultingRanks: string;
  exitedRanks: string;
  reason: string;
}

function makeNonce(): string {
  return crypto.randomBytes(16).toString("hex");
}

function activeMpidbgSession(): vscode.DebugSession | undefined {
  const active = vscode.debug.activeDebugSession;
  if (active && active.type === "mpidbg") {
    return active;
  }
  return undefined;
}

class MpidbgWebviewProvider implements vscode.WebviewViewProvider {
  protected view?: vscode.WebviewView;

  constructor(private readonly onReady: () => void) {}

  resolveWebviewView(webviewView: vscode.WebviewView): void {
    this.view = webviewView;
    webviewView.webview.options = { enableScripts: true };
    webviewView.webview.onDidReceiveMessage(async (msg) => {
      const session = activeMpidbgSession();
      if (!msg || typeof msg !== "object") {
        return;
      }
      if (msg.type === "focus" && session && typeof msg.expr === "string") {
        try {
          const expr = normalizeFocusExpr(msg.expr);
          await session.customRequest("mpidbg/focus", { expr });
          await vscode.commands.executeCommand("mpidbg.refreshPanels");
        } catch (err) {
          vscode.window.showErrorMessage(`mpidbg focus failed: ${err}`);
        }
      } else if (msg.type === "openSource" && typeof msg.path === "string" && msg.path) {
        try {
          const uri = vscode.Uri.file(msg.path);
          const doc = await vscode.workspace.openTextDocument(uri);
          const lineIdx = Math.max(0, (Number(msg.line) || 1) - 1);
          const pos = new vscode.Position(lineIdx, 0);
          await vscode.window.showTextDocument(doc, {
            selection: new vscode.Range(pos, pos),
            preserveFocus: false,
          });
        } catch (err) {
          vscode.window.showWarningMessage(`Could not open ${msg.path}: ${err}`);
        }
      } else if (msg.type === "addExpr" && typeof msg.expr === "string") {
        await vscode.commands.executeCommand("mpidbg.addSparklineExpression", msg.expr);
      } else if (msg.type === "removeExpr" && typeof msg.expr === "string") {
        await vscode.commands.executeCommand("mpidbg._removeSparklineExpression", msg.expr);
      } else if (msg.type === "refresh") {
        await vscode.commands.executeCommand("mpidbg.refreshPanels");
      }
    });
    this.onReady();
  }

  setHtml(html: string): void {
    if (this.view) {
      this.view.webview.html = html;
    }
  }
}

class MpidbgDebugAdapterFactory implements vscode.DebugAdapterDescriptorFactory {
  createDebugAdapterDescriptor(
    _session: vscode.DebugSession
  ): vscode.ProviderResult<vscode.DebugAdapterDescriptor> {
    const cfg = vscode.workspace.getConfiguration("mpidbg");
    const bin = cfg.get<string>("binaryPath", "mpidbg") || "mpidbg";
    const extra = cfg.get<string[]>("extraArgs", []) || [];
    return new vscode.DebugAdapterExecutable(bin, [...extra, "dap"]);
  }
}

class MpidbgConfigurationProvider implements vscode.DebugConfigurationProvider {
  resolveDebugConfiguration(
    folder: vscode.WorkspaceFolder | undefined,
    config: vscode.DebugConfiguration
  ): vscode.ProviderResult<vscode.DebugConfiguration> {
    if (!config.type && !config.request && !config.name) {
      return undefined;
    }
    if (!config.cwd && folder) {
      config.cwd = folder.uri.fsPath;
    }
    if (config.request === "launch" && config.msgq === undefined) {
      config.msgq = true;
    }
    if (config.request === "launch" && config.stopOnEntry === undefined) {
      config.stopOnEntry = true;
    }
    return config;
  }
}

export function activate(context: vscode.ExtensionContext): void {
  let sparklineExprs: string[] = [];
  let lastStackTree: StackTreeResponse | null = null;
  let lastSparklines: SparklinesResponse | null = null;
  let lastMsgq: MessageQueuesResponse | null = null;

  const statusItem = vscode.window.createStatusBarItem(vscode.StatusBarAlignment.Left, 95);
  statusItem.command = "mpidbg.focusProcessSet";
  statusItem.tooltip = "Click to focus an mpidbg process set";
  context.subscriptions.push(statusItem);

  const stackProvider = new MpidbgWebviewProvider(() => {
    stackProvider.setHtml(renderStackTreeHtml(lastStackTree, makeNonce()));
  });
  const sparkProvider = new MpidbgWebviewProvider(() => {
    sparkProvider.setHtml(renderSparklinesHtml(lastSparklines, sparklineExprs, makeNonce()));
  });
  const msgqProvider = new MpidbgWebviewProvider(() => {
    msgqProvider.setHtml(renderMessageQueuesHtml(lastMsgq, makeNonce()));
  });

  const renderAll = () => {
    stackProvider.setHtml(renderStackTreeHtml(lastStackTree, makeNonce()));
    sparkProvider.setHtml(renderSparklinesHtml(lastSparklines, sparklineExprs, makeNonce()));
    msgqProvider.setHtml(renderMessageQueuesHtml(lastMsgq, makeNonce()));
  };

  let refreshInFlight = false;
  const refreshPanels = async () => {
    const session = activeMpidbgSession();
    if (!session) {
      lastStackTree = null;
      lastSparklines = null;
      lastMsgq = null;
      statusItem.hide();
      renderAll();
      return;
    }
    if (refreshInFlight) {
      return;
    }
    refreshInFlight = true;
    try {
      const [tree, sparks, msgq] = await Promise.allSettled([
        session.customRequest("mpidbg/stackTree", { maxDepth: 32 }) as Promise<StackTreeResponse>,
        session.customRequest("mpidbg/sparklines", {
          expressions: sparklineExprs,
          bins: 32,
        }) as Promise<SparklinesResponse>,
        session.customRequest("mpidbg/messageQueues", {}) as Promise<MessageQueuesResponse>,
      ]);
      if (tree.status === "fulfilled") {
        lastStackTree = tree.value;
        statusItem.text = `$(target) mpidbg: ${tree.value.focusedName} ${tree.value.focusedRanks} (${tree.value.worldSize}r)`;
        statusItem.show();
      }
      if (sparks.status === "fulfilled") {
        lastSparklines = sparks.value;
      }
      if (msgq.status === "fulfilled") {
        lastMsgq = msgq.value;
      }
      renderAll();
    } finally {
      refreshInFlight = false;
    }
  };

  context.subscriptions.push(
    vscode.debug.registerDebugAdapterDescriptorFactory("mpidbg", new MpidbgDebugAdapterFactory()),
    vscode.debug.registerDebugConfigurationProvider("mpidbg", new MpidbgConfigurationProvider()),
    vscode.window.registerWebviewViewProvider("mpidbg.stackTreeView", stackProvider),
    vscode.window.registerWebviewViewProvider("mpidbg.sparklinesView", sparkProvider),
    vscode.window.registerWebviewViewProvider("mpidbg.messageQueuesView", msgqProvider),
    vscode.debug.onDidStartDebugSession((s) => {
      if (s.type === "mpidbg") {
        void refreshPanels();
      }
    }),
    vscode.debug.onDidTerminateDebugSession((s) => {
      if (s.type === "mpidbg") {
        lastStackTree = null;
        lastSparklines = null;
        lastMsgq = null;
        statusItem.hide();
        renderAll();
      }
    }),
    vscode.debug.onDidReceiveDebugSessionCustomEvent((ev) => {
      if (ev.session.type === "mpidbg" && ev.event === "mpidbg/stateChanged") {
        const body = ev.body as StateChangedBody | undefined;
        if (body) {
          statusItem.text = `$(target) mpidbg: ${body.focusedName} ${body.focusedRanks} (${body.worldSize}r)`;
          statusItem.show();
        }
        void refreshPanels();
      }
    }),
    vscode.commands.registerCommand("mpidbg.refreshPanels", () => refreshPanels()),
    vscode.commands.registerCommand("mpidbg.focusProcessSet", async () => {
      const session = activeMpidbgSession();
      if (!session) {
        return;
      }
      const expr = await vscode.window.showInputBox({
        prompt: "Enter mpidbg rank or process-set expression",
        placeHolder: "0, 1-3, [0,2], $all, $faulting, $outliers, $deadlocked, comm('row')[0]",
      });
      if (!expr) {
        return;
      }
      await session.customRequest("mpidbg/focus", { expr: normalizeFocusExpr(expr) });
      await refreshPanels();
    }),
    vscode.commands.registerCommand("mpidbg.addSparklineExpression", async (arg?: string) => {
      const expr =
        typeof arg === "string" && arg.trim()
          ? arg.trim()
          : (
              await vscode.window.showInputBox({
                prompt: "Expression to track in Cross-Rank Sparklines",
                placeHolder: "residual",
              })
            )?.trim();
      if (!expr) {
        return;
      }
      if (!sparklineExprs.includes(expr)) {
        sparklineExprs.push(expr);
      }
      await refreshPanels();
    }),
    vscode.commands.registerCommand("mpidbg._removeSparklineExpression", async (expr: string) => {
      sparklineExprs = sparklineExprs.filter((e) => e !== expr);
      await refreshPanels();
    }),
    vscode.commands.registerCommand("mpidbg.focusOutliers", async () => {
      const session = activeMpidbgSession();
      if (!session) {
        return;
      }
      if (lastSparklines && lastSparklines.totalOutliers !== "[]") {
        await session.customRequest("mpidbg/focus", { expr: lastSparklines.totalOutliers });
        await refreshPanels();
      } else {
        vscode.window.showInformationMessage("No numeric/NaN/Inf outliers detected.");
      }
    }),
    vscode.commands.registerCommand("mpidbg.focusDeadlocked", async () => {
      const session = activeMpidbgSession();
      if (!session) {
        return;
      }
      if (lastMsgq && lastMsgq.hasDeadlock && lastMsgq.deadlockedRanks !== "[]") {
        await session.customRequest("mpidbg/focus", { expr: lastMsgq.deadlockedRanks });
        await refreshPanels();
      } else {
        vscode.window.showInformationMessage("No deadlocked ranks detected.");
      }
    })
  );

  renderAll();
}

export function deactivate(): void {
  // Nothing to clean up explicitly; VS Code disposes registered providers and terminates the adapter.
}
