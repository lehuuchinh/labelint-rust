import { execFile } from 'child_process';
import * as path from 'path';
import * as vscode from 'vscode';
import {
  DiagnosticLevel,
  LintReport,
  reportToDiagnostics,
} from './diagnostics';

function toVscodeSeverity(level: DiagnosticLevel): vscode.DiagnosticSeverity {
  switch (level) {
    case 'error':
      return vscode.DiagnosticSeverity.Error;
    case 'warning':
      return vscode.DiagnosticSeverity.Warning;
    case 'information':
      return vscode.DiagnosticSeverity.Information;
  }
}

function runLabelint(
  binaryPath: string,
  targetPath: string,
  cwd?: string,
): Promise<{ code: number; stdout: string; stderr: string }> {
  return new Promise((resolve, reject) => {
    execFile(
      binaryPath,
      ['lint', targetPath, '--output', 'json'],
      { cwd, maxBuffer: 64 * 1024 * 1024 },
      (error, stdout, stderr) => {
        if (error) {
          const errWithCode = error as NodeJS.ErrnoException;
          if (errWithCode.code === 'ENOENT') {
            reject(errWithCode);
            return;
          }
          const exitCode = typeof error.code === 'number' ? error.code : 2;
          resolve({ code: exitCode, stdout, stderr });
          return;
        }
        resolve({ code: 0, stdout, stderr });
      },
    );
  });
}

async function pickDatasetTarget(): Promise<string | undefined> {
  const defaultUri = vscode.workspace.workspaceFolders?.[0]?.uri;
  const picked = await vscode.window.showOpenDialog({
    canSelectFiles: true,
    canSelectFolders: true,
    canSelectMany: false,
    defaultUri,
    openLabel: 'Check dataset',
    filters: {
      'Dataset config': ['yaml', 'yml'],
      'All files': ['*'],
    },
  });
  return picked?.[0]?.fsPath;
}

export function activate(context: vscode.ExtensionContext): void {
  const collection = vscode.languages.createDiagnosticCollection('labelint');
  context.subscriptions.push(collection);

  const checkCmd = vscode.commands.registerCommand('labelint.checkDataset', async () => {
    const targetPath = await pickDatasetTarget();
    if (!targetPath) {
      return;
    }

    const config = vscode.workspace.getConfiguration('labelint');
    const binaryPath = config.get<string>('binaryPath', 'labelint').trim() || 'labelint';
    const workspaceRoot = vscode.workspace.workspaceFolders?.[0]?.uri.fsPath;
    const cwd = workspaceRoot ?? path.dirname(targetPath);

    let result: { code: number; stdout: string; stderr: string };
    try {
      result = await runLabelint(binaryPath, targetPath, cwd);
    } catch (err) {
      const errno = err as NodeJS.ErrnoException;
      if (errno.code === 'ENOENT') {
        void vscode.window.showErrorMessage(
          `Could not find "${binaryPath}". Install labelint with: pip install labelint`,
        );
        return;
      }
      void vscode.window.showErrorMessage(`Failed to run labelint: ${String(err)}`);
      return;
    }

    // Exit code 0 = clean, 1 = problems found, 2 = labelint could not run.
    if (result.code !== 0 && result.code !== 1) {
      const detail = result.stderr.trim() || result.stdout.trim() || `exit code ${result.code}`;
      void vscode.window.showErrorMessage(`labelint could not run: ${detail}`);
      return;
    }

    let report: LintReport;
    try {
      report = JSON.parse(result.stdout) as LintReport;
    } catch (err) {
      void vscode.window.showErrorMessage(`Could not parse labelint JSON output: ${String(err)}`);
      return;
    }

    collection.clear();
    const grouped = reportToDiagnostics(report, cwd);
    let totalDiagnostics = 0;

    for (const [filePath, entries] of grouped) {
      const diagnostics = entries.map((entry) => {
        const range = new vscode.Range(entry.line, 0, entry.line, Number.MAX_SAFE_INTEGER);
        const diag = new vscode.Diagnostic(range, entry.message, toVscodeSeverity(entry.severity));
        diag.code = entry.code;
        diag.source = entry.source;
        return diag;
      });
      totalDiagnostics += diagnostics.length;
      collection.set(vscode.Uri.file(filePath), diagnostics);
    }

    const totalIssues = report.issues?.length ?? 0;
    if (totalIssues === 0) {
      void vscode.window.showInformationMessage('labelint: no issues found.');
    } else {
      void vscode.window.showInformationMessage(
        `labelint: found ${totalIssues} issue(s) (${totalDiagnostics} shown in Problems).`,
      );
    }
  });

  const clearCmd = vscode.commands.registerCommand('labelint.clearDiagnostics', () => {
    collection.clear();
  });

  context.subscriptions.push(checkCmd, clearCmd);
}

export function deactivate(): void {}
