import * as path from 'path';

export interface LintIssue {
  rule: string;
  severity: 'error' | 'warning' | 'note' | string;
  message: string;
  file?: string;
  line?: number;
}

export interface LintReport {
  schema?: number;
  labelint?: string;
  issues?: LintIssue[];
}

export type DiagnosticLevel = 'error' | 'warning' | 'information';

export interface ParsedDiagnostic {
  line: number;
  severity: DiagnosticLevel;
  message: string;
  code: string;
  source: 'labelint';
}

export function mapSeverity(severity: string): DiagnosticLevel {
  switch (severity) {
    case 'error':
      return 'error';
    case 'warning':
      return 'warning';
    case 'note':
    default:
      return 'information';
  }
}

export function resolveIssueFile(file: string, baseDir?: string): string {
  if (path.isAbsolute(file) || !baseDir) {
    return path.normalize(file);
  }
  return path.resolve(baseDir, file);
}

/**
 * Group `labelint lint --output json` issues by resolved file path.
 * Issues without a `file` field are skipped because VS Code diagnostics
 * require a target document URI.
 */
export function reportToDiagnostics(
  report: LintReport,
  baseDir?: string,
): Map<string, ParsedDiagnostic[]> {
  const byFile = new Map<string, ParsedDiagnostic[]>();
  const issues = Array.isArray(report.issues) ? report.issues : [];

  for (const issue of issues) {
    if (!issue.file) {
      continue;
    }
    const filePath = resolveIssueFile(issue.file, baseDir);
    const line =
      typeof issue.line === 'number' && Number.isFinite(issue.line) && issue.line >= 1
        ? Math.floor(issue.line) - 1
        : 0;
    const entry: ParsedDiagnostic = {
      line,
      severity: mapSeverity(issue.severity),
      message: issue.message,
      code: issue.rule,
      source: 'labelint',
    };
    const list = byFile.get(filePath);
    if (list) {
      list.push(entry);
    } else {
      byFile.set(filePath, [entry]);
    }
  }

  return byFile;
}
