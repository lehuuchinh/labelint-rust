const test = require('node:test');
const assert = require('node:assert/strict');
const path = require('node:path');
const { reportToDiagnostics } = require('../out/diagnostics');

test('reportToDiagnostics maps file, line, severity, and rule code', () => {
  const report = {
    schema: 1,
    labelint: '0.17.0',
    issues: [
      {
        rule: 'undefined-class',
        severity: 'error',
        message: 'class id 5 is not defined',
        file: 'labels/train/a.txt',
        line: 2,
      },
      {
        rule: 'tiny-box',
        severity: 'warning',
        message: 'box is only 0.64 x 0.96 px',
        file: 'labels/train/a.txt',
      },
      {
        rule: 'class-imbalance',
        severity: 'note',
        message: 'class ratio is 12:1',
      },
    ],
  };

  const baseDir = path.resolve('/workspace/dataset');
  const byFile = reportToDiagnostics(report, baseDir);

  assert.equal(byFile.size, 1);
  const expectedFile = path.resolve(baseDir, 'labels/train/a.txt');
  const diags = byFile.get(expectedFile);
  assert.ok(diags, 'expected diagnostics for labels/train/a.txt');
  assert.equal(diags.length, 2);

  assert.deepEqual(diags[0], {
    line: 1,
    severity: 'error',
    message: 'class id 5 is not defined',
    code: 'undefined-class',
    source: 'labelint',
  });

  assert.deepEqual(diags[1], {
    line: 0,
    severity: 'warning',
    message: 'box is only 0.64 x 0.96 px',
    code: 'tiny-box',
    source: 'labelint',
  });
});

test('reportToDiagnostics handles empty report and note severity', () => {
  const empty = reportToDiagnostics({});
  assert.equal(empty.size, 0);

  const absPath = path.resolve('/tmp/images/val/x.jpg');
  const withNote = reportToDiagnostics({
    issues: [
      {
        rule: 'low-contrast',
        severity: 'note',
        message: 'image contrast is low',
        file: absPath,
      },
    ],
  });

  assert.equal(withNote.size, 1);
  assert.deepEqual(withNote.get(absPath), [
    {
      line: 0,
      severity: 'information',
      message: 'image contrast is low',
      code: 'low-contrast',
      source: 'labelint',
    },
  ]);
});
