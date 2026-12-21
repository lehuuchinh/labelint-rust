# labelint for VS Code

Shows `labelint lint` findings in VS Code's Problems panel and underlines problematic lines in label files.

## Commands

- **labelint: Check dataset** (`labelint.checkDataset`): Pick a dataset folder or `data.yaml`, run `labelint lint PATH --output json`, and populate the Problems panel.
- **labelint: Clear** (`labelint.clearDiagnostics`): Clear all `labelint` diagnostics.

## Settings

- `labelint.binaryPath`: Path to the `labelint` executable (default: `labelint`). Install with `pip install labelint`.

## Development

```sh
npm install
npm test
```
