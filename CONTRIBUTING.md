# Contributing to labelint

Thank you for helping. Bug reports, false-positive reports, new rules, new
formats and documentation fixes are all welcome.

## Reporting a false positive

A rule that fires on a correct dataset is a bug. Please open an issue with:

- the command you ran and the labelint version (`labelint --version`);
- the smallest label file (or COCO snippet) that triggers the issue;
- why you think the data is fine (for example, which trainer accepts it).

## Development

You need Rust 1.88 or newer.

```sh
cargo build
cargo test
cargo fmt
cargo clippy --all-targets -- -D warnings
```

CI runs the same commands on Linux, macOS and Windows, plus a build with the
minimum supported Rust version.

### Layout

| Path | Contents |
| --- | --- |
| `src/model.rs` | The format-independent dataset model (`Dataset`, `Item`, `Annotation`). |
| `src/io/` | Loaders: `yolo.rs`, `coco.rs`, `voc.rs`, and format detection in `mod.rs`. |
| `src/rules.rs` | The list of rules, their severities and summaries. |
| `src/lint.rs` | The checks. |
| `src/phash.rs` | Perceptual hashing for duplicate and leakage detection. |
| `src/stats.rs`, `src/convert.rs`, `src/split.rs` | The other subcommands. |
| `src/report.rs` | Text, JSON and GitHub Actions output. |
| `tests/cli.rs` | End-to-end tests that build small datasets and run the binary. |

### Adding a rule

1. Add a variant to `Rule` in `src/rules.rs`, with its code, severity and summary
   (the `codes_match_serde_names` test checks the code).
2. Emit it from a loader (problems found while parsing) or from `src/lint.rs`.
3. Add a unit test, and an end-to-end case in `tests/cli.rs` if it depends on files.
4. Add it to the rules table in `README.md` and to `CHANGELOG.md`.

Rule codes are a public interface (people use them in `--allow` and in JSON), so
do not rename existing ones.

## Pull requests

Keep pull requests focused on one change. By submitting a contribution you agree
that it is licensed under both the MIT and the Apache-2.0 licenses, as described
in the README.

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
