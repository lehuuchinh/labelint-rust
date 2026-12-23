# Contributing to labelint

Thank you for helping. Bug reports, false-positive reports, new rules, new
formats and documentation fixes are all welcome.

## Reporting a false positive

A rule that fires on a correct dataset is a bug. Please open an issue with:

- the command you ran and the labelint version (`labelint --version`);
- the smallest label file (or COCO snippet) that triggers the issue;
- why you think the data is fine (for example, which trainer accepts it).

## Contributing without Rust

Much of labelint's work happens outside the Rust code. `pip install labelint`
gives you the binary, so for these you do not have to compile anything:

| You know | What you can work on | Open issues |
| --- | --- | --- |
| Python | Benchmarks in `bench/`, the Python API, examples | [python](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22python%22) |
| Jupyter | Colab notebooks in `examples/` | [python](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22python%22) |
| JavaScript, HTML, CSS | The HTML report, `src/report.html`: one file, no framework, no build step | [javascript](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22javascript%22) |
| TypeScript | An extension for VS Code | [typescript](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22typescript%22) |
| YAML, Bash | The GitHub Action, `action.yml` | [github actions](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22github+actions%22) |
| Docker | An image for CI systems other than GitHub Actions | [docker](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22docker%22) |
| Another language than English | An introduction in `docs/i18n/` | [translation](https://github.com/lehuuchinh/labelint-rust/issues?q=is%3Aissue+is%3Aopen+label%3A%22translation%22) |
| Datasets | Audit a public dataset and describe what is wrong with it in `docs/audits.md` | [#105](https://github.com/lehuuchinh/labelint-rust/issues/105) |

Comment on an issue to take it; if nothing fits, open one with your idea.
Branches, commits and pull requests work [as for the Rust code](#git-workflow).
You can skip the `cargo` commands: CI runs them for you.

## Development

For the Rust code, you need Rust 1.88 or newer.

```sh
cargo build
cargo test
cargo fmt
cargo clippy --all-targets -- -D warnings
```

CI runs the tests on Linux, macOS and Windows, formatting and clippy on Linux,
and a build with the minimum supported Rust version.

### Layout

| Path | Contents |
| --- | --- |
| `src/model.rs` | The format-independent dataset model (`Dataset`, `Item`, `Annotation`). |
| `src/io/` | Loaders: one file per format, and format detection and shared helpers in `mod.rs`. |
| `src/rules.rs` | The list of rules, their severities and summaries. |
| `src/lint.rs` | The checks. |
| `src/obb.rs` | The geometry of oriented boxes. |
| `src/phash.rs` | Perceptual hashing for duplicate and leakage detection. |
| `src/predict.rs` | `lint --predictions`: reading a detector's predictions and comparing them with the labels. |
| `src/classify.rs` | The same for classification datasets and a classifier's probabilities. |
| `src/suspect.rs` | `lint --embed`: comparing the labelled objects with each other. |
| `src/dinov2.rs`, `src/matrix.rs` | The vision model behind it, and the matrix products it spends its time on. After a change, compare it with PyTorch: `LABELINT_DINOV2=model.safetensors cargo test --release -- --ignored`. |
| `src/stats.rs`, `src/convert.rs`, `src/split.rs`, `src/fix.rs` | The other subcommands. |
| `src/report.rs` | Text, JSON and GitHub Actions output. |
| `src/draw.rs` | Drawing an image with its labels (`labelint show`). |
| `src/mcp.rs` | `labelint mcp`, the server for coding agents. Part of the binary, not the library; each tool runs the binary with a subcommand. |
| `src/html.rs`, `src/report.html` | The HTML report: the data is built in Rust and drawn by the page's script. |
| `tests/cli.rs` | End-to-end tests that build small datasets and run the binary. |
| `bench/` | Scripts that measure what labelint finds on datasets where the answer is known. Run them after changing a check, and update the tables in `bench/README.md` and the README. |
| `action.yml` | The GitHub Action. `.github/workflows/test-action.yml` runs it on the datasets in `tests/fixtures/`. |
| `.pre-commit-hooks.yaml` | The hooks for pre-commit. |

### Adding a rule

A rule touches four places. `tiny-box`, the rule for boxes smaller than
`--min-box` pixels, shows each of them; search for `TinyBox` and `tiny-box` to
follow it through the code.

1. **Declare it in `src/rules.rs`.**
   - Add a variant to `Rule`, with a doc comment (`TinyBox`).
   - Add it to `Rule::ALL` and raise the array length by one. The order is the
     order `labelint rules` prints.
   - `code()` returns the kebab-case name (`"tiny-box"`). The
     `codes_match_serde_names` test checks that it matches the JSON name.
   - `severity()`: `Error` when trainers crash or silently drop data, `Warning`
     when it is probably a mistake, `Note` when it is often intentional.
   - `summary()`: one sentence, shown by `labelint rules`.
2. **Emit it.**
   - Checks on one box go in `check_item` in `src/lint.rs`, in the loop over
     `item.annotations`. Build the issue with the `issue(rule, message)`
     closure: it adds the file, the line and the annotation index, which the
     HTML report uses to draw the box.
   - Checks on the whole dataset are separate functions, like
     `check_classes`, called from `lint`.
   - Problems found while parsing belong in the loader in `src/io/`.
   - A threshold becomes a field of `LintOptions` with its default, and a flag
     in `src/main.rs` (`min_box_px` and `--min-box` for `tiny-box`).
   - Messages start in lower case, have no final period and give the numbers
     that make the problem clear: `box is only 1.86 x 2.76 px`. When a trainer
     drops the data, say so: `image is 8x8 px; Ultralytics skips images under
     10 px`.
3. **Test it.**
   - A unit test in the `tests` module of `src/lint.rs`: the helpers `dataset`,
     `ann`, `opts` and `rules` build an `Item`, run `lint` and list the rules
     found.
   - If the rule reads files, an end-to-end test in `tests/cli.rs`: `TempDir`
     writes labels (`write`) and images (`png`, `noise`), `json_lint` runs the
     binary, and `find(&report, "tiny-box")` returns the issue.
   - Test a correct case too. A rule that fires on good data is a bug, and
     usually the one users report first.
4. **Document it** in the rules table in `README.md` and under `Unreleased` in
   `CHANGELOG.md`.

Rule codes are a public interface (people use them in `--allow` and in JSON), so
do not rename existing ones.

## Git workflow

`main` is always releasable: every commit on it builds and passes CI, and its
history is linear, so `git bisect` works. GitHub enforces this. Changes reach
`main` only through pull requests whose CI is green, `main` cannot be
force-pushed, and release tags cannot be moved or deleted.

### Branches

Branch from an up-to-date `main`, one topic per branch:

| Prefix | For |
| --- | --- |
| `fix/` | bug fixes (`fix/coco-empty-segmentation`) |
| `feat/` | new rules, flags, formats or subcommands |
| `docs/` | documentation only |
| `ci/` | workflows and tooling |
| `release/` | version bumps (`release/0.1.3`, maintainers) |

To pick up new commits from `main`, rebase your branch on it instead of
merging it in:

```sh
git fetch upstream
git rebase upstream/main
git push --force-with-lease
```

### Commits

Each commit is one logical change that builds and passes `cargo test` on its
own.

```text
lint: flag boxes with zero area in COCO files

Why the change is needed and what users will see differently, wrapped
at 72 columns. Say how you checked it if the tests do not show it.

Closes #12
```

- The subject is `<area>: <summary>`: at most 72 characters, imperative
  ("flag", not "flags" or "flagged"), lowercase after the colon, no final
  period.
- The area is the part of labelint the change is about, usually a module:
  `lint`, `deep`, `io`, `rules`, `report`, `cli`, `stats`, `convert`, `split`,
  `fix`, `show`, `mcp`, `bench`, `docs`, `test`, `ci`, `deps`. Join two with a comma
  (`io, lint: ...`).
- The body explains why. Small, obvious changes can skip it.
- Release commits are `Release X.Y.Z: <highlight>`.
- While a pull request is open, fix review comments with new commits or
  `git commit --fixup`. They are squashed when it merges.

### Pull requests

- Keep each pull request to one change.
- Write the title like a commit subject (`<area>: <summary>`). A squash merge
  uses it as the commit subject.
- In the description, say what changes for users, why, and how you checked it,
  and link the issue (`Closes #N`).
- Add a line under `## [Unreleased]` in `CHANGELOG.md` for any change users will
  notice.
- Run `cargo fmt`, `cargo clippy --all-targets -- -D warnings` and `cargo test`
  before you push.

Maintainers merge with **rebase** when every commit is a clean, self-contained
step, and with **squash** otherwise, which keeps the pull request's author as
the commit author. Merge commits are turned off.

By submitting a contribution you agree that it is licensed under both the MIT
and the Apache-2.0 licenses, as described in the README.

### Releases (maintainers)

1. On a `release/X.Y.Z` branch, bump `version` in `Cargo.toml`, run
   `cargo build` to update `Cargo.lock`, and turn `## [Unreleased]` in
   `CHANGELOG.md` into `## [X.Y.Z] - YYYY-MM-DD` under a new, empty
   `## [Unreleased]`. Commit as `Release X.Y.Z: <highlight>`, open a pull
   request and merge it.
2. Tag the merged commit on `main` and push the tag. The release workflow
   builds the binaries:

   ```sh
   git switch main && git pull
   git tag -a vX.Y.Z -m "labelint X.Y.Z"
   git push origin vX.Y.Z
   ```

3. Publish the crate with `cargo publish --locked`.
4. The PyPI workflow builds wheels for the tag and publishes them to PyPI with
   trusted publishing. It publishes only when the repository variable
   `PYPI_PUBLISH` is `true`. When its run fails, fix the workflow on `main` and
   run it again for the same tag: `gh workflow run pypi.yml -f tag=vX.Y.Z`.
   One-time setup: on pypi.org, add a trusted publisher for the project
   `labelint` (owner `lehuuchinh`, repository `labelint-rust`, workflow
   `pypi.yml`, environment `pypi`). Then create the `pypi` environment in the
   repository settings and set the variable.

Versions follow [Semantic Versioning](https://semver.org/). While labelint is
0.x, a patch release only fixes bugs. Anything that adds or changes rules,
flags or output bumps the minor version. A published tag is never moved: a bad
release is fixed by the next one (and yanked with `cargo yank` if it does harm).

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
