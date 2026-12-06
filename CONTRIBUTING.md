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

CI runs the tests on Linux, macOS and Windows, formatting and clippy on Linux,
and a build with the minimum supported Rust version.

### Layout

| Path | Contents |
| --- | --- |
| `src/model.rs` | The format-independent dataset model (`Dataset`, `Item`, `Annotation`). |
| `src/io/` | Loaders: `yolo.rs`, `coco.rs`, `voc.rs`, and format detection in `mod.rs`. |
| `src/rules.rs` | The list of rules, their severities and summaries. |
| `src/lint.rs` | The checks. |
| `src/phash.rs` | Perceptual hashing for duplicate and leakage detection. |
| `src/predict.rs` | `lint --predictions`: reading a model's predictions and comparing them with the labels. |
| `src/stats.rs`, `src/convert.rs`, `src/split.rs` | The other subcommands. |
| `src/report.rs` | Text, JSON and GitHub Actions output. |
| `src/html.rs`, `src/report.html` | The HTML report: the data is built in Rust and drawn by the page's script. |
| `tests/cli.rs` | End-to-end tests that build small datasets and run the binary. |
| `action.yml` | The GitHub Action. `.github/workflows/test-action.yml` runs it on the datasets in `tests/fixtures/`. |
| `.pre-commit-hooks.yaml` | The hooks for pre-commit. |

### Adding a rule

1. Add a variant to `Rule` in `src/rules.rs`, with its code, severity and summary
   (the `codes_match_serde_names` test checks the code).
2. Emit it from a loader (problems found while parsing) or from `src/lint.rs`.
3. Add a unit test, and an end-to-end case in `tests/cli.rs` if it depends on files.
4. Add it to the rules table in `README.md` and to `CHANGELOG.md`.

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
  `docs`, `test`, `ci`, `deps`. Join two with a comma (`io, lint: ...`).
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
   `PYPI_PUBLISH` is `true`. One-time setup: on pypi.org, add a trusted
   publisher for the project `labelint` (owner `lehuuchinh`, repository
   `labelint-rust`, workflow `pypi.yml`, environment `pypi`). Then create the
   `pypi` environment in the repository settings and set the variable.

Versions follow [Semantic Versioning](https://semver.org/). While labelint is
0.x, a patch release only fixes bugs. Anything that adds or changes rules,
flags or output bumps the minor version. A published tag is never moved: a bad
release is fixed by the next one (and yanked with `cargo yank` if it does harm).

Everyone taking part is expected to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
