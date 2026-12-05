# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [0.1.0] - 2026-12-05

First release.

### Added

- `labelint lint` with 20 rules for YOLO, COCO and Pascal VOC datasets, text,
  JSON and GitHub Actions output, `--allow`, `--deny-warnings` and CI exit codes.
- `--deep` mode: decodes every image to find corrupt files, near-duplicate
  images and train/val leakage using 64-bit difference hashes.
- `labelint stats`: class balance, boxes per image, COCO size buckets, image sizes.
- `labelint convert`: YOLO, COCO and VOC to YOLO or COCO, with box clipping and
  optional image copying.
- `labelint split`: reproducible stratified train/val/test splits written as
  Ultralytics image lists.
- `labelint rules`: lists every rule.
