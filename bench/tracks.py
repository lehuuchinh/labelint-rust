"""Plant track mistakes in a copy of MOT ground truth and score labelint.

    python bench/tracks.py --labelint target/release/labelint \\
        --mot MOT17/train --out bench-work/mot17

The script copies the `seqinfo.ini` and `gt/` of every video (the frames are
not needed), lints the copy as it is, then plants mistakes of six kinds in
pedestrian tracks, each in a track of its own, and lints again:

- swap: from one frame on, two tracks that are both in the picture trade
  their ids, as when an annotator follows the wrong person;
- shift: one box of a track is moved by one to three times its size;
- size: one box gets 2.5 to 4 times larger or smaller;
- repeat: another box in the same frame is given the track's id;
- class: from one frame on, the track becomes a `static_person` (class 7);
- gap: one to three boxes in the middle of a track are left out.

A planted mistake counts as found when a track rule (`repeated-track-id`,
`track-class-change`, `track-jump`, `track-gap`) reports one of the lines it
changed, or for a gap one of the lines next to it. Any other track issue that
was not there before is a false alarm. Swaps are also counted by how far apart
the two people were, in box sizes: two people who walk side by side trade
places in a step that looks like walking.
"""

import argparse
import json
import math
import random
import shutil
import subprocess
from collections import defaultdict
from pathlib import Path

TRACK_RULES = {"repeated-track-id", "track-class-change", "track-jump", "track-gap"}
KINDS = ["swap", "shift", "size", "repeat", "class", "gap"]


def find_sequences(root):
    """Folders with gt/gt.txt at `root`, one or two levels down."""
    found = []
    for d in [root, *sorted(root.iterdir())]:
        if not d.is_dir():
            continue
        for s in [d, *sorted(p for p in d.iterdir() if p.is_dir())]:
            if (s / "gt" / "gt.txt").is_file() and s not in found:
                found.append(s)
    return found


def lint(labelint, path):
    out = subprocess.run(
        [labelint, "lint", str(path), "--output", "json"],
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if out.returncode not in (0, 1):
        raise SystemExit(f"labelint failed: {out.stderr}")
    return json.loads(out.stdout)["issues"]


def track_issues(issues, root):
    """(video, line) -> rule, for the track rules."""
    found = {}
    for i in issues:
        if i["rule"] in TRACK_RULES and "line" in i:
            video = Path(i["file"]).resolve().parent.parent.relative_to(root.resolve())
            found[(video.as_posix(), i["line"])] = i["rule"]
    return found


class Video:
    def __init__(self, name, path):
        self.name = name
        self.path = path
        self.rows = [line.split(",") for line in path.read_text().splitlines()]
        self.removed = set()
        self.lines = {}  # row index -> line number in the planted file
        self.tracks = defaultdict(list)  # id -> row indexes by frame
        self.frames = defaultdict(list)  # frame -> row indexes
        for i, r in enumerate(self.rows):
            if len(r) < 6:
                continue
            self.tracks[r[1]].append(i)
            self.frames[int(r[0])].append(i)
        for rows in self.tracks.values():
            rows.sort(key=lambda i: int(self.rows[i][0]))

    def box(self, i):
        x, y, w, h = (float(v) for v in self.rows[i][2:6])
        return x, y, w, h

    def size(self, i):
        _, _, w, h = self.box(i)
        return math.sqrt(max(w, 0) * max(h, 0))

    def frame(self, i):
        return int(self.rows[i][0])

    def pedestrian(self, track):
        """A long, unbroken track of a counted pedestrian."""
        rows = self.tracks[track]
        if len(rows) < 30:
            return False
        r = self.rows[rows[0]]
        if len(r) >= 8 and (r[6].strip() == "0" or r[7].strip() != "1"):
            return False
        frames = [self.frame(i) for i in rows]
        return frames[-1] - frames[0] == len(frames) - 1

    def at(self, track, frame):
        for i in self.tracks[track]:
            if self.frame(i) == frame:
                return i
        return None

    def write(self):
        kept = [i for i in range(len(self.rows)) if i not in self.removed]
        self.lines = {i: line for line, i in enumerate(kept, 1)}
        self.path.write_text("".join(",".join(self.rows[i]) + "\n" for i in kept))


def fmt(v):
    return str(round(v, 2))


def plant(videos, per_kind, rng):
    """Returns the planted mistakes: kind, video, changed lines, and for a
    swap the distance of the two people in sizes."""
    used = set()
    planted = []
    candidates = [
        (v, t) for v in videos for t in sorted(v.tracks, key=int) if v.pedestrian(t)
    ]
    rng.shuffle(candidates)
    want = {k: per_kind for k in KINDS}
    for v, t in candidates:
        if (v.name, t) in used:
            continue
        kind = next((k for k in KINDS if want[k] > 0), None)
        if kind is None:
            break
        rows = v.tracks[t]
        k = rng.randrange(10, len(rows) - 10)
        i = rows[k]
        f = v.frame(i)
        if kind == "swap":
            # Another pedestrian track in the picture from 5 frames before
            # to 10 after.
            others = [
                o
                for o in sorted(v.tracks, key=int)
                if o != t
                and (v.name, o) not in used
                and v.pedestrian(o)
                and all(v.at(o, g) is not None for g in range(f - 5, f + 11))
            ]
            if not others:
                continue
            o = rng.choice(others)
            j = v.at(o, f)
            (ax, ay, aw, ah), (bx, by, bw, bh) = v.box(i), v.box(j)
            d = math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2)
            dist = d / ((v.size(i) + v.size(j)) / 2)
            for r in v.tracks[t] + v.tracks[o]:
                if v.frame(r) >= f:
                    v.rows[r][1] = o if v.rows[r][1] == t else t
            used.add((v.name, o))
            planted.append(("swap", v.name, {i, j}, dist))
        elif kind == "shift":
            x, y, w, h = v.box(i)
            a = rng.uniform(0, 2 * math.pi)
            d = rng.uniform(1, 3) * v.size(i)
            v.rows[i][2:4] = [fmt(x + d * math.cos(a)), fmt(y + d * math.sin(a))]
            planted.append(("shift", v.name, {i, rows[k + 1]}, None))
        elif kind == "size":
            x, y, w, h = v.box(i)
            s = rng.uniform(2.5, 4)
            s = s if rng.random() < 0.5 else 1 / s
            v.rows[i][4:6] = [fmt(w * s), fmt(h * s)]
            planted.append(("size", v.name, {i, rows[k + 1]}, None))
        elif kind == "repeat":
            others = [j for j in v.frames[f] if j != i and v.rows[j][1] != t]
            others = [j for j in others if (v.name, v.rows[j][1]) not in used]
            if not others:
                continue
            j = rng.choice(others)
            used.add((v.name, v.rows[j][1]))
            # The other track loses a box here, so its next one comes after a gap.
            robbed = v.tracks[v.rows[j][1]]
            after_gap = robbed[robbed.index(j) + 1 :][:1]
            v.rows[j][1] = t
            planted.append(("repeat", v.name, {i, j, *after_gap}, None))
        elif kind == "class":
            for r in rows[k:]:
                v.rows[r][7] = "7"
            planted.append(("class", v.name, {i}, None))
        elif kind == "gap":
            n = rng.randint(1, 3)
            v.removed.update(rows[k : k + n])
            planted.append(("gap", v.name, {rows[k - 1], rows[k + n]}, None))
        used.add((v.name, t))
        want[kind] -= 1
    return planted


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labelint", required=True)
    ap.add_argument("--mot", required=True, type=Path, help="a MOT folder of videos")
    ap.add_argument("--out", required=True, type=Path, help="work directory")
    ap.add_argument("--per-kind", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    base = args.out / "base"
    if args.out.exists():
        shutil.rmtree(args.out)
    sequences = find_sequences(args.mot)
    for s in sequences:
        dst = base / s.name
        dst.mkdir(parents=True)
        if (s / "seqinfo.ini").is_file():
            shutil.copy(s / "seqinfo.ini", dst)
        shutil.copytree(s / "gt", dst / "gt")
    before = track_issues(lint(args.labelint, base), base)

    copy = args.out / "planted"
    shutil.copytree(base, copy)
    videos = [Video(s.name, copy / s.name / "gt" / "gt.txt") for s in sequences]
    planted = plant(videos, args.per_kind, random.Random(args.seed))
    for v in videos:
        v.write()
    after = track_issues(lint(args.labelint, copy), copy)
    lines = {v.name: v.lines for v in videos}
    known = {(video, lines[video].get(line - 1)) for video, line in before}

    claimed = set()
    found = defaultdict(int)
    count = defaultdict(int)
    swaps = defaultdict(lambda: [0, 0])
    for kind, video, rows, dist in planted:
        hits = [(video, lines[video][r]) for r in rows]
        hits = [h for h in hits if h in after]
        claimed.update(hits)
        count[kind] += 1
        found[kind] += bool(hits)
        if kind == "swap":
            bucket = "under 1" if dist < 1 else "1 to 2" if dist < 2 else "2 or more"
            swaps[bucket][0] += 1
            swaps[bucket][1] += bool(hits)
    false = [k for k in after if k not in claimed and k not in known]

    print(f"{len(sequences)} videos, track issues before planting: {len(before)}")
    print("| Planted mistake | Found |")
    print("| --- | ---: |")
    for kind in KINDS:
        print(f"| {kind} | {found[kind]}/{count[kind]} |")
    for bucket in ["under 1", "1 to 2", "2 or more"]:
        n, f = swaps[bucket]
        if n:
            print(f"| swap, people {bucket} sizes apart | {f}/{n} |")
    print(f"false alarms: {len(false)}")
    for video, line in sorted(false)[:20]:
        print(f"  {video} line {line}: {after[(video, line)]}")


if __name__ == "__main__":
    main()
