//! A one-line progress on stderr for the slow phases of a run (#9).

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use crate::report::group_digits;

/// A one-line stderr progress for one phase, redrawn with `\r`:
/// `hashing images 41,000/120,000`. The line is padded to the width of the
/// completed one, so every redraw covers the last, and [`Progress::finish`]
/// blanks it, so it leaves nothing above the report. Nothing is written
/// unless the caller asks for it: the CLI does when stderr is a terminal, and
/// the library stays quiet.
pub(crate) struct Progress {
    label: &'static str,
    total: usize,
    done: AtomicUsize,
    draw: bool,
    /// Width of the completed line, the widest one.
    width: usize,
}

impl Progress {
    pub(crate) fn new(label: &'static str, total: usize, draw: bool) -> Self {
        Progress {
            label,
            total,
            done: AtomicUsize::new(0),
            draw,
            width: format!("{label} {}/{}", group_digits(total), group_digits(total)).len(),
        }
    }

    /// Counts one finished item. The first, the last and every 128th redraw
    /// the line, so a 100k-image dataset does not spend its time writing.
    /// Called after the work, so the line reaches the total only when the
    /// last item is done.
    pub(crate) fn step(&self) {
        let n = self.done.fetch_add(1, Ordering::Relaxed) + 1;
        if self.draw && (n == 1 || n == self.total || n.is_multiple_of(128)) {
            self.draw_at(n, &mut std::io::stderr().lock());
        }
    }

    /// Blanks the line: spaces over it and a `\r`, with no `\n`, so the
    /// progress disappears instead of pushing the report down.
    pub(crate) fn finish(&self) {
        if self.draw && self.done.load(Ordering::Relaxed) > 0 {
            let _ = write!(std::io::stderr(), "\r{}\r", " ".repeat(self.width));
        }
    }

    /// Draws `label done/total`, padded to the width of the completed line,
    /// so a redraw out of order still covers every earlier one.
    fn draw_at(&self, n: usize, out: &mut impl Write) {
        let line = format!(
            "{} {}/{}",
            self.label,
            group_digits(n),
            group_digits(self.total)
        );
        let _ = write!(out, "\r{line:<width$}", width = self.width);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn drawn(p: &Progress, n: usize) -> String {
        let mut out = Vec::new();
        p.draw_at(n, &mut out);
        String::from_utf8(out).unwrap()
    }

    #[test]
    fn the_line_is_padded_to_the_completed_one() {
        let p = Progress::new("hashing images", 3, true);
        assert_eq!(drawn(&p, 1), "\rhashing images 1/3");
        assert_eq!(drawn(&p, 3), "\rhashing images 3/3");
        // `896` drawn after `1,024` must cover it completely.
        let p = Progress::new("hashing images", 1200, true);
        assert_eq!(drawn(&p, 1), "\rhashing images 1/1,200    ");
        assert_eq!(drawn(&p, 896), "\rhashing images 896/1,200  ");
        assert_eq!(drawn(&p, 1200), "\rhashing images 1,200/1,200");
    }

    #[test]
    fn a_quiet_progress_still_counts() {
        let p = Progress::new("hashing images", 3, false);
        for _ in 0..3 {
            p.step();
        }
        p.finish();
        assert_eq!(p.done.load(Ordering::Relaxed), 3);
    }
}
