//! Small file-system helpers.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Directory depth at which walking stops, as a guard against symlink loops.
const MAX_DEPTH: usize = 64;

/// Returns every file below `dir` (following symlinks), sorted by path so that
/// results are the same on every platform. Unreadable entries are skipped.
pub fn walk_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    walk(dir, 0, &mut files);
    files.sort();
    files
}

fn walk(dir: &Path, depth: usize, files: &mut Vec<PathBuf>) {
    if depth > MAX_DEPTH {
        return;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(kind) = entry.file_type() else {
            continue;
        };
        // `file_type` is free on most platforms but does not follow symlinks.
        let (is_dir, is_file) = if kind.is_symlink() {
            match fs::metadata(&path) {
                Ok(meta) => (meta.is_dir(), meta.is_file()),
                Err(_) => continue,
            }
        } else {
            (kind.is_dir(), kind.is_file())
        };
        if is_dir {
            walk(&path, depth + 1, files);
        } else if is_file {
            files.push(path);
        }
    }
}

/// User cache directory for labelint, outside any dataset folder.
pub fn cache_dir() -> Option<PathBuf> {
    let var = |name: &str| std::env::var_os(name).filter(|v| !v.is_empty());
    let base = var("XDG_CACHE_HOME").map(PathBuf::from).or_else(|| {
        #[cfg(windows)]
        if let Some(dir) = var("LOCALAPPDATA") {
            return Some(PathBuf::from(dir));
        }
        std::env::home_dir().map(|h| h.join(".cache"))
    })?;
    Some(base.join("labelint"))
}

/// Writes `bytes` to `path` via a sibling temporary file and rename, so a
/// crash or concurrent reader never sees a half-written file.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("cache");
    let tmp = path.with_file_name(format!(".{name}.tmp.{}", std::process::id()));
    if let Err(err) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walks_nested_directories_in_order() {
        let root = std::env::temp_dir().join(format!("labelint-walk-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("b/c")).unwrap();
        fs::create_dir_all(root.join("a")).unwrap();
        for f in ["b/c/2.txt", "a/1.txt", "0.txt"] {
            fs::write(root.join(f), "").unwrap();
        }
        let found: Vec<PathBuf> = walk_files(&root)
            .into_iter()
            .map(|p| p.strip_prefix(&root).unwrap().to_path_buf())
            .collect();
        assert_eq!(
            found,
            vec![
                PathBuf::from("0.txt"),
                PathBuf::from("a/1.txt"),
                PathBuf::from("b/c/2.txt")
            ]
        );
        fs::remove_dir_all(&root).unwrap();
    }
}
