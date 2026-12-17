//! NVMe Cold Page Store for 1M-context Qwen4 Paged Q4 QSA KV caching
//! (`specs/qwen4-1m-paged-qsa-kv-design.md`, Phase 3).
//!
//! Stores evicted `40 KiB` (10 × 4 KiB sector aligned) Group-32 Q4 KV pages in a private (`0600`)
//! session spill file with:
//! - Lock-free positional `pread`/`pwrite` (`std::os::unix::fs::FileExt` on Unix) inside the
//!   synchronous GPU forward loop — zero `unsafe`, zero per-page heap allocations on read.
//! - Refcounted Copy-on-Write (`CoW`) snapshot sharing via [`NvmeColdStore::fork_cow`] so
//!   `/v1/state/fork` duplicates only lightweight metadata (~64 KiB) with zero disk copies.
//! - Guaranteed temp-file cleanup when the last handle drops (`Drop` on `ColdStoreBacking`).
//! - Hard disk-space cap (`max_file_bytes`) and spill-directory path validation.
#![forbid(unsafe_code)]
// Synchronous GPU decode/prefill steps perform positional `pread`/`pwrite` directly on the spill
// file outside Tokio tasks; `std::fs` is isolated strictly to this module.
#![allow(clippy::disallowed_types, clippy::disallowed_methods)]

#[cfg(not(unix))]
use std::io::{Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::{
    fs::{self, File, OpenOptions},
    path::{Component, Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicU64, Ordering},
    },
    time::{SystemTime, UNIX_EPOCH},
};

use crate::error::{EngineError, Result};

/// Default maximum spill file size (`16 GiB`, comfortably covering 1M tokens across 10 QSA layers
/// + CoW forks while bounding runaway disk usage).
pub const DEFAULT_MAX_SPILL_BYTES: u64 = 16_u64 * 1024 * 1024 * 1024;

static SPILL_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct ColdStoreBacking {
    path: PathBuf,
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    page_bytes: usize,
    max_slots: u64,
    next_slot: AtomicU64,
}

impl ColdStoreBacking {
    fn alloc_slot(&self) -> Result<u64> {
        let slot = self.next_slot.fetch_add(1, Ordering::Relaxed);
        if slot >= self.max_slots {
            return Err(EngineError::InvalidInput(format!(
                "NVMe cold KV store reached max capacity ({} slots × {} B)",
                self.max_slots, self.page_bytes
            )));
        }
        Ok(slot)
    }

    fn slot_offset(&self, slot: u64) -> Result<u64> {
        slot.checked_mul(self.page_bytes as u64).ok_or_else(|| {
            EngineError::InvalidInput("NVMe cold KV store file offset overflow".to_owned())
        })
    }

    fn write_slot(&self, slot: u64, data: &[u8]) -> Result<()> {
        if data.len() != self.page_bytes {
            return Err(EngineError::InvalidInput(format!(
                "cold store page write size mismatch: got {}, expected {}",
                data.len(),
                self.page_bytes
            )));
        }
        let off = self.slot_offset(slot)?;
        #[cfg(unix)]
        {
            self.file.write_all_at(data, off).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "NVMe cold store write_all_at(off={off}) failed: {e}"
                ))
            })?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = self.file.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store mutex poisoned".to_owned())
            })?;
            guard
                .seek(SeekFrom::Start(off))
                .and_then(|_| guard.write_all(data))
                .map_err(|e| {
                    EngineError::InvalidInput(format!("NVMe cold store write failed: {e}"))
                })?;
        }
        Ok(())
    }

    fn read_slot(&self, slot: u64, dst: &mut [u8]) -> Result<()> {
        if dst.len() != self.page_bytes {
            return Err(EngineError::InvalidInput(format!(
                "cold store page read size mismatch: got {}, expected {}",
                dst.len(),
                self.page_bytes
            )));
        }
        let off = self.slot_offset(slot)?;
        #[cfg(unix)]
        {
            self.file.read_exact_at(dst, off).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "NVMe cold store read_exact_at(off={off}) failed: {e}"
                ))
            })?;
        }
        #[cfg(not(unix))]
        {
            let mut guard = self.file.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store mutex poisoned".to_owned())
            })?;
            guard
                .seek(SeekFrom::Start(off))
                .and_then(|_| guard.read_exact(dst))
                .map_err(|e| {
                    EngineError::InvalidInput(format!("NVMe cold store read failed: {e}"))
                })?;
        }
        Ok(())
    }
}

impl Drop for ColdStoreBacking {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct ColdSlot {
    file_slot: u64,
    /// When `true`, this slot is shared with a CoW fork and must be copied to a fresh slot on
    /// write.
    shared: bool,
}

/// Per-layer Copy-on-Write NVMe cold page store handle.
///
/// Multiple [`NvmeColdStore`] handles (across QSA layers of one session, or across forked
/// `/v1/state/fork` snapshots) share ONE backing temp file via `Arc<ColdStoreBacking>`. The temp
/// file is unlinked automatically when the final handle drops.
#[derive(Debug)]
pub struct NvmeColdStore {
    backing: Arc<ColdStoreBacking>,
    /// Logical page -> backing file slot map (`None` if never spilled). Wrapped in an uncontended
    /// `Mutex` so [`Self::fork_cow`] can mark slots shared through `&self` (e.g., `clone_on_gpu`).
    slots: Mutex<Vec<Option<ColdSlot>>>,
}

/// Validates a caller-supplied spill directory path against NUL bytes and parent traversal (`..`).
fn validate_spill_dir(dir: &Path) -> Result<()> {
    let raw = dir.to_string_lossy();
    if raw.is_empty() || raw.contains('\0') {
        return Err(EngineError::InvalidConfig(
            "NVMe spill directory must be non-empty and contain no NUL bytes".to_owned(),
        ));
    }
    for comp in dir.components() {
        if matches!(comp, Component::ParentDir) {
            return Err(EngineError::InvalidConfig(format!(
                "NVMe spill directory must not contain '..': {}",
                dir.display()
            )));
        }
    }
    Ok(())
}

/// Returns the default temporary spill directory (`std::env::temp_dir().join("tensa-qwen4-kv")`).
#[must_use]
pub fn default_spill_dir() -> PathBuf {
    std::env::temp_dir().join("tensa-qwen4-kv")
}

impl NvmeColdStore {
    /// Creates a new session backing spill file under `spill_dir` and returns `num_layers`
    /// independent per-layer [`NvmeColdStore`] handles sharing that backing file.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidConfig`] on invalid directory/sizes or IO failure.
    pub fn create_session_stores(
        spill_dir: &Path,
        page_bytes: usize,
        num_logical_pages: u32,
        num_layers: usize,
        max_file_bytes: u64,
    ) -> Result<Vec<Self>> {
        validate_spill_dir(spill_dir)?;
        if page_bytes == 0 || !page_bytes.is_multiple_of(4096) {
            return Err(EngineError::InvalidConfig(format!(
                "NVMe cold store page_bytes ({page_bytes}) must be a positive multiple of 4096"
            )));
        }
        let max_slots = max_file_bytes / (page_bytes as u64);
        if max_slots == 0 {
            return Err(EngineError::InvalidConfig(
                "NVMe cold store max_file_bytes too small for a single page".to_owned(),
            ));
        }

        fs::create_dir_all(spill_dir).map_err(|e| {
            EngineError::InvalidConfig(format!(
                "failed to create NVMe spill dir {}: {e}",
                spill_dir.display()
            ))
        })?;
        let canonical_dir = fs::canonicalize(spill_dir).map_err(|e| {
            EngineError::InvalidConfig(format!(
                "failed to canonicalize NVMe spill dir {}: {e}",
                spill_dir.display()
            ))
        })?;

        let pid = std::process::id();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);

        let mut created: Option<(PathBuf, File)> = None;
        for _ in 0..16 {
            let seq = SPILL_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
            let filename = format!("tensa-qwen4-kv-{pid}-{nanos:x}-{seq}.spill");
            let candidate = canonical_dir.join(filename);
            let mut opts = OpenOptions::new();
            opts.read(true).write(true).create_new(true);
            #[cfg(unix)]
            {
                opts.mode(0o600);
            }
            match opts.open(&candidate) {
                Ok(f) => {
                    created = Some((candidate, f));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => {
                    return Err(EngineError::InvalidConfig(format!(
                        "failed to create NVMe spill file {}: {e}",
                        candidate.display()
                    )));
                }
            }
        }
        let Some((path, file)) = created else {
            return Err(EngineError::InvalidConfig(
                "exhausted attempts to create unique NVMe spill file".to_owned(),
            ));
        };

        let backing = Arc::new(ColdStoreBacking {
            path,
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            page_bytes,
            max_slots,
            next_slot: AtomicU64::new(0),
        });

        let cap = num_logical_pages as usize;
        Ok((0..num_layers)
            .map(|_| Self {
                backing: Arc::clone(&backing),
                slots: Mutex::new(vec![None; cap]),
            })
            .collect())
    }

    /// Creates a single-layer [`NvmeColdStore`] backed by its own spill file (convenience for
    /// tests and single-layer MTP caches).
    ///
    /// # Errors
    ///
    /// Propagates directory validation or file creation errors.
    pub fn create_single(
        spill_dir: &Path,
        page_bytes: usize,
        num_logical_pages: u32,
        max_file_bytes: u64,
    ) -> Result<Self> {
        let mut stores = Self::create_session_stores(
            spill_dir,
            page_bytes,
            num_logical_pages,
            1,
            max_file_bytes,
        )?;
        stores.pop().ok_or_else(|| {
            EngineError::InvalidConfig("failed to create single NVMe cold store".to_owned())
        })
    }

    /// Path of the underlying spill file (for diagnostics and cleanup tests).
    #[must_use]
    pub fn spill_path(&self) -> &Path {
        &self.backing.path
    }

    /// Exact byte size per cold page (`40,960` for Qwen4 Group-32 Q4).
    #[must_use]
    pub fn page_bytes(&self) -> usize {
        self.backing.page_bytes
    }

    /// Number of cold file slots currently allocated across all handles sharing this backing file.
    #[must_use]
    pub fn allocated_slots(&self) -> u64 {
        self.backing.next_slot.load(Ordering::Relaxed)
    }

    /// Returns `true` if `logical_page` has been persisted to the cold store.
    #[must_use]
    pub fn contains(&self, logical_page: u32) -> bool {
        self.slots
            .lock()
            .ok()
            .and_then(|g| g.get(logical_page as usize).copied())
            .flatten()
            .is_some()
    }

    /// Grows the logical page table if `max_ctx` expands.
    pub fn grow_logical_pages(&mut self, new_num_logical_pages: u32) {
        if let Ok(mut guard) = self.slots.lock() {
            let target = new_num_logical_pages as usize;
            if target > guard.len() {
                guard.resize(target, None);
            }
        }
    }

    /// Resets all logical page mappings for cache reuse (existing file slots become unreferenced;
    /// when `reset` is called on an unshared session, slots are reclaimed only if refcount == 1).
    pub fn reset(&mut self) {
        if let Ok(mut guard) = self.slots.lock() {
            guard.fill(None);
        }
        if Arc::strong_count(&self.backing) == 1 {
            self.backing.next_slot.store(0, Ordering::Relaxed);
        }
    }

    /// Creates a zero-copy Copy-on-Write (`CoW`) fork of this cold store handle.
    ///
    /// Both `self` and the returned child mark all existing cold slots as `shared = true`, so any
    /// subsequent write to a shared logical page in either handle allocates a fresh backing slot
    /// without mutating the other handle's view.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if the internal slot-table lock is poisoned.
    pub fn fork_cow(&self) -> Result<Self> {
        let mut guard = self.slots.lock().map_err(|_| {
            EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
        })?;
        for slot in guard.iter_mut() {
            if let Some(s) = slot.as_mut() {
                s.shared = true;
            }
        }
        Ok(Self {
            backing: Arc::clone(&self.backing),
            slots: Mutex::new(guard.clone()),
        })
    }

    /// Persists `data` (exact length `page_bytes`) for `logical_page`, honoring Copy-on-Write
    /// semantics if the existing slot is shared with a fork.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] on size mismatch, capacity exhaustion, or IO error.
    pub fn write_page(&mut self, logical_page: u32, data: &[u8]) -> Result<()> {
        let lp = logical_page as usize;
        let file_slot = {
            let mut guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            if lp >= guard.len() {
                guard.resize(lp + 1, None);
            }
            match guard[lp] {
                Some(existing) if !existing.shared => existing.file_slot,
                _ => {
                    let fresh = self.backing.alloc_slot()?;
                    guard[lp] = Some(ColdSlot {
                        file_slot: fresh,
                        shared: false,
                    });
                    fresh
                }
            }
        };
        self.backing.write_slot(file_slot, data)
    }

    /// Loads `logical_page` into `dst` (exact length `page_bytes`).
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::InvalidInput`] if the page was never written, size mismatches, or
    /// IO fails.
    pub fn read_page(&self, logical_page: u32, dst: &mut [u8]) -> Result<()> {
        let file_slot = {
            let guard = self.slots.lock().map_err(|_| {
                EngineError::InvalidInput("NVMe cold store slot mutex poisoned".to_owned())
            })?;
            let Some(Some(slot)) = guard.get(logical_page as usize) else {
                return Err(EngineError::InvalidInput(format!(
                    "NVMe cold store page fault for unwritten logical page {logical_page}"
                )));
            };
            slot.file_slot
        };
        self.backing.read_slot(file_slot, dst)
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MAX_SPILL_BYTES, NvmeColdStore, default_spill_dir};

    #[test]
    fn test_should_roundtrip_pages_isolate_cow_forks_and_cleanup_on_drop() {
        let dir = default_spill_dir();
        let page_bytes = 40_960;
        let mut parent =
            NvmeColdStore::create_single(&dir, page_bytes, 16, DEFAULT_MAX_SPILL_BYTES)
                .expect("create cold store");
        let spill_path = parent.spill_path().to_path_buf();
        assert!(spill_path.exists());

        let page0: Vec<u8> = (0..page_bytes)
            .map(|i| (i.wrapping_mul(31) & 0xFF) as u8)
            .collect();
        let page3: Vec<u8> = (0..page_bytes)
            .map(|i| (i.wrapping_mul(17) & 0xFF) as u8)
            .collect();
        parent.write_page(0, &page0).expect("write page 0");
        parent.write_page(3, &page3).expect("write page 3");

        let mut buf = vec![0_u8; page_bytes];
        parent.read_page(0, &mut buf).expect("read page 0");
        assert_eq!(buf, page0);
        parent.read_page(3, &mut buf).expect("read page 3");
        assert_eq!(buf, page3);

        // CoW fork: zero disk copies, both see identical pages.
        let mut child = parent.fork_cow().expect("cow fork");
        child.read_page(0, &mut buf).expect("child read page 0");
        assert_eq!(buf, page0);

        // Mutating page 0 in child allocates a fresh CoW slot without touching parent's page 0!
        let child_page0 = vec![0xA5_u8; page_bytes];
        child.write_page(0, &child_page0).expect("child cow write");
        assert_eq!(child.allocated_slots(), 3);

        parent.read_page(0, &mut buf).expect("parent still intact");
        assert_eq!(buf, page0);
        child.read_page(0, &mut buf).expect("child sees updated");
        assert_eq!(buf, child_page0);

        // Dropping parent keeps file alive while child lives.
        drop(parent);
        assert!(spill_path.exists());
        child
            .read_page(3, &mut buf)
            .expect("child reads page 3 after parent drop");
        assert_eq!(buf, page3);

        // Dropping final handle deletes temp spill file cleanly!
        drop(child);
        assert!(!spill_path.exists());
    }

    #[test]
    fn test_should_enforce_max_file_bytes_and_reject_traversal() {
        let bad = std::path::Path::new("/tmp/../etc");
        assert!(NvmeColdStore::create_single(bad, 40_960, 4, DEFAULT_MAX_SPILL_BYTES).is_err());

        let dir = default_spill_dir();
        let mut store =
            NvmeColdStore::create_single(&dir, 40_960, 4, 40_960 * 2).expect("2-page cap store");
        let page = vec![1_u8; 40_960];
        store.write_page(0, &page).expect("slot 0");
        store.write_page(1, &page).expect("slot 1");
        assert!(store.write_page(2, &page).is_err());
    }
}
