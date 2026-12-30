//! Finds the model files, either appended to this executable or in a folder.
//!
//! Packed layout: `[executable][graph][weights][vocab][footer]`. The footer is the last
//! 48 bytes: start offset, three lengths, CRC-32 of the three files, version and magic.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::ops::{Deref, Range};
use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;

const MAGIC: &[u8; 8] = b"MINIT2I\0";
const VERSION: u32 = 1;
const FOOTER: usize = 48;
const FILES: [&str; 3] = ["minit2i.onnx", "minit2i.onnx.data", "vocab.json"];

/// A read-only, cheaply cloned part of a memory-mapped file.
#[derive(Clone)]
pub struct Blob {
    map: Arc<Mmap>,
    range: Range<usize>,
}

impl Deref for Blob {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.map[self.range.clone()]
    }
}

pub struct ModelFiles {
    pub graph: Blob,
    pub weights: Blob,
    pub vocab: Blob,
}

struct Footer {
    start: u64,
    lengths: [u64; 3],
    crc: u32,
}

impl Footer {
    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(FOOTER);
        out.extend(self.start.to_le_bytes());
        for len in self.lengths {
            out.extend(len.to_le_bytes());
        }
        out.extend(self.crc.to_le_bytes());
        out.extend(VERSION.to_le_bytes());
        out.extend(MAGIC);
        out
    }

    /// Returns `None` when the file carries no model.
    fn read(file: &mut File) -> Result<Option<Self>> {
        let size = file.metadata()?.len();
        if size < FOOTER as u64 {
            return Ok(None);
        }
        file.seek(SeekFrom::Start(size - FOOTER as u64))?;
        let mut raw = [0u8; FOOTER];
        file.read_exact(&mut raw)?;
        if &raw[40..] != MAGIC {
            return Ok(None);
        }
        let u64_at = |i: usize| u64::from_le_bytes(raw[i..i + 8].try_into().unwrap());
        let u32_at = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
        ensure!(
            u32_at(36) == VERSION,
            "the embedded model uses an unknown format version"
        );
        let footer = Footer {
            start: u64_at(0),
            lengths: [u64_at(8), u64_at(16), u64_at(24)],
            crc: u32_at(32),
        };
        let end = footer
            .lengths
            .iter()
            .try_fold(footer.start, |a, &l| a.checked_add(l));
        ensure!(
            end == Some(size - FOOTER as u64),
            "the embedded model is damaged (its size is wrong); copy or pack the executable again"
        );
        Ok(Some(footer))
    }
}

fn map(path: &Path) -> Result<Arc<Mmap>> {
    let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    // SAFETY: the mapping is read-only; the files are not expected to change while in use.
    Ok(Arc::new(
        unsafe { Mmap::map(&file) }.with_context(|| format!("mapping {}", path.display()))?,
    ))
}

/// Reads the model appended to `exe`, if there is one.
pub fn embedded(exe: &Path) -> Result<Option<ModelFiles>> {
    let mut file = File::open(exe).with_context(|| format!("cannot open {}", exe.display()))?;
    let Some(footer) = Footer::read(&mut file)? else {
        return Ok(None);
    };
    let map = map(exe)?;
    let mut at = footer.start as usize;
    let [graph, weights, vocab] = footer.lengths.map(|len| {
        let range = at..at + len as usize;
        at = range.end;
        Blob {
            map: map.clone(),
            range,
        }
    });
    ensure!(
        crc32fast::hash(&map[footer.start as usize..at]) == footer.crc,
        "the embedded model is damaged (checksum mismatch); copy or pack the executable again"
    );
    Ok(Some(ModelFiles {
        graph,
        weights,
        vocab,
    }))
}

pub fn from_dir(dir: &Path) -> Result<ModelFiles> {
    let missing: Vec<_> = FILES
        .iter()
        .filter(|f| !dir.join(f).is_file())
        .copied()
        .collect();
    if !missing.is_empty() {
        bail!(
            "no complete model in {} (missing {}); run the fetch-model script in the scripts folder to download it",
            dir.display(),
            missing.join(", ")
        );
    }
    let load = |name: &str| -> Result<Blob> {
        let map = map(&dir.join(name))?;
        let range = 0..map.len();
        Ok(Blob { map, range })
    };
    Ok(ModelFiles {
        graph: load(FILES[0])?,
        weights: load(FILES[1])?,
        vocab: load(FILES[2])?,
    })
}

/// Writes a copy of `exe` with the model from `files` appended.
pub fn write(exe: &Path, files: &ModelFiles, out: &Path) -> Result<()> {
    let mut source = File::open(exe)?;
    // Packing from an already packed executable replaces its model.
    let start = match Footer::read(&mut source)? {
        Some(footer) => footer.start,
        None => source.metadata()?.len(),
    };
    source.seek(SeekFrom::Start(0))?;
    let mut target =
        File::create(out).with_context(|| format!("cannot write {}", out.display()))?;
    std::io::copy(&mut source.take(start), &mut target)?;
    let parts = [&files.graph, &files.weights, &files.vocab];
    let mut crc = crc32fast::Hasher::new();
    for part in parts {
        crc.update(part);
        target.write_all(part)?;
    }
    let footer = Footer {
        start,
        lengths: parts.map(|p| p.len() as u64),
        crc: crc.finalize(),
    };
    target.write_all(&footer.to_bytes())?;
    target.sync_all()?;
    // Keeps the copy executable on Linux.
    std::fs::set_permissions(out, std::fs::metadata(exe)?.permissions())?;
    Ok(())
}
