//! Parser for Linux `/proc/<pid>/maps` virtual memory regions.

use anyhow::{Context, Result};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MemoryRegion {
    pub start_vaddr: u64,
    pub end_vaddr: u64,
    pub perms: String,
    pub file_offset: u64,
    pub pathname: Option<PathBuf>,
}

impl MemoryRegion {
    pub fn is_executable(&self) -> bool {
        self.perms.as_bytes().get(2) == Some(&b'x')
    }
}

#[derive(Debug, Clone, Default)]
pub struct ProcMaps {
    regions: Vec<MemoryRegion>,
}

impl ProcMaps {
    pub fn from_pid(pid: u32) -> Result<Self> {
        let path = format!("/proc/{pid}/maps");
        let text = fs::read_to_string(&path)
            .with_context(|| format!("Failed to read memory map {path}"))?;
        Ok(Self::parse_str(&text))
    }

    pub fn parse_str(content: &str) -> Self {
        let mut regions = Vec::new();
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Format: `00401000-00402000 r-xp 00001000 08:01 123456   /path/to/bin`
            let mut parts = line.split_whitespace();
            let Some(range_str) = parts.next() else {
                continue;
            };
            let Some(perms) = parts.next() else {
                continue;
            };
            let Some(offset_str) = parts.next() else {
                continue;
            };
            let _dev = parts.next();
            let _inode = parts.next();
            // Remaining tokens (may contain spaces) form pathname
            let rest: Vec<&str> = parts.collect();
            let pathname = if rest.is_empty() {
                None
            } else {
                let joined = rest.join(" ");
                let cleaned = joined.strip_suffix(" (deleted)").unwrap_or(&joined);
                if cleaned.starts_with('/') {
                    Some(PathBuf::from(cleaned))
                } else {
                    None
                }
            };

            let Some((start_hex, end_hex)) = range_str.split_once('-') else {
                continue;
            };
            let (Ok(start_vaddr), Ok(end_vaddr), Ok(file_offset)) = (
                u64::from_str_radix(start_hex, 16),
                u64::from_str_radix(end_hex, 16),
                u64::from_str_radix(offset_str, 16),
            ) else {
                continue;
            };

            regions.push(MemoryRegion {
                start_vaddr,
                end_vaddr,
                perms: perms.to_string(),
                file_offset,
                pathname,
            });
        }
        regions.sort_by_key(|r| r.start_vaddr);
        Self { regions }
    }

    pub fn find_region(&self, vaddr: u64) -> Option<&MemoryRegion> {
        let idx = self.regions.partition_point(|r| r.end_vaddr <= vaddr);
        let reg = self.regions.get(idx)?;
        if vaddr >= reg.start_vaddr && vaddr < reg.end_vaddr {
            Some(reg)
        } else {
            None
        }
    }

    pub fn regions(&self) -> &[MemoryRegion] {
        &self.regions
    }

    /// Resolves `/proc/<pid>/root` prefix if needed; on bare-metal HPC compute nodes,
    /// direct `region.pathname` is valid.
    pub fn module_path_for(&self, vaddr: u64) -> Option<(&MemoryRegion, &Path)> {
        let reg = self.find_region(vaddr)?;
        let p = reg.pathname.as_deref()?;
        Some((reg, p))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_proc_maps_and_locates_aslr_regions() {
        let sample = "\
00400000-00401000 r--p 00000000 00:2a 9912 /home/user/app/bin/deadlock_p2p
00401000-00402000 r-xp 00001000 00:2a 9912 /home/user/app/bin/deadlock_p2p
7f8a12058000-7f8a12160000 r-xp 00058000 fd:00 4421 /usr/lib/openmpi/lib/libmpi.so.40.40.7
7ffde1200000-7ffde1221000 rw-p 00000000 00:00 0 [stack]
";
        let maps = ProcMaps::parse_str(sample);
        assert_eq!(maps.regions().len(), 4);
        let (reg, path) = maps.module_path_for(0x7f8a12089abc).unwrap();
        assert!(reg.is_executable());
        assert_eq!(reg.file_offset, 0x58000);
        assert!(path.to_string_lossy().ends_with("libmpi.so.40.40.7"));
        assert!(maps.module_path_for(0x7ffde1200100).is_none());
    }
}
