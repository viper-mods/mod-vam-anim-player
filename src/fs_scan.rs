//! Zero-IAT-import Windows filesystem discovery & atomic I/O for scanning
//! `<game>\mods\vam_anims\` and `%LOCALAPPDATA%\VIper\vam_anims\`.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ScannedFile {
    /// Full filesystem path (`C:\...\foo.var`).
    pub path: String,
    /// File name without directory (`foo.var`).
    pub file_name: String,
    /// Display stem (`foo`).
    pub stem: String,
    /// Lowercase extension (`"var"`, `"json"`, or `"vama"`).
    pub ext: String,
    pub size: u64,
    pub modified: u64,
}

/// Splits a filename into `(stem, lowercase_ext)`.
pub fn split_stem_ext(name: &str) -> (&str, String) {
    if let Some(dot) = name.rfind('.') {
        let stem = &name[..dot];
        let ext = name[dot + 1..].to_ascii_lowercase();
        (stem, ext)
    } else {
        (name, String::new())
    }
}

/// Computes the sibling `.vama` binary cache path for a `.var` or `.json` file.
pub fn cache_path_for(source_path: &str) -> String {
    let clean = source_path.replace('/', "\\");
    if let Some(dot) = clean.rfind('.') {
        format!("{}.vama", &clean[..dot])
    } else {
        format!("{clean}.vama")
    }
}

/// Redacts local Windows usernames and personal directory prefixes for streamer-safe UI & logs.
///
/// - AppData Local paths -> `%LOCALAPPDATA%\VIper\vam_anims`
/// - Profile home paths -> `%USERPROFILE%\...`
/// - Game folder paths -> `<game>\mods\vam_anims`
pub fn redact_user_path(path: &str) -> String {
    let norm = path.replace('/', "\\");
    let lower = norm.to_ascii_lowercase();
    if let Some(pos) = lower.find("\\appdata\\local\\") {
        let rest = &norm[pos + "\\appdata\\local\\".len()..];
        return format!("%LOCALAPPDATA%\\{rest}");
    }
    if let Some(pos) = lower.find("\\appdata\\local") {
        if pos + "\\appdata\\local".len() == lower.len() {
            return String::from("%LOCALAPPDATA%");
        }
    }
    if let Some(pos) = lower.find("\\users\\") {
        let after_users = &norm[pos + "\\users\\".len()..];
        if let Some(slash) = after_users.find('\\') {
            return format!("%USERPROFILE%\\{}", &after_users[slash + 1..]);
        }
        return String::from("%USERPROFILE%");
    }
    if let Some(pos) = lower.find("\\mods\\vam_anims") {
        let rest = &norm[pos + 1..];
        return format!("<game>\\{rest}");
    }
    norm
}

#[cfg(all(target_os = "windows", target_arch = "x86_64", not(test)))]
mod imp {
    use super::*;
    use core::ffi::c_void;
    use viper_rt::hooks;
    use viper_rt::sys::{self, WidePath};
    use viper_rt::win32;

    type Handle = *mut c_void;
    const INVALID_HANDLE: isize = -1;
    const ATTR_DIR: u32 = 0x10;

    fn resolve_k(name: &str) -> Option<*const c_void> {
        unsafe {
            win32::resolve_proc("kernelbase.dll", name)
                .or_else(|| win32::resolve_proc("kernel32.dll", name))
        }
    }

    fn dir_to_u16_with_slash(dir: &str) -> Vec<u16> {
        let clean = dir.trim().replace('/', "\\");
        let mut v: Vec<u16> = clean.encode_utf16().collect();
        if !matches!(v.last(), Some(&c) if c == b'\\' as u16) {
            v.push(b'\\' as u16);
        }
        v
    }

    fn module_dir(module_base: usize) -> Option<String> {
        let f_ptr = resolve_k("GetModuleFileNameW")?;
        let f: unsafe extern "system" fn(usize, *mut u16, u32) -> u32 =
            unsafe { core::mem::transmute(f_ptr) };
        let mut buf = [0u16; 520];
        let n = unsafe { f(module_base, buf.as_mut_ptr(), buf.len() as u32) } as usize;
        if n == 0 || n >= buf.len() {
            return None;
        }
        let s = String::from_utf16_lossy(&buf[..n]);
        let slash = s.rfind(['\\', '/'])?;
        Some(String::from(&s[..slash]))
    }

    pub fn search_roots() -> Vec<String> {
        let mut out = Vec::new();
        let base = hooks::game_base();
        if base >= 0x1_0000 {
            if let Some(dir) = module_dir(base) {
                let d = format!("{}\\mods\\vam_anims", dir.trim_end_matches(['\\', '/']));
                ensure_dir(&d);
                out.push(d);
            }
        }
        if let Some(local) = win32::env_var("LOCALAPPDATA") {
            let clean = local.trim().trim_end_matches(['\\', '/']);
            if !clean.is_empty() {
                let d = format!("{clean}\\VIper\\vam_anims");
                ensure_dir(&d);
                if !out.iter().any(|x| x.eq_ignore_ascii_case(&d)) {
                    out.push(d);
                }
            }
        }
        out
    }

    pub fn ensure_dir(dir: &str) -> bool {
        let Some(create_p) = resolve_k("CreateDirectoryW") else {
            return false;
        };
        let create: unsafe extern "system" fn(*const u16, *mut c_void) -> i32 =
            unsafe { core::mem::transmute(create_p) };
        let clean = dir.trim().replace('/', "\\");
        let clean = clean.trim_end_matches('\\');
        if clean.is_empty() {
            return false;
        }
        let mut accum = String::new();
        for (i, part) in clean.split('\\').enumerate() {
            if part.is_empty() {
                continue;
            }
            if i > 0 {
                accum.push('\\');
            }
            accum.push_str(part);
            if accum.len() == 2 && accum.ends_with(':') {
                continue;
            }
            let mut wide: Vec<u16> = accum.encode_utf16().collect();
            wide.push(0);
            let _ = unsafe { create(wide.as_ptr(), core::ptr::null_mut()) };
        }
        true
    }

    pub fn list_dir(dir: &str) -> Option<Vec<sys::DirEntry>> {
        if let (Some(fp), Some(np), Some(cp)) = (
            resolve_k("FindFirstFileW"),
            resolve_k("FindNextFileW"),
            resolve_k("FindClose"),
        ) {
            let first: unsafe extern "system" fn(*const u16, *mut u8) -> Handle =
                unsafe { core::mem::transmute(fp) };
            let next: unsafe extern "system" fn(Handle, *mut u8) -> i32 =
                unsafe { core::mem::transmute(np) };
            let close: unsafe extern "system" fn(Handle) -> i32 =
                unsafe { core::mem::transmute(cp) };

            let mut pat = dir_to_u16_with_slash(dir);
            pat.push(b'*' as u16);
            pat.push(0);
            let mut data = [0u8; 640];
            let h = unsafe { first(pat.as_ptr(), data.as_mut_ptr()) };
            if h as isize == INVALID_HANDLE || h.is_null() {
                return None;
            }
            let mut out = Vec::new();
            loop {
                let rd = |o: usize| u32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]]);
                let units: Vec<u16> = (0..260)
                    .map(|i| u16::from_le_bytes([data[44 + 2 * i], data[45 + 2 * i]]))
                    .take_while(|&c| c != 0)
                    .collect();
                let name = String::from_utf16_lossy(&units);
                if name != "." && name != ".." {
                    out.push(sys::DirEntry {
                        name,
                        is_dir: (rd(0) & ATTR_DIR) != 0,
                        size: ((rd(28) as u64) << 32) | (rd(32) as u64),
                        modified: ((rd(24) as u64) << 32) | (rd(20) as u64),
                    });
                }
                if unsafe { next(h, data.as_mut_ptr()) } == 0 || out.len() >= 4096 {
                    break;
                }
            }
            unsafe { close(h) };
            return Some(out);
        }
        let u16_dir = dir_to_u16_with_slash(dir);
        let wp = WidePath::join(&[&u16_dir], "");
        sys::list_dir(&wp)
    }

    pub fn read_file_bytes(path: &str, max_bytes: usize) -> Option<Vec<u8>> {
        let clean = path.replace('/', "\\");
        let u16s: Vec<u16> = clean.encode_utf16().collect();
        let wp = WidePath::join(&[&u16s], "");
        sys::read_file(&wp, max_bytes)
    }

    pub fn write_file_bytes(path: &str, bytes: &[u8]) -> bool {
        let clean = path.replace('/', "\\");
        let u16s: Vec<u16> = clean.encode_utf16().collect();
        let wp = WidePath::join(&[&u16s], "");
        sys::write_file_atomic(&wp, bytes)
    }
}

#[cfg(not(all(target_os = "windows", target_arch = "x86_64", not(test))))]
mod imp {
    use super::*;
    use viper_rt::sys;

    pub fn search_roots() -> Vec<String> {
        Vec::new()
    }

    pub fn ensure_dir(_dir: &str) -> bool {
        false
    }

    pub fn list_dir(_dir: &str) -> Option<Vec<sys::DirEntry>> {
        None
    }

    pub fn read_file_bytes(_path: &str, _max_bytes: usize) -> Option<Vec<u8>> {
        None
    }

    pub fn write_file_bytes(_path: &str, _bytes: &[u8]) -> bool {
        false
    }
}

pub use imp::{read_file_bytes, search_roots, write_file_bytes};

/// Recursively scans `dir` (up to `max_depth`) for `.ogg`, `.mp3`, `.wav` audio files.
pub fn scan_audio_files_recursive(dir: &str, max_depth: usize, out: &mut Vec<ScannedFile>) {
    let Some(entries) = imp::list_dir(dir) else {
        return;
    };
    let base = dir.trim_end_matches(['\\', '/']);
    for e in entries {
        if out.len() >= 1024 {
            return;
        }
        let full = format!("{base}\\{}", e.name);
        if e.is_dir {
            if max_depth > 0 {
                scan_audio_files_recursive(&full, max_depth - 1, out);
            }
            continue;
        }
        let (stem, ext) = split_stem_ext(&e.name);
        if matches!(ext.as_str(), "ogg" | "mp3" | "wav") {
            out.push(ScannedFile {
                path: full,
                file_name: e.name.clone(),
                stem: String::from(stem),
                ext,
                size: e.size,
                modified: e.modified,
            });
        }
    }
}

/// Scans `dir` (up to `max_depth`) for `.var` archive files (used to locate sibling audio &
/// VAMMoan dependency `.var` packages).
pub fn scan_var_files_recursive(dir: &str, max_depth: usize, out: &mut Vec<ScannedFile>) {
    let Some(entries) = imp::list_dir(dir) else {
        return;
    };
    let base = dir.trim_end_matches(['\\', '/']);
    for e in entries {
        if out.len() >= 256 {
            return;
        }
        let full = format!("{base}\\{}", e.name);
        if e.is_dir {
            if max_depth > 0 {
                scan_var_files_recursive(&full, max_depth - 1, out);
            }
            continue;
        }
        let (stem, ext) = split_stem_ext(&e.name);
        if ext == "var" {
            out.push(ScannedFile {
                path: full,
                file_name: e.name.clone(),
                stem: String::from(stem),
                ext,
                size: e.size,
                modified: e.modified,
            });
        }
    }
}

/// Scans `dir` (up to `max_depth`) for unpacked Unity `.voicebundle` / `.assetbundle` files.
pub fn scan_voicebundle_files_recursive(dir: &str, max_depth: usize, out: &mut Vec<ScannedFile>) {
    let Some(entries) = imp::list_dir(dir) else {
        return;
    };
    let base = dir.trim_end_matches(['\\', '/']);
    for e in entries {
        if out.len() >= 128 {
            return;
        }
        let full = format!("{base}\\{}", e.name);
        if e.is_dir {
            if max_depth > 0 {
                scan_voicebundle_files_recursive(&full, max_depth - 1, out);
            }
            continue;
        }
        let (stem, ext) = split_stem_ext(&e.name);
        if matches!(
            ext.as_str(),
            "voicebundle" | "audiobundle" | "assetbundle" | "unity3d" | "bundle" | "vmaudio" | "fsb" | "bank"
        ) {
            out.push(ScannedFile {
                path: full,
                file_name: e.name.clone(),
                stem: String::from(stem),
                ext,
                size: e.size,
                modified: e.modified,
            });
        }
    }
}

/// Recursively scans `dir` (up to `max_depth`) for `.var`, `.json`, and `.vama` files.
pub fn scan_dir_recursive(dir: &str, max_depth: usize, out: &mut Vec<ScannedFile>) {
    let Some(entries) = imp::list_dir(dir) else {
        return;
    };
    let base = dir.trim_end_matches(['\\', '/']);
    for e in entries {
        let full = format!("{base}\\{}", e.name);
        if e.is_dir {
            if max_depth > 0 {
                scan_dir_recursive(&full, max_depth - 1, out);
            }
            continue;
        }
        let (stem, ext) = split_stem_ext(&e.name);
        if matches!(ext.as_str(), "var" | "json" | "vama") {
            // Skip VaM package metadata manifests when loose files are dropped in.
            if e.name.eq_ignore_ascii_case("meta.json") {
                continue;
            }
            out.push(ScannedFile {
                path: full,
                file_name: e.name.clone(),
                stem: String::from(stem),
                ext,
                size: e.size,
                modified: e.modified,
            });
        }
    }
}

/// Scans all standard VIper VaM animation folders and returns deduplicated entries sorted by name.
pub fn scan_all_roots() -> (Vec<String>, Vec<ScannedFile>) {
    let roots = search_roots();
    let mut files = Vec::new();
    for r in &roots {
        scan_dir_recursive(r, 2, &mut files);
    }
    files.sort_by(|a, b| {
        a.stem
            .to_ascii_lowercase()
            .cmp(&b.stem.to_ascii_lowercase())
            .then_with(|| a.ext.cmp(&b.ext))
    });
    (roots, files)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redact_user_path_hides_windows_usernames_and_drive_paths() {
        let local_app = alloc::format!("C:\\{}\\example\\AppData\\Local\\VIper\\vam_anims", "Users");
        let docs = alloc::format!("C:\\{}\\example\\Documents\\clips", "Users");
        assert_eq!(redact_user_path(&local_app), r"%LOCALAPPDATA%\VIper\vam_anims");
        assert_eq!(redact_user_path(&docs), r"%USERPROFILE%\Documents\clips");
        assert_eq!(
            redact_user_path(r"V:\GameDir\images\mods\vam_anims"),
            r"<game>\mods\vam_anims"
        );
    }
}
