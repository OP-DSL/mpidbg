//! Multi-tenant HPC cluster security primitives (`WI-086`):
//! - 256-bit per-session authentication tokens for the K-ary TCP overlay tree.
//! - Per-user `0700` runtime directory, `0600` Unix domain sockets, and `SO_PEERCRED`/`getpeereid`
//!   peer-UID enforcement.

use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

/// Environment variable carrying the hex-encoded 256-bit session auth token between coordinator,
/// rank shims, and node daemons (never passed via CLI `argv` where `ps aux` would expose it).
pub const AUTH_TOKEN_ENV: &str = "MPIDBG_AUTH_TOKEN";

/// Environment variable overriding the per-user runtime directory for Unix domain sockets.
pub const RUNTIME_DIR_ENV: &str = "MPIDBG_RUNTIME_DIR";

/// Generates a cryptographically random 256-bit authentication token from `/dev/urandom`.
pub fn generate_auth_token() -> io::Result<[u8; 32]> {
    let mut buf = [0u8; 32];
    let mut f = fs::File::open("/dev/urandom")?;
    f.read_exact(&mut buf)?;
    Ok(buf)
}

/// Encodes a 32-byte token as 64 lowercase hexadecimal characters.
pub fn encode_auth_token(token: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for &b in token {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

/// Decodes a 64-character hexadecimal token string.
pub fn decode_auth_token(hex: &str) -> Option<[u8; 32]> {
    let s = hex.trim();
    if s.len() != 64 {
        return None;
    }
    let bytes = s.as_bytes();
    let mut out = [0u8; 32];
    for i in 0..32 {
        let hi = hex_nibble(bytes[2 * i])?;
        let lo = hex_nibble(bytes[2 * i + 1])?;
        out[i] = (hi << 4) | lo;
    }
    Some(out)
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Reads and decodes `MPIDBG_AUTH_TOKEN` from the current process environment.
pub fn auth_token_from_env() -> Option<[u8; 32]> {
    let val = std::env::var(AUTH_TOKEN_ENV).ok()?;
    decode_auth_token(&val)
}

/// Constant-time comparison of two 256-bit tokens.
pub fn constant_time_eq(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff: u8 = 0;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

/// Pure-Rust FIPS 180-4 SHA-256 (zero external OpenSSL/TLS library dependency per `AGENTS.md`).
pub fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = Vec::with_capacity((data.len() + 9 + 63) & !63);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.as_chunks::<64>().0 {
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                chunk[4 * i],
                chunk[4 * i + 1],
                chunk[4 * i + 2],
                chunk[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

/// Pure-Rust RFC 2104 HMAC-SHA256 (`WI-101`).
pub fn hmac_sha256(key: &[u8], msg: &[u8]) -> [u8; 32] {
    let mut k_block = [0u8; 64];
    if key.len() > 64 {
        let digest = sha256(key);
        k_block[..32].copy_from_slice(&digest);
    } else {
        k_block[..key.len()].copy_from_slice(key);
    }
    let mut ipad = Vec::with_capacity(64 + msg.len());
    for b in k_block {
        ipad.push(b ^ 0x36);
    }
    ipad.extend_from_slice(msg);
    let inner = sha256(&ipad);

    let mut opad = [0u8; 96];
    for i in 0..64 {
        opad[i] = k_block[i] ^ 0x5c;
    }
    opad[64..].copy_from_slice(&inner);
    sha256(&opad)
}

/// Fixed 8-byte magic starting Flight 1 of the mutual overlay HMAC handshake (`WI-101`).
pub const OVERLAY_HANDSHAKE_MAGIC: [u8; 8] = *b"MPDBH1\0\0";
/// Flight 1 (`Client -> Server`): `[magic(8) | proto_ver(4) | client_nonce(32)]` = 44 bytes.
pub const OVERLAY_CLIENT_HELLO_LEN: usize = 44;
/// Flight 2 (`Server -> Client`): `[server_nonce(32) | server_tag(32)]` = 64 bytes.
pub const OVERLAY_SERVER_HELLO_LEN: usize = 64;
/// Flight 3 (`Client -> Server`): `[client_tag(32)]` = 32 bytes.
pub const OVERLAY_CLIENT_AUTH_LEN: usize = 32;

/// Computes the server's handshake MAC proving possession of `auth_token` BEFORE the client sends
/// any proof (`WI-101`).
pub fn overlay_server_tag(
    auth_token: &[u8; 32],
    protocol_version: u32,
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
) -> [u8; 32] {
    let mut msg = Vec::with_capacity(10 + 4 + 64);
    msg.extend_from_slice(b"mpidbg-srv");
    msg.extend_from_slice(&protocol_version.to_be_bytes());
    msg.extend_from_slice(client_nonce);
    msg.extend_from_slice(server_nonce);
    hmac_sha256(auth_token, &msg)
}

/// Computes the client's handshake MAC after verifying the server's tag (`WI-101`).
pub fn overlay_client_tag(
    auth_token: &[u8; 32],
    protocol_version: u32,
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
) -> [u8; 32] {
    let mut msg = Vec::with_capacity(10 + 4 + 64);
    msg.extend_from_slice(b"mpidbg-cli");
    msg.extend_from_slice(&protocol_version.to_be_bytes());
    msg.extend_from_slice(client_nonce);
    msg.extend_from_slice(server_nonce);
    hmac_sha256(auth_token, &msg)
}

/// Derives directional per-connection HMAC keys `(c2s_key, s2c_key)` from `(auth_token, nonces)`
/// so messages cannot be replayed across connections or reflected back to the sender (`WI-101`).
pub fn derive_overlay_session_keys(
    auth_token: &[u8; 32],
    client_nonce: &[u8; 32],
    server_nonce: &[u8; 32],
) -> ([u8; 32], [u8; 32]) {
    let mut m1 = Vec::with_capacity(12 + 64);
    m1.extend_from_slice(b"mpidbg-k-c2s");
    m1.extend_from_slice(client_nonce);
    m1.extend_from_slice(server_nonce);
    let c2s = hmac_sha256(auth_token, &m1);

    let mut m2 = Vec::with_capacity(12 + 64);
    m2.extend_from_slice(b"mpidbg-k-s2c");
    m2.extend_from_slice(client_nonce);
    m2.extend_from_slice(server_nonce);
    let s2c = hmac_sha256(auth_token, &m2);
    (c2s, s2c)
}

/// Computes the 32-byte per-frame HMAC-SHA256 tag over `(seq || body_len || flag || body)` (`WI-101`).
pub fn overlay_frame_mac(key: &[u8; 32], seq: u64, flag: u8, body: &[u8]) -> [u8; 32] {
    let mut buf = Vec::with_capacity(8 + 4 + 1 + body.len());
    buf.extend_from_slice(&seq.to_be_bytes());
    buf.extend_from_slice(&(body.len() as u32).to_be_bytes());
    buf.push(flag);
    buf.extend_from_slice(body);
    hmac_sha256(key, &buf)
}

/// Returns (creating and verifying if needed) a private `0700` directory owned by `geteuid()`
/// for `mpidbg` Unix domain sockets and node election locks.
///
/// Resolution order (`WI-086`, `WI-101`):
/// 1. `$MPIDBG_RUNTIME_DIR` (if set and non-empty; **never `chmod`-ed** if it already existed).
/// 2. `$XDG_RUNTIME_DIR/mpidbg` (if `$XDG_RUNTIME_DIR` is set and usable on this node).
/// 3. `/tmp/mpidbg-<euid>`.
/// 4. If `/tmp/mpidbg-<euid>` is owned by another user (or is a symlink/file):
///    - `/tmp/mpidbg-<euid>-<16hex>` derived via HMAC of `MPIDBG_AUTH_TOKEN` (shared across all
///      rank shims and the elected daemon in the same session, unpredictable to co-tenants), or
///    - `$XDG_CACHE_HOME/mpidbg/run` / `$HOME/.cache/mpidbg/run` (when path length fits Unix
///      socket limits), or a clear actionable error recommending `MPIDBG_RUNTIME_DIR`.
#[cfg(unix)]
pub fn secure_runtime_dir() -> io::Result<PathBuf> {
    let uid = unsafe { libc::geteuid() };
    if let Some(dir) = std::env::var_os(RUNTIME_DIR_ENV).filter(|v| !v.is_empty()) {
        let p = PathBuf::from(dir);
        ensure_secure_dir_policy(&p, uid, false)?;
        return Ok(p);
    }
    if let Some(xdg) = std::env::var_os("XDG_RUNTIME_DIR").filter(|v| !v.is_empty()) {
        let base = PathBuf::from(xdg);
        if base.is_dir() {
            let p = base.join("mpidbg");
            // On compute nodes or inside read-only bwrap sandboxes, `$XDG_RUNTIME_DIR` may be
            // mounted read-only while `/tmp` is writable; fall back cleanly in that case.
            if ensure_secure_dir_policy(&p, uid, true).is_ok() {
                return Ok(p);
            }
        }
    }
    let primary = PathBuf::from(format!("/tmp/mpidbg-{uid}"));
    match ensure_secure_dir_policy(&primary, uid, true) {
        Ok(()) => Ok(primary),
        Err(primary_err) => {
            // `/tmp/mpidbg-<uid>` may be squatted by another user on a shared cluster (`WI-101`).
            // Try an unguessable session-shared fallback derived from `MPIDBG_AUTH_TOKEN` first.
            if let Some(tok) = auth_token_from_env() {
                let tag = hmac_sha256(&tok, b"mpidbg-rtdir");
                let suffix = &encode_auth_token(&tag)[..16];
                let alt = PathBuf::from(format!("/tmp/mpidbg-{uid}-{suffix}"));
                if ensure_secure_dir_policy(&alt, uid, true).is_ok() {
                    return Ok(alt);
                }
            }
            // Otherwise try a private cache subdir inside the user's own home (if short enough
            // for `sockaddr_un::sun_path`, typically 108 bytes).
            let cache_base = std::env::var_os("XDG_CACHE_HOME")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME")
                        .filter(|v| !v.is_empty())
                        .map(|h| PathBuf::from(h).join(".cache"))
                });
            if let Some(cb) = cache_base {
                let alt = cb.join("mpidbg").join("run");
                if alt.as_os_str().len() <= 72 && ensure_secure_dir_policy(&alt, uid, true).is_ok()
                {
                    return Ok(alt);
                }
            }
            Err(io::Error::new(
                primary_err.kind(),
                format!(
                    "cannot use {} ({primary_err}); set {RUNTIME_DIR_ENV} to a private 0700 directory you own",
                    primary.display()
                ),
            ))
        }
    }
}

/// Creates (if absent) and validates that `dir` is a real directory (not a symlink), owned by
/// `expected_uid`, and restricted to mode `0700`.
#[cfg(unix)]
pub fn ensure_secure_dir(dir: &Path, expected_uid: u32) -> io::Result<()> {
    ensure_secure_dir_policy(dir, expected_uid, true)
}

/// Like [`ensure_secure_dir`], but when `chmod_if_existing` is `false` (used for user-supplied
/// `MPIDBG_RUNTIME_DIR`, `WI-101`), refuses to `chmod` a pre-existing directory with group/world
/// permission bits and instead returns an actionable `PermissionDenied` error.
#[cfg(unix)]
pub fn ensure_secure_dir_policy(
    dir: &Path,
    expected_uid: u32,
    chmod_if_existing: bool,
) -> io::Result<()> {
    use std::os::unix::fs::{DirBuilderExt, MetadataExt, PermissionsExt};

    let created_by_us = match fs::DirBuilder::new().mode(0o700).create(dir) {
        Ok(()) => true,
        Err(e) if e.kind() == io::ErrorKind::NotFound => {
            fs::DirBuilder::new()
                .recursive(true)
                .mode(0o700)
                .create(dir)?;
            true
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => false,
        Err(e) => return Err(e),
    };

    let meta = fs::symlink_metadata(dir)?;
    if meta.file_type().is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "refusing to use symlink {} as mpidbg runtime directory",
                dir.display()
            ),
        ));
    }
    if !meta.is_dir() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{} exists and is not a directory", dir.display()),
        ));
    }
    if meta.uid() != expected_uid {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "runtime directory {} is owned by uid {}, expected {expected_uid}",
                dir.display(),
                meta.uid()
            ),
        ));
    }
    if meta.mode() & 0o077 != 0 {
        if created_by_us || chmod_if_existing {
            fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                format!(
                    "refusing to chmod pre-existing {RUNTIME_DIR_ENV} {} (mode {:04o}); chmod 0700 it or point {RUNTIME_DIR_ENV} to a new subdirectory",
                    dir.display(),
                    meta.mode() & 0o777
                ),
            ));
        }
    }
    Ok(())
}

/// Tightens a newly bound Unix domain socket file to `0600` (owner read/write only).
#[cfg(unix)]
pub fn harden_unix_socket(path: &Path) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))
}

/// Verifies that the remote peer of a connected Unix domain socket belongs to `geteuid()`.
#[cfg(target_os = "linux")]
pub fn verify_unix_peer_uid(fd: std::os::unix::io::RawFd) -> io::Result<()> {
    let expected = unsafe { libc::geteuid() };
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast::<libc::c_void>(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    if cred.uid != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "rejected Unix socket peer uid {} (expected {expected})",
                cred.uid
            ),
        ));
    }
    Ok(())
}

/// Verifies that the remote peer of a connected Unix domain socket belongs to `geteuid()`.
#[cfg(all(unix, not(target_os = "linux")))]
pub fn verify_unix_peer_uid(fd: std::os::unix::io::RawFd) -> io::Result<()> {
    let expected = unsafe { libc::geteuid() };
    let mut euid: libc::uid_t = 0;
    let mut egid: libc::gid_t = 0;
    let rc = unsafe { libc::getpeereid(fd, &mut euid, &mut egid) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    if euid != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("rejected Unix socket peer uid {euid} (expected {expected})"),
        ));
    }
    Ok(())
}

/// Verifies the peer UID on a connected Unix domain socket and returns its PID (Linux `SO_PEERCRED`,
/// used by `--rank-shim` to narrow `PR_SET_PTRACER` to the elected node daemon's PID, `WI-101`).
#[cfg(target_os = "linux")]
pub fn verify_unix_peer_uid_and_pid(fd: std::os::unix::io::RawFd) -> io::Result<u32> {
    let expected = unsafe { libc::geteuid() };
    let mut cred: libc::ucred = unsafe { std::mem::zeroed() };
    let mut len = std::mem::size_of::<libc::ucred>() as libc::socklen_t;
    let rc = unsafe {
        libc::getsockopt(
            fd,
            libc::SOL_SOCKET,
            libc::SO_PEERCRED,
            (&mut cred as *mut libc::ucred).cast::<libc::c_void>(),
            &mut len,
        )
    };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    if cred.uid != expected {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "rejected Unix socket peer uid {} (expected {expected})",
                cred.uid
            ),
        ));
    }
    if cred.pid <= 0 {
        return Err(io::Error::other("Unix socket peer PID unavailable"));
    }
    Ok(cred.pid as u32)
}

#[cfg(all(unix, not(target_os = "linux")))]
pub fn verify_unix_peer_uid_and_pid(fd: std::os::unix::io::RawFd) -> io::Result<u32> {
    verify_unix_peer_uid(fd)?;
    Ok(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auth_token_generate_encode_decode_and_constant_time_eq() {
        let t1 = generate_auth_token().expect("generate token");
        let t2 = generate_auth_token().expect("generate second token");
        assert!(!constant_time_eq(&t1, &t2));
        assert!(constant_time_eq(&t1, &t1));

        let hex = encode_auth_token(&t1);
        assert_eq!(hex.len(), 64);
        assert_eq!(decode_auth_token(&hex), Some(t1));
        assert_eq!(decode_auth_token(&hex.to_uppercase()), Some(t1));
        assert_eq!(decode_auth_token("short"), None);
        assert_eq!(decode_auth_token(&"z".repeat(64)), None);
    }

    #[cfg(unix)]
    #[test]
    fn secure_dir_enforces_0700_rejects_symlink_and_verifies_peer_uid() {
        use std::os::unix::fs::{symlink, MetadataExt, PermissionsExt};
        use std::os::unix::io::AsRawFd;
        use std::os::unix::net::{UnixListener, UnixStream};

        let uid = unsafe { libc::geteuid() };
        let base = std::env::temp_dir().join(format!("mpidbg-sec-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Loose permissions on an existing directory must be tightened to 0700.
        let dir = base.join("rt");
        fs::create_dir(&dir).unwrap();
        fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        ensure_secure_dir(&dir, uid).unwrap();
        assert_eq!(fs::symlink_metadata(&dir).unwrap().mode() & 0o777, 0o700);

        // Symlink as runtime dir must be rejected.
        let link = base.join("rt-link");
        symlink(&dir, &link).unwrap();
        assert!(ensure_secure_dir(&link, uid).is_err());

        // Socket permissions tightened to 0600 and SO_PEERCRED / getpeereid accepts same UID.
        let sock = dir.join("test.sock");
        let listener = UnixListener::bind(&sock).unwrap();
        harden_unix_socket(&sock).unwrap();
        assert_eq!(fs::symlink_metadata(&sock).unwrap().mode() & 0o777, 0o600);

        let _client = UnixStream::connect(&sock).unwrap();
        let (server_stream, _) = listener.accept().unwrap();
        verify_unix_peer_uid(server_stream.as_raw_fd()).unwrap();

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn wi101_sha256_and_hmac_sha256_match_rfc_vectors() {
        // FIPS 180-4: SHA-256("abc")
        assert_eq!(
            encode_auth_token(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        // FIPS 180-4: SHA-256("")
        assert_eq!(
            encode_auth_token(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        // RFC 4231 Test Case 2: key = "Jefe", data = "what do ya want for nothing?"
        assert_eq!(
            encode_auth_token(&hmac_sha256(b"Jefe", b"what do ya want for nothing?")),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        // RFC 4231 Test Case 1: key = 0x0b * 20, data = "Hi There"
        assert_eq!(
            encode_auth_token(&hmac_sha256(&[0x0bu8; 20], b"Hi There")),
            "b0344c61d8db38535ca8afceaf0bf12b881dc200c9833da726e9376c2e32cff7"
        );
        // Session key derivation produces distinct directional keys
        let tok = [0x11u8; 32];
        let cn = [0x22u8; 32];
        let sn = [0x33u8; 32];
        let (c2s, s2c) = derive_overlay_session_keys(&tok, &cn, &sn);
        assert!(!constant_time_eq(&c2s, &s2c));
        assert!(!constant_time_eq(&c2s, &tok));
    }

    #[cfg(unix)]
    #[test]
    fn wi101_user_runtime_dir_is_not_chmodded_when_preexisting() {
        use std::os::unix::fs::{MetadataExt, PermissionsExt};

        let uid = unsafe { libc::geteuid() };
        let base =
            std::env::temp_dir().join(format!("mpidbg-rtpolicy-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // Pre-existing 0755 dir with chmod_if_existing=false must be rejected WITHOUT chmod-ing it.
        let existing = base.join("existing_0755");
        fs::create_dir(&existing).unwrap();
        fs::set_permissions(&existing, fs::Permissions::from_mode(0o755)).unwrap();
        let err = ensure_secure_dir_policy(&existing, uid, false)
            .expect_err("loose pre-existing MPIDBG_RUNTIME_DIR must be refused");
        assert_eq!(err.kind(), io::ErrorKind::PermissionDenied);
        assert_eq!(
            fs::symlink_metadata(&existing).unwrap().mode() & 0o777,
            0o755,
            "pre-existing directory must NOT have been chmod-ed"
        );

        // Pre-existing 0700 dir is accepted cleanly.
        let existing_0700 = base.join("existing_0700");
        fs::create_dir(&existing_0700).unwrap();
        fs::set_permissions(&existing_0700, fs::Permissions::from_mode(0o700)).unwrap();
        ensure_secure_dir_policy(&existing_0700, uid, false).unwrap();

        // Non-existent dir is created with 0700 even when chmod_if_existing=false.
        let fresh = base.join("fresh_subdir");
        ensure_secure_dir_policy(&fresh, uid, false).unwrap();
        assert_eq!(fs::symlink_metadata(&fresh).unwrap().mode() & 0o777, 0o700);

        let _ = fs::remove_dir_all(&base);
    }
}
