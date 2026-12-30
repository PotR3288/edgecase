// Copyright (c) 2026 PotR3288
// SPDX-License-Identifier: BSD-3-Clause
//! Tiny platform shims so the host compiles on Windows as well as Linux.
//!
//! Everything here has a cfg(unix)/cfg(windows) split; no other module may
//! reference `libc::` or `/proc`-style paths directly.

/// Is stdin attached to a real terminal? (Guards the `h` key toggle and the
/// benchmark y/N prompt from blocking forever on a pipe.)
#[cfg(unix)]
pub fn stdin_is_tty() -> bool {
    unsafe { libc::isatty(libc::STDIN_FILENO) != 0 }
}

#[cfg(windows)]
pub fn stdin_is_tty() -> bool {
    // _isatty on CRT handle 0; GetConsoleMode would also work. No winapi
    // crate needed, the CRT is reachable via a plain extern block.
    unsafe extern "system" {
        // msvcrt's _isatty is a C call, not stdcall, bind via "system" with
        // cdecl semantics which matches x64's single calling convention.
        fn _isatty(fd: i32) -> i32;
    }
    unsafe { _isatty(0) != 0 }
}

/// Read one byte from stdin (0/EOF or error → None). Non-blocking semantics
/// are the caller's problem (they poll only when stdin_is_tty()).
#[cfg(unix)]
pub fn read_stdin_byte() -> Option<u8> {
    let mut buf = [0u8; 1];
    let n = unsafe { libc::read(libc::STDIN_FILENO, buf.as_mut_ptr() as *mut _, 1) };
    if n == 1 { Some(buf[0]) } else { None }
}

#[cfg(windows)]
pub fn read_stdin_byte() -> Option<u8> {
    use std::io::Read;
    let mut buf = [0u8; 1];
    match std::io::stdin().read(&mut buf) {
        Ok(1) => Some(buf[0]),
        _ => None,
    }
}

/// Put stdin into cbreak mode so single keypresses reach `read_stdin_byte()`
/// immediately, no Enter required for the runtime `h` toggle. In canonical
/// (line-buffered) mode the tty line discipline holds every byte until a
/// newline, which is why pressing `h` alone did nothing: the keystroke sat in
/// the input buffer, invisible to the reader. Echo stays ON so keystrokes
/// remain visible and ISIG stays ON so Ctrl+C still raises SIGINT; line-based
/// readers (bench y/N prompt, `--wizard`) are unaffected, they read until
/// newline exactly as before. Returns a guard that restores the original
/// terminal settings on drop; None when stdin is not a real terminal or the
/// mode change fails (the key toggle degrades to pre-cbreak behavior, no
/// error worth surfacing).
#[cfg(unix)]
pub fn cbreak_stdin() -> Option<CbreakGuard> {
    unsafe {
        let mut orig: libc::termios = std::mem::zeroed();
        if libc::tcgetattr(libc::STDIN_FILENO, &mut orig) != 0 {
            return None; // not a tty (pipe/redirect), nothing to reconfigure
        }
        let mut raw = orig;
        // ICANON lives in c_lflag (local flags), not c_iflag, clearing the
        // wrong word leaves the tty line-buffered and single keypresses still
        // wait for Enter.
        raw.c_lflag &= !libc::ICANON; // no line buffering: bytes arrive as typed
        raw.c_cc[libc::VMIN] = 1; // read() returns after one byte...
        raw.c_cc[libc::VTIME] = 0; // ...with no timeout (blocking, per-byte)
        if libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &raw) != 0 {
            return None;
        }
        Some(CbreakGuard(Some(orig)))
    }
}

/// Restores the terminal settings captured by `cbreak_stdin()` on drop.
#[cfg(unix)]
pub struct CbreakGuard(Option<libc::termios>);

#[cfg(unix)]
impl Drop for CbreakGuard {
    fn drop(&mut self) {
        if let Some(orig) = self.0.take() {
            // Best-effort restore; a failing tcsetattr here means the terminal
            // is already gone (session ended), which is exactly the case to
            // ignore.
            unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSANOW, &orig) };
        }
    }
}

// kernel32 console-mode setter, shared by `cbreak_stdin()` and its guard's
// Drop impl. Declared once at module level, two function-local extern
// blocks declaring the same symbol trip `clashing_extern_declarations`.
#[cfg(windows)]
unsafe extern "system" {
    fn SetConsoleMode(hConsoleHandle: *const std::ffi::c_void, dwMode: u32) -> i32;
}

/// Windows equivalent of `cbreak_stdin`: clears ENABLE_LINE_INPUT on the
/// console so keystrokes are delivered per-press instead of per-line. Echo
/// and Ctrl+C handling (ENABLE_PROCESSED_INPUT) stay ON; line-based readers
/// keep working because they read until newline as before. None when stdin is
/// not a console (redirected) or the mode change fails.
#[cfg(windows)]
pub fn cbreak_stdin() -> Option<CbreakGuard> {
    use std::ffi::c_void;
    unsafe extern "system" {
        // kernel32: stdcall on i686, C calling convention on x86_64, both are
        // exactly what `extern "system"` selects. Same pattern as `_isatty` above.
        fn GetStdHandle(nStdHandle: i32) -> *mut c_void;
        fn GetConsoleMode(hConsoleHandle: *mut c_void, lpMode: *mut u32) -> i32;
    }
    const STD_INPUT_HANDLE: i32 = -10;
    const ENABLE_LINE_INPUT: u32 = 0x0002;
    unsafe {
        let h = GetStdHandle(STD_INPUT_HANDLE);
        if (h as isize) == -1 {
            return None; // INVALID_HANDLE_VALUE
        }
        let mut mode: u32 = 0;
        if GetConsoleMode(h, &mut mode) == 0 {
            return None; // redirected stdin, no console to reconfigure
        }
        if SetConsoleMode(h, mode & !ENABLE_LINE_INPUT) == 0 {
            return None;
        }
        Some(CbreakGuard(Some((h as *const c_void, mode))))
    }
}

/// Restores the console mode captured by `cbreak_stdin()` on drop.
#[cfg(windows)]
pub struct CbreakGuard(Option<(*const std::ffi::c_void, u32)>);

#[cfg(windows)]
impl Drop for CbreakGuard {
    fn drop(&mut self) {
        if let Some((h, mode)) = self.0.take() {
            unsafe { SetConsoleMode(h, mode) }; // best-effort, same as unix side
        }
    }
}

/// `~`-expansion target: $HOME on Unix, %USERPROFILE% on Windows.
#[cfg(unix)]
pub fn home_dir() -> Option<String> {
    std::env::var("HOME").ok()
}

#[cfg(windows)]
pub fn home_dir() -> Option<String> {
    std::env::var("USERPROFILE").ok()
}

/// Executable suffix for the current target ("" on Unix, ".exe" on Windows).
#[cfg(unix)]
pub const EXE_SUFFIX: &str = "";

#[cfg(windows)]
pub const EXE_SUFFIX: &str = ".exe";
