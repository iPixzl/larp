//! The title's `clzero` loops done natively: a known loop becomes, before
//! the title runs, a call to a thunk of plain stores doing its work, so it
//! no longer raises an exception (and asks Windows about the memory) every
//! time it runs.
//!
//! The loop is the one [`super::classify`] recognises, in its 12-byte form:
//! `clzero` (`0F 01 FC`), `add rax, 40h`, `cmp rax, <limit>`, `jb` (rel8)
//! back to the `clzero`. Its 12 bytes become `call rel32` and a 7-byte NOP,
//! so the code after the loop runs as before; the thunk zeroes the 64-byte
//! line of RAX, adds 40h and compares with the limit as the loop does, until
//! RAX is no longer below the limit, and leaves RAX and the arithmetic flags
//! as the loop's last `cmp` left them, every other register and the stack as
//! they were. Its two scratch registers are pushed and popped; the thunk is
//! a function with unwind data, so a stack walk inside it finds the title's
//! frame.
//!
//! Only sites named per build (`larp_game::hooks::Hooks::zero_loops`) are
//! patched, with their bytes checked, before the title runs, and only on a
//! processor without `clzero` (on one with it the loop runs natively).
//! `LARP_CLZERO_PATCH=0` leaves every loop to the emulation.

use super::insertq_thunk::{Layout, SLOT};

/// The 12 bytes of a loop the thunk replaces.
pub(crate) const LOOP_LEN: usize = 12;

/// What a patched loop's bytes become after the call's five: one 7-byte
/// NOP (`nop dword [rax + 0]`), to the end of the loop.
pub(crate) const NOP7: [u8; 7] = [0x0F, 0x1F, 0x80, 0x00, 0x00, 0x00, 0x00];

/// The general registers a thunk may take as scratch, in order of choice:
/// volatile ones first. Never RAX (the address) nor RSP.
const SCRATCH: [u8; 13] = [11, 10, 9, 8, 1, 2, 6, 7, 3, 5, 12, 13, 14];

/// `push r64` / `pop r64`.
fn push(code: &mut Vec<u8>, r: u8) {
    if r >= 8 {
        code.push(0x41);
    }
    code.push(0x50 + (r & 7));
}

fn pop(code: &mut Vec<u8>, r: u8) {
    if r >= 8 {
        code.push(0x41);
    }
    code.push(0x58 + (r & 7));
}

/// The slot of the thunk for a loop whose limit is general register
/// `limit` (RAX 0 .. R15 15; not RAX or RSP). None for those.
pub(crate) fn layout(limit: usize) -> Option<Layout> {
    if limit == 0 || limit == 4 || limit > 15 {
        return None;
    }
    let mut free = SCRATCH.iter().copied().filter(|&r| usize::from(r) != limit);
    // `a`: the line's address; `z`: zero.
    let (a, z) = (free.next()?, free.next()?);
    let mut code = Vec::with_capacity(SLOT);
    // Prolog: the scratch registers are saved.
    push(&mut code, a);
    let pushed_a = code.len();
    push(&mut code, z);
    let prolog = code.len();
    // xor z32, z32
    if z >= 8 {
        code.push(0x45);
    }
    code.extend_from_slice(&[0x31, 0xC0 | (z & 7) << 3 | (z & 7)]);
    let top = code.len();
    // mov a, rax
    code.extend_from_slice(&[0x48 | (a >> 3), 0x89, 0xC0 | (a & 7)]);
    // and a, -40h
    code.extend_from_slice(&[0x48 | (a >> 3), 0x83, 0xE0 | (a & 7), 0xC0]);
    // mov [a + 8k], z for the line's eight quadwords
    for k in 0..8u8 {
        code.extend_from_slice(&[0x48 | (z >> 3) << 2 | (a >> 3), 0x89, 0x40 | (z & 7) << 3 | (a & 7)]);
        if a & 7 == 4 {
            // SIB: no index, base `a`.
            code.push(0x24);
        }
        code.push(8 * k);
    }
    // add rax, 40h
    code.extend_from_slice(&[0x48, 0x83, 0xC0, 0x40]);
    // cmp rax, limit (`39 /r`, as the title's)
    let l = limit as u8;
    code.extend_from_slice(&[0x48 | (l >> 3) << 2, 0x39, 0xC0 | (l & 7) << 3]);
    // jb top
    let back = i8::try_from(top as isize - (code.len() as isize + 2)).ok()?;
    code.extend_from_slice(&[0x72, back as u8]);
    // Epilog: pops, then the return (pops leave the flags).
    pop(&mut code, z);
    pop(&mut code, a);
    let ret = code.len();
    code.push(0xC3);
    // UNWIND_INFO, version 1: two UWOP_PUSH_NONVOL, the last push first.
    code.resize(code.len().next_multiple_of(4), 0xCC);
    let unwind = code.len();
    code.extend_from_slice(&[0x01, prolog as u8, 2, 0, prolog as u8, z << 4, pushed_a as u8, a << 4]);
    // The ret's: nothing to undo.
    let unwind_ret = code.len();
    code.extend_from_slice(&[0x01, 0, 0, 0]);
    let functions = code.len();
    (functions + 2 * 12 <= SLOT).then_some(Layout {
        bytes: code,
        ret,
        unwind,
        unwind_ret,
        functions,
    })
}

/// The bytes a loop at `at` becomes, calling the thunk at `thunk`.
pub(crate) fn site_bytes(at: u64, thunk: u64) -> Option<[u8; LOOP_LEN]> {
    let rel = i32::try_from(thunk as i64 - (at as i64 + 5)).ok()?;
    let mut new = [0u8; LOOP_LEN];
    new[0] = 0xE8;
    new[1..5].copy_from_slice(&rel.to_le_bytes());
    new[5..].copy_from_slice(&NOP7);
    Some(new)
}

/// The limit register of the 12-byte loop `bytes` at `at`, if that is what
/// they are.
pub(crate) fn loop_limit(bytes: &[u8], at: u64) -> Option<usize> {
    let decoded = super::classify(bytes, at);
    match decoded.op {
        Some(super::Op::ZeroLoop { limit }) if decoded.next == at + LOOP_LEN as u64 && bytes.len() >= LOOP_LEN => {
            Some(limit)
        }
        _ => None,
    }
}

/// Whether the processor has `clzero` (CPUID 8000_0008h EBX bit 0).
#[cfg(windows)]
pub fn host_has_clzero() -> bool {
    use std::arch::x86_64::__cpuid;
    __cpuid(0x8000_0000).eax >= 0x8000_0008 && __cpuid(0x8000_0008).ebx & 1 != 0
}

/// Replaces the `clzero` loop at `at`, whose 12 bytes must be `expected`,
/// with a call to its thunk ([`layout`]). On an error the code is as it was.
///
/// # Safety
/// `at` is title code, mapped, whose bytes `expected` are whole
/// instructions no branch enters but at the first; no title thread runs
/// (sites are patched before the title starts).
#[cfg(windows)]
pub unsafe fn patch(at: usize, expected: &[u8]) -> Result<(), &'static str> {
    use std::sync::Mutex;
    static POOL: super::insertq_thunk::Pool = super::insertq_thunk::Pool::new();
    static PLACING: Mutex<()> = Mutex::new(());
    if expected.len() != LOOP_LEN {
        return Err("not the 12 bytes of a loop");
    }
    // SAFETY: mapped code, by contract.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, LOOP_LEN) };
    if found != expected {
        return Err("its bytes are not the loop's");
    }
    let limit = loop_limit(expected, at as u64).ok_or("its bytes are no clzero loop")?;
    let slot = layout(limit).ok_or("no thunk for its limit register")?;
    let _placing = PLACING.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: the pool's mutations are serialized by `PLACING`.
    let thunk = unsafe { POOL.place(at as u64, &slot) }?;
    let new = site_bytes(at as u64, thunk).ok_or("its thunk is out of reach")?;
    // SAFETY: by contract; the bytes were checked above.
    unsafe { crate::detour::patch(at, expected, &new) }.map_err(|_| "its code could not be written")
}

#[cfg(test)]
mod tests {
    use super::{LOOP_LEN, NOP7, layout, loop_limit, site_bytes};
    use iced_x86::{Code, Decoder, DecoderOptions, Mnemonic};

    /// The five loops of 1.0.2.1 (`larp_game::hooks`), with their limits.
    const TITLE: [([u8; 12], usize); 5] = [
        ([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4], 10),
        ([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xD0, 0x72, 0xF4], 10),
        ([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xC8, 0x72, 0xF4], 9),
        ([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x4C, 0x39, 0xC0, 0x72, 0xF4], 8),
        ([0x0F, 0x01, 0xFC, 0x48, 0x83, 0xC0, 0x40, 0x48, 0x39, 0xD0, 0x72, 0xF4], 2),
    ];

    #[test]
    fn the_title_loops_decode_with_their_limits() {
        for (i, (bytes, limit)) in TITLE.iter().enumerate() {
            let at = 0x7ff6_0000_0000 + 0x4E8_AA70 + 0x20 * i as u64;
            assert_eq!(loop_limit(bytes, at), Some(*limit), "loop {i}");
        }
        // A loop whose `jb` goes elsewhere, or other code, is none.
        let mut other = TITLE[0].0;
        other[11] = 0xF3;
        assert_eq!(loop_limit(&other, 0x1000), None);
        assert_eq!(loop_limit(&[0x90; 12], 0x1000), None);
    }

    #[test]
    fn a_site_becomes_a_call_and_a_nop_to_the_loops_end() {
        let at = 0x1_4000_0000u64;
        let new = site_bytes(at, at + 0x1000).expect("in reach");
        assert_eq!(new[..5], [0xE8, 0xFB, 0x0F, 0, 0]);
        assert_eq!(new[5..], NOP7);
        let mut decoder = Decoder::with_ip(64, &new, at, DecoderOptions::NONE);
        let call = decoder.decode();
        assert_eq!(call.code(), Code::Call_rel32_64);
        assert_eq!(call.near_branch_target(), at + 0x1000);
        let nop = decoder.decode();
        assert_eq!(nop.mnemonic(), Mnemonic::Nop);
        assert_eq!(nop.next_ip(), at + LOOP_LEN as u64);
        assert!(site_bytes(at, at + (1 << 32)).is_none());
    }

    /// The thunk decodes as the instructions it is written to be, for every
    /// limit, and the scratch registers are never the limit or RAX.
    #[test]
    fn every_thunk_decodes_and_keeps_its_limit() {
        for limit in 0..16 {
            let Some(slot) = layout(limit) else {
                assert!(limit == 0 || limit == 4, "no thunk for limit {limit}");
                continue;
            };
            let code = &slot.bytes[..=slot.ret];
            let mut decoder = Decoder::with_ip(64, code, 0, DecoderOptions::NONE);
            let mut mnemonics = Vec::new();
            let mut cmp = None;
            while decoder.can_decode() {
                let ins = decoder.decode();
                assert_ne!(ins.code(), Code::INVALID, "limit {limit}");
                if ins.mnemonic() == Mnemonic::Cmp {
                    cmp = Some((ins.op0_register(), ins.op1_register()));
                }
                mnemonics.push(ins.mnemonic());
            }
            assert_eq!(mnemonics.first(), Some(&Mnemonic::Push));
            assert_eq!(mnemonics.last(), Some(&Mnemonic::Ret));
            assert_eq!(mnemonics.iter().filter(|m| **m == Mnemonic::Mov).count(), 9);
            let (l, r) = cmp.expect("a cmp");
            assert_eq!(l, iced_x86::Register::RAX);
            assert_eq!(r.number(), limit, "limit {limit}");
            assert_eq!(slot.bytes[slot.unwind], 0x01);
            assert_eq!(slot.bytes[slot.unwind + 2], 2);
            assert!(slot.functions % 4 == 0 && slot.unwind % 4 == 0);
        }
    }

    /// Runs the thunk of each limit natively on a buffer, against the
    /// emulator's arithmetic of the loop ([`super::super::zero_loop_run`]):
    /// the same lines zeroed and nothing else, RAX and the arithmetic flags as
    /// the loop's last `cmp`, the scratch registers, the limit, the other
    /// flags and the stack pointer as they were.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn thunks_zero_what_the_loop_zeroes_and_keep_everything_else() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualFree,
        };
        const ARITHMETIC: u64 = super::super::ARITHMETIC as u64;
        // SAFETY: one RWX test page.
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) }
            as *mut u8;
        assert!(!page.is_null());
        // What one call leaves: RAX, the limit, three marked registers
        // (the scratch ones among them), the flags before and after, the
        // stack pointer before and after.
        struct After {
            rax: u64,
            limit: u64,
            scratch: [u64; 3],
            flags: (u64, u64),
            rsp: (u64, u64),
        }
        const MARKERS: [u64; 3] = [0x9999_0000_0000_0009, 0xAAAA_0000_0000_000A, 0xBBBB_0000_0000_000B];
        // Calls the thunk at `page` with RAX `start` and the limit register
        // (named) `end`; three other registers (named) hold markers.
        macro_rules! call {
            ($reg:tt, $m0:tt, $m1:tt, $m2:tt, $start:expr, $end:expr) => {{
                let (mut rax, mut limit) = ($start, $end);
                let [mut r9, mut r10, mut r11] = MARKERS;
                let (fi, fo, ri, ro): (u64, u64, u64, u64);
                // SAFETY: the thunk zeroes lines of the caller's buffer, uses
                // the stack below its return address, and returns.
                unsafe {
                    std::arch::asm!(
                        "cld",
                        "pushfq", "pop {fi}",
                        "mov {ri}, rsp",
                        "call {thunk}",
                        "mov {ro}, rsp",
                        "pushfq", "pop {fo}",
                        thunk = in(reg) page,
                        fi = out(reg) fi, fo = out(reg) fo, ri = out(reg) ri, ro = out(reg) ro,
                        inout("rax") rax,
                        inout($reg) limit,
                        inout($m0) r9, inout($m1) r10, inout($m2) r11,
                    );
                }
                After { rax, limit, scratch: [r9, r10, r11], flags: (fi, fo), rsp: (ri, ro) }
            }};
        }
        // (start offset, limit offset) from a 64-aligned base: aligned and
        // not, one line, many, and a limit at or below the start (the loop
        // still zeroes one line).
        let cases = [(0usize, 0x200usize), (0x40, 0x41), (0x13, 0x1C0), (0x80, 0x80), (0x100, 0x20), (0x3F, 0x7F)];
        for limit in [10usize, 8, 2, 1, 15, 12] {
            let slot = layout(limit).expect("a thunk");
            // SAFETY: the slot fits the page.
            unsafe { std::ptr::copy_nonoverlapping(slot.bytes.as_ptr(), page, slot.bytes.len()) };
            for &(from, to) in &cases {
                let mut buffer = vec![0xA5u8; 0x400 + 64];
                let base = (buffer.as_mut_ptr() as usize).next_multiple_of(64);
                let start = (base + from) as u64;
                let end = (base + to) as u64;
                let want = super::super::zero_loop_run(start, end, u64::MAX);
                // The scratch registers (r11 and r10, or r11 and r9 with
                // r10 the limit) are among the marked ones.
                let after = match limit {
                    10 => call!("r10", "r9", "r8", "r11", start, end),
                    8 => call!("r8", "r9", "r10", "r11", start, end),
                    2 => call!("rdx", "r9", "r10", "r11", start, end),
                    1 => call!("rcx", "r9", "r10", "r11", start, end),
                    15 => call!("r15", "r9", "r10", "r11", start, end),
                    12 => call!("r12", "r9", "r10", "r11", start, end),
                    _ => unreachable!(),
                };
                let case = format!("limit {limit}, {from:#x}..{to:#x}");
                assert_eq!(after.rax, want.rax, "{case}: rax");
                assert_eq!(after.limit, end, "{case}: the limit");
                assert_eq!(after.scratch, MARKERS, "{case}: the marked registers");
                assert_eq!(after.flags.1 & ARITHMETIC, u64::from(want.flags), "{case}: arithmetic flags");
                assert_eq!(after.flags.1 & !ARITHMETIC, after.flags.0 & !ARITHMETIC, "{case}: other flags");
                assert_eq!(after.rsp.0, after.rsp.1, "{case}: stack pointer");
                let first = (start & !63) as usize - buffer.as_ptr() as usize;
                let zeroed = first..first + 64 * want.iterations as usize;
                for (i, &b) in buffer.iter().enumerate() {
                    let expected = if zeroed.contains(&i) { 0 } else { 0xA5 };
                    assert_eq!(b, expected, "{case}: byte {i:#x}");
                }
            }
        }
        // SAFETY: frees the test page.
        unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
    }

    /// A loop patched in place calls its thunk, and the code after the loop
    /// runs on: the site's bytes, then the loop's work done natively.
    #[cfg(all(windows, target_arch = "x86_64"))]
    #[test]
    fn a_patched_loop_calls_its_thunk_and_runs_on() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
        };
        // SAFETY: one RWX test page (kept: its thunk's unwind data names it).
        let page = unsafe { VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) }
            as *mut u8;
        assert!(!page.is_null());
        let (bytes, limit) = TITLE[0];
        assert_eq!(limit, 10);
        // SAFETY: the loop, then `ret`, at the page's start.
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), page, LOOP_LEN);
            *page.add(LOOP_LEN) = 0xC3;
        }
        // Other bytes are refused, and nothing is written.
        let mut wrong = bytes;
        wrong[9] = 0xC8;
        // SAFETY: our page, no thread runs it.
        assert!(unsafe { super::patch(page as usize, &wrong) }.is_err());
        // SAFETY: as above.
        assert_eq!(unsafe { std::slice::from_raw_parts(page, LOOP_LEN) }, bytes);
        // SAFETY: as above.
        unsafe { super::patch(page as usize, &bytes) }.expect("patched");
        // SAFETY: as above.
        let site = unsafe { std::slice::from_raw_parts(page, LOOP_LEN + 1) };
        assert_eq!(site[0], 0xE8);
        assert_eq!(site[5..LOOP_LEN], NOP7);
        assert_eq!(site[LOOP_LEN], 0xC3);
        let mut buffer = vec![0xA5u8; 0x300];
        let base = (buffer.as_mut_ptr() as usize).next_multiple_of(64);
        let (start, end) = (base as u64 + 0x40, base as u64 + 0x140);
        let mut rax = start;
        // SAFETY: the patched site calls the thunk, which zeroes lines of
        // `buffer`, and returns to the `ret`.
        unsafe {
            std::arch::asm!("call {site}", site = in(reg) page, inout("rax") rax, in("r10") end, out("r11") _);
        }
        assert_eq!(rax, end);
        let first = base + 0x40 - buffer.as_ptr() as usize;
        for (i, &b) in buffer.iter().enumerate() {
            let zeroed = (first..first + 0x100).contains(&i);
            assert_eq!(b, if zeroed { 0 } else { 0xA5 }, "byte {i:#x}");
        }
    }
}
