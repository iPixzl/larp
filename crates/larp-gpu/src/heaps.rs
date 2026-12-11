//! Host buffers cut from heaps of ours, for the buffers a frame makes and
//! lets go.
//!
//! A committed buffer is an allocation of the graphics kernel's on
//! Microsoft's runtime (`crate::made`): made and freed every frame by the
//! hundred, they keep the card at paging work. A placed buffer is a piece of
//! a heap that stays: making one maps nothing, and letting it go gives its
//! piece back for the next. vkd3d-proton cuts its buffers so by itself.
//!
//! A piece is whole multiples of 64 KiB, the alignment D3D12 places a
//! buffer on; it is given back when the host destroys the buffer, by a
//! private-data object of the buffer's that the host releases then (as
//! `crate::host`'s `Gone`). The layer lets a buffer go only once the
//! submissions that name it have finished (`crate::host::retire`, a list's
//! reset), so a piece is never taken again while the card may use it.
//!
//! What a piece holds when it is taken again is what the buffer before it
//! held: a committed buffer starts zeroed, a placed one does not. So only
//! buffers whose taker writes every byte it reads later are cut here: upload
//! memory the CPU fills, read-back buffers a copy fills, ray tracing's
//! structures, scratch, decoded inputs, instance arrays and compacted sizes
//! (zeroed by their maker), a list's indirect arguments, and buffer objects'
//! uploaded copies, whose every byte of the object goes up before their
//! first use (`crate::shadow`'s `Shadow::uploaded_copy`). Other host copies
//! of title memory, which are read where nothing was written, stay committed
//! (the fed graphics heap's is placed over a heap of its own, new and
//! zeroed: `Host::uav_buffer_in_heap`).
//!
//! A piece may also be taken with no buffer in it ([`Tiles`]): the memory
//! that tiles of a reserved buffer are mapped to, ray tracing's structure
//! memory and positions' pool (`crate::sparse`), whose takers write every
//! byte before it is read too.
//!
//! **Heaps go back.** A piece is taken from the fullest heap that has room
//! for it, so that pieces gather in few heaps and the others empty. A heap
//! with every piece free is released, but for one spare of each kind kept
//! empty for the next buffers: made and let go every frame, they would
//! otherwise make and release a heap at the boundary, also while the card's
//! use is past the layer's target, where it stays on a small card. So
//! memory the reserved buffers give back is the card's again, but for one
//! heap. A heap's number stays its own while it lives (pieces name it); a released
//! one's number is taken by the next heap made. Releasing is safe once every
//! piece is free: a buffer's piece is given back when the host destroys the
//! buffer, and a [`Tiles`] only once no tile is mapped to it and no
//! submission may use it.
//!
//! **The lock.** `POOLS` protects the table of heaps and their free pieces.
//! The driver call that makes a heap is made with no lock held; the heap is
//! installed under the lock afterwards, its number looked for again there
//! ([`take`]). A heap is released after the lock is let go ([`put_back`]).
//!
//! **One creation at a time** (`LARP_HEAP_GROW_ONE`, default on). Takes
//! short of room at once would each make a heap (a burst of texture uploads
//! made nine upload heaps at once, each waiting on paging and on the
//! driver's lock, all but one then released): instead one makes it and the
//! others wait for it ([`GROWN`]) and take their pieces from it. Upload
//! heaps are also made ahead, by a thread of their own, once their kind's
//! free room falls under [`AHEAD`] ([`grow_ahead`]), so that a take seldom
//! waits for a creation at all.
//!
//! **Upload heaps stay** (`LARP_UPLOAD_HEAP_RETAIN`, default on). Making an
//! upload heap during play holds the kernel's residency lock for 90-140 ms,
//! and every title thread making a texture then waits on that lock: so an
//! upload heap left empty is not released at once but kept, marked idle
//! ([`Heap::idle`]). The once-a-second sweep ([`second`]) releases empty ones
//! only while the kind holds more than its session's peak (at most
//! [`RETAIN_MOST`]), each idle for [`RETAIN_IDLE`], with no heap made or
//! asked ahead for as long ([`Pool::busy`]), and keeps [`RETAIN_LEAST`]
//! empty ones whatever; when the PC's memory shared with the card runs low
//! ([`pc_pressure`]) it releases every empty one but one, as before. Heaps
//! are released on the heaps' thread, not on the thread giving a piece back.
//! Other kinds are released as before.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// A heap's size, and the largest buffer cut from one (larger ones are
/// committed, as before).
const HEAP: u64 = 128 << 20;
const MOST: u64 = 32 << 20;

/// The piece a buffer of `size` bytes takes (whole 64 KiB steps); `None`
/// where it is larger than [`MOST`] (the caller commits it).
fn piece_len(size: u64) -> Option<u64> {
    let len = size.max(1).next_multiple_of(STEP);
    (len <= MOST).then_some(len)
}
/// What a buffer is placed on (`D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT`).
const STEP: u64 = 64 << 10;

/// Where a buffer's memory is and how it is reached.
#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(usize)]
pub(crate) enum Kind {
    /// The card's memory; shaders may write it.
    Card = 0,
    /// Upload memory, mapped for writing.
    Upload = 1,
    /// Read-back memory.
    ReadBack = 2,
    /// System memory the CPU maps (write-back) and shaders read and write
    /// (`Host::shared_buffer`'s).
    Shared = 3,
}

impl Kind {
    /// Where its heaps lie, for `crate::hostmem`.
    fn place(self) -> crate::hostmem::Place {
        if self == Kind::Card { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc }
    }
}

struct Heap<T = ID3D12Heap> {
    heap: T,
    free: Free,
    /// Since when every piece has been free, for an upload heap kept with
    /// `LARP_UPLOAD_HEAP_RETAIN` ([`Pool::sweep`]); `None` while a piece is
    /// taken (and always for other kinds).
    idle: Option<Instant>,
}

impl<T> Heap<T> {
    fn new(heap: T, free: Free) -> Heap<T> {
        Heap { heap, free, idle: None }
    }

    fn empty(&self) -> bool {
        self.free.empty(HEAP)
    }
}

/// A heap's free pieces, apart from the heap (no device needed to test them).
struct Free {
    /// Offset to length, none touching another.
    pieces: BTreeMap<u64, u64>,
    /// Their bytes.
    bytes: u64,
}

impl Free {
    /// A new heap of `size` bytes whose first piece, `len` bytes at 0, is taken.
    fn first_taken(size: u64, len: u64) -> Free {
        let mut pieces = BTreeMap::new();
        if size > len {
            pieces.insert(len, size - len);
        }
        Free {
            pieces,
            bytes: size - len,
        }
    }

    /// The first free piece at least `len` long: its offset and length.
    fn fit(&self, len: u64) -> Option<(u64, u64)> {
        self.pieces
            .iter()
            .find(|&(_, &n)| n >= len)
            .map(|(&at, &n)| (at, n))
    }

    /// `len` bytes taken from the front of the free piece of `n` at `at` ([`Free::fit`]'s).
    fn take(&mut self, at: u64, n: u64, len: u64) {
        self.pieces.remove(&at);
        if n > len {
            self.pieces.insert(at + len, n - len);
        }
        self.bytes -= len;
    }

    /// A piece free again: joined with the free pieces beside it.
    fn give_back(&mut self, mut at: u64, mut len: u64) {
        self.bytes += len;
        if let Some((&before, &n)) = self.pieces.range(..at).next_back()
            && before + n == at
        {
            self.pieces.remove(&before);
            at = before;
            len += n;
        }
        if let Some(&n) = self.pieces.get(&(at + len)) {
            self.pieces.remove(&(at + len));
            len += n;
        }
        self.pieces.insert(at, len);
    }

    /// Every piece of a heap of `size` bytes is free.
    fn empty(&self, size: u64) -> bool {
        self.bytes == size
    }
}

/// Give memory pressure time to ease before another 128 MiB allocation.
const HEAP_RETRY_DELAY: Duration = Duration::from_secs(1);

enum HeapCreation {
    Ready(u64),
    Cooling(u64, Instant),
    Retrying(u64),
    Refused,
}

#[derive(Debug, PartialEq, Eq)]
enum CreationNotice {
    OutOfMemory,
    Refused,
}

impl HeapCreation {
    /// Open one retry after the cooldown. The caller holds the pool lock.
    fn begin(&mut self, now: impl FnOnce() -> Instant) -> Option<u64> {
        match *self {
            Self::Ready(epoch) => Some(epoch),
            Self::Cooling(epoch, until) if now() >= until => {
                *self = Self::Retrying(epoch);
                Some(epoch)
            }
            _ => None,
        }
    }

    fn failed(
        &mut self,
        attempt: u64,
        error: Option<HRESULT>,
        now: impl FnOnce() -> Instant,
    ) -> Option<CreationNotice> {
        if matches!(self, Self::Refused) {
            return None;
        }
        if error != Some(HRESULT(crate::object::E_OUTOFMEMORY)) {
            *self = Self::Refused;
            return Some(CreationNotice::Refused);
        }
        let notice = match *self {
            Self::Ready(epoch) if epoch == attempt => Some(CreationNotice::OutOfMemory),
            Self::Retrying(epoch) if epoch == attempt => None,
            _ => return None,
        };
        // A new epoch leaves outstanding allocations unable to move the
        // deadline or reopen creation, whichever order they finish in.
        *self = Self::Cooling(attempt.wrapping_add(1), now() + HEAP_RETRY_DELAY);
        notice
    }

    fn succeeded(&mut self, attempt: u64) -> bool {
        if matches!(*self, Self::Retrying(epoch) if epoch == attempt) {
            *self = Self::Ready(attempt);
            true
        } else {
            false
        }
    }
}

struct Pool<T = ID3D12Heap> {
    /// By number; `None`: released, the number free for the next heap made.
    heaps: Vec<Option<Heap<T>>>,
    creation: HeapCreation,
    /// A heap of this kind is being made by one thread (`LARP_HEAP_GROW_ONE`):
    /// takes short of room wait for it ([`HeapRequest::Wait`]).
    growing: bool,
    /// The most heaps of the kind held at once this session.
    peak: usize,
    /// When a heap of the kind was last made, or one asked for ahead: a
    /// burst; nothing kept is released within [`RETAIN_IDLE`] of it.
    busy: Option<Instant>,
}
// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Pool {}

#[cfg_attr(test, derive(Debug, PartialEq, Eq))]
enum HeapRequest<T> {
    Existing(T, usize, u64),
    Grow(u64),
    /// Another thread is making a heap of the kind: wait for it, then ask
    /// again (only asked with `one`).
    Wait,
}

impl<T: Clone> Pool<T> {
    /// Take an existing fit before consulting the growth cooldown.
    #[cfg(test)]
    fn request(&mut self, len: u64, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        self.request_as(len, false, now)
    }

    /// [`Pool::request`]; with `one`, a growth already under way makes this
    /// a [`HeapRequest::Wait`] (asked before the cooldown, so that a waiter
    /// never opens a retry it does not make), and a growth begun here is
    /// noted in [`Pool::growing`] (cleared by [`Pool::grown`]).
    fn request_as(&mut self, len: u64, one: bool, now: impl FnOnce() -> Instant) -> Option<HeapRequest<T>> {
        let fullest = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                let (at, n) = h.free.fit(len)?;
                Some((h.free.bytes, i, at, n))
            })
            .min_by_key(|&(free, ..)| free);
        if let Some((_, i, at, n)) = fullest
            && let Some(h) = self.heaps[i].as_mut()
        {
            h.free.take(at, n, len);
            h.idle = None;
            return Some(HeapRequest::Existing(h.heap.clone(), i, at));
        }
        if one && self.growing {
            return Some(HeapRequest::Wait);
        }
        let epoch = self.creation.begin(now)?;
        if one {
            self.growing = true;
        }
        Some(HeapRequest::Grow(epoch))
    }

    /// The growth noted by [`Pool::request_as`] ended (made or not).
    fn grown(&mut self) {
        self.growing = false;
    }

    /// Free bytes over the kind's heaps.
    fn free_bytes(&self) -> u64 {
        self.heaps.iter().flatten().map(|h| h.free.bytes).sum()
    }

    /// Whether a heap is to be made ahead ([`grow_ahead`]): free room under
    /// [`AHEAD`], no growth under way and growth not paused.
    fn wants_ahead(&self) -> bool {
        !self.growing && matches!(self.creation, HeapCreation::Ready(_)) && self.free_bytes() < AHEAD
    }

    /// Heaps held now.
    fn held(&self) -> usize {
        self.heaps.iter().flatten().count()
    }

    /// Heaps with every piece free.
    fn empties(&self) -> usize {
        self.heaps.iter().flatten().filter(|h| h.empty()).count()
    }

    /// A heap was installed at `now`: the peak and the burst noted.
    fn note_made(&mut self, now: Instant) {
        self.peak = self.peak.max(self.held());
        self.busy = Some(now);
    }

    /// The empty heaps kept with `LARP_UPLOAD_HEAP_RETAIN` that go now,
    /// taken out of the table (released by the caller, after the lock).
    /// With `pressure` (the PC's memory shared with the card is short):
    /// every empty one but the last to go idle, as without retention.
    /// Else none within [`RETAIN_IDLE`] of a burst ([`Pool::busy`]), and
    /// then the longest idle first, each idle at least [`RETAIN_IDLE`],
    /// while more heaps are held than the session's peak (at most
    /// [`RETAIN_MOST`]) and more than [`RETAIN_LEAST`] are empty.
    fn sweep(&mut self, now: Instant, pressure: bool) -> Vec<Heap<T>> {
        let mut empty: Vec<(Instant, usize)> = self
            .heaps
            .iter()
            .enumerate()
            .filter_map(|(i, h)| {
                let h = h.as_ref()?;
                h.empty().then(|| (h.idle.unwrap_or(now), i))
            })
            .collect();
        let mut gone = Vec::new();
        if empty.len() <= 1 {
            return gone;
        }
        // The longest idle first.
        empty.sort();
        if pressure {
            for &(_, i) in &empty[..empty.len() - 1] {
                gone.extend(self.heaps[i].take());
            }
            return gone;
        }
        if self.busy.is_some_and(|at| now.saturating_duration_since(at) < RETAIN_IDLE) {
            return gone;
        }
        let target = self.peak.min(RETAIN_MOST);
        let mut held = self.held();
        let mut left = empty.len();
        for &(since, i) in &empty {
            if held <= target || left <= RETAIN_LEAST || now.saturating_duration_since(since) < RETAIN_IDLE {
                break;
            }
            gone.extend(self.heaps[i].take());
            held -= 1;
            left -= 1;
        }
        gone
    }
}

/// How long a kept upload heap stands empty, and how long after a burst,
/// before the sweep may release it ([`Pool::sweep`]).
const RETAIN_IDLE: Duration = Duration::from_secs(10);
/// The most upload heaps kept when more were held at the peak (1 GiB).
const RETAIN_MOST: usize = 8;
/// Empty upload heaps kept whatever the peak, but under memory pressure.
const RETAIN_LEAST: usize = 2;

/// Free room of upload heaps under which one more is made ahead
/// ([`grow_ahead`]): a texture events' arena (32 MiB) and as much again.
const AHEAD: u64 = 2 * MOST;

/// Woken when a heap's creation noted in [`Pool::growing`] ends.
static GROWN: std::sync::Condvar = std::sync::Condvar::new();

/// How long a take waits for another thread's heap creation before it makes
/// one itself (a creation that never ends must not stop every take).
const GROW_WAIT: Duration = Duration::from_secs(2);

/// Clears [`Pool::growing`] of a kind when dropped, the creation over (made,
/// failed or unwound), and wakes the waiters.
struct Growing(usize);

impl Drop for Growing {
    fn drop(&mut self) {
        pools()[self.0].grown();
        GROWN.notify_all();
    }
}

static POOLS: Mutex<[Pool; 4]> = Mutex::new(
    [const {
        Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0), growing: false, peak: 0, busy: None }
    }; 4],
);

#[cfg(test)]
pub(crate) static CARD_POOL_TEST_LOCK: Mutex<()> = Mutex::new(());

/// Buffers placed, buffers given back, pieces lost (a buffer that took no
/// private data), heaps released.
static COUNT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

fn pools() -> std::sync::MutexGuard<'static, [Pool; 4]> {
    POOLS.lock().unwrap_or_else(|e| e.into_inner())
}

/// A piece of `len` bytes of a heap of `kind`: the heap, its number and the
/// offset. Taken from the fullest heap with a free piece that long (module
/// comment, "Heaps go back"), first fit within it; a heap is made when none
/// has room.
///
/// `POOLS` protects the table only: the heap is made with no lock held, so
/// that a creation (a driver call of 128 MiB) never holds up the buffers the
/// host gives back ([`put_back`]) or another take that finds room. The made
/// heap is then installed under the lock, in a free number looked for again
/// (one may have been released meanwhile), with its first piece cut from it.
/// A heap is in `POOLS` only once installed, so nothing cuts from it or
/// releases it before. Two takes short of room at once can make a heap each.
/// Out of memory pauses growth of that kind and admits one retry at a time.
/// With `LARP_HEAP_GROW_ONE` (module comment, "One creation at a time"), a
/// take short of room while another makes a heap of the kind waits for it.
#[track_caller]
fn take(device: &ID3D12Device, kind: Kind, len: u64) -> Option<(ID3D12Heap, usize, u64)> {
    let one = crate::perf_flags::heap_grow_one();
    let began = Instant::now();
    let mut pools_held = pools();
    let (attempt, noted) = loop {
        // Past the wait, a take grows beside the other creation (not noted).
        let asked_one = one && began.elapsed() < GROW_WAIT;
        match pools_held[kind as usize].request_as(len, asked_one, Instant::now)? {
            HeapRequest::Existing(heap, number, at) => {
                let ahead = one && kind == Kind::Upload && pools_held[kind as usize].wants_ahead();
                if ahead {
                    pools_held[kind as usize].growing = true;
                    pools_held[kind as usize].busy = Some(Instant::now());
                }
                drop(pools_held);
                if ahead {
                    grow_ahead(device, kind);
                }
                return Some((heap, number, at));
            }
            HeapRequest::Grow(attempt) => break (attempt, asked_one),
            HeapRequest::Wait => {
                pools_held = GROWN
                    .wait_timeout(pools_held, Duration::from_millis(100))
                    .unwrap_or_else(|e| e.into_inner())
                    .0;
            }
        }
    };
    drop(pools_held);
    // Noted as growing when asked with `one`: cleared however this ends.
    let _growing = noted.then_some(Growing(kind as usize));
    let heap = make_heap(device, kind, attempt)?;
    let made = Heap::new(heap.clone(), Free::first_taken(HEAP, len));
    let number = install(kind, made, attempt);
    Some((heap, number, 0))
}

/// Makes a heap of `kind` ahead on the heap thread (started at the first),
/// installed with every piece free ([`install`]); [`Pool::growing`] is set
/// by the caller and cleared here. Without the thread nothing is made ahead.
fn grow_ahead(device: &ID3D12Device, kind: Kind) {
    if let Err(Job::Grow(_, kind)) = send_job(Job::Grow(device.clone(), kind)) {
        drop(Growing(kind as usize));
    }
}

/// What the heaps' thread ("larp-heaps-ahead") is asked to do.
enum Job {
    /// Make a heap of the kind ahead ([`grow_ahead`]).
    Grow(ID3D12Device, Kind),
    /// Release a kept heap the sweep let go ([`second`]).
    Release(ID3D12Heap),
}
// SAFETY: D3D12 devices and heaps are free-threaded.
unsafe impl Send for Job {}

/// Hands `job` to the heaps' thread (started at the first); the job back
/// where there is no thread.
fn send_job(job: Job) -> Result<(), Job> {
    static THREAD: std::sync::OnceLock<Option<Mutex<std::sync::mpsc::Sender<Job>>>> = std::sync::OnceLock::new();
    let thread = THREAD.get_or_init(|| {
        let (send, receive) = std::sync::mpsc::channel::<Job>();
        let work = move || {
            for job in receive {
                match job {
                    Job::Grow(device, kind) => {
                        let _growing = Growing(kind as usize);
                        let Some(attempt) = pools()[kind as usize].creation.begin(Instant::now) else {
                            continue;
                        };
                        if let Some(heap) = make_heap(&device, kind, attempt) {
                            install(kind, Heap::new(heap, Free::first_taken(HEAP, 0)), attempt);
                            COUNT_AHEAD.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    Job::Release(heap) => drop(heap),
                }
            }
        };
        match std::thread::Builder::new().name("larp-heaps-ahead".into()).spawn(work) {
            Ok(_) => Some(Mutex::new(send)),
            Err(e) => {
                tracing::warn!("heaps of placed buffers: no thread to make them ahead: {e}");
                None
            }
        }
    });
    match thread {
        Some(send) => send.lock().unwrap_or_else(|e| e.into_inner()).send(job).map_err(|e| e.0),
        None => Err(job),
    }
}

/// Whether the PC's memory shared with the card is short: its use past
/// three quarters of the system's budget for it. Without figures, not.
fn pc_pressure() -> bool {
    let Some([_, _, budget, used]) = crate::host::host_if_initialized().and_then(|h| h.video_memory()) else {
        return false;
    };
    budget > 0 && used > budget / 4 * 3
}

/// Once a second (with the frame line): with `LARP_UPLOAD_HEAP_RETAIN`,
/// the kept upload heaps that go now ([`Pool::sweep`]) are released on the
/// heaps' thread. Asks the system for its memory figures only when more
/// than one upload heap is empty.
pub(crate) fn second() {
    if !crate::perf_flags::upload_heap_retain() {
        return;
    }
    if pools()[Kind::Upload as usize].empties() <= 1 {
        return;
    }
    let pressure = pc_pressure();
    let gone = pools()[Kind::Upload as usize].sweep(Instant::now(), pressure);
    if gone.is_empty() {
        return;
    }
    tracing::debug!(heaps = gone.len(), pressure, "heaps of placed buffers: kept upload heaps released");
    for h in gone {
        crate::hostmem::heap_of_pieces_gone(Kind::Upload.place(), HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        if let Err(Job::Release(heap)) = send_job(Job::Release(h.heap)) {
            drop(heap);
        }
    }
}

/// Heaps made ahead ([`grow_ahead`]) since the start.
static COUNT_AHEAD: AtomicU64 = AtomicU64::new(0);

/// A heap of `kind` made with no lock held, for growth `attempt`; `None`
/// where the host refuses it (the failure noted for the cooldown).
fn make_heap(device: &ID3D12Device, kind: Kind, attempt: u64) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: HEAP,
        Properties: match kind {
            Kind::Card => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            Kind::Upload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() },
            Kind::ReadBack => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            Kind::Shared => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        },
        Alignment: 0,
        Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
    };
    let mut heap: Option<ID3D12Heap> = None;
    // SAFETY: plain creation.
    let made = unsafe { device.CreateHeap(&desc, &mut heap) };
    let Some(heap) = made.as_ref().ok().and(heap) else {
        let error = made.err().map(|err| err.code());
        let notice = pools()[kind as usize].creation.failed(attempt, error, Instant::now);
        match notice {
            Some(CreationNotice::OutOfMemory) => tracing::warn!(
                kind = kind as usize,
                cooldown = ?HEAP_RETRY_DELAY,
                "out of memory creating a heap for placed buffers; pausing heap creation of this kind"
            ),
            Some(CreationNotice::Refused) => tracing::warn!(
                kind = kind as usize,
                ?error,
                "no heap for placed buffers; disabling heap creation of this kind"
            ),
            None => (),
        }
        return None;
    };
    crate::made::at("heap of placed buffers", HEAP);
    crate::hostmem::heap_of_pieces(kind.place(), HEAP);
    crate::residency::set_heap(
        device,
        &heap,
        if kind == Kind::Card { crate::residency::Priority::Critical } else { crate::residency::Priority::Low },
    );
    crate::host::name(&heap, || "a heap of placed buffers".into());
    Some(heap)
}

/// Installs `made` in its kind's table, in a free number looked for under
/// the lock (one may have been released meanwhile): its number.
fn install(kind: Kind, made: Heap, attempt: u64) -> usize {
    let mut pools = pools();
    let pool = &mut pools[kind as usize];
    let number = match pool.heaps.iter().position(Option::is_none) {
        Some(i) => {
            pool.heaps[i] = Some(made);
            i
        }
        None => {
            pool.heaps.push(Some(made));
            pool.heaps.len() - 1
        }
    };
    let recovered = pool.creation.succeeded(attempt);
    pool.note_made(Instant::now());
    drop(pools);
    if recovered {
        tracing::info!(kind = kind as usize, "heap creation for placed buffers resumed");
    }
    number
}

/// Gives a placed buffer's piece back ([`put_back`]), counted.
fn give(kind: usize, heap: usize, at: u64, len: u64) {
    put_back(kind, heap, at, len);
    COUNT[1].fetch_add(1, Ordering::Relaxed);
}

/// A piece free again: joined with the free pieces beside it. A heap it
/// leaves empty is released unless it is its kind's spare (module comment,
/// "Heaps go back").
fn put_back(kind: usize, heap: usize, at: u64, len: u64) {
    // Upload heaps are kept and released by the sweep ([`second`]).
    let retain = kind == Kind::Upload as usize && crate::perf_flags::upload_heap_retain();
    let released = {
        let mut pools = pools();
        let pool = &mut pools[kind];
        let Some(Some(h)) = pool.heaps.get_mut(heap) else { return };
        h.free.give_back(at, len);
        if retain {
            if h.empty() {
                h.idle.get_or_insert_with(Instant::now);
            }
            return;
        }
        let other_empty = || pool.heaps.iter().enumerate().any(|(i, h)| i != heap && h.as_ref().is_some_and(Heap::empty));
        if pool.heaps[heap].as_ref().is_some_and(Heap::empty) && other_empty() {
            pool.heaps[heap].take()
        } else {
            None
        }
    };
    // Dropped outside the lock: the host's release of the heap.
    if let Some(h) = released {
        let place = if kind == Kind::Card as usize { crate::hostmem::Place::Card } else { crate::hostmem::Place::Pc };
        crate::hostmem::heap_of_pieces_gone(place, HEAP);
        COUNT[3].fetch_add(1, Ordering::Relaxed);
        drop(h);
    }
}

/// The piece a placed buffer lies in, given back when the host destroys the
/// buffer: private data of the buffer, a minimal COM object (its first
/// field the table of `IUnknown`'s three methods). Its bytes are counted in
/// `pool` (`crate::hostmem`) while it is taken.
#[repr(C)]
struct Piece {
    methods: &'static Methods,
    refs: AtomicU32,
    pool: crate::hostmem::Pool,
    kind: Kind,
    heap: usize,
    at: u64,
    len: u64,
}

#[repr(C)]
struct Methods {
    query: unsafe extern "system" fn(*mut c_void, *const GUID, *mut *mut c_void) -> HRESULT,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

static METHODS: Methods = Methods { query: Piece::query, add_ref: Piece::add_ref, release: Piece::release };

/// The key of a [`Piece`] in a buffer's private data.
const KEY: GUID = GUID::from_u128(0x8f3a_2c51_6d0b_4e7a_9c14_5b2e_71d8_a6f3);

impl Piece {
    unsafe extern "system" fn query(this: *mut c_void, iid: *const GUID, out: *mut *mut c_void) -> HRESULT {
        if out.is_null() {
            return windows::Win32::Foundation::E_POINTER;
        }
        // SAFETY: the caller's pointers; `this` is a live `Piece`.
        unsafe {
            if !iid.is_null() && *iid == IUnknown::IID {
                Piece::add_ref(this);
                *out = this;
                return windows::Win32::Foundation::S_OK;
            }
            *out = std::ptr::null_mut();
        }
        windows::Win32::Foundation::E_NOINTERFACE
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        unsafe { &*this.cast::<Piece>() }.refs.fetch_add(1, Ordering::Relaxed) + 1
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: a live `Piece`.
        let left = unsafe { &*this.cast::<Piece>() }.refs.fetch_sub(1, Ordering::AcqRel) - 1;
        if left == 0 {
            // SAFETY: the last reference: made by `Box::into_raw` in `buffer`.
            let piece = unsafe { Box::from_raw(this.cast::<Piece>()) };
            crate::hostmem::piece_back(piece.pool, piece.kind.place(), piece.len);
            give(piece.kind as usize, piece.heap, piece.at, piece.len);
        }
        left
    }
}

/// A buffer of `size` bytes of `kind` for `pool`, placed in a heap of ours,
/// starting in `state` with `flags`; `None` where it is too large for one
/// or no heap can be made (the caller makes a committed one, as before).
/// Its bytes are not zeroed.
#[track_caller]
pub(crate) fn buffer(
    device: &ID3D12Device,
    kind: Kind,
    pool: crate::hostmem::Pool,
    size: u64,
    state: D3D12_RESOURCE_STATES,
    flags: D3D12_RESOURCE_FLAGS,
) -> Option<ID3D12Resource> {
    let len = piece_len(size)?;
    let (heap, number, at) = take(device, kind, len)?;
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: size.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a heap of ours and a piece of it nothing else lies in.
    let placed = unsafe { device.CreatePlacedResource(&heap, at, &desc, state, None, &mut made) };
    let Some(buffer) = placed.as_ref().ok().and(made) else {
        give(kind as usize, number, at, len);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                error = ?placed.err(),
                size,
                kind = kind as usize,
                "a buffer could not be placed in a heap of ours: committed instead (said once)"
            );
        });
        return None;
    };
    let piece = Box::into_raw(Box::new(Piece {
        methods: &METHODS,
        refs: AtomicU32::new(1),
        pool,
        kind,
        heap: number,
        at,
        len,
    }));
    // SAFETY: a COM object of ours, its first field its method table; the
    // `IUnknown` made here owns the reference it was made with.
    let unknown = unsafe { IUnknown::from_raw(piece.cast()) };
    // SAFETY: a plain call on a live buffer; the host takes a reference of
    // its own, and releases it when it destroys the buffer.
    if unsafe { buffer.SetPrivateDataInterface(&KEY, &unknown) }.is_err() {
        // The piece is given back when `unknown` goes, right here: keep it
        // out of the heap instead, so that nothing else is placed in it
        // while this buffer lives.
        std::mem::forget(unknown);
        COUNT[2].fetch_add(1, Ordering::Relaxed);
    }
    // Counted while taken; a lost piece stays counted, as it stays taken.
    crate::hostmem::piece(pool, kind.place(), len);
    COUNT[0].fetch_add(1, Ordering::Relaxed);
    Some(buffer)
}

/// A piece of a heap of ours with no buffer placed in it: memory that tiles of a reserved
/// resource are mapped to (`crate::sparse`). Counted in its pool (`crate::hostmem`) while it is
/// held, and given back when it is dropped: its holder drops it only once no tile is mapped to
/// it and no submission that may use it is running, so a piece is never another buffer's while
/// the card may reach it through a mapping.
/// A piece that was one buffer's is another's only in a later submission: D3D12 needs no
/// aliasing barrier there ("the synchronization definition of ExecuteCommandLists is equivalent
/// to an aliasing barrier", `CreatePlacedResource`), and a buffer needs no initialization.
pub(crate) struct Tiles {
    heap: ID3D12Heap,
    number: usize,
    at: u64,
    len: u64,
    kind: Kind,
    pool: crate::hostmem::Pool,
}

// SAFETY: D3D12 heaps are free-threaded.
unsafe impl Send for Tiles {}
// SAFETY: as above.
unsafe impl Sync for Tiles {}

impl Tiles {
    /// The heap it lies in.
    pub(crate) fn heap(&self) -> &ID3D12Heap {
        &self.heap
    }

    /// Its offset in the heap, in bytes (on 64 KiB, a tile's size).
    pub(crate) fn at(&self) -> u64 {
        self.at
    }
}

impl Drop for Tiles {
    fn drop(&mut self) {
        crate::hostmem::piece_back(self.pool, self.kind.place(), self.len);
        put_back(self.kind as usize, self.number, self.at, self.len);
    }
}

/// A piece of `len` bytes (whole 64 KiB tiles, at most the largest piece a buffer is cut from)
/// of a heap of `kind` for `pool`, with no buffer in it; `None` where it is larger or no heap
/// has room and none can be made.
pub(crate) fn tiles(device: &ID3D12Device, kind: Kind, pool: crate::hostmem::Pool, len: u64) -> Option<Tiles> {
    if len == 0 || !len.is_multiple_of(STEP) || len > MOST {
        return None;
    }
    let (heap, number, at) = take(device, kind, len)?;
    crate::hostmem::piece(pool, kind.place(), len);
    Some(Tiles { heap, number, at, len, kind, pool })
}

/// For the line of `crate::made`: buffers placed and given back since the
/// start, pieces lost, heaps held, heaps released since the start.
pub(crate) fn counts() -> [u64; 5] {
    let heaps = pools().iter().map(|p| p.heaps.iter().flatten().count() as u64).sum();
    [
        COUNT[0].load(Ordering::Relaxed),
        COUNT[1].load(Ordering::Relaxed),
        COUNT[2].load(Ordering::Relaxed),
        heaps,
        COUNT[3].load(Ordering::Relaxed),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const OOM: Option<HRESULT> = Some(HRESULT(crate::object::E_OUTOFMEMORY));

    fn unexpected_clock() -> Instant {
        panic!("this creation state should not need the clock");
    }

    #[test]
    fn out_of_memory_allows_one_retry_per_cooldown_until_recovered() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(creation.begin(unexpected_clock), Some(attempt));
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );

        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);

        let failed_at = due + HEAP_RETRY_DELAY;
        assert_eq!(creation.failed(retry, OOM, || failed_at), None);
        let next_due = failed_at + HEAP_RETRY_DELAY;
        assert_eq!(creation.begin(|| next_due - Duration::from_millis(1)), None);
        let retry = creation.begin(|| next_due).unwrap();
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));

        let successful = creation.begin(unexpected_clock).unwrap();
        let attempt = creation.begin(unexpected_clock).unwrap();
        assert_eq!(successful, attempt);
        assert!(!creation.succeeded(successful));
        assert_eq!(
            creation.failed(attempt, OOM, || next_due),
            Some(CreationNotice::OutOfMemory)
        );
    }

    #[test]
    fn outstanding_creations_cannot_change_a_newer_retry_epoch() {
        let start = Instant::now();
        let mut creation = HeapCreation::Ready(0);
        let attempt = creation.begin(unexpected_clock).unwrap();
        let early_oom = creation.begin(unexpected_clock).unwrap();
        let early_ok = creation.begin(unexpected_clock).unwrap();
        let late_ok = creation.begin(unexpected_clock).unwrap();
        let late_oom = creation.begin(unexpected_clock).unwrap();
        let after_recovery_oom = creation.begin(unexpected_clock).unwrap();
        assert_eq!(
            creation.failed(attempt, OOM, || start),
            Some(CreationNotice::OutOfMemory)
        );
        assert_eq!(creation.failed(early_oom, OOM, unexpected_clock), None);
        assert!(!creation.succeeded(early_ok));

        let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
        assert!(!creation.succeeded(late_ok));
        assert_eq!(creation.failed(late_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), None);
        assert!(creation.succeeded(retry));
        assert_eq!(creation.failed(after_recovery_oom, OOM, unexpected_clock), None);
        assert_eq!(creation.begin(unexpected_clock), Some(retry));
    }

    #[test]
    fn a_freed_range_bypasses_growth_during_cooldown_and_retry() {
        let start = Instant::now();
        let mut pool = Pool {
            heaps: vec![Some(Heap::new(17u8, Free::first_taken(HEAP, HEAP)))],
            creation: HeapCreation::Ready(0),
            growing: false,
            peak: 0,
            busy: None,
        };
        let growth = |pool: &mut Pool<u8>, now| match pool.request(STEP, || now) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            _ => panic!("expected to begin a heap creation"),
        };
        let initial_oom = growth(&mut pool, start);
        let old_oom = growth(&mut pool, start);
        let old_success = growth(&mut pool, start);
        assert_eq!(pool.creation.failed(initial_oom, OOM, || start), Some(CreationNotice::OutOfMemory));

        let first_due = start + HEAP_RETRY_DELAY;
        let failed_retry = growth(&mut pool, first_due);
        assert_eq!(pool.creation.failed(failed_retry, OOM, || first_due), None);
        assert_eq!(pool.creation.failed(old_oom, OOM, unexpected_clock), None);

        let reuse = |pool: &mut Pool<u8>| {
            pool.heaps[0].as_mut().unwrap().free.give_back(STEP, STEP);
            assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Existing(17, 0, STEP)));
        };
        reuse(&mut pool);
        let next_due = first_due + HEAP_RETRY_DELAY;
        assert_eq!(pool.request(STEP, || next_due - Duration::from_millis(1)), None);
        let active = growth(&mut pool, next_due);
        assert!(!pool.creation.succeeded(old_success));
        reuse(&mut pool);
        assert_eq!(pool.request(STEP, unexpected_clock), None);
        assert!(pool.creation.succeeded(active));
        assert_eq!(pool.request(STEP, unexpected_clock), Some(HeapRequest::Grow(active)));
    }

    #[test]
    fn a_permanent_failure_wins_over_an_outstanding_retry_for_its_kind() {
        let start = Instant::now();
        let invalid = Some(HRESULT(crate::object::E_INVALIDARG));
        for failure in [invalid, None] {
            let [mut creation, mut other_kind] = [HeapCreation::Ready(0), HeapCreation::Ready(0)];
            let attempt = creation.begin(unexpected_clock).unwrap();
            let will_refuse = creation.begin(unexpected_clock).unwrap();
            let second_refusal = creation.begin(unexpected_clock).unwrap();
            assert_eq!(
                creation.failed(attempt, OOM, || start),
                Some(CreationNotice::OutOfMemory)
            );
            let retry = creation.begin(|| start + HEAP_RETRY_DELAY).unwrap();
            assert_eq!(
                creation.failed(will_refuse, failure, unexpected_clock),
                Some(CreationNotice::Refused)
            );
            assert!(!creation.succeeded(retry));
            assert_eq!(creation.failed(second_refusal, failure, unexpected_clock), None);
            assert_eq!(creation.begin(unexpected_clock), None);
            assert_eq!(other_kind.begin(unexpected_clock), Some(0));
        }
    }

    /// A buffer object's uploaded copy (`crate::shadow`'s
    /// `Shadow::uploaded_copy`) as it asks for it: a card-heap piece in the
    /// copies' pool with unordered access, of the asked width, given back
    /// when the host destroys it and then taken by the next one; a copy past
    /// the largest piece is left to the caller, which commits it. Skipped
    /// without a D3D12 device.
    #[test]
    fn uploaded_copies_are_card_heap_pieces_up_to_the_largest() {
        let _card_pool = super::CARD_POOL_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, D3D12CreateDevice,
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("a device");
        let copy = |size| {
            buffer(
                &device,
                Kind::Card,
                crate::hostmem::Pool::Copies,
                size,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            )
        };
        for size in [STEP, 3 * STEP, MOST] {
            let placed = copy(size).expect("placed in a card heap");
            // SAFETY: a live buffer.
            let desc = unsafe { placed.GetDesc() };
            assert_eq!(desc.Width, size);
            assert!(desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS));
            // SAFETY: as above.
            let at = unsafe { placed.GetGPUVirtualAddress() };
            drop(placed);
            let again = copy(size).expect("placed again");
            // SAFETY: as above.
            assert_eq!(unsafe { again.GetGPUVirtualAddress() }, at, "the piece given back is taken again");
        }
        assert!(copy(MOST + STEP).is_none(), "past the largest piece: committed by the caller");
    }

    #[test]
    fn one_growth_at_a_time_makes_the_others_wait_and_then_take_from_it() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        // The first take short of room grows, the others wait for it.
        let first = match pool.request_as(MOST, true, || start) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            other => panic!("expected a growth, got {other:?}"),
        };
        assert!(pool.growing);
        for _ in 0..8 {
            assert_eq!(pool.request_as(MOST, true, unexpected_clock), Some(HeapRequest::Wait));
        }
        // Without the switch they would each grow.
        assert!(matches!(pool.request_as(MOST, false, || start), Some(HeapRequest::Grow(_))));
        // The heap is in: the waiters' pieces come from it, three of them.
        pool.heaps.push(Some(Heap::new(5, Free::first_taken(HEAP, MOST))));
        assert!(!pool.creation.succeeded(first), "a first creation is no retry");
        pool.grown();
        for i in 1..4 {
            assert_eq!(pool.request_as(MOST, true, unexpected_clock), Some(HeapRequest::Existing(5, 0, i * MOST)));
        }
        // Full: the next grows (one again).
        assert!(matches!(pool.request_as(MOST, true, || start), Some(HeapRequest::Grow(_))));
        assert_eq!(pool.request_as(MOST, true, unexpected_clock), Some(HeapRequest::Wait));
    }

    #[test]
    fn a_waiter_never_opens_a_retry_during_the_cooldown() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        let attempt = match pool.request_as(STEP, true, || start) {
            Some(HeapRequest::Grow(epoch)) => epoch,
            other => panic!("expected a growth, got {other:?}"),
        };
        assert_eq!(pool.creation.failed(attempt, OOM, || start), Some(CreationNotice::OutOfMemory));
        // Still noted as growing (the failing thread clears it after): a
        // waiter past the cooldown waits and does not take the retry.
        let due = start + HEAP_RETRY_DELAY;
        assert_eq!(pool.request_as(STEP, true, || due), Some(HeapRequest::Wait));
        pool.grown();
        // The retry is opened by the next take, which grows.
        assert!(matches!(pool.request_as(STEP, true, || due), Some(HeapRequest::Grow(_))));
        assert!(pool.growing);
    }

    #[test]
    fn upload_heaps_are_made_ahead_only_when_room_is_low_and_none_is_growing() {
        let mut pool = Pool::<u8>::test_new();
        assert!(pool.wants_ahead(), "no heap at all: no room");
        pool.heaps.push(Some(Heap::new(1, Free::first_taken(HEAP, MOST))));
        assert!(!pool.wants_ahead(), "96 MiB free");
        pool.heaps.push(Some(Heap::new(2, Free::first_taken(HEAP, HEAP))));
        let h = pool.heaps[0].as_mut().unwrap();
        let (at, n) = h.free.fit(2 * MOST).unwrap();
        h.free.take(at, n, 2 * MOST);
        assert_eq!(pool.free_bytes(), MOST);
        assert!(pool.wants_ahead(), "32 MiB free");
        pool.growing = true;
        assert!(!pool.wants_ahead(), "one is being made");
        pool.growing = false;
        pool.creation = HeapCreation::Cooling(1, Instant::now());
        assert!(!pool.wants_ahead(), "growth paused");
    }

    #[test]
    fn a_heap_made_ahead_starts_with_every_piece_free() {
        let free = Free::first_taken(HEAP, 0);
        assert!(free.empty(HEAP));
        assert_eq!(free.fit(MOST), Some((0, HEAP)));
    }

    #[test]
    fn a_piece_is_whole_steps_up_to_the_largest() {
        assert_eq!(piece_len(0), Some(STEP));
        assert_eq!(piece_len(STEP + 1), Some(2 * STEP));
        assert_eq!(piece_len(MOST - 1), Some(MOST));
        assert_eq!(piece_len(MOST), Some(MOST));
        // Larger buffers are committed, not placed.
        assert_eq!(piece_len(MOST + 1), None);
    }

    /// A heap as large as its largest piece: that piece fills it and
    /// leaves no free piece behind.
    #[test]
    fn a_heap_filled_by_one_piece_is_empty_once_it_is_back() {
        let mut free = Free::first_taken(MOST, MOST);
        assert!(free.pieces.is_empty());
        assert!(!free.empty(MOST));
        assert_eq!(free.fit(STEP), None);
        free.give_back(0, MOST);
        assert!(free.empty(MOST));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &MOST)]);
    }

    #[test]
    fn a_heap_is_empty_only_after_its_last_piece_is_back() {
        let mut free = Free::first_taken(HEAP, STEP);
        let mut taken = vec![(0, STEP)];
        for len in [3 * STEP, 8 * STEP, 100 * STEP] {
            let (at, n) = free.fit(len).expect("room");
            free.take(at, n, len);
            taken.push((at, len));
        }
        // The rest of the heap, so that no byte is free.
        let (at, n) = free.fit(STEP).expect("room");
        free.take(at, n, n);
        taken.push((at, n));
        assert_eq!(free.bytes, 0);
        // Back out of order, the last one between two free pieces.
        for &i in &[0, 2, 4, 1] {
            let (at, len) = taken[i];
            free.give_back(at, len);
            assert!(!free.empty(HEAP));
        }
        let (at, len) = taken[3];
        free.give_back(at, len);
        assert!(free.empty(HEAP));
        assert_eq!(free.pieces.iter().collect::<Vec<_>>(), [(&0, &HEAP)]);
    }

    impl Pool<u8> {
        fn test_new() -> Pool<u8> {
            Pool { heaps: Vec::new(), creation: HeapCreation::Ready(0), growing: false, peak: 0, busy: None }
        }

        /// `n` heaps installed now, numbered from `first`, every piece free
        /// and idle since `idle`.
        fn test_empties(&mut self, first: u8, n: u8, idle: Instant) {
            for i in 0..n {
                let mut h = Heap::new(first + i, Free::first_taken(HEAP, 0));
                h.idle = Some(idle);
                self.heaps.push(Some(h));
            }
            self.peak = self.peak.max(self.held());
        }
    }

    #[test]
    fn kept_upload_heaps_stay_up_to_the_peak() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        // A burst made five heaps; all are empty again.
        pool.test_empties(0, 5, start);
        pool.note_made(start);
        assert_eq!(pool.peak, 5);
        let late = start + 10 * RETAIN_IDLE;
        assert!(pool.sweep(late, false).is_empty(), "never more than the peak: all five stay");
        assert_eq!(pool.held(), 5);
        // Taking from a kept heap clears its idle mark.
        match pool.request_as(MOST, true, unexpected_clock) {
            Some(HeapRequest::Existing(_, i, 0)) => assert!(pool.heaps[i].as_ref().unwrap().idle.is_none()),
            other => panic!("expected a kept heap, got {other:?}"),
        }
    }

    #[test]
    fn kept_upload_heaps_past_the_most_go_only_idle_and_outside_a_burst() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        let n = RETAIN_MOST as u8 + 3;
        pool.test_empties(0, n, start);
        pool.note_made(start);
        // Within the burst's quiet time: nothing goes.
        assert!(pool.sweep(start + RETAIN_IDLE / 2, false).is_empty());
        // Idle long enough and the burst over: back down to the most.
        let late = start + RETAIN_IDLE;
        let gone = pool.sweep(late, false);
        assert_eq!(gone.len(), 3);
        assert_eq!(pool.held(), RETAIN_MOST);
        // Heaps only just idle are not let go, past the most or not.
        let mut fresh = Pool::<u8>::test_new();
        fresh.test_empties(0, n, late);
        assert!(fresh.sweep(late + Duration::from_secs(1), false).is_empty());
        // A new burst holds everything again.
        fresh.busy = Some(late + RETAIN_IDLE);
        assert!(fresh.sweep(late + RETAIN_IDLE + Duration::from_secs(1), false).is_empty());
        assert_eq!(fresh.sweep(late + 2 * RETAIN_IDLE, false).len(), 3);
    }

    #[test]
    fn kept_upload_heaps_keep_the_least_spares() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        pool.test_empties(0, 4, start);
        pool.peak = 1; // as if the peak were lower than what is empty
        let gone = pool.sweep(start + RETAIN_IDLE, false);
        assert_eq!(gone.len(), 4 - RETAIN_LEAST);
        assert_eq!(pool.empties(), RETAIN_LEAST);
    }

    #[test]
    fn memory_pressure_releases_every_empty_upload_heap_but_one() {
        let start = Instant::now();
        let mut pool = Pool::<u8>::test_new();
        pool.test_empties(0, 3, start);
        pool.heaps.push(Some(Heap::new(9, Free::first_taken(HEAP, STEP))));
        pool.note_made(start);
        // At once, in a burst too: the most recently idle stays.
        let gone = pool.sweep(start, true);
        assert_eq!(gone.len(), 2);
        assert_eq!(pool.empties(), 1);
        assert_eq!(pool.held(), 2, "the heap with a piece taken stays");
        assert!(pool.sweep(start, true).is_empty());
    }
}
