use nextplay_mer::{
    audio::{ANALYSIS_SAMPLE_RATE, AnalysisChannelLayout, AudioBuffer},
    catalog::{self, TrackRecord},
    concepts, continuation,
    model::Model,
    nextplay::{self, Track},
    personal::{Profile, Transition},
    storage::CatalogDatabase,
};
use rusqlite::{Connection, params};
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{
    Mutex,
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread::JoinHandle;
use std::time::Duration;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
static STOP: AtomicBool = AtomicBool::new(false);
static STATUS: Mutex<String> = Mutex::new(String::new());
#[derive(Default)]
struct Panel {
    on: bool,
    prompt: String,
    scanned: i32,
    total: i32,
    ready: usize,
    next: String,
    reason: String,
    transition: String,
    notice: String,
    failed: bool,
    calibrating: bool,
}
static PANEL: std::sync::LazyLock<Mutex<Panel>> = std::sync::LazyLock::new(Mutex::default);

#[repr(C)]
struct View {
    fraction: f64,
    on: i32,
    prompt: [c_char; 512],
    can_rate: i32,
    enabled: i32,
    scan: [c_char; 128],
    next: [c_char; 1024],
    reason: [c_char; 512],
    transition: [c_char; 1024],
}

fn label(out: &mut [c_char], text: &str) {
    let mut n = text.len().min(out.len() - 1);
    while !text.is_char_boundary(n) {
        n -= 1;
    }
    for (dst, src) in out.iter_mut().zip(text.bytes().take(n)) {
        *dst = src as c_char;
    }
    out[n] = 0;
}

#[unsafe(no_mangle)]
extern "C" fn np_view(out: *mut View) {
    let Some(v) = (unsafe { out.as_mut() }) else {
        return;
    };
    let p = PANEL.lock().unwrap();
    v.on = p.on.into();
    label(
        &mut v.prompt,
        if p.failed {
            &p.reason
        } else if p.prompt.is_empty() {
            "Preparing question…"
        } else {
            &p.prompt
        },
    );
    v.fraction = p.scanned as f64 / p.total.max(1) as f64;
    v.enabled = i32::from(!p.failed && !p.calibrating);
    v.can_rate = i32::from(!p.transition.is_empty() && v.enabled == 1);
    label(
        &mut v.scan,
        &format!(
            "{} of {} checked · {} available",
            p.scanned, p.total, p.ready
        ),
    );
    label(&mut v.next, &p.next);
    label(&mut v.reason, &p.reason);
    label(
        &mut v.transition,
        if !p.transition.is_empty() {
            &p.transition
        } else if !p.notice.is_empty() {
            &p.notice
        } else {
            "Rate a NextPlay pick once it starts playing."
        },
    );
}
static WORKER: Mutex<Option<(mpsc::Sender<i32>, JoinHandle<()>)>> = Mutex::new(None);
fn status(msg: String) {
    eprintln!("NextPlay: {msg}");
    if let Ok(mut s) = STATUS.lock() {
        *s = msg;
    }
}
#[unsafe(no_mangle)]
extern "C" fn np_start(dir: *const c_char, on: i32) -> i32 {
    if dir.is_null() {
        return -1;
    }
    let root = PathBuf::from(unsafe { CStr::from_ptr(dir) }.to_string_lossy().as_ref());
    let Ok(mut worker) = WORKER.lock() else {
        return -1;
    };
    if worker.is_some() {
        return 0;
    }
    STOP.store(false, Ordering::Release);
    *PANEL.lock().unwrap() = Panel {
        next: "Opening music index…".into(),
        on: on != 0,
        ..Panel::default()
    };
    let (tx, rx) = mpsc::channel();
    let Ok(handle) = std::thread::Builder::new()
        .name("nextplay".into())
        .spawn(move || {
            if let Err(e) = run(&root, on != 0, rx) {
                *PANEL.lock().unwrap() = Panel {
                    failed: true,
                    next: "NextPlay unavailable".into(),
                    reason: e.to_string(),
                    ..Panel::default()
                };
                status(format!("{e}"));
            }
            unsafe { host_cancel() };
        })
    else {
        return -1;
    };
    *worker = Some((tx, handle));
    0
}
#[unsafe(no_mangle)]
extern "C" fn np_stop() {
    STOP.store(true, Ordering::Release);
    let worker = WORKER.lock().ok().and_then(|mut w| w.take());
    if let Some((tx, h)) = worker {
        drop(tx);
        let _ = h.join();
    }
}
#[unsafe(no_mangle)]
extern "C" fn np_event(op: i32) {
    if let Ok(w) = WORKER.lock()
        && let Some((tx, _)) = &*w
    {
        let _ = tx.send(op);
    }
}
#[unsafe(no_mangle)]
extern "C" fn np_status(out: *mut c_char, len: i32) -> i32 {
    if len <= 0 || out.is_null() {
        return -1;
    }
    let s = STATUS.lock().map(|s| s.clone()).unwrap_or_default();
    let mut n = s.len().min(len as usize - 1);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    unsafe {
        std::ptr::copy_nonoverlapping(s.as_ptr(), out.cast(), n);
        *out.add(n) = 0;
    }
    0
}

#[derive(Default)]
struct Library {
    paths: Vec<String>,
    titles: Vec<String>,
    starts: Vec<i32>,
    tracks: Vec<Track>,
    pool: Vec<usize>,
}
impl Library {
    fn load(file: &Path, active: &std::collections::HashSet<String>) -> Result<Self> {
        let mut db = Connection::open_in_memory()?;
        continuation::snapshot(&mut db, file)?;
        let mut lib = Self {
            tracks: continuation::load_tracks(&db)?.0,
            ..Self::default()
        };
        let mut st =
            db.prepare("SELECT path,artist || ' — ' || title,body FROM library ORDER BY id")?;
        let mut rows = st.query([])?;
        while let Some(r) = rows.next()? {
            let path: String = r.get(0)?;
            if active.contains(&path) {
                lib.pool.push(lib.paths.len());
            }
            lib.paths.push(path);
            lib.titles.push(r.get(1)?);
            lib.starts.push((r.get::<_, f64>(2)? * 1000.) as i32);
        }
        Ok(lib)
    }
    fn transition(&self, x: usize, y: usize) -> Transition {
        self.tracks[x].transition(&self.tracks[y])
    }
}

fn scan_one(
    db: &mut CatalogDatabase,
    index: i32,
    known: &mut std::collections::HashSet<String>,
    active: &mut std::collections::HashSet<String>,
) -> Result<()> {
    let (mut path, mut artist, mut title) = ([0; 4096], [0; 4096], [0; 4096]);
    let ptr = unsafe {
        host_item(
            index,
            path.as_mut_ptr(),
            artist.as_mut_ptr(),
            title.as_mut_ptr(),
        )
    };
    if ptr.is_null() {
        return Ok(());
    }
    let item = Item(ptr);
    let path = text(&path);
    let file = Path::new(&path);
    if !file.is_absolute() || !file.is_file() {
        return Ok(());
    }
    active.insert(path.clone());
    if known.contains(&path) {
        return Ok(());
    }
    let audio = decode(&item)?;
    let mut artist = normalize(&text(&artist));
    let mut title = normalize(&text(&title));
    let stem = file.file_stem().unwrap_or_default().to_string_lossy();
    if artist.is_empty() {
        artist = normalize(stem.split_once(" - ").map(|x| x.0).unwrap_or_else(|| {
            file.parent()
                .and_then(Path::file_name)
                .and_then(|s| s.to_str())
                .unwrap_or("unknown")
        }));
    }
    if title.is_empty() {
        title = normalize(stem.split_once(" - ").map_or(&*stem, |x| x.1));
    }
    let fingerprint = catalog::fingerprint(&std::fs::read(file)?);
    let record = TrackRecord {
        id: format!("track:{}", &fingerprint[8..]),
        path: file.into(),
        artist,
        title,
        chromaprint: None,
        fingerprint,
        acoustic_signature: catalog::acoustic_signature(&audio.samples),
        duplicate_of: None,
        sample_rate: audio.sample_rate,
        channels: audio.source_channels,
        duration_seconds: audio.duration_seconds(),
        summaries: concepts::summaries(&audio),
    };
    db.write_decoded(&record, "deadbeef")?;
    known.insert(path);
    Ok(())
}

// The journal stores the actual observation vectors, independent of playlist ordering.
fn apply(p: &mut Profile, u: Transition, v: Transition, answer: &str) -> Result<()> {
    match answer {
        "fit" | "broke" => p.feedback(u, answer == "fit"),
        other => p.pair(u, v, other)?,
    }
    Ok(())
}
fn restore(db: &Connection) -> Result<Profile> {
    let mut p = Profile::default();
    let mut s=db.prepare("SELECT a,b,c,d,e,f,g,h,answer FROM nextplay_feedback WHERE id>coalesce((SELECT max(id) FROM nextplay_feedback WHERE answer='reset'),0) ORDER BY id")?;
    let mut rows = s.query([])?;
    while let Some(r) = rows.next()? {
        let get = |i: usize| -> rusqlite::Result<Transition> {
            Ok(Transition {
                axes: [r.get(i)?, r.get(i + 1)?, r.get(i + 2)?],
                fixed: r.get(i + 3)?,
            })
        };
        apply(&mut p, get(0)?, get(4)?, &r.get::<_, String>(8)?)?;
    }
    Ok(p)
}
fn observe(
    db: &Connection,
    p: &mut Profile,
    u: Transition,
    v: Transition,
    answer: &str,
    x: &str,
    y: &str,
) -> Result<()> {
    let mut next = *p;
    if answer == "reset" {
        next = Profile::default()
    } else {
        apply(&mut next, u, v, answer)?;
    }
    db.execute("INSERT INTO nextplay_feedback(a,b,c,d,e,f,g,h,answer,src,dst) VALUES(?,?,?,?,?,?,?,?,?,?,?)",params![u.axes[0],u.axes[1],u.axes[2],u.fixed,v.axes[0],v.axes[1],v.axes[2],v.fixed,answer,x,y])?;
    *p = next;
    status(format!("Saved {answer}. Preferences: {:.3?}", p.mean));
    Ok(())
}

fn current() -> String {
    let mut path = [0; 4096];
    unsafe {
        host_current(path.as_mut_ptr());
    }
    text(&path)
}
fn run(root: &Path, mut on: bool, rx: mpsc::Receiver<i32>) -> Result<()> {
    let file = root.join("nextplay.sqlite");
    let mut db = CatalogDatabase::open(&file)?;
    let journal = Connection::open(&file)?;
    journal.execute_batch("CREATE TABLE IF NOT EXISTS nextplay_feedback(id INTEGER PRIMARY KEY,a REAL,b REAL,c REAL,d REAL,e REAL,f REAL,g REAL,h REAL,answer TEXT,src TEXT,dst TEXT,created INTEGER DEFAULT(unixepoch()))")?;
    let mut profile = restore(&journal)?;
    let model_path = root.join("nextplay_population_v1.json");
    let model = Model::parse(
        &std::fs::read_to_string(&model_path)
            .map_err(|e| format!("{}: {e}", model_path.display()))?,
    )?;
    let mut known = db.current_paths()?;
    let mut active = std::collections::HashSet::new();
    let mut lib = Library::default();
    let mut history = Vec::<usize>::new();
    let mut pending = None;
    let mut reason = String::new();
    let mut feedback = None;
    let mut calibration = false;
    let mut question: Option<[usize; 3]> = None;
    let mut used = Vec::new();
    let mut index = 0;
    let mut count = 0;
    let mut refresh = true;
    let mut dirty = false;
    status(format!(
        "Radio {}. Preferences: {:.3?}",
        if on { "on" } else { "off" },
        profile.mean
    ));
    while !STOP.load(Ordering::Acquire) {
        let wait = if !calibration && (index < count || refresh) {
            0
        } else {
            150
        };
        let event = match rx.recv_timeout(Duration::from_millis(wait)) {
            Ok(op) => op,
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(_) => 0,
        };
        match event {
            10 => refresh = true,
            6 | 7 => {
                on = event == 6;
                if !on {
                    unsafe { host_cancel() };
                    pending = None;
                }
                status(format!("Radio {}", if on { "on" } else { "off" }));
            }
            1 | 2 => {
                if let Some((x, y)) = feedback.take() {
                    if current() == lib.paths[y] {
                        observe(
                            &journal,
                            &mut profile,
                            lib.transition(x, y),
                            Transition::default(),
                            if event == 1 { "fit" } else { "broke" },
                            &lib.paths[x],
                            &lib.paths[y],
                        )?;
                        PANEL.lock().unwrap().notice = if event == 1 {
                            "Saved: the transition fit."
                        } else {
                            "Saved: the transition broke the mood."
                        }
                        .into();
                    }
                } else {
                    status("No unrated NextPlay transition playing".into());
                }
            }
            5 => {
                observe(
                    &journal,
                    &mut profile,
                    Transition::default(),
                    Transition::default(),
                    "reset",
                    "",
                    "",
                )?;
                PANEL.lock().unwrap().notice = "Personal preferences reset.".into();
            }
            3 => {
                let mut p = PANEL.lock().unwrap();
                p.calibrating = true;
                p.next = "Radio paused during calibration".into();
                p.reason.clear();
                p.transition.clear();
                p.prompt.clear();
                drop(p);
                calibration = true;
                used.clear();
                question = None;
                unsafe { host_cancel() };
                pending = None;
                feedback = None;
            }
            20..=22 => {
                if let Some(q) = question {
                    let i = q[(event - 20) as usize];
                    unsafe {
                        host_preview(CString::new(lib.paths[i].as_str())?.as_ptr(), lib.starts[i]);
                    }
                }
            }
            23..=27 => {
                if let Some([x, a, b]) = question.take() {
                    let answer = ["A", "B", "both", "neither", "skip"][(event - 23) as usize];
                    observe(
                        &journal,
                        &mut profile,
                        lib.transition(x, a),
                        lib.transition(x, b),
                        answer,
                        &lib.paths[x],
                        &lib.paths[a],
                    )?;
                    used.push(lib.tracks[x].group);
                }
            }
            28 => {
                let mut p = PANEL.lock().unwrap();
                p.calibrating = false;
                p.prompt.clear();
                calibration = false;
                question = None;
                history.clear();
            }
            _ => {}
        }
        unsafe { host_preview_tick() };
        if calibration {
            if question.is_none() && used.len() < 5 {
                let pool: Vec<_> = lib
                    .pool
                    .iter()
                    .copied()
                    .filter(|&i| !used.contains(&lib.tracks[i].group))
                    .take(120)
                    .collect();
                question = nextplay::query(&lib.tracks, &pool, &profile);
                if question.is_none() {
                    PANEL.lock().unwrap().prompt =
                        "Close calibration and index more songs by different artists.".into();
                    used.resize(5, 0);
                } else {
                    PANEL.lock().unwrap().prompt = format!("Question {} of 5", used.len() + 1);
                }
            } else if used.len() == 5 && event >= 23 {
                PANEL.lock().unwrap().prompt =
                    "Calibration complete. Your answers are saved.".into();
            }
            continue;
        }
        if refresh {
            refresh = false;
            index = 0;
            count = unsafe { host_count() };
            let mut p = PANEL.lock().unwrap();
            p.total = count;
            p.scanned = 0;
            p.ready = 0;
            p.next = "Checking playlist…".into();
            p.reason.clear();
            p.transition.clear();
            active.clear();
            dirty = true;
        }
        if index < count {
            if let Err(e) = scan_one(&mut db, index, &mut known, &mut active) {
                eprintln!("NextPlay item {index}: {e}");
            }
            index += 1;
            PANEL.lock().unwrap().scanned = index;
            if index == count || index == 12 || index % 100 == 0 {
                dirty = true;
            }
        }
        if dirty && (index == count || index == 12 || index % 100 == 0) {
            dirty = false;
            let old_paths = std::mem::take(&mut lib.paths);
            if active.is_empty() {
                lib = Library::default();
            } else {
                db.predict(&model)?;
                match Library::load(&file, &active) {
                    Ok(l) => lib = l,
                    Err(e) => {
                        status(format!("Index: {e}"));
                        lib = Library::default();
                    }
                }
            }
            let remap = |i: usize| {
                lib.paths
                    .iter()
                    .position(|s| s == &old_paths[i])
                    .filter(|j| lib.pool.contains(j))
            };
            history = history.into_iter().filter_map(remap).collect();
            if pending.is_some() && pending.and_then(remap).is_none() {
                unsafe { host_cancel() };
            }
            pending = pending.and_then(remap);
            feedback = feedback.and_then(|(x, y)| Some((remap(x)?, remap(y)?)));
            status(format!(
                "Indexed {} active tracks. Radio {}",
                lib.pool.len(),
                if on { "on" } else { "off" }
            ));
        }
        let path = current();
        let playing = lib.pool.iter().copied().find(|&i| lib.paths[i] == path);
        let mut idle = "No compatible pick · normal playback continues";
        if !on || playing.is_none() {
            idle = if !on {
                "Choose Playback → Shuffle → NextPlay Radio."
            } else if count == 0 {
                "Open a playlist of local songs."
            } else if lib.pool.is_empty() && index < count {
                "Waiting for indexed songs…"
            } else if lib.pool.is_empty() {
                "No playable songs indexed."
            } else {
                "Play an indexed song from this playlist."
            };
            history.clear();
            feedback = None;
            pending = None;
        } else if let Some(i) = playing {
            if history.last() != Some(&i) {
                feedback = history
                    .last()
                    .copied()
                    .filter(|_| pending == Some(i))
                    .map(|x| (x, i));
                if feedback.is_some() {
                    PANEL.lock().unwrap().notice.clear();
                    eprintln!("NextPlay: transition started: {}", lib.titles[i]);
                }
                pending = None;
                history.push(i);
                if history.len() > 30 {
                    history.remove(0);
                }
            }
            if pending.is_none() {
                let mut pool = lib.pool.clone();
                let mut stmt=journal.prepare("SELECT dst FROM nextplay_feedback WHERE src=? AND answer='broke' AND id>coalesce((SELECT max(id) FROM nextplay_feedback WHERE answer='reset'),0)")?;
                for row in stmt.query_map([&path], |r| r.get::<_, String>(0))? {
                    let reject = row?;
                    pool.retain(|&j| lib.paths[j] != reject);
                }
                if let Some(j) = nextplay::radio(&lib.tracks, &history, &pool, &profile) {
                    if unsafe {
                        host_enqueue(
                            CString::new(path)?.as_ptr(),
                            CString::new(lib.paths[j].as_str())?.as_ptr(),
                        )
                    } != 0
                    {
                        pending = Some(j);
                        let t = lib.transition(i, j);
                        let mood = if -t.axes[0] <= 0.5 {
                            "Similar mood"
                        } else if -t.axes[0] <= 1.5 {
                            "Some change in mood"
                        } else {
                            "Larger mood change"
                        };
                        let energy = if t.axes[2] > 0.4 {
                            "higher energy"
                        } else if t.axes[2] < -0.4 {
                            "lower energy"
                        } else {
                            "steady energy"
                        };
                        reason = format!("{mood} · {energy}");
                        status(format!(
                            "Queued {} → {}: {}",
                            lib.titles[i],
                            lib.titles[j],
                            nextplay::explanation(lib.transition(i, j), &profile)
                        ));
                    } else {
                        idle = "Waiting for the player queue to clear.";
                    }
                }
            }
        }
        let mut p = PANEL.lock().unwrap();
        p.on = on;
        p.ready = lib.pool.len();
        p.next = pending
            .map(|j| lib.titles[j].clone())
            .unwrap_or_else(|| idle.into());
        p.reason = if pending.is_some() {
            reason.clone()
        } else {
            String::new()
        };
        p.transition = feedback
            .map(|(a, b)| format!("{} → {}", lib.titles[a], lib.titles[b]))
            .unwrap_or_default();
    }
    Ok(())
}

unsafe extern "C" {
    fn host_load(api: *mut c_void) -> *mut c_void;
    fn host_count() -> i32;
    fn host_item(
        index: i32,
        path: *mut c_char,
        artist: *mut c_char,
        title: *mut c_char,
    ) -> *mut c_void;
    fn host_unref(item: *mut c_void);
    fn host_open(item: *mut c_void, fmt: *mut i32) -> *mut c_void;
    fn host_read(info: *mut c_void, data: *mut f32) -> i32;
    fn host_close(info: *mut c_void);
    fn host_current(path: *mut c_char) -> i32;
    fn host_enqueue(current: *const c_char, path: *const c_char) -> i32;
    fn host_preview(path: *const c_char, start: i32) -> i32;
    fn host_preview_tick();
    fn host_cancel();
}

/// # Safety
/// `api` must be a valid DeaDBeeF `DB_functions_t` pointer supplied by the host loader.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ddb_nextplay_load(api: *mut c_void) -> *mut c_void {
    unsafe { host_load(api) }
}
/// # Safety
/// `api` must be a valid DeaDBeeF `DB_functions_t` pointer supplied by the host loader.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn libddb_nextplay_load(api: *mut c_void) -> *mut c_void {
    unsafe { host_load(api) }
}

struct Item(*mut c_void);
impl Drop for Item {
    fn drop(&mut self) {
        unsafe { host_unref(self.0) }
    }
}
struct Decoder(*mut c_void);
impl Drop for Decoder {
    fn drop(&mut self) {
        unsafe { host_close(self.0) }
    }
}
fn text(buf: &[c_char]) -> String {
    unsafe { CStr::from_ptr(buf.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}
fn normalize(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn decode(item: &Item) -> Result<AudioBuffer> {
    let mut fmt = [0; 3];
    let ptr = unsafe { host_open(item.0, fmt.as_mut_ptr()) };
    if ptr.is_null() {
        return Err("decoder unavailable".into());
    }
    let decoder = Decoder(ptr);
    let [rate, count, mask] = fmt;
    let layout = match (count, mask) {
        (1, _) => AnalysisChannelLayout::Mono,
        (2, _) => AnalysisChannelLayout::Stereo,
        (6, 63 | 1551) => AnalysisChannelLayout::FivePointOne,
        (8, 1599) => AnalysisChannelLayout::SevenPointOne,
        _ => AnalysisChannelLayout::Unsupported,
    };
    let channels = count as usize;
    let mut pcm = vec![Vec::new(); channels];
    let mut block = vec![0f32; 4096 * channels];
    loop {
        if STOP.load(Ordering::Relaxed) {
            return Err("stopping".into());
        }
        let n = unsafe { host_read(decoder.0, block.as_mut_ptr()) };
        if n == 0 {
            break;
        }
        if n < 0 || n as usize > block.len() || !(n as usize).is_multiple_of(channels) {
            return Err("invalid PCM block".into());
        }
        for frame in block[..n as usize].chunks_exact(channels) {
            for (ch, &v) in pcm.iter_mut().zip(frame) {
                ch.push(v)
            }
        }
        if pcm[0].len() * channels > 64_000_000
            || pcm[0].len() * channels * 48000 / rate as usize > 64_000_000
        {
            return Err("PCM budget exceeded".into());
        }
    }
    drop(decoder);
    if pcm[0].len() < 10 * rate as usize {
        return Err("short clip".into());
    }
    for channel in &mut pcm {
        if rate as u32 != ANALYSIS_SAMPLE_RATE {
            *channel = resample(channel, rate as usize);
        }
    }
    let samples = (0..pcm[0].len())
        .map(|i| pcm.iter().map(|c| c[i]).sum::<f32>() / count as f32)
        .collect();
    Ok(AudioBuffer {
        sample_rate: ANALYSIS_SAMPLE_RATE,
        source_channels: count as u16,
        channel_samples: pcm,
        channel_layout: layout,
        samples,
    })
}

// Polyphase windowed sinc, with cutoff lowered before decimation.
fn resample(input: &[f32], rate: usize) -> Vec<f32> {
    let dst = ANALYSIS_SAMPLE_RATE as usize;
    let cutoff = (dst as f64 / rate as f64).min(1.) * 0.95;
    let phases: Vec<[f32; 32]> = (0..512)
        .map(|p| {
            let mut taps = std::array::from_fn(|i| {
                let x = (i as f64 - 15. - p as f64 / 512.) * std::f64::consts::PI;
                let sinc = if x == 0. {
                    cutoff
                } else {
                    (cutoff * x).sin() / x
                };
                (sinc * (1. + (x / 16.).cos())) as f32
            });
            let sum = taps.iter().sum::<f32>();
            for t in &mut taps {
                *t /= sum;
            }
            taps
        })
        .collect();
    (0..input.len() * dst / rate)
        .map(|i| {
            let pos = i * rate;
            let offset = pos / dst;
            let kernel = &phases[pos % dst * 512 / dst];
            if offset >= 15 && offset + 16 < input.len() {
                kernel
                    .iter()
                    .zip(&input[offset - 15..])
                    .map(|(w, x)| w * x)
                    .sum()
            } else {
                kernel
                    .iter()
                    .enumerate()
                    .map(|(k, w)| w * input[(offset + k).saturating_sub(15).min(input.len() - 1)])
                    .sum()
            }
        })
        .collect()
}

#[test]
fn rate_conversion_preserves_dc_and_rejects_ultrasound() {
    let out = resample(&vec![0.3; 4410], 44100);
    assert_eq!(out.len(), 4800);
    assert!(out.iter().all(|x| (x - 0.3).abs() < 1e-5));
    let out = resample(
        &(0..9600)
            .map(|i| if i % 2 == 0 { 1. } else { -1. })
            .collect::<Vec<_>>(),
        96000,
    );
    assert!(out[20..4780].iter().all(|x| x.abs() < 0.01));
}
