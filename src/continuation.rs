use crate::nextplay::{Edge, Track};
#[cfg(feature = "ffmpeg")]
use crate::{nextplay, personal::Profile};
use rusqlite::{Connection, params};
#[cfg(feature = "ffmpeg")]
use rusqlite::{OpenFlags, TransactionBehavior};
use std::path::Path;
#[cfg(feature = "ffmpeg")]
use std::{ffi::OsString, process::Command};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Freeze the feature snapshot and identity components before collecting feedback.
#[cfg(feature = "ffmpeg")]
fn init(store: &Path, catalog: &Path) -> Result<()> {
    if !catalog.is_file() {
        return Err("missing catalog".into());
    }
    std::fs::File::create_new(store)?;
    let mut db = Connection::open(store)?;
    snapshot(&mut db, catalog)
}
pub fn snapshot(db: &mut Connection, catalog: &Path) -> Result<()> {
    db.execute(
        "ATTACH DATABASE ? AS src",
        [catalog
            .canonicalize()?
            .to_str()
            .ok_or("invalid catalog path")?],
    )?;
    let tx = db.transaction()?;
    tx.execute_batch("CREATE TABLE library AS SELECT row_number() OVER(ORDER BY path)-1 id,path,artist,title,fingerprint,acoustic_signature,chromaprint_60s,weights_sha256,
        valence,arousal,uncertainty,b.tempo,pulse_clarity,p.brightness,roughness,
        i.loudness entry_db,i.brightness entry_color,i.chroma_f32le entry_chroma,
        o.loudness exit_db,o.brightness exit_color,o.chroma_f32le exit_chroma,
        b.start_seconds body,b.duration_seconds span,o.start_seconds+o.duration_seconds ending,
        0 component,0 recording,0 verified FROM src.tracks t JOIN src.population_predictions p ON p.track_path=t.path
        JOIN src.track_summaries b ON b.track_path=t.path AND b.role='body'
        JOIN src.track_summaries i ON i.track_path=t.path AND i.role='intro'
        JOIN src.track_summaries o ON o.track_path=t.path AND o.role='outro'
        WHERE t.feature_version='explicit-v1.5' AND artist<>'' AND title<>'';
        CREATE UNIQUE INDEX ids ON library(id);
        CREATE TABLE continuation(id INTEGER PRIMARY KEY,kind TEXT,x INTEGER,a INTEGER,b INTEGER,source INTEGER,personal INTEGER,answer TEXT,created INTEGER DEFAULT(unixepoch()),answered INTEGER);
        CREATE UNIQUE INDEX pending ON continuation((1)) WHERE answer IS NULL;")?;
    let count: i64 = tx.query_row(
        "SELECT count(distinct weights_sha256) FROM library",
        [],
        |r| r.get(0),
    )?;
    if count != 1 {
        return Err("missing or mixed population predictions".into());
    }
    let mut identities = Vec::new();
    let mut stmt=tx.prepare("SELECT artist,title,fingerprint,acoustic_signature,chromaprint_60s FROM library ORDER BY id")?;
    for row in stmt.query_map([], |r| {
        let bytes: Option<Vec<u8>> = r.get(4)?;
        let frames = bytes
            .unwrap_or_default()
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, Option<String>>(3)?,
            frames,
        ))
    })? {
        identities.push(row?);
    }
    drop(stmt);
    let mut groups: Vec<_> = (0..identities.len()).collect();
    let mut recordings = groups.clone();
    for (i, (artist, title, file, sig, frames)) in identities.iter().enumerate() {
        for (j, (a, t, f, s, v)) in identities[..i].iter().enumerate() {
            let same = file == f
                || if frames.len().min(v.len()) >= 160 {
                    crate::catalog::same_recording(frames, v)
                } else {
                    artist == a && title == t
                        || (title == t
                            && sig == s
                            && s.as_ref().is_some_and(|s| !s.ends_with("unavailable")))
                };
            if same || artist == a {
                merge(&mut groups, i, j);
            }
            if same {
                merge(&mut recordings, i, j);
            }
        }
    }
    for (id, identity) in identities.iter().enumerate() {
        tx.execute(
            "UPDATE library SET component=?,recording=?,verified=? WHERE id=?",
            params![
                groups[id] as i64,
                recordings[id] as i64,
                identity.4.len() >= 160,
                id as i64
            ],
        )?;
    }
    let mut textures = Vec::new();
    let mut features=tx.prepare("SELECT d.data,c.name,c.value FROM library l JOIN src.descriptor_sequences d ON d.track_path=l.path AND d.window_start_seconds=l.body AND d.name='mfcc' JOIN src.concepts c ON c.track_path=l.path AND c.window_start_seconds=l.body WHERE l.id=? AND c.name IN ('dynamics_db','loudness_dbfs','onset_peak_rate','rhythmic_activity_onsets_per_second','spectral_contrast','tonal_clarity') ORDER BY c.name")?;
    for i in 0..identities.len() {
        let mut rows = features.query([i as i64])?;
        let mut x = [0.; 30];
        for k in 0..6 {
            let row = rows.next()?.ok_or("missing body descriptors")?;
            x[24 + k] = row.get::<_, Option<f64>>(2)?.unwrap_or_default();
            if k == 0 {
                let data: Vec<u8> = row.get(0)?;
                if data.is_empty() || !data.len().is_multiple_of(52) {
                    return Err("invalid MFCC frames".into());
                }
                let n = (data.len() / 52) as f64;
                for frame in data.chunks_exact(52) {
                    for (j, b) in frame[4..].chunks_exact(4).enumerate() {
                        let v = f32::from_le_bytes(b.try_into()?) as f64;
                        x[j] += v / n;
                        x[j + 12] += v * v / n;
                    }
                }
                for j in 0..12 {
                    x[j + 12] = (x[j + 12] - x[j] * x[j]).max(0.).sqrt();
                }
            }
        }
        textures.push(x);
    }
    drop(features);
    for j in 0..30 {
        let n = textures.len() as f64;
        let mean = textures.iter().map(|x| x[j]).sum::<f64>() / n;
        let sd = (textures.iter().map(|x| (x[j] - mean).powi(2)).sum::<f64>() / n)
            .sqrt()
            .max(1e-8);
        for x in &mut textures {
            x[j] = ((x[j] - mean) / sd).clamp(-3., 3.);
        }
    }
    tx.execute(
        "CREATE TABLE radio_texture(id INTEGER PRIMARY KEY,data BLOB NOT NULL)",
        [],
    )?;
    for (id, x) in textures.iter().enumerate() {
        let bytes: Vec<_> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        tx.execute(
            "INSERT INTO radio_texture VALUES(?,?)",
            params![id as i64, bytes],
        )?;
    }
    tx.commit()?;
    Ok(())
}
fn merge(groups: &mut [usize], i: usize, j: usize) {
    let (a, b) = (groups[i], groups[j]);
    for g in groups {
        if *g == a {
            *g = b;
        }
    }
}
fn edge(r: &rusqlite::Row, offset: usize) -> rusqlite::Result<Edge> {
    let data: Vec<u8> = r.get(offset + 2)?;
    if data.len() != 48 {
        return Err(rusqlite::Error::InvalidQuery);
    }
    let mut chroma = [0.; 12];
    for (v, b) in chroma.iter_mut().zip(data.chunks_exact(4)) {
        *v = f32::from_le_bytes(b.try_into().unwrap()) as f64;
    }
    Ok(Edge {
        db: r.get::<_, Option<f64>>(offset)?.unwrap_or(-60.),
        brightness: r.get::<_, Option<f64>>(offset + 1)?.unwrap_or_default(),
        chroma,
    })
}
#[cfg(feature = "ffmpeg")]
struct Trial {
    id: usize,
    kind: String,
    x: usize,
    a: usize,
    b: usize,
    answer: Option<String>,
}
pub fn load_tracks(db: &Connection) -> Result<(Vec<Track>, Vec<bool>)> {
    let mut verified = vec![];
    let mut stmt=db.prepare("SELECT component,recording,valence,arousal,uncertainty,tempo,pulse_clarity,brightness,roughness,entry_db,entry_color,entry_chroma,exit_db,exit_color,exit_chroma,verified FROM library ORDER BY id")?;
    let mut tracks = stmt
        .query_map([], |r| {
            verified.push(r.get::<_, bool>(15)?);
            Ok(Track {
                group: r.get::<_, u32>(0)? as usize,
                recording: r.get::<_, u32>(1)? as usize,
                valence: r.get(2)?,
                arousal: r.get(3)?,
                uncertainty: r.get(4)?,
                tempo: r.get::<_, Option<f64>>(5)?.unwrap_or_default(),
                pulse: r.get(6)?,
                brightness: r.get(7)?,
                roughness: r.get(8)?,
                texture: [0.; 30],
                intro: edge(r, 9)?,
                outro: edge(r, 12)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    if db.query_row(
        "SELECT count(*) FROM sqlite_master WHERE name='radio_texture'",
        [],
        |r| r.get::<_, bool>(0),
    )? {
        let mut stmt = db.prepare("SELECT id,data FROM radio_texture")?;
        let mut rows = stmt.query([])?;
        while let Some(row) = rows.next()? {
            let data: Vec<u8> = row.get(1)?;
            if data.len() != 240 {
                return Err("invalid texture".into());
            }
            let track = tracks
                .get_mut(row.get::<_, u32>(0)? as usize)
                .ok_or("invalid texture id")?;
            for (x, b) in track.texture.iter_mut().zip(data.chunks_exact(8)) {
                *x = f64::from_le_bytes(b.try_into()?);
            }
        }
    }
    Ok((tracks, verified))
}
#[cfg(feature = "ffmpeg")]
fn next(db: &Connection, radio: bool) -> Result<()> {
    let (tracks, verified) = load_tracks(db)?;
    let mut stmt = db.prepare("SELECT id,kind,x,a,b,answer FROM continuation ORDER BY id")?;
    let trials = stmt
        .query_map([], |r| {
            Ok(Trial {
                id: r.get::<_, u32>(0)? as usize,
                kind: r.get(1)?,
                x: r.get::<_, u32>(2)? as usize,
                a: r.get::<_, u32>(3)? as usize,
                b: r.get::<_, u32>(4)? as usize,
                answer: r.get(5)?,
            })
        })?
        .collect::<rusqlite::Result<Vec<_>>>()?;
    let mut p = Profile::default();
    let mut history = vec![];
    let mut used = vec![];
    let mut held = vec![];
    let mut n = 0;
    for t in &trials {
        if t.x.max(t.a).max(t.b) >= tracks.len() {
            return Err("invalid trial index".into());
        }
        let Some(answer) = t.answer.as_deref() else {
            return show(t, &tracks, &p, n, held.len(), history.len());
        };
        let u = tracks[t.x].transition(&tracks[t.a]);
        match t.kind.as_str() {
            "train" => {
                p.pair(u, tracks[t.x].transition(&tracks[t.b]), answer)?;
                used.extend([t.x, t.a, t.b].map(|i| tracks[i].group));
                n += 1;
            }
            "repeat" => n += 1,
            "blind" => held.push(tracks[t.x].group),
            "radio" => {
                if history.is_empty() {
                    history.push(t.x);
                }
                history.push(t.a);
                if answer != "skip" {
                    p.feedback(u, answer == "fit");
                }
            }
            _ => return Err("invalid trial".into()),
        }
    }
    let mut pool: Vec<_> = (0..tracks.len())
        .filter(|&i| verified[i] && !used.contains(&tracks[i].group))
        .collect();
    let flip: bool = db.query_row("SELECT random()<0", [], |r| r.get(0))?;
    let mut source = None;
    let mut personal = None;
    let (kind, [x, mut a, mut b]) = if radio || !history.is_empty() {
        pool = (0..tracks.len()).collect();
        if history.is_empty() {
            history.push(
                pool.iter()
                    .copied()
                    .filter(|&i| tracks[i].uncertainty < 3.)
                    .max_by_key(|&i| nextplay::eligible(&tracks, &[i], &pool).len())
                    .ok_or("no radio seed")?,
            );
        }
        let last = *history.last().unwrap();
        if db.query_row(
            "SELECT count(*) FROM sqlite_master WHERE name='prior_breaks'",
            [],
            |r| r.get::<_, bool>(0),
        )? {
            let mut rejected = db.prepare("SELECT a FROM prior_breaks WHERE x=?")?;
            for row in rejected.query_map([last as i64], |r| r.get::<_, u32>(0))? {
                let id = row? as usize;
                pool.retain(|&i| i != id);
            }
        }
        pool.retain(|&i| {
            !trials.iter().any(|t| {
                t.kind == "radio" && t.x == last && t.a == i && t.answer.as_deref() == Some("broke")
            })
        });
        let a = nextplay::radio(&tracks, &history, &pool, &p).ok_or("no compatible next track")?;
        ("radio", [*history.last().unwrap(), a, a])
    } else if n < 9 {
        if let Some(index) = match n {
            4 => Some(0),
            6 => Some(2),
            8 => Some(1),
            _ => None,
        } {
            let t = &trials[index];
            source = Some(t.id as i64);
            ("repeat", [t.x, t.a, t.b])
        } else {
            (
                "train",
                nextplay::query(&tracks, &pool, &p).ok_or("no verified calibration pair")?,
            )
        }
    } else {
        if held.len() >= 10 {
            println!("done");
            return Ok(());
        }
        let mut pick = None;
        for &x in &pool {
            if held.contains(&tracks[x].group) || tracks[x].uncertainty > 5. {
                continue;
            }
            let options = nextplay::eligible(&tracks, &[x], &pool);
            if let (Some(a), Some(b)) = (
                nextplay::best(&options, &p),
                nextplay::best(&options, &Profile::default()),
            ) {
                if tracks[a].group != tracks[b].group {
                    pick = Some([x, a, b]);
                    break;
                }
            }
        }
        let Some(pair) = pick else {
            println!("done");
            return Ok(());
        };
        personal = Some(if flip { "B" } else { "A" });
        ("blind", pair)
    };
    if flip {
        std::mem::swap(&mut a, &mut b);
    }
    db.execute(
        "INSERT INTO continuation(kind,x,a,b,source,personal) VALUES(?,?,?,?,?,?)",
        params![kind, x as i64, a as i64, b as i64, source, personal],
    )?;
    show(
        &Trial {
            id: db.last_insert_rowid() as usize,
            kind: kind.into(),
            x,
            a,
            b,
            answer: None,
        },
        &tracks,
        &p,
        n,
        held.len(),
        history.len(),
    )
}
#[cfg(feature = "ffmpeg")]
fn show(t: &Trial, tracks: &[Track], p: &Profile, n: usize, h: usize, r: usize) -> Result<()> {
    let id = t.id;
    match t.kind.as_str() {
        "radio" => println!(
            "radio\t{id}\t{}\t{}",
            r.max(1),
            nextplay::explanation(tracks[t.x].transition(&tracks[t.a]), p)
        ),
        "blind" => println!("blind\t{id}\t{}", h + 1),
        _ => println!("calibration\t{id}\t{}", n + 1),
    }
    Ok(())
}
#[cfg(feature = "ffmpeg")]
fn audio(db: &Connection, id: u32, slot: &str, role: &str) -> Result<()> {
    let col = match slot {
        "X" => "x",
        "A" => "a",
        "B" => "b",
        _ => return Err("invalid slot".into()),
    };
    let (path,body,span,end,kind):(String,f64,f64,f64,String)=db.query_row(&format!("SELECT path,body,span,ending,kind FROM library l JOIN continuation c ON l.id=c.{col} WHERE c.id=? AND answer IS NULL"),[id],|r|Ok((r.get(0)?,r.get(1)?,r.get(2)?,r.get(3)?,r.get(4)?)))?;
    let (start, len) = match role {
        "body" => (body, span.min(10.)),
        "intro" if slot != "X" => (0., 6.),
        "outro" if slot == "X" => ((end - 6.).max(0.), 6.),
        "full" if kind == "radio" => (0., end),
        _ => return Err("invalid excerpt".into()),
    };
    let status = Command::new("ffmpeg")
        .args(["-v", "error", "-nostdin", "-ss", &start.to_string(), "-i"])
        .arg(Path::new(&path).canonicalize()?)
        .args([
            "-t",
            &len.to_string(),
            "-vn",
            "-ac",
            "2",
            "-ar",
            "44100",
            "-f",
            "wav",
            "pipe:1",
        ])
        .status()?;
    if !status.success() {
        return Err("audio unavailable".into());
    }
    Ok(())
}
#[cfg(feature = "ffmpeg")]
pub fn run(args: &[OsString]) -> Result<()> {
    let op = args[0].to_str().ok_or("invalid operation")?;
    let store = Path::new(&args[1]);
    let arg = |i: usize| {
        args.get(i)
            .and_then(|x| x.to_str())
            .ok_or("missing argument")
    };
    if op == "init" {
        return init(store, Path::new(arg(2)?));
    }
    let mut db = Connection::open_with_flags(store, OpenFlags::SQLITE_OPEN_READ_WRITE)?;
    if op == "audio" {
        return audio(&db, arg(2)?.parse()?, arg(3)?, arg(4)?);
    }
    let tx = db.transaction_with_behavior(TransactionBehavior::Immediate)?;
    match op {
        "ask" | "radio" => next(&tx, op == "radio")?,
        "answer" => {
            let id = arg(2)?.parse::<u32>()?;
            let choice = arg(3)?;
            if tx.execute("UPDATE continuation SET answer=?1,answered=unixepoch() WHERE id=?2 AND answer IS NULL AND (?1='skip' OR (kind='radio' AND ?1 IN ('fit','broke')) OR (kind!='radio' AND ?1 IN ('A','B','both','neither')))",params![choice,id])?!=1{return Err("stale or invalid answer".into());}
        }
        "report" => {
            let mut stmt=tx.prepare("SELECT t.kind, CASE WHEN t.answer='skip' THEN 'skip' WHEN t.kind='blind' AND t.answer IN ('A','B') THEN iif(t.answer=t.personal,'personal','population') WHEN t.kind='repeat' THEN CASE WHEN s.answer='skip' THEN 'unrated' WHEN t.answer=s.answer AND t.answer IN ('both','neither') OR t.answer IN ('A','B') AND s.answer IN ('A','B') AND iif(t.answer='A',t.a,t.b)=iif(s.answer='A',s.a,s.b) THEN 'consistent' ELSE 'changed' END ELSE t.answer END outcome,count(*) FROM continuation t LEFT JOIN continuation s ON s.id=t.source WHERE t.answer IS NOT NULL GROUP BY t.kind,outcome")?;
            for row in stmt.query_map([], |r| {
                Ok(format!(
                    "{} {}: {}",
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, u32>(2)?
                ))
            })? {
                println!("{}", row?);
            }
        }
        _ => return Err("unknown command".into()),
    }
    tx.commit()?;
    Ok(())
}
