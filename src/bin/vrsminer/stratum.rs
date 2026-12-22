use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::net::TcpStream;
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

#[derive(Clone, Debug)]
pub enum Json {
    Null,
    Bool(bool),
    Number(f64),
    Str(String),
    Array(Vec<Json>),
    Object(BTreeMap<String, Json>),
}

impl Json {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Number(n) if *n >= 0.0 => Some(*n as u64),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Json]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }
    pub fn get(&self, key: &str) -> Option<&Json> {
        match self {
            Json::Object(m) => m.get(key),
            _ => None,
        }
    }
}

pub fn parse_json(input: &str) -> Result<Json, String> {
    let bytes = input.as_bytes();
    let mut pos = 0usize;
    let val = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    Ok(val)
}

fn skip_ws(b: &[u8], pos: &mut usize) {
    while *pos < b.len() && b[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_value(b: &[u8], pos: &mut usize) -> Result<Json, String> {
    skip_ws(b, pos);
    if *pos >= b.len() {
        return Err("unexpected EOF".into());
    }
    match b[*pos] {
        b'n' if b[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(Json::Null)
        }
        b't' if b[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(Json::Bool(true))
        }
        b'f' if b[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(Json::Bool(false))
        }
        b'"' => parse_string(b, pos).map(Json::Str),
        b'[' => {
            *pos += 1;
            let mut arr = Vec::new();
            loop {
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b']' {
                    *pos += 1;
                    return Ok(Json::Array(arr));
                }
                arr.push(parse_value(b, pos)?);
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                } else if *pos < b.len() && b[*pos] == b']' {
                    *pos += 1;
                    return Ok(Json::Array(arr));
                } else {
                    return Err("expected ',' or ']'".into());
                }
            }
        }
        b'{' => {
            *pos += 1;
            let mut map = BTreeMap::new();
            loop {
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b'}' {
                    *pos += 1;
                    return Ok(Json::Object(map));
                }
                let k = parse_string(b, pos)?;
                skip_ws(b, pos);
                if *pos >= b.len() || b[*pos] != b':' {
                    return Err("expected ':'".into());
                }
                *pos += 1;
                let v = parse_value(b, pos)?;
                map.insert(k, v);
                skip_ws(b, pos);
                if *pos < b.len() && b[*pos] == b',' {
                    *pos += 1;
                } else if *pos < b.len() && b[*pos] == b'}' {
                    *pos += 1;
                    return Ok(Json::Object(map));
                } else {
                    return Err("expected ',' or '}'".into());
                }
            }
        }
        b'-' | b'0'..=b'9' => {
            let start = *pos;
            *pos += 1;
            while *pos < b.len()
                && (b[*pos].is_ascii_digit()
                    || matches!(b[*pos], b'.' | b'e' | b'E' | b'+' | b'-'))
            {
                *pos += 1;
            }
            let s = std::str::from_utf8(&b[start..*pos]).map_err(|e| e.to_string())?;
            let n: f64 = s.parse().map_err(|_| format!("invalid number: {s}"))?;
            Ok(Json::Number(n))
        }
        c => Err(format!("unexpected byte: {}", c as char)),
    }
}

fn parse_string(b: &[u8], pos: &mut usize) -> Result<String, String> {
    if *pos >= b.len() || b[*pos] != b'"' {
        return Err("expected '\"'".into());
    }
    *pos += 1;
    let mut out = String::new();
    while *pos < b.len() {
        let c = b[*pos];
        *pos += 1;
        if c == b'"' {
            return Ok(out);
        }
        if c == b'\\' {
            if *pos >= b.len() {
                return Err("unterminated escape".into());
            }
            let esc = b[*pos];
            *pos += 1;
            match esc {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'u' if *pos + 4 <= b.len() => {
                    let hex = std::str::from_utf8(&b[*pos..*pos + 4]).map_err(|e| e.to_string())?;
                    let code = u16::from_str_radix(hex, 16).map_err(|e| e.to_string())?;
                    if let Some(ch) = char::from_u32(code as u32) {
                        out.push(ch);
                    }
                    *pos += 4;
                }
                other => out.push(other as char),
            }
        } else {
            out.push(c as char);
        }
    }
    Err("unterminated string".into())
}

pub fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let s = s.trim();
    if s.len() % 2 != 0 {
        return Err("odd hex length".into());
    }
    let mut out = Vec::with_capacity(s.len() / 2);
    let b = s.as_bytes();
    for i in (0..b.len()).step_by(2) {
        let part = std::str::from_utf8(&b[i..i + 2]).map_err(|e| e.to_string())?;
        let byte = u8::from_str_radix(part, 16).map_err(|e| e.to_string())?;
        out.push(byte);
    }
    Ok(out)
}

pub fn encode_hex(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[derive(Clone, Debug)]
pub struct StratumJob {
    pub job_id: String,
    pub ntime_hex: String,
    pub extranonce1: Vec<u8>,
    pub target_le: [u8; 32],
    pub template: [u8; 1487],
}

pub enum StratumEvent {
    NewJob(Arc<StratumJob>),
    ShareResult { accepted: bool, reason: Option<String> },
    Disconnected(String),
}

pub struct ShareSubmission {
    pub job_id: String,
    pub ntime_hex: String,
    pub extranonce2: Vec<u8>,
    pub solution_1344: [u8; 1344],
}

#[derive(Clone)]
pub struct ShareSubmitter(Sender<ShareSubmission>);

impl ShareSubmitter {
    pub fn submit(&self, sub: ShareSubmission) {
        let _ = self.0.send(sub);
    }
}

pub struct StratumClient {
    pub submitter: ShareSubmitter,
    pub events: Receiver<StratumEvent>,
}

impl StratumClient {
    pub fn connect(url: &str, user: &str, pass: &str) -> Result<Self, String> {
        let addr = if let Some(rest) = url.strip_prefix("stratum+tcp://") {
            rest
        } else if url.starts_with("stratum+ssl://") || url.starts_with("stratum+tls://") {
            return Err(
                "TLS stratum is not enabled in this zero-dependency build; use a stratum+tcp:// port"
                    .into(),
            );
        } else {
            url
        };

        let (host, port) = addr
            .rsplit_once(':')
            .ok_or_else(|| format!("expected host:port, got '{addr}'"))?;

        let stream =
            TcpStream::connect(addr).map_err(|e| format!("failed to connect to {addr}: {e}"))?;
        let _ = stream.set_read_timeout(Some(Duration::from_secs(120)));

        let mut write_stream = stream
            .try_clone()
            .map_err(|e| format!("stream clone failed: {e}"))?;

        let subscribe = format!(
            "{{\"id\":1,\"method\":\"mining.subscribe\",\"params\":[\"vrsminer/0.1\",null,\"{host}\",\"{port}\"]}}\n"
        );
        write_stream
            .write_all(subscribe.as_bytes())
            .map_err(|e| e.to_string())?;

        let authorize = format!(
            "{{\"id\":2,\"method\":\"mining.authorize\",\"params\":[\"{user}\",\"{pass}\"]}}\n"
        );
        write_stream
            .write_all(authorize.as_bytes())
            .map_err(|e| e.to_string())?;

        let (event_tx, event_rx) = mpsc::channel();
        let (submit_tx, submit_rx) = mpsc::channel::<ShareSubmission>();

        let user_owned = user.to_string();
        thread::spawn(move || {
            let mut next_id = 10u64;
            while let Ok(sub) = submit_rx.recv() {
                let id = next_id;
                next_id += 1;
                let msg = format!(
                    "{{\"id\":{id},\"method\":\"mining.submit\",\"params\":[\"{}\",\"{}\",\"{}\",\"{}\",\"fd4005{}\"]}}\n",
                    user_owned,
                    sub.job_id,
                    sub.ntime_hex,
                    encode_hex(&sub.extranonce2),
                    encode_hex(&sub.solution_1344)
                );
                if write_stream.write_all(msg.as_bytes()).is_err() {
                    break;
                }
            }
        });

        thread::spawn(move || {
            let mut reader = BufReader::new(stream);
            let mut extranonce1 = Vec::new();
            let mut target_le = [0xffu8; 32];
            target_le[31] = 0x00;
            let mut last_job: Option<StratumJob> = None;

            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) => {
                        let _ = event_tx.send(StratumEvent::Disconnected("EOF from pool".into()));
                        break;
                    }
                    Ok(_) => {
                        let trimmed = line.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        let Ok(msg) = parse_json(trimmed) else {
                            continue;
                        };

                        if let Some(method) = msg.get("method").and_then(|v| v.as_str()) {
                            let params = msg.get("params").and_then(|v| v.as_array());
                            match method {
                                "mining.set_target" => {
                                    if let Some(p) =
                                        params.and_then(|a| a.first()).and_then(|v| v.as_str())
                                    {
                                        if let Ok(mut bytes) = decode_hex(p) {
                                            if bytes.len() == 32 {
                                                bytes.reverse();
                                                target_le.copy_from_slice(&bytes);
                                                println!("[stratum] target set: {p}");
                                                if let Some(ref mut job) = last_job {
                                                    job.target_le = target_le;
                                                    let _ = event_tx.send(StratumEvent::NewJob(
                                                        Arc::new(job.clone()),
                                                    ));
                                                }
                                            }
                                        }
                                    }
                                }
                                "mining.set_difficulty" => {
                                    if let Some(d) =
                                        params.and_then(|a| a.first()).and_then(|v| v.as_f64())
                                    {
                                        println!("[stratum] pool difficulty: {d}");
                                    }
                                }
                                "mining.notify" => {
                                    if let Some(p) = params {
                                        match build_job(p, &extranonce1, target_le) {
                                            Ok(job) => {
                                                last_job = Some(job.clone());
                                                let _ = event_tx
                                                    .send(StratumEvent::NewJob(Arc::new(job)));
                                            }
                                            Err(e) => {
                                                eprintln!("[stratum] ignored notify: {e}");
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        } else if let Some(id) = msg.get("id").and_then(|v| v.as_u64()) {
                            let err = msg.get("error");
                            let has_err = err.is_some() && !matches!(err, Some(Json::Null));
                            if id == 1 {
                                if let Some(res) = msg.get("result").and_then(|v| v.as_array()) {
                                    if let Some(xn1_hex) = res.get(1).and_then(|v| v.as_str()) {
                                        if let Ok(xn1) = decode_hex(xn1_hex) {
                                            extranonce1 = xn1;
                                            println!("[stratum] subscribed, extranonce1={xn1_hex}");
                                        }
                                    }
                                }
                            } else if id == 2 {
                                let ok = msg
                                    .get("result")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                if ok && !has_err {
                                    println!("[stratum] authorized");
                                } else {
                                    let _ = event_tx.send(StratumEvent::Disconnected(format!(
                                        "authorization failed: {trimmed}"
                                    )));
                                    break;
                                }
                            } else if id >= 10 {
                                let ok = msg
                                    .get("result")
                                    .and_then(|v| v.as_bool())
                                    .unwrap_or(false);
                                let reason = if has_err {
                                    Some(trimmed.to_string())
                                } else {
                                    None
                                };
                                let _ = event_tx.send(StratumEvent::ShareResult {
                                    accepted: ok && !has_err,
                                    reason,
                                });
                            }
                        }
                    }
                    Err(e) => {
                        let _ = event_tx.send(StratumEvent::Disconnected(e.to_string()));
                        break;
                    }
                }
            }
        });

        Ok(Self {
            submitter: ShareSubmitter(submit_tx),
            events: event_rx,
        })
    }
}

fn build_job(params: &[Json], extranonce1: &[u8], target_le: [u8; 32]) -> Result<StratumJob, String> {
    if params.len() < 9 {
        return Err(format!("expected 9 notify params, got {}", params.len()));
    }
    let job_id = params[0].as_str().ok_or("bad job_id")?.to_string();
    let version = decode_hex(params[1].as_str().ok_or("bad version")?)?;
    let prev = decode_hex(params[2].as_str().ok_or("bad prev")?)?;
    let merkle = decode_hex(params[3].as_str().ok_or("bad merkle")?)?;
    let sapling = decode_hex(params[4].as_str().ok_or("bad sapling")?)?;
    let ntime_hex = params[5].as_str().ok_or("bad ntime")?.to_string();
    let ntime = decode_hex(&ntime_hex)?;
    let nbits = decode_hex(params[6].as_str().ok_or("bad nbits")?)?;
    let sol_raw = decode_hex(params[8].as_str().ok_or("bad solution")?)?;

    if version.len() != 4
        || prev.len() != 32
        || merkle.len() != 32
        || sapling.len() != 32
        || ntime.len() != 4
        || nbits.len() != 4
    {
        return Err("unexpected header field length in notify".into());
    }

    let sol_bytes = if sol_raw.len() == 1347 && sol_raw[0..3] == [0xfd, 0x40, 0x05] {
        &sol_raw[3..]
    } else if sol_raw.len() <= 1344 {
        &sol_raw[..]
    } else {
        return Err(format!("unexpected solution length {}", sol_raw.len()));
    };

    let mut template = [0u8; 1487];
    template[0..4].copy_from_slice(&version);
    template[4..36].copy_from_slice(&prev);
    template[36..68].copy_from_slice(&merkle);
    template[68..100].copy_from_slice(&sapling);
    template[100..104].copy_from_slice(&ntime);
    template[104..108].copy_from_slice(&nbits);

    let xn1_len = extranonce1.len().min(32);
    template[108..108 + xn1_len].copy_from_slice(&extranonce1[..xn1_len]);
    template[140..143].copy_from_slice(&[0xfd, 0x40, 0x05]);
    template[143..143 + sol_bytes.len()].copy_from_slice(sol_bytes);

    let tail_xn1 = xn1_len.min(5);
    template[1472..1472 + tail_xn1].copy_from_slice(&extranonce1[..tail_xn1]);

    Ok(StratumJob {
        job_id,
        ntime_hex,
        extranonce1: extranonce1[..xn1_len].to_vec(),
        target_le,
        template,
    })
}