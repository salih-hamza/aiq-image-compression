//! Training samples: one record per sampled 8x8 block, labelled by the oracle.
//!
//! Record (little endian): f[64] f32 | kind q left above label n pad pad (u8) |
//! regret[8] f32 | mean f32 | global f32

use std::io::{self, Read, Write};

/// Table-set size the record format holds (the v3 data files: 8). Kept separate from
/// `quant::MAX_MODES` so the existing files stay readable.
pub const DATA_MODES: usize = 8;
const MAX_MODES: usize = DATA_MODES;

pub const REC: usize = 64 * 4 + 8 + MAX_MODES * 4 + 4 + 4;

#[derive(Clone, Debug)]
pub struct Sample {
    /// |coef| / reference step (raster order); [0] = |DC - prediction| / step
    pub f: [f32; 64],
    /// block brightness 0..1
    pub mean: f32,
    /// image-level texture feature (0 for SSE / chroma)
    pub global: f32,
    pub kind: u8,
    pub q: u8,
    /// number of modes in the table set
    pub n: u8,
    /// neighbour modes, MAX_MODES = none
    pub left: u8,
    pub above: u8,
    /// oracle choice
    pub label: u8,
    /// extra cost (in bits) of choosing each mode instead of the best one (first n used)
    pub regret: [f32; MAX_MODES],
}

impl Sample {
    pub fn write_to(&self, out: &mut Vec<u8>) {
        for v in &self.f {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&[self.kind, self.q, self.left, self.above, self.label, self.n, 0, 0]);
        for v in &self.regret {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.mean.to_le_bytes());
        out.extend_from_slice(&self.global.to_le_bytes());
    }

    pub fn read_from(b: &[u8]) -> Sample {
        let f32at = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let mut f = [0f32; 64];
        for (i, v) in f.iter_mut().enumerate() {
            *v = f32at(i * 4);
        }
        let o = 256;
        let mut regret = [0f32; MAX_MODES];
        for (i, v) in regret.iter_mut().enumerate() {
            *v = f32at(o + 8 + i * 4);
        }
        let r = o + 8 + MAX_MODES * 4;
        Sample {
            f,
            mean: f32at(r),
            global: f32at(r + 4),
            kind: b[o],
            q: b[o + 1],
            left: b[o + 2],
            above: b[o + 3],
            label: b[o + 4],
            n: b[o + 5],
            regret,
        }
    }
}

pub fn append(w: &mut impl Write, samples: &[Sample]) -> io::Result<()> {
    let mut buf = Vec::with_capacity(samples.len() * REC);
    for s in samples {
        s.write_to(&mut buf);
    }
    w.write_all(&buf)
}

/// Number of records in a data file.
pub fn count(path: &str) -> io::Result<usize> {
    Ok(std::fs::metadata(path)?.len() as usize / REC)
}

/// Streams the records of a file in order without loading it all (for big datasets).
pub fn stream(path: &str, mut f: impl FnMut(usize, Sample)) -> io::Result<()> {
    let mut r = io::BufReader::with_capacity(1 << 22, std::fs::File::open(path)?);
    let mut buf = vec![0u8; REC * 4096];
    let mut idx = 0usize;
    loop {
        // read up to 4096 whole records
        let mut filled = 0;
        while filled < buf.len() {
            let k = r.read(&mut buf[filled..])?;
            if k == 0 {
                break;
            }
            filled += k;
        }
        let whole = filled / REC;
        for c in buf[..whole * REC].chunks_exact(REC) {
            f(idx, Sample::read_from(c));
            idx += 1;
        }
        if filled < buf.len() {
            return Ok(());
        }
    }
}

/// Reads records [start, start+count) of a file.
pub fn read_range(path: &str, start: usize, count: usize) -> io::Result<Vec<Sample>> {
    use std::io::Seek;
    let mut f = std::fs::File::open(path)?;
    f.seek(io::SeekFrom::Start((start * REC) as u64))?;
    let mut buf = vec![0u8; count * REC];
    f.read_exact(&mut buf)?;
    Ok(buf.chunks_exact(REC).map(Sample::read_from).collect())
}

pub fn load(path: &str) -> io::Result<Vec<Sample>> {
    let mut data = Vec::new();
    std::fs::File::open(path)?.read_to_end(&mut data)?;
    let s: Vec<Sample> = data.chunks_exact(REC).map(Sample::read_from).collect();
    if let Some(first) = s.first() {
        if s.iter().any(|x| x.n != first.n || x.n == 0 || x.n as usize > MAX_MODES) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "mixed or bad table-set sizes in data file"));
        }
    }
    Ok(s)
}
