//! Quantization tables.
//!
//! A *table set* is the list of modes a block can choose from; each mode is one of the
//! well-known base tables below times a strength factor, scaled by the global quality
//! (libjpeg formula). The set is written into the file header, so the decoder knows it.
//!
//! Base tables: mozjpeg's `std_luminance/chrominance_quant_tbl` (jcparam.c), which collects
//! the JPEG Annex K tables, a flat table, two tables mozjpeg tuned for MS-SSIM / PSNR-HVS on
//! Kodak, the ImageMagick table by N. Robidoux, and four tables from vision research
//! (Klein-Silverstein-Carney 1992, Watson DCTune 1997, Ahumada-Watson-Peterson 1993,
//! Peterson-Ahumada-Watson 1993).

/// Most modes a table set may have (16 since 2026-11-13; files with <= 8 modes are coded
/// exactly as before). The released model and its data files still use 8 (see
/// `select::MODEL_MODES`, `dataset::DATA_MODES`).
pub const MAX_MODES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PlaneKind {
    Luma = 0,
    Chroma = 1,
}

pub struct BaseTable {
    pub name: &'static str,
    pub luma: [u16; 64],
    pub chroma: [u16; 64],
}

#[rustfmt::skip]
pub const BASE_TABLES: [BaseTable; 9] = [
    BaseTable { name: "annexk",
        luma: [16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55, 14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
               18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92, 49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99],
        chroma: [17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99, 24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
                 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99] },
    BaseTable { name: "flat", luma: [16; 64], chroma: [16; 64] },
    BaseTable { name: "msssim",
        luma: [12,17,20,21,30,34,56,63, 18,20,20,26,28,51,61,55, 19,20,21,26,33,58,69,55, 26,26,26,30,46,87,86,66,
               31,33,36,40,46,96,100,73, 40,35,46,62,81,100,111,91, 46,66,76,86,102,121,120,101, 68,90,90,96,113,102,105,103],
        chroma: [8,12,15,15,86,96,96,98, 13,13,15,26,90,96,99,98, 12,15,18,96,99,99,99,99, 17,16,90,96,99,99,99,99,
                 96,96,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99] },
    BaseTable { name: "robidoux",
        luma: [16,16,16,18,25,37,56,85, 16,17,20,27,34,40,53,75, 16,20,24,31,43,62,91,135, 18,27,31,40,53,74,106,156,
               25,34,43,53,69,94,131,189, 37,40,62,74,94,124,169,238, 56,53,91,106,131,169,226,311, 85,75,135,156,189,238,311,418],
        chroma: [16,16,16,18,25,37,56,85, 16,17,20,27,34,40,53,75, 16,20,24,31,43,62,91,135, 18,27,31,40,53,74,106,156,
                 25,34,43,53,69,94,131,189, 37,40,62,74,94,124,169,238, 56,53,91,106,131,169,226,311, 85,75,135,156,189,238,311,418] },
    BaseTable { name: "psnrhvs",
        luma: [9,10,12,14,27,32,51,62, 11,12,14,19,27,44,59,73, 12,14,18,25,42,59,79,78, 17,18,25,42,61,92,87,92,
               23,28,42,75,79,112,112,99, 40,42,59,84,88,124,132,111, 42,64,78,95,105,126,125,99, 70,75,100,102,116,100,107,98],
        chroma: [9,10,17,19,62,89,91,97, 12,13,18,29,84,91,88,98, 14,19,29,93,95,95,98,97, 20,26,84,88,95,95,98,94,
                 26,86,91,93,97,99,98,99, 99,100,98,99,99,99,99,99, 99,99,99,99,99,99,99,99, 97,97,99,99,99,99,97,99] },
    BaseTable { name: "klein",
        luma: [10,12,14,19,26,38,57,86, 12,18,21,28,35,41,54,76, 14,21,25,32,44,63,92,136, 19,28,32,41,54,75,107,157,
               26,35,44,54,70,95,132,190, 38,41,63,75,95,125,170,239, 57,54,92,107,132,170,227,312, 86,76,136,157,190,239,312,419],
        chroma: [10,12,14,19,26,38,57,86, 12,18,21,28,35,41,54,76, 14,21,25,32,44,63,92,136, 19,28,32,41,54,75,107,157,
                 26,35,44,54,70,95,132,190, 38,41,63,75,95,125,170,239, 57,54,92,107,132,170,227,312, 86,76,136,157,190,239,312,419] },
    BaseTable { name: "watson",
        luma: [7,8,10,14,23,44,95,241, 8,8,11,15,25,47,102,255, 10,11,13,19,31,58,127,255, 14,15,19,27,44,83,181,255,
               23,25,31,44,72,136,255,255, 44,47,58,83,136,255,255,255, 95,102,127,181,255,255,255,255, 241,255,255,255,255,255,255,255],
        chroma: [7,8,10,14,23,44,95,241, 8,8,11,15,25,47,102,255, 10,11,13,19,31,58,127,255, 14,15,19,27,44,83,181,255,
                 23,25,31,44,72,136,255,255, 44,47,58,83,136,255,255,255, 95,102,127,181,255,255,255,255, 241,255,255,255,255,255,255,255] },
    BaseTable { name: "ahumada",
        luma: [15,11,11,12,15,19,25,32, 11,13,10,10,12,15,19,24, 11,10,14,14,16,18,22,27, 12,10,14,18,21,24,28,33,
               15,12,16,21,26,31,36,42, 19,15,18,24,31,38,45,53, 25,19,22,28,36,45,55,65, 32,24,27,33,42,53,65,77],
        chroma: [15,11,11,12,15,19,25,32, 11,13,10,10,12,15,19,24, 11,10,14,14,16,18,22,27, 12,10,14,18,21,24,28,33,
                 15,12,16,21,26,31,36,42, 19,15,18,24,31,38,45,53, 25,19,22,28,36,45,55,65, 32,24,27,33,42,53,65,77] },
    BaseTable { name: "peterson",
        luma: [14,10,11,14,19,25,34,45, 10,11,11,12,15,20,26,33, 11,11,15,18,21,25,31,38, 14,12,18,24,28,33,39,47,
               19,15,21,28,36,43,51,59, 25,20,25,33,43,54,64,74, 34,26,31,39,51,64,77,91, 45,33,38,47,59,74,91,108],
        chroma: [14,10,11,14,19,25,34,45, 10,11,11,12,15,20,26,33, 11,11,15,18,21,25,31,38, 14,12,18,24,28,33,39,47,
                 19,15,21,28,36,43,51,59, 25,20,25,33,43,54,64,74, 34,26,31,39,51,64,77,91, 45,33,38,47,59,74,91,108] },
];

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModeSpec {
    pub table: u8,
    pub scale: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TableSet {
    pub modes: Vec<ModeSpec>,
}

pub const DEFAULT_SET: &str = "annexk:0.6,annexk:1,annexk:1.6,annexk:2.6";

impl TableSet {
    pub fn n(&self) -> usize {
        self.modes.len()
    }

    /// "robidoux:1,klein:1.6,..." (name or index : strength)
    pub fn parse(s: &str) -> Result<TableSet, String> {
        let mut modes = Vec::new();
        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
            let (name, scale) = part.split_once(':').unwrap_or((part, "1"));
            let table = BASE_TABLES
                .iter()
                .position(|t| t.name == name)
                .or_else(|| name.parse::<usize>().ok().filter(|&i| i < BASE_TABLES.len()))
                .ok_or_else(|| {
                    let names: Vec<&str> = BASE_TABLES.iter().map(|t| t.name).collect();
                    format!("unknown table '{name}' (known: {})", names.join(", "))
                })? as u8;
            let scale: f32 = scale.parse().map_err(|_| format!("bad strength in '{part}'"))?;
            if !(0.05..=20.0).contains(&scale) {
                return Err(format!("strength out of range in '{part}'"));
            }
            modes.push(ModeSpec { table, scale });
        }
        if modes.is_empty() || modes.len() > MAX_MODES {
            return Err(format!("a table set needs 1..={MAX_MODES} modes"));
        }
        Ok(TableSet { modes })
    }

    pub fn describe(&self) -> String {
        self.modes
            .iter()
            .map(|m| format!("{}:{}", BASE_TABLES[m.table as usize].name, m.scale))
            .collect::<Vec<_>>()
            .join(",")
    }

    pub fn write(&self, out: &mut Vec<u8>) {
        out.push(self.modes.len() as u8);
        for m in &self.modes {
            out.push(m.table);
            out.extend_from_slice(&m.scale.to_le_bytes());
        }
    }

    /// Returns the set and the number of bytes read.
    pub fn read(b: &[u8]) -> Result<(TableSet, usize), String> {
        let n = *b.first().ok_or("truncated table set")? as usize;
        if n == 0 || n > MAX_MODES || b.len() < 1 + 5 * n {
            return Err("bad table set in header".into());
        }
        let mut modes = Vec::with_capacity(n);
        for i in 0..n {
            let o = 1 + 5 * i;
            let table = b[o];
            if table as usize >= BASE_TABLES.len() {
                return Err("unknown table id in header".into());
            }
            let scale = f32::from_le_bytes(b[o + 1..o + 5].try_into().unwrap());
            modes.push(ModeSpec { table, scale });
        }
        Ok((TableSet { modes }, 1 + 5 * n))
    }
}

pub struct Tables {
    /// step[mode][raster index]
    pub step: Vec<[f32; 64]>,
    /// Annex K x1 at this quality: the common reference for lambda and model features,
    /// so different table sets are compared with the same rate/quality trade-off.
    pub ref_step: [f32; 64],
    /// Lagrange multiplier for J = distortion + lambda * bits
    pub lambda: f32,
}

pub fn quality_scale(q: u8) -> f32 {
    let q = q.clamp(1, 100) as f32;
    if q < 50.0 {
        5000.0 / q
    } else {
        200.0 - 2.0 * q
    }
}

fn scaled(base: &[u16; 64], s: f32, strength: f32) -> [f32; 64] {
    let mut out = [0f32; 64];
    for i in 0..64 {
        out[i] = ((base[i] as f32 * s).max(1.0) * strength).max(0.5);
    }
    out
}

pub fn tables(set: &TableSet, kind: PlaneKind, q: u8, k_lambda: f32) -> Tables {
    let s = quality_scale(q) / 100.0;
    let pick = |t: &BaseTable| match kind {
        PlaneKind::Luma => t.luma,
        PlaneKind::Chroma => t.chroma,
    };
    let step = set.modes.iter().map(|m| scaled(&pick(&BASE_TABLES[m.table as usize]), s, m.scale)).collect();
    let ref_step = scaled(&pick(&BASE_TABLES[0]), s, 1.0);
    // Use luma's mean-square step for lambda on both luma and chroma: annexk.chroma is mostly 99,
    // which otherwise penalises chroma bits ~2.5x harder than luma and washes out subtle colours.
    let lam_step = scaled(&BASE_TABLES[0].luma, s, 1.0);
    let ms: f32 = lam_step.iter().map(|v| v * v).sum::<f32>() / 64.0;
    // experiment switch: lambda grows with (mean-square step)^p instead of p = 1; same value at q50
    let p = lam_pow();
    let lambda = if p == 1.0 {
        k_lambda * ms
    } else {
        let ms50: f32 = scaled(&BASE_TABLES[0].luma, 1.0, 1.0).iter().map(|v| v * v).sum::<f32>() / 64.0;
        k_lambda * ms50 * (ms / ms50).powf(p)
    };
    Tables { step, ref_step, lambda }
}

/// AIQ_LAM_POW (encoder-only switch, default 0.75 since aiq_v5): exponent of the step in lambda.
pub(crate) const DEFAULT_LAM_POW: f32 = 0.75;
fn lam_pow() -> f32 {
    static P: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("AIQ_LAM_POW").ok().and_then(|v| v.parse().ok()).filter(|p: &f32| p.is_finite()).unwrap_or(DEFAULT_LAM_POW))
}
