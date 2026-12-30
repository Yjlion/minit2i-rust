//! Starting noise and PNG output.

use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

use anyhow::{Context, Result};
use rand::SeedableRng;
use rand_distr::{Distribution, StandardNormal};

use crate::model::{NOISE_LEN, SIZE};

/// The model was trained on noise with a standard deviation of 2.
const NOISE_SCALE: f32 = 2.0;

pub fn noise(seed: u64) -> Vec<f32> {
    let rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    let normal: rand_distr::DistIter<_, _, f32> = StandardNormal.sample_iter(rng);
    normal.take(NOISE_LEN).map(|v| v * NOISE_SCALE).collect()
}

/// Turns CHW values in -1..1 into interleaved RGB bytes.
pub fn to_rgb(chw: &[f32]) -> Vec<u8> {
    let plane = SIZE * SIZE;
    (0..plane)
        .flat_map(|i| (0..3).map(move |c| c * plane + i))
        .map(|i| (chw[i].clamp(-1.0, 1.0) * 127.5 + 128.0) as u8)
        .collect()
}

pub fn save_png(path: &Path, rgb: &[u8]) -> Result<()> {
    let file = File::create(path).with_context(|| format!("cannot write {}", path.display()))?;
    let mut encoder = png::Encoder::new(BufWriter::new(file), SIZE as u32, SIZE as u32);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header()?;
    writer.write_image_data(rgb)?;
    writer
        .finish()
        .with_context(|| format!("cannot write {}", path.display()))
}
