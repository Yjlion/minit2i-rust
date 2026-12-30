//! FLAN-T5's Unigram tokenizer: the split of each word with the highest total score.

use std::collections::HashMap;

use anyhow::{anyhow, ensure, Context, Result};
use spm_precompiled::Precompiled;

/// SentencePiece's own character table (close to NFKC, but it also handles control and
/// zero-width characters), as shipped with FLAN-T5.
const CHARACTER_TABLE: &[u8] = include_bytes!("nmt_nfkc.bin");

const EOS: i64 = 1;
const UNK: i64 = 2;
const FIRST_PIECE: usize = 3;

pub struct Tokenizer {
    normalizer: Precompiled,
    pieces: HashMap<String, (i64, f64)>,
    max_chars: usize,
    unk_score: f64,
}

pub struct Encoded {
    pub ids: Vec<i64>,
    pub mask: Vec<i64>,
    /// How many tokens did not fit.
    pub dropped: usize,
}

impl Tokenizer {
    pub fn new(vocab_json: &[u8]) -> Result<Self> {
        let vocab: Vec<(String, f64)> =
            serde_json::from_slice(vocab_json).context("reading the vocabulary")?;
        ensure!(vocab.len() > FIRST_PIECE, "the vocabulary is empty");
        let mut pieces = HashMap::with_capacity(vocab.len());
        let (mut max_chars, mut min_score) = (0, 0f64);
        for (id, (piece, score)) in vocab.into_iter().enumerate().skip(FIRST_PIECE) {
            max_chars = max_chars.max(piece.chars().count());
            min_score = min_score.min(score);
            pieces.insert(piece, (id as i64, score));
        }
        let normalizer = Precompiled::from(CHARACTER_TABLE)
            .map_err(|e| anyhow!("reading the character table: {e:?}"))?;
        Ok(Self {
            normalizer,
            pieces,
            max_chars,
            unk_score: min_score - 10.0,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<i64> {
        let text = self.normalizer.normalize_string(text);
        let mut ids = Vec::new();
        for word in text.split(' ').filter(|w| !w.is_empty()) {
            self.encode_word(&format!("\u{2581}{word}"), &mut ids);
        }
        ids.push(EOS);
        ids
    }

    /// Pads or cuts to exactly `len` tokens, always keeping the end marker.
    pub fn encode_padded(&self, text: &str, len: usize) -> Encoded {
        let mut ids = self.encode(text);
        let dropped = ids.len().saturating_sub(len);
        if dropped > 0 {
            ids.truncate(len - 1);
            ids.push(EOS);
        }
        let mut mask = vec![1; ids.len()];
        ids.resize(len, 0);
        mask.resize(len, 0);
        Encoded { ids, mask, dropped }
    }

    fn encode_word(&self, word: &str, out: &mut Vec<i64>) {
        // Byte offset of every character boundary, including the end.
        let at: Vec<usize> = word
            .char_indices()
            .map(|(i, _)| i)
            .chain(std::iter::once(word.len()))
            .collect();
        let n = at.len() - 1;
        let mut best = vec![(f64::NEG_INFINITY, 0usize, UNK); n + 1];
        best[0].0 = 0.0;
        for i in 0..n {
            let base = best[i].0;
            let mut has_single = false;
            for end in i + 1..=n.min(i + self.max_chars) {
                if let Some(&(id, score)) = self.pieces.get(&word[at[i]..at[end]]) {
                    has_single |= end == i + 1;
                    if base + score > best[end].0 {
                        best[end] = (base + score, i, id);
                    }
                }
            }
            if !has_single && base + self.unk_score > best[i + 1].0 {
                best[i + 1] = (base + self.unk_score, i, UNK);
            }
        }
        let first = out.len();
        let mut end = n;
        while end > 0 {
            let (_, start, id) = best[end];
            // Neighbouring unknown characters count as one unknown token.
            if id != UNK || out.len() == first || out.last() != Some(&UNK) {
                out.push(id);
            }
            end = start;
        }
        out[first..].reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected ids come from Hugging Face's `tokenizers` with FLAN-T5's own tokenizer file.
    #[test]
    fn matches_hugging_face() {
        let vocab = std::fs::read(concat!(env!("CARGO_MANIFEST_DIR"), "/model/vocab.json"))
            .expect("run the fetch-model script first");
        let tokenizer = Tokenizer::new(&vocab).unwrap();
        let cases: Vec<(String, Vec<i64>)> =
            serde_json::from_str(include_str!("../tests/tokenizer.json")).unwrap();
        assert!(cases.len() > 200);
        for (text, ids) in cases {
            assert_eq!(tokenizer.encode(&text), ids, "{text:?}");
        }

        let long = tokenizer.encode_padded(&"word ".repeat(400), 256);
        assert_eq!(
            (long.ids.len(), long.ids[255], long.dropped),
            (256, EOS, 145)
        );
        let short = tokenizer.encode_padded("word", 256);
        assert_eq!(
            (
                short.mask.iter().sum::<i64>(),
                short.mask.len(),
                short.dropped
            ),
            (2, 256, 0)
        );
    }
}
