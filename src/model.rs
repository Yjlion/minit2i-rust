//! Loads the MiniT2I ONNX graph into tract and runs it.

use std::sync::Arc;

use anyhow::{bail, ensure, Context, Result};
use tract_onnx::data_resolver::ModelDataResolver;
use tract_onnx::pb::{self, tensor_proto::DataType};
use tract_onnx::prelude::multithread::Executor;
use tract_onnx::prelude::*;

use crate::bundle::Blob;

pub const TOKENS: usize = 256;
pub const SIZE: usize = 512;
pub const NOISE_LEN: usize = 3 * SIZE * SIZE;

/// Serves the graph's external weights from memory instead of from a file.
struct BlobResolver(Blob);

impl ModelDataResolver for BlobResolver {
    fn read_bytes_from_path(
        &self,
        buf: &mut Vec<u8>,
        _path: &std::path::Path,
        offset: usize,
        length: Option<usize>,
    ) -> TractResult<()> {
        buf.extend_from_slice(slice(&self.0, offset, length)?);
        Ok(())
    }

    fn read_external(
        &self,
        buf: &mut Vec<u8>,
        _model_dir: &str,
        _location: &str,
        offset: usize,
        length: Option<usize>,
    ) -> TractResult<()> {
        buf.extend_from_slice(slice(&self.0, offset, length)?);
        Ok(())
    }
}

fn slice(data: &[u8], offset: usize, length: Option<usize>) -> Result<&[u8]> {
    let end = match length {
        Some(len) => offset.checked_add(len).context("weight range overflows")?,
        None => data.len(),
    };
    data.get(offset..end).with_context(|| {
        format!(
            "weights {offset}..{end} lie outside the {} byte weight file",
            data.len()
        )
    })
}

pub struct Model {
    plan: Arc<TypedRunnableModel>,
    executor: Executor,
}

impl Model {
    pub fn load(graph: &[u8], weights: Blob, threads: usize) -> Result<Self> {
        let mut onnx = tract_onnx::onnx();
        onnx.provider = Arc::new(BlobResolver(weights.clone()));

        let mut proto = onnx
            .proto_model_for_read(&mut std::io::Cursor::new(graph))
            .context("reading the ONNX graph")?;
        widen_fp16(&mut proto, &weights).context("converting fp16 to fp32")?;

        simplify_einsum(&mut proto);

        let parsed = onnx.parse(&proto, Some(""))?;
        drop(proto);
        ensure!(
            parsed.unresolved_inputs.is_empty(),
            "the graph has unresolved inputs: {:?}",
            parsed.unresolved_inputs
        );
        let mut graph = parsed.model;
        let names: Vec<String> = graph
            .input_outlets()?
            .iter()
            .map(|o| graph.node(o.node).name.clone())
            .collect();
        ensure!(
            names == ["input_ids", "attention_mask", "noise"],
            "unexpected model inputs {names:?}: this is not the MiniT2I export this program supports"
        );
        graph.set_input_fact(0, i64::fact([1, TOKENS]).into())?;
        graph.set_input_fact(1, i64::fact([1, TOKENS]).into())?;
        graph.set_input_fact(2, f32::fact([1, 3, SIZE, SIZE]).into())?;

        let executor = executor(threads);
        let plan = multithread::multithread_tract_scope(executor.clone(), || {
            graph.into_optimized()?.into_runnable()
        })
        .context("preparing the model")?;
        Ok(Self { plan, executor })
    }

    pub fn set_threads(&mut self, threads: usize) {
        self.executor = executor(threads);
    }

    /// Runs text encoding and all four Mean Flow steps. Returns CHW pixels in about -1..1.
    pub fn run(&self, ids: &[i64], mask: &[i64], noise: &[f32]) -> Result<Vec<f32>> {
        let ids = Tensor::from_shape(&[1, TOKENS], ids)?;
        let mask = Tensor::from_shape(&[1, TOKENS], mask)?;
        let noise = Tensor::from_shape(&[1, 3, SIZE, SIZE], noise)?;
        let out = multithread::multithread_tract_scope(self.executor.clone(), || {
            self.plan.run(tvec!(ids.into(), mask.into(), noise.into()))
        })?;
        let view = out[0].to_plain_array_view::<f32>()?;
        ensure!(
            view.shape() == [1, 3, SIZE, SIZE],
            "unexpected output shape {:?}",
            view.shape()
        );
        let pixels: Vec<f32> = view.iter().copied().collect();
        ensure!(
            pixels.iter().all(|v| v.is_finite()),
            "the model produced invalid numbers"
        );
        Ok(pixels)
    }
}

fn executor(threads: usize) -> Executor {
    if threads > 1 {
        Executor::multithread(threads)
    } else {
        Executor::SingleThread
    }
}

/// The published graph computes the image transformer in fp16, which suits GPUs. Desktop CPUs
/// have no fast fp16 arithmetic, so every fp16 constant and cast becomes fp32.
fn widen_fp16(model: &mut pb::ModelProto, weights: &[u8]) -> Result<()> {
    let graph = model.graph.as_mut().context("the file holds no graph")?;
    for tensor in &mut graph.initializer {
        widen_tensor(tensor, weights).with_context(|| format!("tensor {}", tensor.name))?;
    }
    for node in &mut graph.node {
        let is_cast = node.op_type == "Cast";
        for attr in &mut node.attribute {
            if is_cast && attr.name == "to" && attr.i == DataType::Float16 as i64 {
                attr.i = DataType::Float as i64;
            }
            if let Some(tensor) = attr.t.as_mut() {
                widen_tensor(tensor, weights).with_context(|| format!("node {}", node.name))?;
            }
        }
    }
    // Recorded intermediate types would contradict the rewritten graph.
    graph.value_info.clear();
    Ok(())
}

/// The graph shuffles image patches with single-input `Einsum` nodes. Those are plain
/// transpositions, which tract runs far faster than a general `Einsum`.
fn simplify_einsum(model: &mut pb::ModelProto) {
    let Some(graph) = model.graph.as_mut() else {
        return;
    };
    for node in &mut graph.node {
        if node.op_type != "Einsum" || node.input.len() != 1 {
            continue;
        }
        let Some(attr) = node.attribute.iter_mut().find(|a| a.name == "equation") else {
            continue;
        };
        let Some(perm) = permutation(&String::from_utf8_lossy(&attr.s)) else {
            continue;
        };
        node.op_type = "Transpose".into();
        attr.name = "perm".into();
        attr.r#type = pb::attribute_proto::AttributeType::Ints as i32;
        attr.s = Default::default();
        attr.ints = perm;
    }
}

/// Reads `abc->cab` as `[2, 0, 1]`; `None` if the equation does anything but reorder axes.
fn permutation(equation: &str) -> Option<Vec<i64>> {
    let equation = equation.replace(' ', "");
    let (from, to) = equation.split_once("->")?;
    let is_set = |s: &str| {
        s.bytes().all(|b| b.is_ascii_alphabetic())
            && s.bytes()
                .enumerate()
                .all(|(i, b)| s.as_bytes()[..i].iter().all(|&p| p != b))
    };
    if from.len() != to.len() || !is_set(from) || !is_set(to) {
        return None;
    }
    to.chars().map(|c| from.find(c).map(|i| i as i64)).collect()
}

fn widen_tensor(tensor: &mut pb::TensorProto, weights: &[u8]) -> Result<()> {
    if tensor.data_type != DataType::Float16 as i32 {
        return Ok(());
    }
    let half: Vec<u8> = if !tensor.external_data.is_empty() {
        let entry = |key: &str| {
            tensor
                .external_data
                .iter()
                .find(|e| e.key == key)
                .map(|e| e.value.parse())
        };
        let offset = entry("offset").transpose()?.unwrap_or(0);
        slice(weights, offset, entry("length").transpose()?)?.to_vec()
    } else if !tensor.int32_data.is_empty() {
        tensor
            .int32_data
            .iter()
            .flat_map(|&v| (v as u16).to_le_bytes())
            .collect()
    } else {
        tensor.raw_data.to_vec()
    };
    let count: usize = tensor.dims.iter().map(|&d| d as usize).product();
    if half.len() != count * 2 {
        bail!(
            "expected {} bytes of fp16 data, found {}",
            count * 2,
            half.len()
        );
    }
    let wide: Vec<u8> = half
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|b| f16::from_le_bytes(*b).to_f32().to_le_bytes())
        .collect();
    tensor.raw_data = wide;
    tensor.int32_data.clear();
    tensor.external_data.clear();
    tensor.data_location = None;
    tensor.data_type = DataType::Float as i32;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::permutation;

    #[test]
    fn only_pure_transpositions_are_rewritten() {
        assert_eq!(permutation("nhwpqc->nchpwq"), Some(vec![0, 5, 1, 3, 2, 4]));
        assert_eq!(permutation("abc -> cab"), Some(vec![2, 0, 1]));
        assert_eq!(permutation("ab->a"), None);
        assert_eq!(permutation("aab->aba"), None);
        assert_eq!(permutation("ij,jk->ik"), None);
    }
}
