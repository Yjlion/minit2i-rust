mod bundle;
mod image;
mod model;
mod tokenizer;

use std::io::{BufRead, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use clap::{Parser, Subcommand};

use bundle::ModelFiles;
use model::Model;
use tokenizer::Tokenizer;

const PACKED_NAME: &str = if cfg!(windows) {
    "minit2i-full.exe"
} else {
    "minit2i-full"
};

/// Turn a text prompt into a 512x512 picture, on the CPU, with no other software installed.
#[derive(Parser)]
#[command(version, args_conflicts_with_subcommands = true)]
struct Cli {
    #[command(subcommand)]
    command: Option<Command>,

    /// What to draw. Leave it out to type prompts one after another.
    prompt: Option<String>,

    /// Where to save the PNG.
    #[arg(short, long, default_value = "out.png")]
    output: PathBuf,

    /// Repeat a picture by reusing its seed. Random if left out.
    #[arg(short, long)]
    seed: Option<u64>,

    /// CPU threads to use. Defaults to the number of physical cores.
    #[arg(short, long, value_parser = clap::value_parser!(u16).range(1..=256))]
    threads: Option<u16>,

    /// Folder with the model files, instead of the built-in model.
    #[arg(short, long)]
    model: Option<PathBuf>,
}

#[derive(Subcommand)]
enum Command {
    /// Join this program and a model folder into one self-contained executable.
    Pack {
        /// Folder holding minit2i.onnx, minit2i.onnx.data and vocab.json.
        model_dir: PathBuf,
        #[arg(short, long, default_value = PACKED_NAME)]
        output: PathBuf,
    },
    /// Run the network on raw little-endian tensors (for testing).
    #[command(hide = true)]
    RunRaw {
        model_dir: PathBuf,
        input_dir: PathBuf,
        output: PathBuf,
        threads: Vec<usize>,
    },
    /// Read JSON strings, one per line, and print their token ids (for testing).
    #[command(hide = true)]
    Tokenize { model_dir: PathBuf },
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    // tract walks the graph recursively in places, and Windows' main stack is only 1 MB.
    let worker = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || run(cli));
    match worker.expect("cannot start a thread").join() {
        Ok(Ok(())) => ExitCode::SUCCESS,
        Ok(Err(err)) => {
            eprintln!("error: {err:#}");
            ExitCode::FAILURE
        }
        Err(_) => ExitCode::FAILURE,
    }
}

fn run(cli: Cli) -> Result<()> {
    match cli.command {
        Some(Command::Pack { model_dir, output }) => pack(&model_dir, &output),
        Some(Command::RunRaw {
            model_dir,
            input_dir,
            output,
            threads,
        }) => run_raw(&model_dir, &input_dir, &output, &threads),
        Some(Command::Tokenize { model_dir }) => tokenize(&model_dir),
        None => generate(cli),
    }
}

fn generate(cli: Cli) -> Result<()> {
    if let Some(prompt) = &cli.prompt {
        ensure!(!prompt.trim().is_empty(), "the prompt is empty");
    }
    check_writable(&cli.output)?;
    let files = find_model(cli.model.as_deref())?;
    let tokenizer = Tokenizer::new(&files.vocab)?;
    let threads = cli.threads.map_or_else(num_cpus::get_physical, usize::from);
    eprintln!("Loading the model ({threads} threads)...");
    let start = Instant::now();
    let model = Model::load(&files.graph, files.weights.clone(), threads)?;
    eprintln!("Ready in {:.1} s", start.elapsed().as_secs_f32());

    if let Some(prompt) = &cli.prompt {
        return draw(&model, &tokenizer, prompt, cli.seed, &cli.output);
    }

    let stdin = std::io::stdin();
    let interactive = stdin.is_terminal();
    if interactive {
        eprintln!("Type a prompt and press Enter. An empty line quits.");
    }
    let mut lines = stdin.lock().lines();
    let mut count = 0;
    loop {
        if interactive {
            eprint!("> ");
            std::io::stderr().flush()?;
        }
        let Some(line) = lines.next() else { break };
        let line = line.context("reading the prompt")?;
        let prompt = line.trim_start_matches('\u{feff}').trim();
        if prompt.is_empty() {
            if interactive {
                break;
            }
            continue;
        }
        count += 1;
        if let Err(err) = draw(
            &model,
            &tokenizer,
            prompt,
            cli.seed,
            &numbered(&cli.output, count),
        ) {
            if !interactive {
                return Err(err);
            }
            eprintln!("error: {err:#}");
        }
    }
    Ok(())
}

fn draw(
    model: &Model,
    tokenizer: &Tokenizer,
    prompt: &str,
    seed: Option<u64>,
    output: &Path,
) -> Result<()> {
    // Kept to 32 bits so a printed seed is short enough to retype.
    let seed = seed.unwrap_or_else(|| rand::random::<u32>().into());
    let text = tokenizer.encode_padded(prompt, model::TOKENS);
    if text.dropped > 0 {
        eprintln!(
            "warning: the prompt is too long; its last {} tokens are ignored",
            text.dropped
        );
    }
    let start = Instant::now();
    let pixels = model.run(&text.ids, &text.mask, &image::noise(seed))?;
    image::save_png(output, &image::to_rgb(&pixels))?;
    println!(
        "{} (seed {seed}, {:.1} s)",
        output.display(),
        start.elapsed().as_secs_f32()
    );
    Ok(())
}

/// `out.png` becomes `out-1.png`, `out-2.png` and so on.
fn numbered(path: &Path, n: usize) -> PathBuf {
    let stem = path.file_stem().unwrap_or_default().to_string_lossy();
    let ext = path
        .extension()
        .map_or("png".into(), |e| e.to_string_lossy());
    path.with_file_name(format!("{stem}-{n}.{ext}"))
}

/// Fails before the slow work rather than after it.
fn check_writable(output: &Path) -> Result<()> {
    ensure!(
        !output.is_dir(),
        "cannot write {}: it is a folder",
        output.display()
    );
    let parent = match output.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    ensure!(
        parent.is_dir(),
        "cannot write {}: the folder does not exist",
        output.display()
    );
    Ok(())
}

fn find_model(dir: Option<&Path>) -> Result<ModelFiles> {
    if let Some(dir) = dir {
        return bundle::from_dir(dir);
    }
    let exe = std::env::current_exe()?;
    if let Some(files) = bundle::embedded(&exe)? {
        return Ok(files);
    }
    let beside_exe = exe.with_file_name("model");
    if beside_exe.is_dir() {
        return bundle::from_dir(&beside_exe);
    }
    if Path::new("model").is_dir() {
        return bundle::from_dir(Path::new("model"));
    }
    bail!("this executable has no built-in model; pass --model <folder> or use the packed version")
}

fn pack(model_dir: &Path, output: &Path) -> Result<()> {
    let files = bundle::from_dir(model_dir)?;
    check_writable(output)?;
    let exe = std::env::current_exe()?;
    let partial = output.with_extension("partial.exe");
    let picture = output.with_extension("partial.png");
    let result = (|| {
        bundle::write(&exe, &files, &partial)?;
        eprintln!("Testing the packed program...");
        let status = std::process::Command::new(std::path::absolute(&partial)?)
            .args(["a red apple on a table", "--seed", "1", "-o"])
            .arg(&picture)
            .status()
            .context("starting the packed program")?;
        ensure!(status.success(), "the packed program failed its test run");
        std::fs::rename(&partial, output)
            .with_context(|| format!("cannot write {}", output.display()))
    })();
    // Both are temporary files made just above.
    let _ = std::fs::remove_file(&picture);
    if result.is_err() {
        let _ = std::fs::remove_file(&partial);
    }
    result?;
    println!(
        "{} ({} MB)",
        output.display(),
        std::fs::metadata(output)?.len() / 1_000_000
    );
    Ok(())
}

fn run_raw(model_dir: &Path, input_dir: &Path, output: &Path, threads: &[usize]) -> Result<()> {
    fn read<const N: usize, T>(path: PathBuf, f: fn([u8; N]) -> T) -> Result<Vec<T>> {
        let bytes = std::fs::read(&path).with_context(|| path.display().to_string())?;
        Ok(bytes.as_chunks::<N>().0.iter().map(|c| f(*c)).collect())
    }
    let files = bundle::from_dir(model_dir)?;
    let ids = read(input_dir.join("ids.bin"), i64::from_le_bytes)?;
    let mask = read(input_dir.join("mask.bin"), i64::from_le_bytes)?;
    let noise = read(input_dir.join("noise.bin"), f32::from_le_bytes)?;
    let start = Instant::now();
    let first = *threads.first().context("give at least one thread count")?;
    let mut model = Model::load(&files.graph, files.weights.clone(), first)?;
    eprintln!("load {:.2} s", start.elapsed().as_secs_f32());
    let mut pixels = Vec::new();
    for &count in threads {
        model.set_threads(count);
        let start = Instant::now();
        pixels = model.run(&ids, &mask, &noise)?;
        eprintln!(
            "run {:.2} s on {count} threads",
            start.elapsed().as_secs_f32()
        );
    }
    std::fs::write(
        output,
        pixels
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>(),
    )?;
    Ok(())
}

fn tokenize(model_dir: &Path) -> Result<()> {
    let tokenizer = Tokenizer::new(&bundle::from_dir(model_dir)?.vocab)?;
    for line in std::io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&line?)?;
        println!("{}", serde_json::to_string(&tokenizer.encode(&text))?);
    }
    Ok(())
}
