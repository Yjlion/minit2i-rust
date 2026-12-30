# minit2i-rust

[![Build](https://github.com/Yjlion/minit2i-rust/actions/workflows/build.yml/badge.svg)](https://github.com/Yjlion/minit2i-rust/actions/workflows/build.yml)

Text to image in one executable for Windows and Linux. The
[MiniT2I](https://peppaking8.github.io/minit2i/) model is built in and runs on the CPU through
[tract](https://github.com/sonos/tract), with no Python, ONNX Runtime, GPU or internet connection.

| ![An astronaut on a beach under two moons](site/img/astronaut.webp) | ![A watercolor fox in the snow](site/img/fox.webp) | ![A bookshop at night in the rain](site/img/bookshop.webp) |
|---|---|---|
| a lonely astronaut on a quiet beach under two moons | a red fox sleeping in the snow, watercolor | a cozy bookshop at night in the rain |

**[Website](https://yjlion.github.io/minit2i-rust/) · [Documentation](https://yjlion.github.io/minit2i-rust/docs.html) · [Releases](https://github.com/Yjlion/minit2i-rust/releases)**

## Use

```sh
minit2i-full "a lonely astronaut on a quiet beach under two moons" -o astronaut.png --seed 42
```

Leave out the prompt to type several in a row; the model then loads only once.

On a Core i7-13700HX (Windows 11) it took 14-34 s to load, then 10-25 s per 512x512 picture, and
used about 2 GB of memory. Speed varied between runs on the same PC.

## Build

Needs [Rust](https://rustup.rs) and a C toolchain (Visual Studio C++ build tools, or gcc).

Windows:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\fetch-model.ps1
cargo build --profile dist
.\target\dist\minit2i.exe pack model -o minit2i-full.exe
```

Linux:

```sh
sh scripts/fetch-model.sh
cargo build --profile dist
./target/dist/minit2i pack model -o minit2i-full
```

The [documentation](https://yjlion.github.io/minit2i-rust/docs.html) covers every option, static
Linux builds, automated builds and how it works inside.

## Limits

- Picture size, step count (4) and guidance strength (12) are fixed inside the model file.
- Lettering inside pictures comes out garbled.
- Seeds repeat pictures in this program only, not in PyTorch or the browser demo.
- The Windows executable is not code-signed, so SmartScreen may show a warning.

## Credits

MiniT2I is by Xianbang Wang, Hanhong Zhao, Yiyang Lu, Kangyang Zhou, Linrui Ma and Kaiming He. The
compact model is by [lox9973](https://huggingface.co/lox9973/MiniT2I-B-16-MF-compact) and the ONNX
export by [cfahlgren1](https://huggingface.co/cfahlgren1/MiniT2I-B-16-MF-compact-webgpu-int8). The
model is MIT licensed; see [LICENSE-MiniT2I.txt](LICENSE-MiniT2I.txt). `src/nmt_nfkc.bin` is the
character table from [FLAN-T5](https://huggingface.co/google/flan-t5-large) (Apache 2.0).

This is an independent project, not affiliated with the MiniT2I authors.

## Licence

This program is [MIT licensed](LICENSE). The model and character table keep their own licences, listed
above.
