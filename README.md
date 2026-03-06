# gguf-peek

A command-line tool that inspects GGUF model files on disk and reports useful metadata without loading the models. Think `file` or `exiftool` but for GGUFs.

**Zero dependencies** -- pure Python, stdlib only.

## Install

```bash
pip install gguf-peek
```

Or from source:

```bash
git clone https://github.com/go-redrock-software/gguf-peek.git
cd gguf-peek
pip install -e .
```

## Usage

### Inspect a single file

```bash
gguf-peek model.gguf
```

Output:

```
File: model.gguf (8.5 GB)
Architecture: llama
Name: Llama-3.1-8B-Instruct
Quantization: Q8_0
Context Length: 131072
Embedding Size: 4096
Layers: 32
Attention Heads: 32
Vocab Size: 128256
GGUF Version: 3
Tensor Count: 292
```

### Scan a directory

```bash
gguf-peek /path/to/models/
```

Output:

```
Found 42 GGUF files (186.3 GB total)

File                                          Size    Arch     Quant   Ctx
--------------------------------------------  ------  -------  ------  ------
instruct/qwen3-4b/Qwen3-4B-Q8.gguf           4.2 GB  qwen2    Q8_0   262144
instruct/llama-8b/Llama-3.1-8B-Q8.gguf       8.5 GB  llama    Q8_0   131072
embedding/nomic/nomic-embed-v1.5.gguf         274 MB  bert     F16      8192
...

Summary:
  llama: 15 files (89.2 GB)
  qwen2: 12 files (45.1 GB)
```

### Additional options

```bash
# Show all metadata keys
gguf-peek model.gguf --keys

# JSON output
gguf-peek model.gguf --json
gguf-peek /path/to/models/ --json
```

## How it works

Reads only the GGUF file header (first few KB) using `struct.unpack`. Never loads tensor data, so it is fast even for 50 GB+ files.

Extracts: architecture, model name, quantization type, context length, embedding size, layer count, attention heads, and vocab size.

## Development

```bash
pip install pytest
python -m pytest tests/ -v
```

## License

MIT
