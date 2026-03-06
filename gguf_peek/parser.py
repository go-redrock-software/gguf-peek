"""GGUF header parser — reads metadata from GGUF files without loading tensors."""

import struct
from pathlib import Path
from typing import Any

# GGUF magic number: bytes "GGUF" in little-endian uint32
GGUF_MAGIC = 0x46475547

# Metadata value type enum
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

# File type (quantization) enum — maps general.file_type integer to name.
# Values from llama_ftype in llama.cpp (not ggml_type, which is per-tensor).
FILE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

# Model family detection patterns (applied to filename, case-insensitive)
MODEL_FAMILIES: dict[str, list[str]] = {
    "Llama": ["llama", "codellama"],
    "Qwen": ["qwen"],
    "Mistral": ["mistral", "mixtral"],
    "Gemma": ["gemma"],
    "Phi": ["phi-", "phi2", "phi3", "phi4"],
    "DeepSeek": ["deepseek"],
    "Yi": ["yi-"],
    "Command-R": ["command-r"],
    "DBRX": ["dbrx"],
    "StarCoder": ["starcoder"],
    "Falcon": ["falcon"],
    "MPT": ["mpt-"],
    "BLOOM": ["bloom"],
    "OLMo": ["olmo"],
    "InternLM": ["internlm"],
    "Nous": ["nous-"],
    "Solar": ["solar"],
    "RWKV": ["rwkv"],
    "Nomic": ["nomic"],
    "BERT": ["bert", "bge-"],
    "Jina": ["jina"],
}


class GGUFError(Exception):
    """Raised when a file is not a valid GGUF file or cannot be parsed."""


class GGUFReader:
    """Reads and parses the header of a GGUF file.

    Only reads the header bytes — never loads tensor data. Safe and fast
    even for very large model files.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._offset = 0
        self._data = b""

    def _read_bytes(self, n: int) -> bytes:
        end = self._offset + n
        if end > len(self._data):
            raise GGUFError(
                f"Unexpected end of header at offset {self._offset} "
                f"(needed {n} bytes, {len(self._data) - self._offset} available)"
            )
        chunk = self._data[self._offset:end]
        self._offset = end
        return chunk

    def _read_u8(self) -> int:
        return struct.unpack("<B", self._read_bytes(1))[0]

    def _read_i8(self) -> int:
        return struct.unpack("<b", self._read_bytes(1))[0]

    def _read_u16(self) -> int:
        return struct.unpack("<H", self._read_bytes(2))[0]

    def _read_i16(self) -> int:
        return struct.unpack("<h", self._read_bytes(2))[0]

    def _read_u32(self) -> int:
        return struct.unpack("<I", self._read_bytes(4))[0]

    def _read_i32(self) -> int:
        return struct.unpack("<i", self._read_bytes(4))[0]

    def _read_u64(self) -> int:
        return struct.unpack("<Q", self._read_bytes(8))[0]

    def _read_i64(self) -> int:
        return struct.unpack("<q", self._read_bytes(8))[0]

    def _read_f32(self) -> float:
        return struct.unpack("<f", self._read_bytes(4))[0]

    def _read_f64(self) -> float:
        return struct.unpack("<d", self._read_bytes(8))[0]

    def _read_bool(self) -> bool:
        return self._read_u8() != 0

    def _read_string(self) -> str:
        length = self._read_u64()
        return self._read_bytes(length).decode("utf-8", errors="replace")

    def _read_value(self, value_type: int) -> Any:
        """Read a single metadata value based on its type enum."""
        readers = {
            GGUF_TYPE_UINT8: self._read_u8,
            GGUF_TYPE_INT8: self._read_i8,
            GGUF_TYPE_UINT16: self._read_u16,
            GGUF_TYPE_INT16: self._read_i16,
            GGUF_TYPE_UINT32: self._read_u32,
            GGUF_TYPE_INT32: self._read_i32,
            GGUF_TYPE_FLOAT32: self._read_f32,
            GGUF_TYPE_BOOL: self._read_bool,
            GGUF_TYPE_STRING: self._read_string,
            GGUF_TYPE_UINT64: self._read_u64,
            GGUF_TYPE_INT64: self._read_i64,
            GGUF_TYPE_FLOAT64: self._read_f64,
        }
        if value_type == GGUF_TYPE_ARRAY:
            return self._read_array()
        reader = readers.get(value_type)
        if reader is None:
            raise GGUFError(f"Unknown metadata value type: {value_type}")
        return reader()

    def _read_array(self) -> list[Any]:
        """Read an array value: element type (u32), count (u64), then elements."""
        elem_type = self._read_u32()
        count = self._read_u64()
        return [self._read_value(elem_type) for _ in range(count)]

    def parse(self, max_header_bytes: int = 10 * 1024 * 1024) -> dict[str, Any]:
        """Parse the GGUF file header and return structured metadata.

        Args:
            max_header_bytes: Maximum bytes to read from the file for header
                parsing. Default 10 MB, which covers even very large headers.

        Returns:
            Dictionary with keys:
                version, tensor_count, metadata_kv_count, metadata (dict),
                file_size, file_name, architecture, name, quantization,
                context_length, embedding_length, block_count,
                head_count, vocab_size, model_family
        """
        if not self.path.exists():
            raise GGUFError(f"File not found: {self.path}")

        file_size = self.path.stat().st_size

        with open(self.path, "rb") as f:
            self._data = f.read(max_header_bytes)

        self._offset = 0

        # Read magic number
        magic = self._read_u32()
        if magic != GGUF_MAGIC:
            raise GGUFError(
                f"Not a GGUF file (magic: 0x{magic:08X}, expected 0x{GGUF_MAGIC:08X})"
            )

        version = self._read_u32()
        tensor_count = self._read_u64()
        metadata_kv_count = self._read_u64()

        # Parse all metadata key-value pairs
        metadata: dict[str, Any] = {}
        for _ in range(metadata_kv_count):
            try:
                key = self._read_string()
                value_type = self._read_u32()
                value = self._read_value(value_type)
                metadata[key] = value
            except GGUFError:
                # Ran out of header bytes — return what we have so far
                break

        # Extract commonly-needed fields
        arch = metadata.get("general.architecture", "")
        name = metadata.get("general.name", "")

        # Quantization type
        file_type_int = metadata.get("general.file_type")
        quantization = FILE_TYPE_NAMES.get(file_type_int, "") if file_type_int is not None else ""

        # Architecture-specific keys
        ctx_length = metadata.get(f"{arch}.context_length")
        embedding_length = metadata.get(f"{arch}.embedding_length")
        block_count = metadata.get(f"{arch}.block_count")
        head_count = metadata.get(f"{arch}.attention.head_count")

        # Vocab size — check tokenizer metadata
        vocab_size = None
        tokens = metadata.get("tokenizer.ggml.tokens")
        if isinstance(tokens, list):
            vocab_size = len(tokens)

        # Detect model family from filename
        model_family = detect_model_family(self.path.name)

        return {
            "file_name": self.path.name,
            "file_path": str(self.path),
            "file_size": file_size,
            "version": version,
            "tensor_count": tensor_count,
            "metadata_kv_count": metadata_kv_count,
            "metadata": metadata,
            "architecture": arch,
            "name": name,
            "quantization": quantization,
            "context_length": ctx_length,
            "embedding_length": embedding_length,
            "block_count": block_count,
            "head_count": head_count,
            "vocab_size": vocab_size,
            "model_family": model_family,
        }


def detect_model_family(filename: str) -> str:
    """Detect model family from filename patterns."""
    lower = filename.lower()
    for family, patterns in MODEL_FAMILIES.items():
        for pattern in patterns:
            if pattern in lower:
                return family
    return ""


def format_size(size_bytes: int) -> str:
    """Format byte count as human-readable string (e.g., '8.5 GB')."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 ** 2:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 ** 3:
        return f"{size_bytes / 1024 ** 2:.1f} MB"
    elif size_bytes < 1024 ** 4:
        return f"{size_bytes / 1024 ** 3:.1f} GB"
    else:
        return f"{size_bytes / 1024 ** 4:.1f} TB"
