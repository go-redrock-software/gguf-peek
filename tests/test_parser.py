"""Tests for gguf_peek.parser using synthetic GGUF headers."""

import struct
import tempfile
from pathlib import Path

import pytest

from gguf_peek.parser import (
    FILE_TYPE_NAMES,
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_TYPE_UINT64,
    GGUFError,
    GGUFReader,
    detect_model_family,
    format_size,
)


def _pack_string(s: str) -> bytes:
    """Pack a GGUF string: uint64 length + raw bytes."""
    encoded = s.encode("utf-8")
    return struct.pack("<Q", len(encoded)) + encoded


def _pack_kv_string(key: str, value: str) -> bytes:
    """Pack a GGUF metadata KV pair with a string value."""
    data = _pack_string(key)
    data += struct.pack("<I", GGUF_TYPE_STRING)
    data += _pack_string(value)
    return data


def _pack_kv_uint32(key: str, value: int) -> bytes:
    """Pack a GGUF metadata KV pair with a uint32 value."""
    data = _pack_string(key)
    data += struct.pack("<I", GGUF_TYPE_UINT32)
    data += struct.pack("<I", value)
    return data


def _pack_kv_bool(key: str, value: bool) -> bytes:
    """Pack a GGUF metadata KV pair with a bool value."""
    data = _pack_string(key)
    data += struct.pack("<I", GGUF_TYPE_BOOL)
    data += struct.pack("<B", 1 if value else 0)
    return data


def _pack_kv_array_string(key: str, values: list[str]) -> bytes:
    """Pack a GGUF metadata KV pair with an array of strings."""
    data = _pack_string(key)
    data += struct.pack("<I", GGUF_TYPE_ARRAY)
    data += struct.pack("<I", GGUF_TYPE_STRING)  # element type
    data += struct.pack("<Q", len(values))  # count
    for v in values:
        data += _pack_string(v)
    return data


def build_gguf(
    version: int = 3,
    tensor_count: int = 0,
    kv_pairs: list[bytes] | None = None,
) -> bytes:
    """Build a minimal synthetic GGUF file header."""
    if kv_pairs is None:
        kv_pairs = []
    header = struct.pack("<I", GGUF_MAGIC)
    header += struct.pack("<I", version)
    header += struct.pack("<Q", tensor_count)
    header += struct.pack("<Q", len(kv_pairs))
    for kv in kv_pairs:
        header += kv
    return header


def write_gguf(tmp_path: Path, data: bytes, filename: str = "test.gguf") -> Path:
    """Write synthetic GGUF data to a temporary file."""
    path = tmp_path / filename
    path.write_bytes(data)
    return path


class TestGGUFReader:
    """Tests for the GGUFReader class."""

    def test_minimal_valid_gguf(self, tmp_path: Path):
        """Parse a GGUF with no metadata."""
        data = build_gguf(version=3, tensor_count=42)
        path = write_gguf(tmp_path, data)

        reader = GGUFReader(path)
        info = reader.parse()

        assert info["version"] == 3
        assert info["tensor_count"] == 42
        assert info["metadata_kv_count"] == 0
        assert info["metadata"] == {}
        assert info["file_name"] == "test.gguf"

    def test_string_metadata(self, tmp_path: Path):
        """Parse string metadata values."""
        kv = [
            _pack_kv_string("general.architecture", "llama"),
            _pack_kv_string("general.name", "Llama-3.1-8B-Instruct"),
        ]
        data = build_gguf(version=3, tensor_count=10, kv_pairs=kv)
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()

        assert info["architecture"] == "llama"
        assert info["name"] == "Llama-3.1-8B-Instruct"
        assert info["metadata"]["general.architecture"] == "llama"

    def test_numeric_metadata(self, tmp_path: Path):
        """Parse uint32 metadata values (context length, embedding, etc.)."""
        kv = [
            _pack_kv_string("general.architecture", "llama"),
            _pack_kv_uint32("llama.context_length", 131072),
            _pack_kv_uint32("llama.embedding_length", 4096),
            _pack_kv_uint32("llama.block_count", 32),
            _pack_kv_uint32("llama.attention.head_count", 32),
            _pack_kv_uint32("general.file_type", 7),  # Q8_0
        ]
        data = build_gguf(version=3, tensor_count=200, kv_pairs=kv)
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()

        assert info["context_length"] == 131072
        assert info["embedding_length"] == 4096
        assert info["block_count"] == 32
        assert info["head_count"] == 32
        assert info["quantization"] == "Q8_0"

    def test_vocab_from_token_array(self, tmp_path: Path):
        """Detect vocab size from tokenizer.ggml.tokens array."""
        tokens = ["<s>", "</s>", "hello", "world", "test"]
        kv = [
            _pack_kv_string("general.architecture", "llama"),
            _pack_kv_array_string("tokenizer.ggml.tokens", tokens),
        ]
        data = build_gguf(version=3, tensor_count=10, kv_pairs=kv)
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()

        assert info["vocab_size"] == 5

    def test_bool_metadata(self, tmp_path: Path):
        """Parse bool metadata values."""
        kv = [
            _pack_kv_bool("general.some_flag", True),
        ]
        data = build_gguf(version=3, tensor_count=0, kv_pairs=kv)
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()
        assert info["metadata"]["general.some_flag"] is True

    def test_file_size_reported(self, tmp_path: Path):
        """File size is reported in the result."""
        data = build_gguf() + b"\x00" * 1000  # pad with zeros
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()
        assert info["file_size"] == len(data)

    def test_invalid_magic(self, tmp_path: Path):
        """Reject files with wrong magic bytes."""
        data = struct.pack("<I", 0xDEADBEEF) + b"\x00" * 20
        path = write_gguf(tmp_path, data)

        with pytest.raises(GGUFError, match="Not a GGUF file"):
            GGUFReader(path).parse()

    def test_file_not_found(self):
        """Raise GGUFError for missing files."""
        with pytest.raises(GGUFError, match="File not found"):
            GGUFReader("/nonexistent/path/model.gguf").parse()

    def test_model_family_from_filename(self, tmp_path: Path):
        """Detect model family from filename."""
        data = build_gguf()
        path = write_gguf(tmp_path, data, filename="Llama-3.1-8B-Q8_0.gguf")

        info = GGUFReader(path).parse()
        assert info["model_family"] == "Llama"

    def test_all_quantization_types_known(self):
        """Verify all llama_ftype values have names."""
        expected_types = [
            0, 1, 2, 3, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18,
            19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32,
            36, 37,
        ]
        for ft in expected_types:
            assert ft in FILE_TYPE_NAMES, f"File type {ft} not in FILE_TYPE_NAMES"

    def test_version_2(self, tmp_path: Path):
        """Accept GGUF version 2."""
        data = build_gguf(version=2, tensor_count=5)
        path = write_gguf(tmp_path, data)

        info = GGUFReader(path).parse()
        assert info["version"] == 2

    def test_truncated_header(self, tmp_path: Path):
        """Gracefully handle a header that's cut off mid-metadata."""
        kv = [
            _pack_kv_string("general.architecture", "llama"),
            _pack_kv_uint32("llama.context_length", 131072),
        ]
        data = build_gguf(version=3, tensor_count=10, kv_pairs=kv)
        # Truncate mid-way through the second KV pair
        truncated = data[:len(data) - 5]
        path = write_gguf(tmp_path, truncated)

        # Should still parse the first KV pair successfully
        info = GGUFReader(path).parse()
        assert info["architecture"] == "llama"
        # The second KV pair may or may not be present depending on
        # exactly where the truncation happened

    def test_empty_file(self, tmp_path: Path):
        """Reject an empty file."""
        path = tmp_path / "empty.gguf"
        path.write_bytes(b"")

        with pytest.raises(GGUFError):
            GGUFReader(path).parse()

    def test_too_short_for_header(self, tmp_path: Path):
        """Reject a file shorter than the minimum GGUF header."""
        path = tmp_path / "short.gguf"
        path.write_bytes(b"GGUF")  # magic only, no version/counts

        with pytest.raises(GGUFError):
            GGUFReader(path).parse()

    def test_multiple_architectures(self, tmp_path: Path):
        """Parse architecture-specific keys for non-llama models."""
        kv = [
            _pack_kv_string("general.architecture", "qwen2"),
            _pack_kv_uint32("qwen2.context_length", 262144),
            _pack_kv_uint32("qwen2.embedding_length", 3584),
            _pack_kv_uint32("qwen2.block_count", 28),
            _pack_kv_uint32("general.file_type", 15),  # Q4_K_M
        ]
        data = build_gguf(version=3, tensor_count=150, kv_pairs=kv)
        path = write_gguf(tmp_path, data, filename="Qwen2.5-7B-Q4_K_M.gguf")

        info = GGUFReader(path).parse()

        assert info["architecture"] == "qwen2"
        assert info["context_length"] == 262144
        assert info["embedding_length"] == 3584
        assert info["block_count"] == 28
        assert info["quantization"] == "Q4_K_M"
        assert info["model_family"] == "Qwen"


class TestDetectModelFamily:
    """Tests for detect_model_family()."""

    def test_known_families(self):
        assert detect_model_family("Llama-3.1-8B-Q8_0.gguf") == "Llama"
        assert detect_model_family("Qwen2.5-72B-Q4_K_M.gguf") == "Qwen"
        assert detect_model_family("Mistral-7B-v0.3.gguf") == "Mistral"
        assert detect_model_family("gemma-2-27b-it-Q6_K.gguf") == "Gemma"
        assert detect_model_family("phi-4-reasoning-Q8_0.gguf") == "Phi"
        assert detect_model_family("deepseek-coder-v2.gguf") == "DeepSeek"
        assert detect_model_family("nomic-embed-text-v1.5.gguf") == "Nomic"

    def test_unknown_family(self):
        assert detect_model_family("random-model-v1.gguf") == ""


class TestFormatSize:
    """Tests for format_size()."""

    def test_bytes(self):
        assert format_size(512) == "512 B"

    def test_kilobytes(self):
        assert format_size(1536) == "1.5 KB"

    def test_megabytes(self):
        assert format_size(274 * 1024 * 1024) == "274.0 MB"

    def test_gigabytes(self):
        size = int(8.5 * 1024 ** 3)
        assert format_size(size) == "8.5 GB"

    def test_terabytes(self):
        size = int(1.2 * 1024 ** 4)
        assert format_size(size) == "1.2 TB"
