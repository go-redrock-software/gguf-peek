"""CLI entry point for gguf-peek."""

import argparse
import sys
from pathlib import Path

from . import __version__
from .parser import GGUFError, GGUFReader, format_size
from .scanner import format_table, scan_directory


def print_single_file(info: dict) -> None:
    """Print detailed info for a single GGUF file."""
    lines = []
    lines.append(f"File: {info['file_name']} ({format_size(info['file_size'])})")

    if info.get("architecture"):
        lines.append(f"Architecture: {info['architecture']}")
    if info.get("name"):
        lines.append(f"Name: {info['name']}")
    if info.get("model_family"):
        lines.append(f"Model Family: {info['model_family']}")
    if info.get("quantization"):
        lines.append(f"Quantization: {info['quantization']}")
    if info.get("context_length") is not None:
        lines.append(f"Context Length: {info['context_length']}")
    if info.get("embedding_length") is not None:
        lines.append(f"Embedding Size: {info['embedding_length']}")
    if info.get("block_count") is not None:
        lines.append(f"Layers: {info['block_count']}")
    if info.get("head_count") is not None:
        lines.append(f"Attention Heads: {info['head_count']}")
    if info.get("vocab_size") is not None:
        lines.append(f"Vocab Size: {info['vocab_size']}")

    lines.append(f"GGUF Version: {info['version']}")
    lines.append(f"Tensor Count: {info['tensor_count']}")

    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="gguf-peek",
        description="Inspect GGUF model files without loading them.",
    )
    parser.add_argument(
        "target",
        help="Path to a .gguf file or directory to scan",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"gguf-peek {__version__}",
    )
    parser.add_argument(
        "--keys",
        action="store_true",
        help="Show all metadata keys (single file mode only)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="output_json",
        help="Output as JSON",
    )

    args = parser.parse_args(argv)
    target = Path(args.target)

    if not target.exists():
        print(f"Error: {target} does not exist", file=sys.stderr)
        return 1

    try:
        if target.is_file():
            reader = GGUFReader(target)
            info = reader.parse()

            if args.output_json:
                import json
                # Remove raw metadata from JSON output unless --keys
                output = {k: v for k, v in info.items() if k != "metadata"}
                if args.keys:
                    # Include metadata keys but skip large arrays (like token lists)
                    filtered_meta = {}
                    for k, v in info["metadata"].items():
                        if isinstance(v, list) and len(v) > 100:
                            filtered_meta[k] = f"[array of {len(v)} items]"
                        else:
                            filtered_meta[k] = v
                    output["metadata"] = filtered_meta
                print(json.dumps(output, indent=2, default=str))
            else:
                print_single_file(info)
                if args.keys:
                    print("\nMetadata Keys:")
                    for key in sorted(info["metadata"]):
                        value = info["metadata"][key]
                        # Truncate large arrays
                        if isinstance(value, list) and len(value) > 10:
                            display = f"[array of {len(value)} items]"
                        elif isinstance(value, str) and len(value) > 80:
                            display = value[:77] + "..."
                        else:
                            display = repr(value)
                        print(f"  {key}: {display}")

        elif target.is_dir():
            results = scan_directory(target)

            if args.output_json:
                import json
                # Strip raw metadata for directory scan JSON
                output = []
                for r in results:
                    entry = {k: v for k, v in r.items() if k != "metadata"}
                    output.append(entry)
                print(json.dumps(output, indent=2, default=str))
            else:
                print(format_table(results, target))
        else:
            print(f"Error: {target} is not a file or directory", file=sys.stderr)
            return 1

    except GGUFError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
