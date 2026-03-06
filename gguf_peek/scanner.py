"""Directory scanner — recursively finds and inspects GGUF files."""

from pathlib import Path

from .parser import GGUFError, GGUFReader, format_size


def scan_directory(directory: str | Path) -> list[dict]:
    """Recursively find all .gguf files and parse their headers.

    Returns a list of parsed metadata dicts (one per file), sorted by
    path. Files that fail to parse are included with an 'error' key.
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")

    results = []
    for gguf_path in sorted(root.rglob("*.gguf")):
        if not gguf_path.is_file():
            continue
        try:
            reader = GGUFReader(gguf_path)
            info = reader.parse()
            # Store path relative to scan root for cleaner display
            info["relative_path"] = str(gguf_path.relative_to(root))
            results.append(info)
        except (GGUFError, OSError) as e:
            results.append({
                "file_name": gguf_path.name,
                "file_path": str(gguf_path),
                "relative_path": str(gguf_path.relative_to(root)),
                "file_size": gguf_path.stat().st_size if gguf_path.exists() else 0,
                "error": str(e),
            })

    return results


def format_table(results: list[dict], root: str | Path) -> str:
    """Format scan results as a text table with summary."""
    if not results:
        return f"No GGUF files found in {root}"

    # Separate successful parses from errors
    parsed = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    total_count = len(results)
    total_size = sum(r.get("file_size", 0) for r in results)

    lines = []
    lines.append(f"Found {total_count} GGUF file{'s' if total_count != 1 else ''} ({format_size(total_size)} total)")
    lines.append("")

    if parsed:
        # Calculate column widths
        col_file = "File"
        col_size = "Size"
        col_arch = "Arch"
        col_quant = "Quant"
        col_ctx = "Ctx"

        rows = []
        for r in parsed:
            rel = r.get("relative_path", r["file_name"])
            size = format_size(r["file_size"])
            arch = r.get("architecture", "") or ""
            quant = r.get("quantization", "") or ""
            ctx = str(r["context_length"]) if r.get("context_length") else ""
            rows.append((rel, size, arch, quant, ctx))

        # Determine column widths
        w_file = max(len(col_file), max(len(r[0]) for r in rows))
        w_size = max(len(col_size), max(len(r[1]) for r in rows))
        w_arch = max(len(col_arch), max(len(r[2]) for r in rows))
        w_quant = max(len(col_quant), max(len(r[3]) for r in rows))
        w_ctx = max(len(col_ctx), max(len(r[4]) for r in rows))

        # Cap file column at 60 chars to avoid overly wide tables
        w_file = min(w_file, 60)

        # Header
        header = (
            f"{col_file:<{w_file}}  {col_size:>{w_size}}  "
            f"{col_arch:<{w_arch}}  {col_quant:<{w_quant}}  {col_ctx:>{w_ctx}}"
        )
        separator = (
            f"{'-' * w_file}  {'-' * w_size}  "
            f"{'-' * w_arch}  {'-' * w_quant}  {'-' * w_ctx}"
        )
        lines.append(header)
        lines.append(separator)

        for rel, size, arch, quant, ctx in rows:
            # Truncate filename if needed
            display_file = rel if len(rel) <= w_file else "..." + rel[-(w_file - 3):]
            line = (
                f"{display_file:<{w_file}}  {size:>{w_size}}  "
                f"{arch:<{w_arch}}  {quant:<{w_quant}}  {ctx:>{w_ctx}}"
            )
            lines.append(line)

    if errors:
        lines.append("")
        lines.append(f"Errors ({len(errors)} file{'s' if len(errors) != 1 else ''}):")
        for r in errors:
            lines.append(f"  {r.get('relative_path', r['file_name'])}: {r['error']}")

    # Summary by architecture
    if parsed:
        arch_stats: dict[str, tuple[int, int]] = {}
        for r in parsed:
            arch = r.get("architecture", "") or "unknown"
            count, size = arch_stats.get(arch, (0, 0))
            arch_stats[arch] = (count + 1, size + r["file_size"])

        lines.append("")
        lines.append("Summary:")
        for arch in sorted(arch_stats, key=lambda a: arch_stats[a][1], reverse=True):
            count, size = arch_stats[arch]
            lines.append(f"  {arch}: {count} file{'s' if count != 1 else ''} ({format_size(size)})")

    return "\n".join(lines)
