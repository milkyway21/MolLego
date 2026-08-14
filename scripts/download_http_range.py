"""Resume one explicit HTTP byte range with bounded reconnects."""

from __future__ import annotations

import argparse
import re
import socket
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


_CONTENT_RANGE_RE = re.compile(r"^bytes (\d+)-(\d+)/(\d+)$")


def parse_content_range(value: str) -> tuple[int, int, int]:
    match = _CONTENT_RANGE_RE.fullmatch(value)
    if match is None:
        raise ValueError(f"invalid Content-Range: {value!r}")
    return tuple(int(item) for item in match.groups())


def download_range(
    url: str,
    start: int,
    end: int,
    output: Path,
    *,
    timeout_seconds: float = 20.0,
    max_reconnects: int = 1_000,
) -> None:
    """Download inclusive ``start:end`` while preserving verified partial bytes."""
    if start < 0 or end < start:
        raise ValueError("invalid byte range")
    expected = end - start + 1
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = output.stat().st_size if output.exists() else 0
    if existing > expected:
        raise RuntimeError(f"partial file is larger than its range: {output}")
    reconnects = 0
    while existing < expected:
        absolute_start = start + existing
        request = Request(
            url,
            headers={
                "Range": f"bytes={absolute_start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "MolLego-EXP-005/1.0",
            },
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                if getattr(response, "status", None) != 206:
                    raise RuntimeError("server did not honor the byte-range request")
                actual_start, actual_end, _ = parse_content_range(
                    response.headers.get("Content-Range", "")
                )
                if actual_start != absolute_start or actual_end > end:
                    raise RuntimeError("server returned an unexpected byte range")
                with output.open("ab") as handle:
                    while existing < expected:
                        chunk = response.read(min(4 * 1024 * 1024, expected - existing))
                        if not chunk:
                            break
                        handle.write(chunk)
                        handle.flush()
                        existing += len(chunk)
        except (HTTPError, URLError, TimeoutError, socket.timeout, OSError) as exc:
            reconnects += 1
            if reconnects > max_reconnects:
                raise RuntimeError(
                    f"range download exceeded reconnect limit: {output}"
                ) from exc
            time.sleep(min(5.0, 0.25 * reconnects))
            existing = output.stat().st_size if output.exists() else 0
    if output.stat().st_size != expected:
        raise RuntimeError(f"range length mismatch after download: {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout-seconds", type=float, default=20.0)
    args = parser.parse_args()
    download_range(
        args.url,
        args.start,
        args.end,
        args.output,
        timeout_seconds=args.timeout_seconds,
    )
    print(f"complete {args.output} {args.output.stat().st_size}")


if __name__ == "__main__":
    main()
