"""Check a cached snapshot without importing MLX or loading model weights."""

import json
import struct
import sys
from pathlib import Path


def check_snapshot(snapshot: Path) -> None:
    for name in (
        "config.json", "tokenizer.json", "tokenizer_config.json",
        "chat_template.jinja", "model.safetensors.index.json",
    ):
        if not (snapshot / name).is_file():
            raise ValueError("missing " + name)
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    weights = sorted(set(index["weight_map"].values()))
    if not weights:
        raise ValueError("empty weight index")
    tensor_bytes = 0
    for name in weights:
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("unsafe weight path in index")
        path = snapshot / name
        if not path.is_file():
            raise ValueError("missing " + name)
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
            if header_size > 32 * 1024 * 1024:
                raise ValueError("invalid header in " + name)
            header = json.loads(stream.read(header_size))
        data_end = max(
            (value["data_offsets"][1] for key, value in header.items()
             if key != "__metadata__"), default=0,
        )
        if path.stat().st_size != 8 + header_size + data_end:
            raise ValueError("incomplete or invalid " + name)
        tensor_bytes += data_end
    if tensor_bytes != index["metadata"]["total_size"]:
        raise ValueError("weight sizes do not match the index")


if __name__ == "__main__":
    snapshot = Path(sys.argv[1])
    try:
        check_snapshot(snapshot)
    except (OSError, ValueError, KeyError, TypeError, struct.error) as error:
        print("Local model cache is unavailable or incomplete: " + str(error), file=sys.stderr)
        print("Snapshot: " + str(snapshot), file=sys.stderr)
        print("Run on M5Max or set HF_HOME to an existing cache. No download started.",
              file=sys.stderr)
        sys.exit(1)
