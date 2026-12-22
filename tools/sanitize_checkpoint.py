"""Remove local project paths from protocol-2/3 PyTorch ZIP checkpoints.

Only string opcodes are rewritten. Tensor storage and all other ZIP members stay
byte-for-byte identical. This utility never unpickles or executes model contents.
"""
import argparse
import os
from pathlib import Path
import pickletools
import re
import struct
import tempfile
import zipfile


def clean_path(value):
    # Training paths in this project are rooted in a user's project directory.
    return re.sub(r"^/(?:home|Users)/[^/]+/[^/]+(?=/|$)", ".", value)


def sanitize_pickle(data):
    operations = list(pickletools.genops(data))
    if not operations or operations[0][0].name != "PROTO" or operations[0][1] not in (2, 3):
        raise ValueError("Only protocol-2/3 checkpoints are supported")
    chunks = []
    changed = 0
    for index, (opcode, value, start) in enumerate(operations):
        end = operations[index + 1][2] if index + 1 < len(operations) else len(data)
        if opcode.name == "BINUNICODE" and clean_path(value) != value:
            encoded = clean_path(value).encode("utf-8")
            chunks.append(b"X" + struct.pack("<I", len(encoded)) + encoded)
            changed += 1
        else:
            chunks.append(data[start:end])
    result = b"".join(chunks)
    list(pickletools.genops(result))  # Validate the rewritten instruction stream.
    return result, changed


def sanitize_checkpoint(path):
    path = Path(path)
    replacements = {}
    changed = 0
    with zipfile.ZipFile(path) as source:
        for member in source.infolist():
            if member.filename.endswith("/data.pkl"):
                data, count = sanitize_pickle(source.read(member))
                replacements[member.filename] = data
                changed += count
        if not replacements:
            raise ValueError("Checkpoint has no data.pkl member")
        if not changed:
            return 0
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", dir=path.parent)
        os.close(descriptor)
        try:
            with zipfile.ZipFile(temporary, "w") as destination:
                destination.comment = source.comment
                for member in source.infolist():
                    data = replacements.get(member.filename)
                    if data is None:
                        data = source.read(member)
                    destination.writestr(member, data)
            os.chmod(temporary, path.stat().st_mode & 0o777)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return changed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    for checkpoint in parser.parse_args().checkpoints:
        count = sanitize_checkpoint(checkpoint)
        print(f"{checkpoint.name}: sanitized {count} local paths")
