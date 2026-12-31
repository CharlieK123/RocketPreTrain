"""A folder of prepared rows as one small file, and back again, bit for bit.

Prepared rows are shuffled, and neighbours that have nothing to do with each other hardly get smaller. So a shard's rows are
put back in the order of play first, and the file also says where each one was. Then every column stands alone, the high
bytes of its numbers apart from the low ones. A real shard goes from 268 to 115 MB.

    pack(folder, file)      the folder's .npy and .json files
    unpack(file, folder)    the same folder. Its arrays are compared with what was packed before it gets its name
"""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import zstandard

from loader import _publish

MARK, LEVEL = b"packed rows 1\n", 6
ORDER = "perspective", "row"  # the arrays that say where a shard's row was in play


class Damaged(ValueError):
    """The file isn't what was packed."""


def planes(v):
    """An array's bytes: the first of every number, column by column, then the second, and so on."""
    v = np.ascontiguousarray(v).reshape(len(v), -1)
    return np.ascontiguousarray(v.view(np.uint8).reshape(*v.shape, v.itemsize).transpose(2, 1, 0))


def together(block, kind, shape):
    """The array that planes() took apart."""
    size, columns = np.dtype(kind).itemsize, int(np.prod(shape[1:], dtype=int))
    v = np.frombuffer(block, np.uint8).reshape(size, columns, shape[0]).transpose(2, 1, 0)
    return np.ascontiguousarray(v).view(kind).reshape(shape)


def pack(folder, file):
    """Returns the size of the file."""
    arrays = {path.stem: np.load(path) for path in sorted(folder.glob("*.npy"))}
    kept, about, blocks = {}, [], []
    if set(ORDER) <= arrays.keys():
        order = np.lexsort([arrays[name] for name in reversed(ORDER)])
        kept["order"] = np.empty(len(order), np.uint32)
        kept["order"][order] = np.arange(len(order), dtype=np.uint32)
    for name, v in {**kept, **arrays}.items():
        blocks.append(zstandard.ZstdCompressor(LEVEL).compress(planes(v[order] if kept and name not in kept else v)))
        about.append({"name": name, "kind": v.dtype.str, "shape": v.shape, "bytes": len(blocks[-1]), "sha1": hashlib.sha1(np.ascontiguousarray(v)).hexdigest()})
    head = json.dumps({"arrays": about, "ordered": bool(kept), "texts": {path.name: path.read_bytes().decode() for path in sorted(folder.glob("*.json"))}}).encode()
    part = file.with_name(file.name + ".part")
    with open(part, "wb") as out:
        for block in MARK, len(head).to_bytes(8, "little"), head, *blocks:
            out.write(block)
    part.replace(file)
    return file.stat().st_size


def unpack(file, folder):
    """The folder gets its name only when all of it is there and right."""
    scratch = folder.with_name(folder.name + ".partial")
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    with open(file, "rb") as f:
        if f.read(len(MARK)) != MARK:
            raise Damaged(f"{file.name} isn't a packed folder")
        head, order = json.loads(f.read(int.from_bytes(f.read(8), "little"))), None
        for about in head["arrays"]:
            try:
                v = together(zstandard.ZstdDecompressor().decompress(f.read(about["bytes"])), about["kind"], about["shape"])
            except (zstandard.ZstdError, ValueError) as e:
                raise Damaged(f"{about['name']} in {file.name} can't be read ({e})") from None
            if head["ordered"] and order is not None:
                v = v[order]
            if hashlib.sha1(v).hexdigest() != about["sha1"]:
                raise Damaged(f"{about['name']} in {file.name} isn't what was packed")
            if head["ordered"] and order is None:
                order = v
            else:
                np.save(scratch / f"{Path(about['name']).name}.npy", v)
        for name, text in head["texts"].items():
            (scratch / Path(name).name).write_bytes(text.encode())
    _publish(scratch, folder)
