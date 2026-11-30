"""Extracted Phase 10B assembly for pre-encoded Q3_K gate/up donors."""
from hashlib import sha256
import os
from pathlib import Path
import struct
from tempfile import TemporaryDirectory

import gguf
import numpy as np

from shape_budget import tensor_bytes

Q2_K = gguf.GGMLQuantizationType.Q2_K
Q3_K = gguf.GGMLQuantizationType.Q3_K
Q4_0 = gguf.GGMLQuantizationType.Q4_0


def _aligned(size, alignment):
    return ((size + alignment - 1) // alignment) * alignment


def _write_partial(base, replacements, partial, name):
    reader = gguf.GGUFReader(base)
    fields = reader.fields
    if (
        reader.endianess != gguf.GGUFEndian.LITTLE
        or int(fields["GGUF.version"].parts[-1][0]) != 3
        or fields["general.architecture"].parts[-1].tobytes() != b"gemma4"
        or int(fields["gemma4.expert_feed_forward_length"].parts[-1][0]) != 704
    ):
        raise ValueError("Expected a little-endian Native-704 Gemma 4 GGUF v3")
    tensors = {t.name: t for t in reader.tensors}
    donors = {}
    for layer, path in replacements.items():
        if layer not in range(30):
            raise ValueError(f"Invalid layer {layer}")
        gate = tensors[f"blk.{layer}.ffn_gate_up_exps.weight"]
        down = tensors[f"blk.{layer}.ffn_down_exps.weight"]
        width, rows, experts = map(int, gate.shape)
        if (rows != 1408 or gate.tensor_type != Q2_K
                or tuple(down.shape) != (704, width, experts) or down.tensor_type != Q4_0):
            raise ValueError(f"Unexpected gate/up or down layout at layer {layer}")
        size = tensor_bytes((experts, rows, width), "Q3_K")
        if path.stat().st_size != size:
            raise ValueError(f"Wrong Q3_K donor byte count at layer {layer}")
        donors[gate.name] = (path, size)

    head = bytearray(reader.data[:reader.data_offset])
    origin = reader.data.ctypes.data

    def set_header(part, data):
        pos = part.ctypes.data - origin
        if len(data) != part.nbytes or head[pos:pos + len(data)] != part.tobytes():
            raise ValueError("Header update must preserve field layout")
        head[pos:pos + len(data)] = data

    set_header(fields["general.name"].parts[-1], name.encode("utf-8"))
    expected = {}
    offset = 0
    for tensor in sorted(reader.tensors, key=lambda t: t.data_offset):
        donor = donors.get(tensor.name)
        quant_type = Q3_K if donor else tensor.tensor_type
        size = donor[1] if donor else int(tensor.n_bytes)
        set_header(tensor.field.parts[-2], struct.pack("<I", quant_type.value))
        set_header(tensor.field.parts[-1], struct.pack("<Q", offset))
        expected[tensor.name] = (quant_type, size, reader.data_offset + offset)
        offset = _aligned(offset + size, int(reader.alignment))

    digests = {}
    with partial.open("xb") as out, base.open("rb") as source:
        out.write(head)
        for key, (_, size, position) in expected.items():
            if out.tell() != position:
                raise ValueError(f"Wrong output offset for {key}")
            digest = sha256()
            if key in donors:
                path, _ = donors[key]
                with path.open("rb") as donor:
                    _copy_exact(donor, out, size, digest)
                    if donor.read(1):
                        raise ValueError(f"Donor size changed for {key}")
            else:
                source.seek(tensors[key].data_offset)
                _copy_exact(source, out, size, digest)
            digests[key] = digest.digest()
            out.write(bytes(_aligned(size, int(reader.alignment)) - size))
    if partial.stat().st_size != reader.data_offset + offset:
        raise ValueError("Wrong output file size")
    return expected, digests


def _copy_exact(source, out, left, digest):
    while left:
        chunk = source.read(min(left, 4 << 20))
        if not chunk:
            raise EOFError("Incomplete tensor payload")
        out.write(chunk)
        digest.update(chunk)
        left -= len(chunk)


def _verify(path, expected, digests):
    reader = gguf.GGUFReader(path)
    return len(reader.tensors) == len(expected) and all(
        (t.tensor_type, int(t.n_bytes), t.data_offset) == expected.get(t.name)
        and sha256(t.data).digest() == digests[t.name]
        for t in reader.tensors
    )


def assemble_native704(base: Path, replacements: dict[int, Path], output: Path, name: str):
    """Patch an immutable base using raw donor bytes. Publish into an unused path."""
    if not replacements:
        raise ValueError("Supply at least one pre-encoded gate/up donor")
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as folder:
        partial = Path(folder) / "candidate.gguf"
        expected, digests = _write_partial(base, replacements, partial, name)
        if not _verify(partial, expected, digests):
            raise ValueError("Output tensor layout or digest mismatch")
        os.link(partial, output)


def _fixture():
    with TemporaryDirectory() as folder:
        root = Path(folder)
        base, donor, output = (root / name for name in ("base.gguf", "gate.q3k", "mixed.gguf"))
        gate_name = "blk.0.ffn_gate_up_exps.weight"
        down_name = "blk.0.ffn_down_exps.weight"
        other_gate = "blk.1.ffn_gate_up_exps.weight"
        scale = np.array([0.5, 1.0, 1.5], dtype=np.float32)
        assert (tensor_bytes((1, 1408, 256), "Q2_K"),
                tensor_bytes((1, 1408, 256), "Q3_K")) == (1408 * 84, 1408 * 110)
        gate = np.zeros((1, 1408, 84), dtype=np.uint8)
        down = np.full((1, 256, 396), 42, dtype=np.uint8)
        original = gguf.GGUFWriter(base, "gemma4")
        original.add_name("Q2")
        original.add_uint32("gemma4.expert_feed_forward_length", 704)
        original.add_tensor(gate_name, gate, raw_dtype=Q2_K)
        original.add_tensor("fixture.scale", scale)
        original.add_tensor(down_name, down, raw_dtype=Q4_0)
        original.add_tensor(other_gate, gate, raw_dtype=Q2_K)
        original.write_header_to_file()
        original.write_kv_data_to_file()
        original.write_tensors_to_file()
        original.close()
        base_digest = sha256(base.read_bytes()).digest()
        donor_data = bytes([9]) * (1408 * 110)
        donor.write_bytes(donor_data)
        assemble_native704(base, {0: donor}, output, "Q3")
        mixed = gguf.GGUFReader(output)
        gate_tensor, scale_tensor, down_tensor, unchanged = mixed.tensors
        assert tuple(gate_tensor.shape) == (256, 1408, 1)
        assert gate_tensor.tensor_type == Q3_K and gate_tensor.data.tobytes() == donor_data
        np.testing.assert_array_equal(scale_tensor.data, scale)
        assert scale_tensor.n_bytes == 12 and down_tensor.data_offset - scale_tensor.data_offset == mixed.alignment
        assert down_tensor.tensor_type == Q4_0 and down_tensor.data.tobytes() == down.tobytes()
        assert unchanged.tensor_type == Q2_K and unchanged.data.tobytes() == gate.tobytes()
        assert sha256(base.read_bytes()).digest() == base_digest
        assert mixed.fields["gemma4.expert_feed_forward_length"].parts[-1][0] == 704
        del gate_tensor, scale_tensor, down_tensor, unchanged, mixed

        donor.write_bytes(b"short")
        invalid = root / "invalid.gguf"
        try:
            assemble_native704(base, {0: donor}, invalid, "Q3")
        except ValueError:
            assert not invalid.exists()
        else:
            raise AssertionError("Expected a short donor to be rejected")
    print("PASS: Native-704 synthetic GGUF replacement, unchanged tensors and donor validation")


if __name__ == "__main__":
    _fixture()
