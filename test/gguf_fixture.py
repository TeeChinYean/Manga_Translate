"""Write tiny GGUF files (header + metadata only) for tests."""
import struct


def _s(text):
    b = text.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path, nextn=None):
    kvs = [_s("general.architecture") + struct.pack("<I", 8) + _s("qwen35"),
           # a string array before the key, like tokenizer.ggml.tokens
           _s("tokenizer.ggml.tokens") + struct.pack("<I", 9) + struct.pack("<IQ", 8, 3) + _s("a") + _s("bb") + _s("ccc"),
           _s("qwen35.block_count") + struct.pack("<I", 4) + struct.pack("<I", 32)]
    if nextn is not None:
        kvs.append(_s("qwen35.nextn_predict_layers") + struct.pack("<I", 4) + struct.pack("<I", nextn))
    with open(path, "wb") as f:
        f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    return path
