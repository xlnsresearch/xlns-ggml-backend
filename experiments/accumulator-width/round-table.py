#!/usr/bin/env python3

import math
import re
import struct
import sys

SIZE = 1 << 17


def rounded_code(index):
    x = struct.unpack("f", struct.pack("I", (index << 15) | (1 << 14)))[0]
    code = math.floor(math.log2(abs(x)) * 128 + 0.5) + 0x4000
    code = max(1, min(0x7FFF, code))
    return code | (0x8000 if x < 0 else 0)


def main():
    src, dst = sys.argv[1:3]
    with open(src) as f:
        old = [int(v) for v in re.findall(r"^\s*(\d+)\s*,", f.read(), re.M)]
    old += [0] * (SIZE - len(old))
    if len(old) != SIZE:
        raise SystemExit(f"{src}: expected at most {SIZE} entries, found {len(old)}")
    new = [code if (i >> 8) & 255 in (0, 255) else rounded_code(i) for i, code in enumerate(old)]
    step = max(abs(a - b) for a, b in zip(old, new))
    if step > 1:
        raise SystemExit(f"{src}: a code moved by {step}, expected at most 1")
    with open(dst, "w") as f:
        f.write(f"xlns16 xlns16revcvtbl[{SIZE}] = {{\n" + "".join(f"{v},\n" for v in new) + "};\n")
    changed = sum(a != b for a, b in zip(old, new))
    print(f"  rounded conversion table: {100 * changed / SIZE:.1f}% of the codes move by one")


if __name__ == "__main__":
    main()
