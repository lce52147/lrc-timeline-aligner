"""Small dependency-free QR Code encoder (ISO/IEC 18004, byte mode, versions 1-10) that renders SVG for the review page's pairing panel.

MIT License

Copyright (c) 2026 LRC tools contributors

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"),
to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense,
and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
IN THE SOFTWARE.

Written for this repository from the public specification; the module layout (function patterns, zig-zag placement, block interleaving, mask scoring)
follows the approach documented by Nayuki's QR Code generator library (MIT, https://www.nayuki.io/page/qr-code-generator-library). No code was copied.
"""
from __future__ import annotations

MAX_VERSION = 10
_ECL_BITS = {"L": 1, "M": 0, "Q": 3, "H": 2}
_ECL_ROW = {"L": 0, "M": 1, "Q": 2, "H": 3}
# error-correction codewords per block / number of blocks, indexed [ecl row][version] (index 0 unused)
_ECC_PER_BLOCK = (
    (0, 7, 10, 15, 20, 26, 18, 20, 24, 30, 18),
    (0, 10, 16, 26, 18, 24, 16, 18, 22, 22, 26),
    (0, 13, 22, 18, 26, 18, 24, 18, 22, 20, 24),
    (0, 17, 28, 22, 16, 22, 28, 26, 26, 24, 28),
)
_BLOCKS = (
    (0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 4),
    (0, 1, 1, 1, 2, 2, 4, 4, 4, 5, 5),
    (0, 1, 1, 2, 2, 4, 4, 6, 6, 8, 8),
    (0, 1, 1, 2, 4, 4, 4, 5, 6, 8, 8),
)


def _raw_codewords(version):
    result = (16 * version + 128) * version + 64
    if version >= 2:
        align = version // 7 + 2
        result -= (25 * align - 10) * align - 55
        if version >= 7:
            result -= 36
    return result // 8


def data_capacity(version, ecc):
    """Data codewords of a version at an error-correction level."""
    row = _ECL_ROW[ecc]
    return _raw_codewords(version) - _ECC_PER_BLOCK[row][version] * _BLOCKS[row][version]


# --- Reed-Solomon over GF(256) / 0x11D --------------------------------------------------------------------------------------------------------

def _gf_mul(x, y):
    result = 0
    for i in range(7, -1, -1):
        result = (result << 1) ^ ((result >> 7) * 0x11D)
        result ^= ((y >> i) & 1) * x
    return result


def _rs_divisor(degree):
    result = [0] * (degree - 1) + [1]
    root = 1
    for _ in range(degree):
        for j in range(degree):
            result[j] = _gf_mul(result[j], root)
            if j + 1 < degree:
                result[j] ^= result[j + 1]
        root = _gf_mul(root, 2)
    return result


def _rs_remainder(data, divisor):
    result = [0] * len(divisor)
    for byte in data:
        factor = byte ^ result.pop(0)
        result.append(0)
        for i, coef in enumerate(divisor):
            result[i] ^= _gf_mul(coef, factor)
    return result


# --- codewords ---------------------------------------------------------------------------------------------------------------------------------

def _data_codewords(payload, version, ecc):
    bits = [0, 1, 0, 0]
    count_bits = 8 if version < 10 else 16
    bits += [(len(payload) >> i) & 1 for i in range(count_bits - 1, -1, -1)]
    for byte in payload:
        bits += [(byte >> i) & 1 for i in range(7, -1, -1)]
    capacity_bits = data_capacity(version, ecc) * 8
    bits += [0] * min(4, capacity_bits - len(bits))
    bits += [0] * (-len(bits) % 8)
    words = [int("".join(map(str, bits[i:i + 8])), 2) for i in range(0, len(bits), 8)]
    pad = 0xEC
    while len(words) < capacity_bits // 8:
        words.append(pad)
        pad ^= 0xEC ^ 0x11
    return words


def _interleave(data, version, ecc):
    row = _ECL_ROW[ecc]
    blocks, ecc_len, raw = _BLOCKS[row][version], _ECC_PER_BLOCK[row][version], _raw_codewords(version)
    short_blocks, short_len = blocks - raw % blocks, raw // blocks
    divisor = _rs_divisor(ecc_len)
    out, start = [], 0
    for i in range(blocks):
        length = short_len - ecc_len + (0 if i < short_blocks else 1)
        block = data[start:start + length]
        start += length
        parity = _rs_remainder(block, divisor)
        if i < short_blocks:
            block = block + [0]  # placeholder so every block has the same length; skipped below
        out.append(block + parity)
    result = []
    for i in range(len(out[0])):
        for j, block in enumerate(out):
            if i != short_len - ecc_len or j >= short_blocks:
                result.append(block[i])
    return result


# --- matrix ------------------------------------------------------------------------------------------------------------------------------------

class _Matrix:
    def __init__(self, version):
        self.version = version
        self.size = version * 4 + 17
        self.cells = [[False] * self.size for _ in range(self.size)]
        self.reserved = [[False] * self.size for _ in range(self.size)]

    def set(self, x, y, dark, function=True):
        self.cells[y][x] = bool(dark)
        if function:
            self.reserved[y][x] = True

    def draw_functions(self):
        size = self.size
        for i in range(size):
            self.set(6, i, i % 2 == 0)
            self.set(i, 6, i % 2 == 0)
        for cx, cy in ((3, 3), (size - 4, 3), (3, size - 4)):
            for dy in range(-4, 5):
                for dx in range(-4, 5):
                    x, y = cx + dx, cy + dy
                    if 0 <= x < size and 0 <= y < size:
                        self.set(x, y, max(abs(dx), abs(dy)) not in (2, 4))
        positions = self.alignment_positions()
        last = len(positions) - 1
        for i, py in enumerate(positions):
            for j, px in enumerate(positions):
                if (i == 0 and j == 0) or (i == 0 and j == last) or (i == last and j == 0):
                    continue
                for dy in range(-2, 3):
                    for dx in range(-2, 3):
                        self.set(px + dx, py + dy, max(abs(dx), abs(dy)) != 1)
        self.draw_format(0)
        self.draw_version()

    def alignment_positions(self):
        if self.version == 1:
            return []
        count = self.version // 7 + 2
        step = (self.version * 4 + count * 2 + 1) // (count * 2 - 2) * 2
        return list(reversed([self.size - 7 - i * step for i in range(count - 1)] + [6]))

    def draw_format(self, ecc_bits_mask):
        ecc, mask = ecc_bits_mask if isinstance(ecc_bits_mask, tuple) else (0, ecc_bits_mask)
        data = (ecc << 3) | mask
        rem = data
        for _ in range(10):
            rem = (rem << 1) ^ ((rem >> 9) * 0x537)
        bits = ((data << 10) | rem) ^ 0x5412
        size = self.size
        bit = lambda i: (bits >> i) & 1 == 1
        for i in range(0, 6):
            self.set(8, i, bit(i))
        self.set(8, 7, bit(6))
        self.set(8, 8, bit(7))
        self.set(7, 8, bit(8))
        for i in range(9, 15):
            self.set(14 - i, 8, bit(i))
        for i in range(0, 8):
            self.set(size - 1 - i, 8, bit(i))
        for i in range(8, 15):
            self.set(8, size - 15 + i, bit(i))
        self.set(8, size - 8, True)

    def draw_version(self):
        if self.version < 7:
            return
        rem = self.version
        for _ in range(12):
            rem = (rem << 1) ^ ((rem >> 11) * 0x1F25)
        bits = (self.version << 12) | rem
        for i in range(18):
            dark = (bits >> i) & 1 == 1
            a, b = self.size - 11 + i % 3, i // 3
            self.set(a, b, dark)
            self.set(b, a, dark)

    def place(self, codewords):
        size, index, total = self.size, 0, len(codewords) * 8
        for right in range(size - 1, 0, -2):
            if right <= 6:
                right -= 1  # the vertical timing column is skipped
            for vert in range(size):
                for j in range(2):
                    x = right - j
                    y = size - 1 - vert if ((right + 1) & 2) == 0 else vert
                    if not self.reserved[y][x] and index < total:
                        self.cells[y][x] = (codewords[index >> 3] >> (7 - (index & 7))) & 1 == 1
                        index += 1

    def apply_mask(self, mask):
        tests = (lambda x, y: (x + y) % 2 == 0, lambda x, y: y % 2 == 0, lambda x, y: x % 3 == 0, lambda x, y: (x + y) % 3 == 0,
                 lambda x, y: (x // 3 + y // 2) % 2 == 0, lambda x, y: x * y % 2 + x * y % 3 == 0,
                 lambda x, y: (x * y % 2 + x * y % 3) % 2 == 0, lambda x, y: ((x + y) % 2 + x * y % 3) % 2 == 0)
        test = tests[mask]
        for y in range(self.size):
            for x in range(self.size):
                if not self.reserved[y][x] and test(x, y):
                    self.cells[y][x] = not self.cells[y][x]

    def penalty(self):
        size, cells, score = self.size, self.cells, 0
        lines = [row for row in cells] + [[cells[y][x] for y in range(size)] for x in range(size)]
        pattern = [True, False, True, True, True, False, True]
        for line in lines:
            run = 1
            for i in range(1, size):
                if line[i] == line[i - 1]:
                    run += 1
                else:
                    score += 3 + run - 5 if run >= 5 else 0
                    run = 1
            score += 3 + run - 5 if run >= 5 else 0
            for i in range(size - 6):
                if line[i:i + 7] == pattern:
                    before = line[max(0, i - 4):i]
                    after = line[i + 7:i + 11]
                    if (len(before) == 4 and not any(before)) or (len(after) == 4 and not any(after)):
                        score += 40
        for y in range(size - 1):
            for x in range(size - 1):
                if cells[y][x] == cells[y][x + 1] == cells[y + 1][x] == cells[y + 1][x + 1]:
                    score += 3
        dark = sum(map(sum, cells))
        total = size * size
        score += ((abs(dark * 20 - total * 10) + total - 1) // total - 1) * 10
        return score


def encode(text, ecc="M"):
    """The module matrix (list of rows of bool) of ``text`` at the smallest version that fits; raises ValueError when it does not fit version 10."""
    if ecc not in _ECL_ROW:
        raise ValueError("ecc must be one of L, M, Q, H")
    payload = text.encode("utf-8")
    for version in range(1, MAX_VERSION + 1):
        if len(payload) <= data_capacity(version, ecc) - (2 if version < 10 else 3):
            break
    else:
        raise ValueError("text is too long for a version 10 QR code")
    codewords = _interleave(_data_codewords(payload, version, ecc), version, ecc)
    matrix = _Matrix(version)
    matrix.draw_functions()
    matrix.place(codewords)
    best, best_mask = None, 0
    for mask in range(8):
        matrix.apply_mask(mask)
        matrix.draw_format((_ECL_BITS[ecc], mask))
        score = matrix.penalty()
        matrix.apply_mask(mask)  # XOR again: back to the unmasked data
        if best is None or score < best:
            best, best_mask = score, mask
    matrix.apply_mask(best_mask)
    matrix.draw_format((_ECL_BITS[ecc], best_mask))
    return matrix.cells


def svg(text, ecc="M", border=4):
    """The QR code of ``text`` as a standalone SVG (black modules on white, quiet zone ``border`` modules). Falls back to level L when M does not fit."""
    try:
        cells = encode(text, ecc)
    except ValueError:
        if ecc == "L":
            raise
        cells = encode(text, "L")
    size = len(cells)
    parts = []
    for y, row in enumerate(cells):
        x = 0
        while x < size:
            if row[x]:
                start = x
                while x < size and row[x]:
                    x += 1
                parts.append(f"M{start + border},{y + border}h{x - start}v1h-{x - start}z")
            else:
                x += 1
    total = size + border * 2
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {total} {total}" shape-rendering="crispEdges" role="img" aria-label="QR code">'
            f'<rect width="{total}" height="{total}" fill="#fff"/><path d="{"".join(parts)}" fill="#000"/></svg>')
