# 표준 라이브러리만으로 8비트 PNG를 읽어 (너비, 높이, 채널, 픽셀 bytes)를 돌려준다. 캐시 .check.png 비교용.
# 사용: python3 -I png_px.py a.png b.png   → 크기와 픽셀 일치 여부
#       python3 -I png_px.py a.png          → 크기만
import struct, sys, zlib


def read_png(path):
    d = open(path, 'rb').read()
    assert d[:8] == b'\x89PNG\r\n\x1a\n', path
    i, idat, text = 8, b'', {}
    while i < len(d):
        n, t = struct.unpack('>I4s', d[i:i + 8])
        body = d[i + 8:i + 8 + n]
        if t == b'IHDR':
            w, h, bd, ct = struct.unpack('>IIBB', body[:10])
        elif t == b'IDAT':
            idat += body
        elif t in (b'tEXt', b'iTXt'):
            text[body.split(b'\0', 1)[0].decode()] = len(body)
        i += 12 + n
    assert bd == 8, 'bit depth'
    ch = {0: 1, 2: 3, 4: 2, 6: 4}[ct]
    raw, stride = zlib.decompress(idat), w * ch
    out, prev, p = bytearray(), bytearray(stride), 0
    for _ in range(h):
        f, row = raw[p], bytearray(raw[p + 1:p + 1 + stride])
        p += 1 + stride
        for x in range(stride):
            a = row[x - ch] if x >= ch else 0
            b = prev[x]
            c = prev[x - ch] if x >= ch else 0
            if f == 1: row[x] = (row[x] + a) & 255
            elif f == 2: row[x] = (row[x] + b) & 255
            elif f == 3: row[x] = (row[x] + (a + b) // 2) & 255
            elif f == 4:
                pa, pb, pc = abs(b - c), abs(a - c), abs(a + b - 2 * c)
                row[x] = (row[x] + (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255
        out += row
        prev = row
    return w, h, ch, bytes(out), text


if __name__ == '__main__':
    A = read_png(sys.argv[1])
    if len(sys.argv) == 2:
        print(f'{sys.argv[1]}: {A[0]}x{A[1]} ch={A[2]} text={A[4]}')
    else:
        B = read_png(sys.argv[2])
        same = A[:4] == B[:4]
        print(f'{A[0]}x{A[1]} vs {B[0]}x{B[1]}: ' + ('픽셀 완전 일치' if same else '픽셀 다름'))
        sys.exit(0 if same else 1)
