#!/usr/bin/env python3
"""
stegtool - keyed, authenticated LSB steganography for lossless images (PNG/BMP/TIFF in, PNG out).

Design
------
  password --scrypt(salt)--> master --HKDF--> { AES key, permutation key, length mask }

  payload  = name_len(1) | name | data   --zlib-->  --AES-256-GCM-->  ciphertext||tag

  Embedded bit stream (1 LSB per R/G/B channel byte; alpha is never touched):

     slots [0 .. 127]      : 16-byte random scrypt salt, written sequentially
     slots [128 .. N-1]    : keyed pseudo-random permutation (AES-CTR keystream + stable argsort)
                             carries  nonce(12) | masked_len(4) | ciphertext||tag

  * No magic bytes or plaintext header: without the password the stream is random-looking
    and there is nothing to fingerprint (except that LSBs of a stego image look random).
  * Payload bits are scattered over the whole image, so embedding density is uniform
    instead of the classic "noisy top rows" sequential-LSB tell.
  * AES-GCM authenticates payload + salt + nonce + length: a wrong password or a modified
    image fails loudly instead of returning garbage.
  * The permutation is built from AES-CTR + argsort (not numpy's RNG), so images stay
    extractable across numpy versions and platforms.

Limits (be honest with yourself about threat model)
---------------------------------------------------
  * Survives only lossless handling. JPEG recompression, resizing, or social-media
    re-encoding destroys the payload.
  * LSB replacement is detectable by modern statistical steganalysis (RS, SPA, and
    ML-based detectors such as SRNet), especially at high fill. Keep payloads small
    relative to capacity (the `embed` command warns above 10% fill) and use cover
    images that have never been through a lossy codec.
  * Cryptography protects the content, not the existence of the channel.
"""
from __future__ import annotations

import argparse
import getpass
import math
import os
import struct
import sys
import zlib

import numpy as np
from PIL import Image
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

SALT_LEN = 16
NONCE_LEN = 12
LEN_LEN = 4
TAG_LEN = 16
SALT_SLOTS = SALT_LEN * 8
SCRYPT_N = 2 ** 15
SCRYPT_R = 8
SCRYPT_P = 1
FILL_WARN = 0.10
ENV_PASSWORD = "STEG_PASSWORD"


class StegoError(Exception):
    """Any user-facing failure (bad key, no capacity, bad file...)."""


# --------------------------------------------------------------------------- crypto

def derive_keys(password: str, salt: bytes):
    master = Scrypt(salt=salt, length=32, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P).derive(
        password.encode("utf-8")
    )

    def sub(label: bytes, n: int) -> bytes:
        return HKDF(algorithm=hashes.SHA256(), length=n, salt=None, info=label).derive(master)

    return sub(b"stegtool/v1/enc", 32), sub(b"stegtool/v1/perm", 32), sub(b"stegtool/v1/len", LEN_LEN)


def keyed_permutation(perm_key: bytes, n: int) -> np.ndarray:
    """Deterministic permutation of range(n) from a key, independent of numpy's RNG."""
    enc = Cipher(algorithms.AES(perm_key), modes.CTR(b"\x00" * 16)).encryptor()
    stream = enc.update(b"\x00" * (8 * n)) + enc.finalize()
    keys = np.frombuffer(stream, dtype="<u8")
    return np.argsort(keys, kind="stable")


# --------------------------------------------------------------------------- image io

def load_cover(path: str):
    try:
        img = Image.open(path)
        img.load()
    except Exception as exc:  # noqa: BLE001 - surface any PIL failure cleanly
        raise StegoError(f"cannot open image '{path}': {exc}") from exc
    has_alpha = "A" in img.getbands() or "transparency" in img.info
    img = img.convert("RGBA" if has_alpha else "RGB")
    return np.array(img), has_alpha


def channel_slots(arr: np.ndarray) -> np.ndarray:
    """Flat copy of the R,G,B bytes (alpha excluded)."""
    return np.ascontiguousarray(arr[..., :3]).reshape(-1)


def capacity_bytes(arr: np.ndarray) -> int:
    """Max ciphertext||tag size that fits (after salt, nonce and length field)."""
    slots = arr.shape[0] * arr.shape[1] * 3
    return max(0, (slots - SALT_SLOTS) // 8 - NONCE_LEN - LEN_LEN)


def max_plaintext_estimate(arr: np.ndarray) -> int:
    return max(0, capacity_bytes(arr) - TAG_LEN)


# --------------------------------------------------------------------------- embed / extract

def pack_payload(data: bytes, name: str) -> bytes:
    nb = name.encode("utf-8")[:255]
    return zlib.compress(struct.pack("B", len(nb)) + nb + data, 9)


def unpack_payload(blob: bytes):
    try:
        raw = zlib.decompress(blob)
        nlen = raw[0]
        name = raw[1:1 + nlen].decode("utf-8", errors="replace")
        return name, raw[1 + nlen:]
    except Exception as exc:  # noqa: BLE001
        raise StegoError("payload is corrupt after decryption") from exc


def embed(cover_path: str, out_path: str, data: bytes, name: str, password: str) -> dict:
    if not out_path.lower().endswith(".png"):
        raise StegoError("output must be a .png file (lossy formats would destroy the payload)")
    arr, has_alpha = load_cover(cover_path)
    h, w = arr.shape[:2]

    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    enc_key, perm_key, len_mask = derive_keys(password, salt)

    blob = pack_payload(data, name)
    ct_len = len(blob) + TAG_LEN
    if ct_len >= 2 ** 32:
        raise StegoError("payload too large")
    len_bytes = struct.pack(">I", ct_len)
    ct = AESGCM(enc_key).encrypt(nonce, blob, salt + nonce + len_bytes)
    masked_len = bytes(a ^ b for a, b in zip(len_bytes, len_mask))

    stream = nonce + masked_len + ct
    bits = np.unpackbits(np.frombuffer(stream, dtype=np.uint8))
    flat = channel_slots(arr)
    avail = flat.size - SALT_SLOTS
    if bits.size > avail:
        raise StegoError(
            f"payload does not fit: need {len(stream)} bytes of channel space, "
            f"image offers {avail // 8} (max plaintext ~ {max_plaintext_estimate(arr)} bytes "
            f"before compression)"
        )

    original = flat.copy()
    salt_bits = np.unpackbits(np.frombuffer(salt, dtype=np.uint8))
    flat[:SALT_SLOTS] = (flat[:SALT_SLOTS] & 0xFE) | salt_bits
    order = SALT_SLOTS + keyed_permutation(perm_key, avail)
    idx = order[: bits.size]
    flat[idx] = (flat[idx] & 0xFE) | bits

    arr[..., :3] = flat.reshape(h, w, 3)
    Image.fromarray(arr, "RGBA" if has_alpha else "RGB").save(out_path, format="PNG")

    mse = float(np.mean((flat.astype(np.float64) - original.astype(np.float64)) ** 2))
    psnr = float("inf") if mse == 0 else 10 * math.log10(255 ** 2 / mse)
    return {
        "image": f"{w}x{h}",
        "stream_bytes": len(stream),
        "capacity_bytes": avail // 8,
        "fill": bits.size / avail,
        "changed_slots": int(np.count_nonzero(flat != original)),
        "psnr_db": psnr,
    }


def extract(stego_path: str, password: str):
    arr, _ = load_cover(stego_path)
    flat = channel_slots(arr)
    if flat.size < SALT_SLOTS + (NONCE_LEN + LEN_LEN + TAG_LEN) * 8:
        raise StegoError("image too small to contain a payload")

    salt = np.packbits(flat[:SALT_SLOTS] & 1).tobytes()
    enc_key, perm_key, len_mask = derive_keys(password, salt)
    avail = flat.size - SALT_SLOTS
    order = SALT_SLOTS + keyed_permutation(perm_key, avail)

    def read_bytes(start_byte: int, count: int) -> bytes:
        idx = order[start_byte * 8:(start_byte + count) * 8]
        return np.packbits(flat[idx] & 1).tobytes()

    nonce = read_bytes(0, NONCE_LEN)
    masked = read_bytes(NONCE_LEN, LEN_LEN)
    len_bytes = bytes(a ^ b for a, b in zip(masked, len_mask))
    ct_len = struct.unpack(">I", len_bytes)[0]
    max_ct = avail // 8 - NONCE_LEN - LEN_LEN
    if ct_len < TAG_LEN or ct_len > max_ct:
        raise StegoError("no payload found (wrong password, or image has no embedded data)")
    ct = read_bytes(NONCE_LEN + LEN_LEN, ct_len)
    try:
        blob = AESGCM(enc_key).decrypt(nonce, ct, salt + nonce + len_bytes)
    except InvalidTag as exc:
        raise StegoError(
            "authentication failed (wrong password, or the image was modified/recompressed)"
        ) from exc
    return unpack_payload(blob)


# --------------------------------------------------------------------------- analysis

def _chi2_sf(x: float, df: int) -> float:
    if df <= 0:
        return float("nan")
    try:
        from scipy.stats import chi2
        return float(chi2.sf(x, df))
    except Exception:  # noqa: BLE001 - Wilson-Hilferty approximation fallback
        z = ((x / df) ** (1 / 3) - (1 - 2 / (9 * df))) / math.sqrt(2 / (9 * df))
        return 0.5 * math.erfc(z / math.sqrt(2))


def chi_square_pov(values: np.ndarray):
    """Westfeld-Pfitzmann pairs-of-values test on one channel.

    Returns (chi2, df, p) where p near 1 means the (2k, 2k+1) histogram pairs are
    suspiciously equalised, as LSB replacement tends to make them.
    """
    h = np.bincount(values, minlength=256).astype(np.float64)
    even, odd = h[0::2], h[1::2]
    exp = (even + odd) / 2
    m = exp >= 5
    chi = float(np.sum((even[m] - exp[m]) ** 2 / exp[m]))
    df = int(m.sum()) - 1
    return chi, df, _chi2_sf(chi, df)


def detect(path: str) -> dict:
    arr, _ = load_cover(path)
    res = {}
    for i, c in enumerate("RGB"):
        chi, df, p = chi_square_pov(arr[..., i].reshape(-1))
        res[c] = {"chi2": chi, "df": df, "p": p}
    lsb_ones = float(np.mean(channel_slots(arr) & 1))
    return {"channels": res, "lsb_ones_ratio": lsb_ones}


def lsb_plane(path: str, out: str):
    arr, _ = load_cover(path)
    plane = ((arr[..., :3] & 1) * 255).astype(np.uint8)
    Image.fromarray(plane, "RGB").save(out, format="PNG")


# --------------------------------------------------------------------------- cli

def get_password(args, confirm=False) -> str:
    pw = args.password or os.environ.get(ENV_PASSWORD)
    if pw:
        return pw
    pw = getpass.getpass("Password: ")
    if confirm and getpass.getpass("Confirm:  ") != pw:
        raise StegoError("passwords do not match")
    if not pw:
        raise StegoError("empty password")
    return pw


def cmd_embed(args):
    if bool(args.file) == (args.message is not None):
        raise StegoError("give exactly one of --file or --message")
    if args.file:
        try:
            with open(args.file, "rb") as fh:
                data = fh.read()
        except OSError as exc:
            raise StegoError(f"cannot read '{args.file}': {exc}") from exc
        name = os.path.basename(args.file)
    else:
        data, name = args.message.encode("utf-8"), ""
    pw = get_password(args, confirm=True)
    info = embed(args.input, args.output, data, name, pw)
    print(f"wrote {args.output}  ({info['image']})")
    print(f"  stream      : {info['stream_bytes']} / {info['capacity_bytes']} bytes "
          f"({info['fill'] * 100:.2f}% fill)")
    print(f"  LSBs flipped: {info['changed_slots']}   PSNR: {info['psnr_db']:.2f} dB")
    if info["fill"] > FILL_WARN:
        print(f"  warning: fill above {FILL_WARN * 100:.0f}% is easy for steganalysis tools to flag",
              file=sys.stderr)


def cmd_extract(args):
    pw = get_password(args)
    name, data = extract(args.input, pw)
    if args.output:
        target = args.output
        if os.path.isdir(target):
            safe = os.path.basename(name.replace("\\", "/"))
            if safe in ("", ".", ".."):
                safe = "extracted.bin"
            target = os.path.join(target, safe)
        with open(target, "wb") as fh:
            fh.write(data)
        print(f"extracted {len(data)} bytes -> {target}")
    elif sys.stdout.isatty():
        try:
            print(data.decode("utf-8"))
        except UnicodeDecodeError:
            raise StegoError("payload is binary; use -o to write it to a file") from None
    else:
        sys.stdout.buffer.write(data)


def cmd_capacity(args):
    arr, _ = load_cover(args.input)
    print(f"{arr.shape[1]}x{arr.shape[0]}  raw channel space: "
          f"{(arr.shape[0] * arr.shape[1] * 3 - SALT_SLOTS) // 8} bytes")
    print(f"max encrypted stream payload: {capacity_bytes(arr)} bytes "
          f"(~{capacity_bytes(arr) // 10} bytes at the recommended <10% fill)")


def cmd_detect(args):
    r = detect(args.input)
    print("Chi-square pairs-of-values (p close to 1 => LSB pairs equalised => suspicious)")
    for c, v in r["channels"].items():
        print(f"  {c}: chi2={v['chi2']:.1f} df={v['df']} p={v['p']:.4f}")
    print(f"LSB ones ratio: {r['lsb_ones_ratio']:.4f}  (natural images ~0.5 too; weak signal alone)")
    print("note: this test is strong for high-fill LSB embedding and weak for low-fill or "
          "permuted embedding. Treat it as a screening heuristic, not proof.")


def cmd_lsbplane(args):
    lsb_plane(args.input, args.output)
    print(f"wrote LSB plane -> {args.output}")


def build_parser():
    p = argparse.ArgumentParser(prog="umbra", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", help="hide a message/file in an image")
    e.add_argument("-i", "--input", required=True, help="cover image (lossless)")
    e.add_argument("-o", "--output", required=True, help="stego image (.png)")
    e.add_argument("-f", "--file", help="file to hide")
    e.add_argument("-m", "--message", help="text to hide")
    e.add_argument("-p", "--password", help=f"password (else ${ENV_PASSWORD} or prompt)")
    e.set_defaults(fn=cmd_embed)

    x = sub.add_parser("extract", help="recover hidden data")
    x.add_argument("-i", "--input", required=True)
    x.add_argument("-o", "--output", help="file or directory (default: stdout)")
    x.add_argument("-p", "--password")
    x.set_defaults(fn=cmd_extract)

    c = sub.add_parser("capacity", help="show how much an image can hold")
    c.add_argument("-i", "--input", required=True)
    c.set_defaults(fn=cmd_capacity)

    d = sub.add_parser("detect", help="chi-square LSB steganalysis screen")
    d.add_argument("-i", "--input", required=True)
    d.set_defaults(fn=cmd_detect)

    l = sub.add_parser("lsbplane", help="dump the LSB plane as an image for visual inspection")
    l.add_argument("-i", "--input", required=True)
    l.add_argument("-o", "--output", required=True)
    l.set_defaults(fn=cmd_lsbplane)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        args.fn(args)
    except StegoError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())