# Umbra

A command-line image steganography tool: keyed, encrypted LSB embedding with a built-in
steganalysis screen. Written for learning and defensive research.

## Features

- Hide text or files in lossless images (PNG/BMP/TIFF in, PNG out)
- Payload is compressed and encrypted with AES-256-GCM (key from scrypt + HKDF)
- No magic bytes or plaintext header; payload bits are scattered across the whole image in a key-derived order
- Wrong password or modified image fails authentication instead of returning garbage
- Alpha channel is preserved; only R/G/B least-significant bits change
- `detect`: chi-square pairs-of-values steganalysis screen
- `lsbplane`: dump the LSB plane for visual inspection

## Install

```bash
git clone https://github.com/.../Umbra.git
cd umbra
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest test_umbra      # sanity check
```

On Ubuntu/WSL you may first need: `sudo apt install python3-venv`

## Usage

```bash
python3 umbra.py capacity -i cover.png
python3 umbra.py embed    -i cover.png -o stego.png -f secret.bin     # or -m "text"
python3 umbra.py extract  -i stego.png -o ./out/
python3 umbra.py detect   -i suspect.png
python3 umbra.py lsbplane -i stego.png -o lsb.png
```

The password is read from a prompt, `-p`, or the `STEG_PASSWORD` environment variable.
Prefer the prompt or the variable: `-p` lands in your shell history.

## How it works

```
password --scrypt(salt)--> master --HKDF--> { AES key, permutation key, length mask }

slots [0..127]   : 16-byte random salt, written sequentially in R/G/B LSBs
slots [128..N-1] : keyed permutation (AES-CTR keystream + stable argsort) carrying
                   nonce(12) | masked_len(4) | ciphertext || GCM tag
```

The permutation uses AES-CTR rather than NumPy's RNG so images stay extractable across
NumPy versions and platforms.

## Limitations

- **LSB replacement is statistically detectable** by modern steganalysis (RS, SPA, ML detectors),
  especially above ~10% fill. Encryption protects the content, not the existence of the channel.
- Lossless only: JPEG recompression, resizing, or messenger re-encoding destroys the payload.
- `detect` is a screening heuristic: strong at high fill, weak at low fill. Not proof.

## Roadmap ideas

LSB matching (±1), RS/SPA analysis, adaptive embedding (HUGO/WOW/S-UNIWARD), JPEG-domain embedding.

## Responsible use

For education, research, and defensive work. Use it only on data and systems you are
authorized to handle.