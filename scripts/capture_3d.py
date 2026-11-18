"""Record the 3D board as a looping GIF: one slow 360° camera orbit around a finished game's board, no UI.

    python scripts/build_viewers.py      # builds viewers/build/capture3d.html (the game is CAPTURE_GAME there)
    python scripts/capture_3d.py         # -> docs/media/board3d_orbit.gif

Opens the page in headless Chrome with ?capture=N. The page renders N frames of the orbit itself and writes them
into the DOM; Chrome's --dump-dom hands them back, and Pillow assembles the GIF. Needs Google Chrome installed.
"""

import argparse
import base64
import html
import io
import json
import re
import subprocess
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"


def grab_frames(page: Path, n: int, width: int, height: int, scale: float, chrome: str) -> list:
    cmd = [chrome, "--headless=new", "--hide-scrollbars", "--allow-file-access-from-files",
           f"--window-size={width},{height}", f"--force-device-scale-factor={scale}",
           "--virtual-time-budget=20000", "--dump-dom", f"{page.resolve().as_uri()}?capture={n}"]
    dom = subprocess.run(cmd, capture_output=True, text=True, timeout=600).stdout
    m = re.search(r'<pre id="frames">(\[.*?\])</pre>', dom, re.S)   # the JSON list, not the comment in the script
    if not m:
        raise SystemExit("no frames in the page output: did WebGL start, and did the page load three.js?")
    urls = json.loads(html.unescape(m.group(1)))
    return [Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB") for u in urls]


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--page", type=Path, default=ROOT / "viewers" / "build" / "capture3d.html")
    p.add_argument("--out", type=Path, default=ROOT / "docs" / "media" / "board3d_orbit.gif")
    p.add_argument("--frames", type=int, default=72, help="frames per full orbit")
    p.add_argument("--fps", type=float, default=12)
    p.add_argument("--size", default="640x420", help="output size, WxH")
    p.add_argument("--scale", type=float, default=2.0, help="render at this pixel ratio, then downsample (smoother)")
    p.add_argument("--chrome", default=CHROME)
    args = p.parse_args()
    w, h = map(int, args.size.split("x"))
    frames = grab_frames(args.page, args.frames, w, h, args.scale, args.chrome)
    frames = [f.resize((w, h), Image.LANCZOS) for f in frames]
    # one shared palette from a few frames keeps colours steady across the loop (no flicker)
    sample = Image.new("RGB", (w, h * 4))
    for i, f in enumerate(frames[:: max(1, len(frames) // 4)][:4]):
        sample.paste(f, (0, h * i))
    palette = sample.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    gif = [f.quantize(palette=palette, dither=Image.Dither.NONE) for f in frames]   # no speckle on flat tiles
    args.out.parent.mkdir(parents=True, exist_ok=True)
    gif[0].save(args.out, save_all=True, append_images=gif[1:], duration=round(1000 / args.fps), loop=0,
                optimize=True, disposal=1)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB, {len(gif)} frames, {w}x{h})")


if __name__ == "__main__":
    main()
