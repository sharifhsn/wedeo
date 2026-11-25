#!/usr/bin/env python3
"""Render an ordered local PNG storyboard through the native wedeo-film executable."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFont, ImageOps


def integer(value, low, high, field):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{field} must be an integer in {low}..{high}")
    return value


def prepare(plan):
    if plan.stat().st_size > 2 ** 20:
        raise ValueError("plan exceeds 1 MiB")
    doc = json.loads(plan.read_text(encoding="utf-8"))
    size = (integer(doc["width"], 16, 1920, "width"), integer(doc["height"], 16, 1080, "height"))
    if any(v % 2 for v in size):
        raise ValueError("frame dimensions must be even")
    if not isinstance(doc["clips"], list):
        raise ValueError("clips must be an ordered array")
    shots = []
    count = 0
    for clip in doc["clips"]:
        files = clip["files"]
        if not isinstance(files, list) or not files or not all(isinstance(p, str) for p in files):
            raise ValueError("each clip needs an ordered array of PNG filenames")
        start = integer(clip.get("start", 0), 0, len(files)-1, "start")
        end = integer(clip.get("end", len(files)), start+1, len(files), "end")
        hold = integer(clip.get("hold", 1), 1, 14400, "hold")
        count += (end-start)*hold
        if count > 14400:
            raise ValueError("film exceeds 14400 frames")
        for name in files[start:end]:
            shots.append((plan.parent / name, hold, clip))
    if not shots:
        raise ValueError("empty film")
    return size, shots, count


def render(path, size, clip):
    with Image.open(path, formats=["PNG"]) as image:
        if image.width * image.height > 16777216 or image.is_animated:
            raise ValueError("expected one PNG still of at most 16 megapixels")
        image = image.convert("RGBA")
    if "crop" in clip:
        x,y,w,h = clip["crop"]
        if (not all(type(v) is int for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<1
                or x+w>image.width or y+h>image.height):
            raise ValueError("crop [x,y,width,height] exceeds the PNG")
        image = image.crop((x,y,x+w,y+h))
    frame = Image.new("RGB", size, clip.get("pad", "black"))
    image = ImageOps.contain(image, size, Image.Resampling.LANCZOS)
    frame.paste(image, ((size[0]-image.width)//2, (size[1]-image.height)//2), image.getchannel("A"))
    if "text" in clip:
        overlay = clip["text"]
        font = ImageFont.truetype(str(path.parent / overlay["font"]), integer(overlay["size"], 1, 512, "font size"))
        ImageDraw.Draw(frame).multiline_text(tuple(overlay["xy"]), overlay["value"], font=font, fill=overlay.get("color","white"))
    return frame.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--encoder",default="wedeo-film")
    args = parser.parse_args()
    size, shots, count = prepare(args.plan)
    cmd = [args.encoder, "rgb24", *map(str, size), str(count), args.output]
    # Read/decode or encoder failures discard the producer's unpublished temp file.
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as p:
        try:
            for path,hold,clip in shots:
                frame = render(path,size,clip)
                for _ in range(hold):
                    p.stdin.write(frame)
        finally:
            p.stdin.close()
        if p.wait():
            raise RuntimeError("wedeo-film failed")


if __name__ == "__main__":
    try:
        main()
    except (KeyError, TypeError, ValueError, OSError, RuntimeError) as exc:
        print(f"wedeo-storyboard: {exc}",file=sys.stderr)
        sys.exit(1)
