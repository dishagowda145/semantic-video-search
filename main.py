import argparse, json, time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

MODEL_ID = "openai/clip-vit-base-patch32"
SAMPLE_FPS = 1.0
BATCH = 16
CROP = 0.6  # each corner crop keeps 60% of width and height, so crops overlap


def load_model():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(MODEL_ID).to(device).eval()
    proc = CLIPProcessor.from_pretrained(MODEL_ID)

    def normed(x):
        return (x / x.norm(dim=-1, keepdim=True)).cpu().numpy()

    def images(imgs):
        with torch.no_grad():
            px = proc(images=imgs, return_tensors="pt").pixel_values.to(device)
            return normed(model.visual_projection(model.vision_model(pixel_values=px)[1]))

    def texts(strings):
        with torch.no_grad():
            t = proc(text=strings, return_tensors="pt", padding=True, truncation=True).to(device)
            return normed(model.text_projection(model.text_model(**t)[1]))

    revision = getattr(model.config, "_commit_hash", None)
    return images, texts, device, revision


def pad_square(img):
    # CLIP center-crops; padding keeps the left and right edges of 16:9 frames.
    side = max(img.size)
    out = Image.new("RGB", (side, side))
    out.paste(img, ((side - img.width) // 2, (side - img.height) // 2))
    return out


def make_views(img):
    """Full frame plus four overlapping corner crops, so small objects get more pixels."""
    w, h = img.size
    cw, ch = round(w * CROP), round(h * CROP)
    crops = [img.crop((x, y, x + cw, y + ch)) for y in (0, h - ch) for x in (0, w - cw)]
    return [pad_square(v) for v in [img] + crops]


def frame_scores(vectors, text):
    """vectors: (frames, views, dim). A frame scores as its best view."""
    return (vectors @ text).max(axis=1)


def sample_frames(path):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(f"Cannot read {path}")
    n, target = 0, 0.0
    while cap.grab():
        t = n / fps  # assumes constant frame rate
        if t >= target - 1e-6:
            ok, frame = cap.retrieve()
            if ok:
                yield t, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            target += 1 / SAMPLE_FPS
        n += 1
    cap.release()


def index(args):
    videos = sorted(p for p in Path(args.videos).iterdir() if p.suffix.lower() == ".mp4")
    if not videos:
        raise SystemExit("No MP4 files found")
    out = Path(args.out)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    encode_images, _, device, revision = load_model()
    start = time.perf_counter()
    records, vectors, batch = [], [], []

    def flush():
        if batch:
            vectors.append(encode_images(batch))
            batch.clear()

    for video in videos:
        for t, img in sample_frames(video):
            thumb = f"thumbs/{len(records):06d}.jpg"
            small = img.copy()
            small.thumbnail((480, 270))
            small.save(out / thumb)
            records.append({"video_id": video.stem, "time_s": round(t, 3), "thumb": thumb})
            batch.extend(make_views(img))
            if len(batch) >= BATCH:
                flush()
    flush()
    np.save(out / "embeddings.npy", np.vstack(vectors).reshape(len(records), 5, -1))
    seconds = time.perf_counter() - start
    meta = {"model": MODEL_ID, "revision": revision, "device": device,
            "sample_fps": SAMPLE_FPS, "frames_processed": len(records), "views_per_frame": 5, "crop": CROP,
            "indexing_seconds": round(seconds, 2), "records": records}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{len(records)} frames, {seconds:.1f}s, {size / 1e6:.2f} MB, device={device}")


def search(args):
    idx = Path(args.index)
    meta = json.loads((idx / "meta.json").read_text())
    if meta["model"] != MODEL_ID:
        raise SystemExit("Index was built with a different model")
    vectors = np.load(idx / "embeddings.npy")
    queries = json.loads(Path(args.queries).read_text(encoding="utf-8-sig"))
    _, encode_texts, device, _ = load_model()
    encode_texts(["warm up"])

    answers, tiles, latencies = [], [], []
    for q in queries:
        start = time.perf_counter()
        scores = frame_scores(vectors, encode_texts([q["text"]])[0])
        best = int(scores.argmax())
        latencies.append((time.perf_counter() - start) * 1000)
        r = meta["records"][best]
        answers.append({"id": q["id"], "status": "FOUND", "video_id": r["video_id"],
                        "time_s": r["time_s"], "score": round(float(scores[best]), 4)})
        tile = Image.new("RGB", (480, 295), "white")
        tile.paste(Image.open(idx / r["thumb"]), (0, 25))
        ImageDraw.Draw(tile).text(
            (6, 7), f"{q['id']}  {r['video_id']}  {r['time_s']}s  score={scores[best]:.3f}", fill="black")
        tiles.append(tile)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(answers, indent=2))
    if tiles:
        sheet = Image.new("RGB", (960, 295 * ((len(tiles) + 1) // 2)), "white")
        for i, tile in enumerate(tiles):
            sheet.paste(tile, ((i % 2) * 480, (i // 2) * 295))
        sheet.save(out.parent / "contact_sheet.jpg")
        print(f"Warm query latency: {np.mean(latencies):.1f} ms mean, device={device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(required=True)
    a = sub.add_parser("index"); a.add_argument("--videos", required=True); a.add_argument("--out", required=True); a.set_defaults(fn=index)
    b = sub.add_parser("search"); b.add_argument("--index", required=True); b.add_argument("--queries", required=True); b.add_argument("--out", required=True); b.set_defaults(fn=search)
    args = ap.parse_args()
    args.fn(args)
