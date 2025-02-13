"""Fetch all OnChainMind video metadata + transcripts."""
import json
import os
import sys
import time

import yt_dlp
from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (TranscriptsDisabled,
                                              NoTranscriptFound,
                                              VideoUnavailable)

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(__file__)
TRANS_DIR = os.path.join(ROOT, "transcripts")
META_PATH = os.path.join(ROOT, "videos.json")

CHANNEL = "https://www.youtube.com/channel/UCbs3kIX9ddwnDmGEo3Mwbew/videos"


def list_videos():
    opts = {"quiet": True, "extract_flat": True, "skip_download": True,
            "playlistend": 200}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(CHANNEL, download=False)
    return [{"id": e["id"],
             "title": e.get("title", "?"),
             "duration": e.get("duration", 0),
             "url": f"https://www.youtube.com/watch?v={e['id']}"}
            for e in info.get("entries", []) if e.get("id")]


def fetch_transcript(video_id: str, max_retries: int = 4) -> tuple[str, list]:
    """Returns (status, segments). Retries with exponential backoff on
    IpBlocked errors."""
    backoff = 30
    for attempt in range(max_retries):
        try:
            api = YouTubeTranscriptApi()
            transcript_list = api.list(video_id)
            try:
                transcript = transcript_list.find_manually_created_transcript(["en"])
            except NoTranscriptFound:
                try:
                    transcript = transcript_list.find_generated_transcript(["en"])
                except NoTranscriptFound:
                    return ("none", [])
            fetched = transcript.fetch()
            segments = [{"text": s.text, "start": s.start, "duration": s.duration}
                        for s in fetched]
            return ("ok", segments)
        except (TranscriptsDisabled, VideoUnavailable):
            return ("disabled", [])
        except Exception as e:
            err_name = type(e).__name__
            if "IpBlocked" in err_name or "TooManyRequests" in err_name:
                if attempt + 1 < max_retries:
                    print(f"    {err_name}, sleeping {backoff}s...")
                    time.sleep(backoff)
                    backoff *= 2
                    continue
            return (f"error:{err_name}", [])
    return ("error:exhausted_retries", [])


def main():
    if os.path.exists(META_PATH):
        with open(META_PATH, "r", encoding="utf-8") as f:
            videos = json.load(f)
        print(f"Loaded {len(videos)} cached videos")
    else:
        print("Listing channel videos...")
        videos = list_videos()
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(videos, f, indent=2)
        print(f"  {len(videos)} videos saved")

    counts = {"ok": 0, "none": 0, "disabled": 0, "error": 0, "cached": 0}
    for i, v in enumerate(videos, 1):
        out_path = os.path.join(TRANS_DIR, f"{v['id']}.json")
        if os.path.exists(out_path):
            counts["cached"] += 1
            continue
        status, segs = fetch_transcript(v["id"])
        if status == "ok":
            counts["ok"] += 1
        elif status == "none":
            counts["none"] += 1
        elif status == "disabled":
            counts["disabled"] += 1
        else:
            counts["error"] += 1
            print(f"  [{i:>3}] {v['title'][:60]}: {status}")
        record = {"id": v["id"], "title": v["title"],
                  "duration": v["duration"], "status": status,
                  "segments": segs}
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2)
        if i % 10 == 0:
            print(f"  [{i}/{len(videos)}] running counts: {counts}")
        time.sleep(8)  # generous pacing to avoid IP block

    print()
    print(f"Final counts: {counts}")


if __name__ == "__main__":
    main()
