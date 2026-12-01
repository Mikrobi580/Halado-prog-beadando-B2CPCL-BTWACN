"""0. lépés: bemenet beszerzése (helyi fájl vagy YouTube-link)."""
from __future__ import annotations

from pathlib import Path


# Link-e a bemenet, vagy helyi fájl.
def is_url(s: str) -> bool:
    return s.startswith(("http://", "https://"))


# Helyi fájlnál visszaadja az útvonalat, YouTube-linknél yt-dlp-vel letölti H.264-es MP4-be.
def fetch(source: str, workdir: Path) -> Path:
    """Helyi fájlnál visszaadja az útvonalat, URL-nél letölti yt-dlp-vel."""
    if not is_url(source):
        p = Path(source).expanduser().resolve()
        if not p.exists():
            raise FileNotFoundError(p)
        return p

    import yt_dlp

    workdir.mkdir(parents=True, exist_ok=True)
    opts = {
        # H.264 (avc1) képet kérünk: az AV1-et/VP9-et a Safari nem mindenhol játssza le
        "format": "bv*[vcodec^=avc1][height<=1080]+ba[ext=m4a]/b[vcodec^=avc1]/bv*+ba/b",
        "merge_output_format": "mp4",
        "outtmpl": str(workdir / "%(id)s.%(ext)s"),  # videónként külön munkamappa
        "noplaylist": True,
        "quiet": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(source, download=True)
        return Path(ydl.prepare_filename(info)).with_suffix(".mp4")
