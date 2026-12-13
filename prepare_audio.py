"""Build the set of sound clips for the audio side study, and a manifest of which clip belongs to which concept.

Run from the repo root, in the probing-norms environment, after `bash get_audio_data.sh all`.
Needs fsd50k_esc50_classes.csv and bbc_clips.csv (sent with this script) in the repo root.

    python prepare_audio.py check   quick check (1-2 minutes): tools, clip counts, 3 BBC clips downloaded and decoded
    python prepare_audio.py all     unpack the chosen FSD50K clips, download the BBC clips (about 1.5 GB)

Clips per concept (at most 20): FSD50K first (clips with the fewest labels first, so mostly one sound),
then ESC-50 to fill up, BBC Sound Effects for the concepts the other two do not cover.
Writes data/audio/manifest.csv with: concept, source, clip, path. Safe to re-run.
"""
import io
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd

MODE = sys.argv[1] if len(sys.argv) > 1 else "check"
A = Path("data/audio")
CLIPS = A / "clips"
MAX_CLIPS = 20
UA = "Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0"
FSD = A / "fsd50k"
UNSPLIT = FSD / "FSD50K.dev_audio.unsplit.zip"

classes = pd.read_csv("fsd50k_esc50_classes.csv")
bbc = pd.read_csv("bbc_clips.csv", dtype={"id": str})


def fsd_rows():
    with zipfile.ZipFile(FSD / "FSD50K.ground_truth.zip") as z:
        name = [n for n in z.namelist() if n.endswith("dev.csv")][0]
        dev = pd.read_csv(io.BytesIO(z.read(name)), dtype={"fname": str})
    dev["labelset"] = dev["labels"].str.split(",").map(set)
    dev["n_labels"] = dev["labelset"].map(len)
    rows = []
    for concept, g in classes[classes.source == "fsd50k"].groupby("concept"):
        want = set(g["class"])
        pick = dev[dev.labelset.map(lambda s: bool(s & want))].sort_values(["n_labels", "fname"]).head(MAX_CLIPS)
        rows += [(concept, "fsd50k", f, str(CLIPS / "fsd50k" / f"{f}.wav")) for f in pick.fname]
    return rows


def esc_rows():
    meta = pd.read_csv(A / "esc50/ESC-50-master/meta/esc50.csv")
    rows = []
    for concept, g in classes[classes.source == "esc50"].groupby("concept"):
        files = meta[meta.category.isin(set(g["class"]))].sort_values("filename").filename.head(MAX_CLIPS)
        rows += [(concept, "esc50", f[:-4], str(A / "esc50/ESC-50-master/audio" / f)) for f in files]
    return rows


def bbc_rows(df):
    return [(r.concept, "bbc", r.id, str(CLIPS / "bbc" / f"{r.id}.wav")) for r in df.itertuples()]


def plan():
    """FSD50K first, then ESC-50 up to 20 clips per concept, then BBC."""
    m = pd.DataFrame(fsd_rows() + esc_rows() + bbc_rows(bbc), columns=["concept", "source", "clip", "path"])
    m["order"] = m.source.map({"fsd50k": 0, "esc50": 1, "bbc": 2})
    m = m.sort_values(["concept", "order"], kind="stable").groupby("concept").head(MAX_CLIPS)
    return m.drop(columns="order").reset_index(drop=True)


def download_bbc(df):
    """Download BBC zips (aria2c, 4 at a time; wget if aria2c is missing), unzip to <id>.wav, delete the zip."""
    out = CLIPS / "bbc"
    out.mkdir(parents=True, exist_ok=True)
    todo = df[[not (out / f"{i}.wav").exists() for i in df.id]]
    if len(todo):
        if shutil.which("aria2c"):
            lst = out / "urls.txt"
            lst.write_text("".join(f"{r.download_link}\n  out={r.id}.wav.zip\n" for r in todo.itertuples()))
            subprocess.run(["aria2c", "-i", str(lst), "-d", str(out), "-j", "4", "-x", "1", "-c",
                            "--file-allocation=none", "--console-log-level=error", "--summary-interval=0",
                            "--auto-file-renaming=false", "-U", UA])
        else:
            for r in todo.itertuples():
                subprocess.run(["wget", "-q", "-c", "-U", UA, "-O", str(out / f"{r.id}.wav.zip"), r.download_link])
    bad = []
    for i in df.id:
        z, wav = out / f"{i}.wav.zip", out / f"{i}.wav"
        if wav.exists():
            continue
        try:
            with zipfile.ZipFile(z) as zz:
                member = [n for n in zz.namelist() if n.lower().endswith(".wav")][0]
                with zz.open(member) as src, open(wav, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            z.unlink()
        except Exception as e:  # missing or broken download
            bad.append(f"{i} ({type(e).__name__})")
    return bad


def decode(path):
    import soundfile as sf
    info = sf.info(path)
    return info.duration, info.samplerate, info.channels


if MODE == "check":
    print("1. Tools")
    for t in ["zip", "aria2c", "wget"]:
        print(f"  {t}: {'yes' if shutil.which(t) else 'NO'}")
    try:
        import soundfile  # noqa: F401
        print("  soundfile: yes")
    except ImportError:
        print("  soundfile: NO  ->  run 'pip install soundfile', then this check again"); sys.exit(1)
    print("2. Clips planned per source")
    m = plan()
    print(m.groupby("source").agg(concepts=("concept", "nunique"), clips=("clip", "size")).to_string())
    per = m.groupby("concept").size()
    print(f"  total: {m.concept.nunique()} concepts, {len(m)} clips, {per.min()} to {per.max()} clips per concept")
    print("3. Download 3 BBC clips and decode them")
    bad = download_bbc(bbc.head(3))
    for i in bbc.head(3).id:
        p = CLIPS / "bbc" / f"{i}.wav"
        if p.exists():
            d, sr, ch = decode(p); print(f"  OK  {i}: {d:.1f} s, {sr} Hz, {ch} channel(s)")
    if bad:
        print("  FAILED:", ", ".join(bad))
    print("4. Free disk space (unpacking FSD50K needs about 19 GB for a while)")
    print("  " + subprocess.run(["df", "-h", "."], capture_output=True, text=True).stdout.splitlines()[-1])
    sys.exit(0)

# MODE == all
m = plan()
print(f"{len(m)} clips for {m.concept.nunique()} concepts")
need = m[m.source == "fsd50k"]
missing = [p for p in need.path if not Path(p).exists()]
if missing:
    if not UNSPLIT.exists():
        print("Joining the FSD50K zip parts into one file (a few minutes)...")
        subprocess.run(["zip", "-q", "-s", "0", "FSD50K.dev_audio.zip", "--out", UNSPLIT.name], cwd=FSD, check=True)
    (CLIPS / "fsd50k").mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(UNSPLIT) as z:
        names = set(z.namelist())
        for p in missing:
            member = f"FSD50K.dev_audio/{Path(p).name}"
            if member not in names:
                print("  not in the zip:", member); continue
            with z.open(member) as src, open(p, "wb") as dst:
                shutil.copyfileobj(src, dst)
    print(f"  FSD50K: {len(missing)} clips unpacked")
print("Downloading BBC clips...")
bad = download_bbc(bbc)
if bad:
    print(f"  {len(bad)} BBC clips failed and are left out:", ", ".join(bad[:10]))
m = m[[Path(p).exists() for p in m.path]]
m.to_csv(A / "manifest.csv", index=False)
print(f"Manifest: {len(m)} clips for {m.concept.nunique()} concepts -> {A / 'manifest.csv'}")
print(m.groupby("source").agg(concepts=("concept", "nunique"), clips=("clip", "size")).to_string())
print("You can delete the FSD50K zip parts now if you want (about 37 GB): data/audio/fsd50k/FSD50K.dev_audio.*")
