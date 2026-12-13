#!/usr/bin/env bash
# Download the sound datasets for the audio side study into data/audio/.
# Run from the repo root.
#   bash get_audio_data.sh check   quick check (1 minute): small label file + MD5, links answer, free disk
#   bash get_audio_data.sh all     the full download (FSD50K dev part, 18.3 GB, and ESC-50, 0.6 GB)
# Safe to re-run: finished files are kept, broken downloads continue where they stopped.
# BBC Sound Effects clips are downloaded later, by a separate script, once the clip list is made.

set -eu
MODE=${1:-check}
mkdir -p data/audio/fsd50k data/audio/esc50
Z="https://zenodo.org/records/4060432/files"
ESC="https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip"
# Zenodo answers 403 to a bare browser name like "Mozilla/5.0"; a full browser name works (tested on Alex's PC)
UA="Mozilla/5.0 (X11; Linux x86_64; rv:133.0) Gecko/20100101 Firefox/133.0"

get() {  # get URL OUTFILE  (prints every error; aria2c first, wget if aria2c is missing or fails)
  if command -v aria2c >/dev/null; then
    aria2c -x 2 -s 2 -c --auto-file-renaming=false --file-allocation=none --console-log-level=error --summary-interval=0 \
      -U "$UA" -d "$(dirname "$2")" -o "$(basename "$2")" "$1" && return 0
    echo "  aria2c failed (see above), trying wget"
  fi
  wget -c -nv --show-progress -U "$UA" -O "$2" "$1" && return 0
  echo "  DOWNLOAD FAILED: $1"
  return 1
}

check_md5() {  # check_md5 FILE MD5
  echo "$2  $1" | md5sum -c --quiet - && echo "  OK  $1"
}

# FSD50K files (dev part only: 40,966 clips, enough for every class we need) with their MD5 from Zenodo
FILES=(
  "FSD50K.ground_truth.zip ca27382c195e37d2269c4c866dd73485"
  "FSD50K.metadata.zip b9ea0c829a411c1d42adb9da539ed237"
  "FSD50K.dev_audio.z01 faa7cf4cc076fc34a44a479a5ed862a3"
  "FSD50K.dev_audio.z02 8f9b66153e68571164fb1315d00bc7bc"
  "FSD50K.dev_audio.z03 1196ef47d267a993d30fa98af54b7159"
  "FSD50K.dev_audio.z04 d088ac4e11ba53daf9f7574c11cccac9"
  "FSD50K.dev_audio.z05 81356521aa159accd3c35de22da28c7f"
  "FSD50K.dev_audio.zip c480d119b8f7a7e32fdb58f3ea4d6c5a"
)

if [ "$MODE" = check ]; then
  echo "0. Downloaders and Zenodo's answer:"
  for t in aria2c wget curl; do command -v "$t" >/dev/null && echo "  $t: yes" || echo "  $t: no"; done
  curl -sIL --max-time 30 -A "$UA" "$Z/FSD50K.ground_truth.zip?download=1" | grep -iE "^HTTP|^content-length|^retry-after" | sed 's/^/  /' || true
  echo "1. Download the small FSD50K label file and check it"
  get "$Z/FSD50K.ground_truth.zip?download=1" data/audio/fsd50k/FSD50K.ground_truth.zip
  check_md5 data/audio/fsd50k/FSD50K.ground_truth.zip ca27382c195e37d2269c4c866dd73485
  echo "2. Check that the large files answer"
  for f in FSD50K.dev_audio.z01 FSD50K.dev_audio.zip; do
    code=$(curl -sIL -o /dev/null --max-time 30 -w "%{http_code}" -A "$UA" "$Z/$f?download=1" || true)
    echo "  $code  $f"
  done
  code=$(curl -sIL -o /dev/null --max-time 30 -w "%{http_code}" "$ESC" || true); echo "  $code  ESC-50"
  echo "3. Free disk space (need about 40 GB: 18.3 GB download + 18.3 GB while unpacking)"
  df -h . | tail -1
  echo "Check done. 200 means the link works."
  exit 0
fi

echo "$(date +%H:%M) FSD50K (18.3 GB)"
for entry in "${FILES[@]}"; do
  set -- $entry
  out=data/audio/fsd50k/$1
  if [ -f "$out" ] && echo "$2  $out" | md5sum -c --status - 2>/dev/null; then
    echo "  OK  $1 (already here)"; continue
  fi
  echo "  $(date +%H:%M) downloading $1"
  get "$Z/$1?download=1" "$out"
  check_md5 "$out" "$2" || { echo "  MD5 MISMATCH for $1: delete it and run again"; exit 1; }
done

echo "$(date +%H:%M) ESC-50 (0.6 GB)"
if [ ! -d data/audio/esc50/ESC-50-master ]; then
  get "$ESC" data/audio/esc50/ESC-50-master.zip
  (cd data/audio/esc50 && unzip -q ESC-50-master.zip && rm ESC-50-master.zip)
fi
ls data/audio/esc50/ESC-50-master/audio | wc -l | xargs echo "  ESC-50 clips:"
echo "$(date +%H:%M) all downloads done"
