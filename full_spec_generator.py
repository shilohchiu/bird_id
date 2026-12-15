import random
import re
from collections import defaultdict
from pathlib import Path
 
import librosa
import numpy as np
from PIL import Image
from scipy.signal import find_peaks
 
# Paths
BASE = Path("/Users/jacksonnovotny/Folders Of Class Work/Machine Learning Final Project/Spectogram Generators")
INPUT = BASE / "birdSoundsClean"
OUTPUT = BASE / "Converted Spectograms"
AUDIO_EXTS = {".mp3"}
 
# Settings we will use for librosa and spectograms, all constants do not change
# Found most of these through librosa library 
SR, N_FFT, HOP, N_MELS = 22050, 2048, 512, 128
SLICE_SEC = 2.0                                     # length of each slice
MIN_GAP = 0.5                                       # min seconds between peaks
OFFSETS = [-1.5, -1.25, -1.0, -0.75, -0.5, -0.25]   # peak position in window
MAX_SLICES = 60                                     # cap per file, this was my solution to make sure we don't overskew the data
FALLBACK_HOP = 1.0                                  # sliding-window hop if no peaks
SPLIT_FRAC = {"val": 0.15, "test": 0.15}            # rest goes to train
AUG_COPIES = 2                                      # augmented copies per train slice
SEED = 42

# For standardization
random.seed(SEED)
np.random.seed(SEED)
 
 
# --Helpers--

# Extracts a clean class label from a file's path by checking its folder structure first
def define_the_label(path: Path) -> str:
    if path.parent != INPUT:
        return path.parent.name
    m = re.match(r"^(.*?)\s+\d+\b", path.stem)
    return m.group(1).strip() if m else path.stem
 
# Pretty standard peak detection, I found some code that would help by looking at the
# median sourounding sound to find more peaks
def detect_peak_times(y):
    hop = 256
    root_mean_squared = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    root_mean_squared /= root_mean_squared.max() + 1e-9
    med = np.median(root_mean_squared)
    mad = np.median(np.abs(root_mean_squared - med)) + 1e-9
    peaks, _ = find_peaks(root_mean_squared, height=med + 4 * mad, prominence=3 * mad, distance=max(1, int(MIN_GAP * SR / hop)))
    return peaks * hop / SR
 

def fallback_starts(y):
    win, step = int(SLICE_SEC * SR), int(FALLBACK_HOP * SR)
    if len(y) < win:
        return [0.0]
    starts = np.arange(0, len(y) - win + 1, step)
    # Computes the Root Mean Square (RMS) energy for each window slice
    ambient_energy = np.array([np.sqrt(np.mean(y[s:s + win] ** 2)) for s in starts])
    return list(starts[ambient_energy >= np.median(ambient_energy)] / SR)
 
 
def get_segment(y, start_s):
    num = int(SLICE_SEC * SR)
    start = int(round(start_s * SR))
    padded = np.pad(y, (num, num))
    return padded[start + num:start + 2 * num]

# https://librosa.org/doc/0.11.0/generated/librosa.feature.melspectrogram.htmls
def to_image(seg):
    mel = librosa.feature.melspectrogram(y=seg, sr=SR, n_fft=N_FFT, hop_length=HOP, n_mels=N_MELS)
    if mel.max() <= 0:
        return None
    db = np.clip(librosa.power_to_db(mel, ref=np.max), -80, 0)
    return np.flipud(((db + 80) / 80 * 255).astype(np.uint8))
 
# This is how we add randomness
# https://medium.com/data-science/image-augmentation-examples-in-python-d552c26f2873

def augment(seg):
    seg = seg * np.random.uniform(0.8, 1.2)
    noise = np.random.uniform(0, 0.005) * (np.abs(seg).max() + 1e-9)
    img = to_image(seg + np.random.randn(len(seg)) * noise)
    if img is None:
        return None
 
    fill = int(img.mean())
    hieght, width = img.shape
    for _ in range(2):                                  
        t = np.random.randint(1, 13)
        t0 = np.random.randint(0, max(1, width - t))
        img[:, t0:t0 + t] = fill
    for _ in range(2):                                   
        f = np.random.randint(1, 13)
        f0 = np.random.randint(0, max(1, hieght - f))
        img[f0:f0 + f, :] = fill
    return img
 

# 
def assign_splits(files):
    # Pretty helpful for doing some class sorting
    # https://alpopkes.com/posts/python/magical_universe/day_47_to_48_defaultdict/
    by_class = defaultdict(list)
    for f in sorted(files):
        by_class[define_the_label(f)].append(f)
 
    split_of = {}
    for label, group in by_class.items():
        if len(group) < 3:
            split_of.update({f: "train" for f in group})
            continue
        random.shuffle(group)
        n_test = max(1, round(len(group) * SPLIT_FRAC["test"]))
        n_val = max(1, round(len(group) * SPLIT_FRAC["val"]))
        for i, f in enumerate(group):
            split_of[f] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return split_of

# To save the image path
def save(img, path):
    Image.fromarray(img).save(path)
 
 
# Main
def main():
    files = [f for f in INPUT.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS]
    print(f"Found {len(files)} audio files.")
    split_of = assign_splits(files)
 
    counts = {"train": 0, "val": 0, "test": 0}
    failed = fallback_used = 0
 
    for i, file in enumerate(files, start=1):
        print(f"[{i}/{len(files)}] Processing: {file.name}")
        try:
            y, _ = librosa.load(file, sr=SR, mono=True)
            if len(y) == 0:
                print(f"Skipping empty file: {file.name}")
                failed += 1
                continue
 
            split = split_of[file]
            out_dir = OUTPUT / split / define_the_label(file)
            out_dir.mkdir(parents=True, exist_ok=True)

            peaks = detect_peak_times(y)
            if len(peaks):
                starts = [p + off for p in peaks for off in OFFSETS]
            else:
                fallback_used += 1
                starts = fallback_starts(y)
 
            if len(starts) > MAX_SLICES:
                starts = random.sample(starts, MAX_SLICES)
 
            for n, start in enumerate(sorted(starts), start=1):
                seg = get_segment(y, start)
                img = to_image(seg)
                if img is None:
                    continue
                save(img, out_dir / f"{file.stem}_slice{n}.png")
                counts[split] += 1
 
                if split == "train":
                    for a in range(1, AUG_COPIES + 1):
                        aug = augment(seg)
                        if aug is not None:
                            save(aug, out_dir / f"{file.stem}_slice{n}_aug{a}.png")
                            counts[split] += 1
 
        except Exception as e:
            print(f"Error processing {file.name}: {e}")
            failed += 1
 
    print("\nProcessing complete!")
    print(f"Images saved: {sum(counts.values())}  "
          f"(train {counts['train']}, val {counts['val']}, test {counts['test']})")
    print(f"Files that needed the no-peak fallback: {fallback_used}")
    print(f"Failed files: {failed}")
    print(f"Output folder: {OUTPUT}")
 
 
if __name__ == "__main__":
    main()