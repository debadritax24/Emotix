from pathlib import Path
import random
import shutil

BASE = Path("data/raw")
TRAIN = BASE / "train"
VAL = BASE / "val"

CLASSES = [
    "angry", "disgust", "fear",
    "happy", "neutral", "sad", "surprise"
]

if VAL.exists() and any(VAL.iterdir()):
    raise SystemExit("Validation folder already contains data. Stopping.")

rng = random.Random(42)

for emotion in CLASSES:
    source = TRAIN / emotion
    destination = VAL / emotion

    if not source.is_dir():
        raise FileNotFoundError(f"Missing class folder: {source}")

    destination.mkdir(parents=True, exist_ok=True)

    images = [p for p in source.iterdir() if p.is_file()]
    rng.shuffle(images)

    count = round(len(images) * 0.10)
    selected = images[:count]

    for image in selected:
        shutil.move(str(image), str(destination / image.name))

    print(
        f"{emotion}: train={len(images)-count}, "
        f"validation={count}"
    )

print("\nValidation split completed.")
print("Original test folder remains untouched.")
