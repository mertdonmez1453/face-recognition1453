import os
import cv2
import numpy as np
from numpy.lib.format import open_memmap

# Create a 224x224 RGB dataset and save it as .npy + labels.txt

dataset_dir = "datasets/Faces-Datasets"
output_npy = "images.npy"
output_labels = "labels.txt"
image_size = (224, 224)

print("=" * 50)
print("Loading raw images and resizing to 224x224")
print("=" * 50)

if not os.path.isdir(dataset_dir):
    raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

# First pass: collect valid image paths and labels without keeping all images in memory
image_paths = []
labels = []

for person_name in sorted(os.listdir(dataset_dir)):
    person_path = os.path.join(dataset_dir, person_name)
    if not os.path.isdir(person_path):
        continue

    for img_name in sorted(os.listdir(person_path)):
        img_path = os.path.join(person_path, img_name)
        img = cv2.imread(img_path)
        if img is None:
            continue

        image_paths.append(img_path)
        labels.append(person_name)

if not image_paths:
    raise ValueError("No images were found.")

num_images = len(image_paths)
print(f"Found {num_images} valid images")
print(f"Classes: {len(np.unique(labels))}")

# Create a memory-mapped .npy file directly on disk to avoid huge RAM usage
images_array = open_memmap(
    output_npy,
    mode="w+",
    dtype=np.float32,
    shape=(num_images, image_size[0], image_size[1], 3),
)

for idx, img_path in enumerate(image_paths):
    img = cv2.imread(img_path)
    if img is None:
        continue

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (image_size[1], image_size[0]), interpolation=cv2.INTER_LINEAR)
    img = img.astype(np.float32) / 255.0
    images_array[idx] = img

    if (idx + 1) % 1000 == 0:
        print(f"Processed {idx + 1}/{num_images} images")

images_array.flush()

print("\n" + "=" * 50)
print("Saving labels")
print("=" * 50)

with open(output_labels, "w") as f:
    f.write("\n".join(labels))
print(f"OK - {output_labels} saved: {len(labels)} labels")

print("\n" + "=" * 50)
print("DONE!")
print("=" * 50)

