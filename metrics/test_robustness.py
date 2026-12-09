r"""Test the robustness metric and make a picture for the slides.

Run from the repo folder (works whether this file is in the repo folder or in metrics/):
    .\.venv\Scripts\python.exe metrics\test.py

What it does:
  1. Loads the trained model and the MNIST test images (needs only torch).
  2. Calls robustness.score(model, image) on the first few test images.
  3. Checks the team rule: 49 scores, all between 0 and 1.
  4. Saves robustness_test.png in the repo folder: images on top, heatmaps below.
     With matplotlib the picture has titles and a colour bar; without it, a plain
     picture is saved instead, so the titles can be added in PowerPoint.
"""
import gzip
import struct
import sys
import time
import urllib.request
import warnings
import zlib
from pathlib import Path

warnings.filterwarnings("ignore", message="Failed to initialize NumPy")

import torch
from torch import nn

# The repo folder is the one that has "models" in it: this file's folder, or the one above.
HERE = Path(__file__).resolve().parent
ROOT = HERE if (HERE / "models").is_dir() else HERE.parent
sys.path.insert(0, str(ROOT))

from metrics import robustness  # noqa: E402

N_IMAGES = 5        # how many test images to try (the first five are 7, 2, 1, 0, 4)
NORMALIZE = True    # same as main.py and sensitivity.py; set False if your score() expects 0-1 images
MEAN, STD = 0.1307, 0.3081
MODEL_PATH = ROOT / "models" / "mnist_relu_3_100.onnx"
DATA_DIR = ROOT / "data" / "mnist_raw"
OUTPUT = ROOT / "robustness_test.png"
MNIST_MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
]


# ---------- reading the ONNX model without the onnx package ----------

def _varint(buf, i):
    result = shift = 0
    while True:
        byte = buf[i]
        i += 1
        result |= (byte & 0x7F) << shift
        shift += 7
        if byte < 0x80:
            return result, i


def _fields(buf):
    """Split one protobuf message into (field number, wire type, value) triples."""
    i, out = 0, []
    while i < len(buf):
        key, i = _varint(buf, i)
        field, wire = key >> 3, key & 7
        if wire == 0:
            value, i = _varint(buf, i)
        elif wire == 2:
            size, i = _varint(buf, i)
            value, i = buf[i:i + size], i + size
        elif wire == 5:
            value, i = buf[i:i + 4], i + 4
        elif wire == 1:
            value, i = buf[i:i + 8], i + 8
        else:
            raise ValueError(f"unsupported protobuf wire type {wire}")
        out.append((field, wire, value))
    return out


def _read_onnx_gemms(path):
    """Return [(weight, bias), ...] for every Gemm node, in order."""
    model = _fields(Path(path).read_bytes())
    graph = _fields(next(v for f, _, v in model if f == 7))
    tensors, gemm_inputs = {}, []
    for field, _, value in graph:
        if field == 5:  # initializer (TensorProto)
            dims, name, raw, floats = [], None, None, b""
            for tf, tw, tv in _fields(value):
                if tf == 1:  # dims
                    if tw == 0:
                        dims.append(tv)
                    else:
                        j = 0
                        while j < len(tv):
                            d, j = _varint(tv, j)
                            dims.append(d)
                elif tf == 8:
                    name = tv.decode()
                elif tf == 9:
                    raw = tv
                elif tf == 4:  # float_data, packed or one value at a time
                    floats += tv
            data = raw if raw is not None else floats
            tensors[name] = torch.frombuffer(bytearray(data), dtype=torch.float32).reshape(dims).clone()
        elif field == 1:  # node (NodeProto)
            inputs, op = [], None
            for nf, _, nv in _fields(value):
                if nf == 1:
                    inputs.append(nv.decode())
                elif nf == 4:
                    op = nv.decode()
            if op == "Gemm":
                gemm_inputs.append(inputs)
    # Nodes can come before the weights in the file, so look the weights up at the end.
    return [(tensors[inputs[1]], tensors[inputs[2]]) for inputs in gemm_inputs]


def load_model():
    """Same network as models/model.py: Flatten, then Linear + ReLU layers, last Linear without ReLU."""
    layers, size = [nn.Flatten()], 28 * 28
    gemms = _read_onnx_gemms(MODEL_PATH)
    for k, (weight, bias) in enumerate(gemms):
        if weight.shape[1] != size:
            weight = weight.T
        linear = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            linear.weight.copy_(weight)
            linear.bias.copy_(bias)
        layers.append(linear)
        if k < len(gemms) - 1:
            layers.append(nn.ReLU())
        size = weight.shape[0]
    model = nn.Sequential(*layers)
    model.eval()
    return model


# ---------- reading the MNIST test set without torchvision ----------

def _download(name):
    target = DATA_DIR / name
    if target.exists():
        return target
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for mirror in MNIST_MIRRORS:
        try:
            print(f"Downloading {name} ...")
            urllib.request.urlretrieve(mirror + name, target)
            return target
        except Exception as error:
            print(f"  could not download from {mirror}: {error}")
            target.unlink(missing_ok=True)
    raise RuntimeError(f"Could not download {name}. Check your internet connection and try again.")


def load_mnist_test():
    """Return images (10000, 1, 28, 28) with values in [0, 1] and labels (10000,)."""
    images_raw = gzip.decompress(_download("t10k-images-idx3-ubyte.gz").read_bytes())
    labels_raw = gzip.decompress(_download("t10k-labels-idx1-ubyte.gz").read_bytes())
    _, count, rows, cols = struct.unpack(">IIII", images_raw[:16])
    images = torch.frombuffer(bytearray(images_raw[16:]), dtype=torch.uint8)
    images = images.reshape(count, 1, rows, cols).float() / 255
    labels = torch.frombuffer(bytearray(labels_raw[8:]), dtype=torch.uint8).long()
    return images, labels


# ---------- checking the team rule ----------

def check_scores(scores):
    """Return a list of problems with one image's scores (empty list = all good)."""
    problems = []
    if scores.numel() != 49:
        problems.append(f"expected 49 scores, got {scores.numel()}")
    if torch.isnan(scores).any():
        problems.append("some scores are NaN")
    elif scores.numel() and (scores.min() < 0 or scores.max() > 1):
        problems.append(f"scores go from {scores.min():.3f} to {scores.max():.3f}, not inside [0, 1]")
    return problems


# ---------- saving the picture ----------

def save_with_matplotlib(images, labels, preds, heatmaps, path):
    import matplotlib
    matplotlib.use("Agg")  # save to a file, no window
    import matplotlib.pyplot as plt

    n = len(images)
    fig, axes = plt.subplots(2, n, figsize=(2.3 * n, 5), squeeze=False)
    for i in range(n):
        axes[0, i].imshow(images[i], cmap="gray", vmin=0, vmax=1)
        axes[0, i].set_title(f"True {labels[i]}  |  Pred {preds[i]}", fontsize=10)
        shown = axes[1, i].imshow(heatmaps[i], cmap="hot", vmin=0, vmax=1)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("MNIST image", fontsize=11)
    axes[1, 0].set_ylabel("Robustness score", fontsize=11)
    fig.colorbar(shown, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02, shrink=0.6, label="Importance (0-1)")
    fig.suptitle("Robustness metric on MNIST test images", fontsize=13)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def _hot(value):
    """Map 0..1 to black -> red -> yellow -> white, like matplotlib's "hot" colours."""
    value = min(max(value, 0.0), 1.0)
    red = min(1.0, value * 3)
    green = min(1.0, max(0.0, value * 3 - 1))
    blue = max(0.0, value * 3 - 2)
    return bytes((round(red * 255), round(green * 255), round(blue * 255)))


def save_plain_png(images, heatmaps, path, panel=224, gap=16):
    """Plain PNG without text, written with the standard library only."""
    n = len(images)
    width = gap + n * (panel + gap)
    height = gap + 2 * (panel + gap)
    canvas = [bytearray(b"\xff" * (width * 3)) for _ in range(height)]

    def paint(grid, left, top, colour):
        cells = len(grid)
        size = panel // cells
        for y in range(panel):
            row = grid[min(y // size, cells - 1)]
            line = canvas[top + y]
            for x in range(panel):
                start = (left + x) * 3
                line[start:start + 3] = colour(row[min(x // size, cells - 1)])

    for i in range(n):
        left = gap + i * (panel + gap)
        paint(images[i], left, gap, lambda v: bytes((round(min(max(v, 0.0), 1.0) * 255),) * 3))
        paint(heatmaps[i], left, gap + panel + gap, _hot)

    raw = b"".join(b"\x00" + bytes(line) for line in canvas)

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n"
           + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9))
           + chunk(b"IEND", b""))
    Path(path).write_bytes(png)


# ---------- the test ----------

def main():
    if not hasattr(robustness, "score"):
        sys.exit("metrics/robustness.py needs a function score(model, image) that returns 49 scores.")

    model = load_model()
    images, labels = load_mnist_test()  # values 0-1, for the picture
    inputs = (images - MEAN) / STD if NORMALIZE else images

    with torch.no_grad():
        accuracy = (model(inputs[:1000]).argmax(dim=1) == labels[:1000]).float().mean().item()
    print(f"Model accuracy on the first 1000 test images: {accuracy:.1%}\n")

    print(f"{'#':>2}  {'true':>4}  {'pred':>4}  {'time (s)':>8}  {'rule':>4}  top-3 regions (row, col)")
    shown_images, shown_labels, preds, heatmaps, times, all_problems = [], [], [], [], [], []
    for i in range(N_IMAGES):
        image = inputs[i:i + 1]
        with torch.no_grad():
            pred = model(image).argmax(dim=1).item()

        start = time.perf_counter()
        scores = robustness.score(model, image)  # no torch.no_grad() here: score() may need gradients
        seconds = time.perf_counter() - start
        scores = torch.as_tensor(scores, dtype=torch.float32).detach().flatten()

        problems = check_scores(scores)
        all_problems += [f"image {i}: {p}" for p in problems]
        if scores.numel() == 49:
            top = [divmod(int(k), 7) for k in scores.argsort(descending=True)[:3]]
            grid = scores.reshape(7, 7).tolist()
        else:
            top, grid = [], [[0.0] * 7 for _ in range(7)]

        print(f"{i:>2}  {labels[i].item():>4}  {pred:>4}  {seconds:>8.2f}  {'ok' if not problems else 'FAIL':>4}  {top}")
        shown_images.append(images[i, 0].tolist())
        shown_labels.append(labels[i].item())
        preds.append(pred)
        heatmaps.append(grid)
        times.append(seconds)

    print(f"\nAverage time per image: {sum(times) / len(times):.2f} s")
    if all_problems:
        print("Team rule check: FAIL")
        for problem in all_problems:
            print("  - " + problem)
    else:
        print("Team rule check: PASS (49 scores per image, all between 0 and 1)")

    try:
        save_with_matplotlib(shown_images, shown_labels, preds, heatmaps, OUTPUT)
        print(f"\nSaved the picture with titles: {OUTPUT}")
    except ImportError:
        save_plain_png(shown_images, heatmaps, OUTPUT)
        print(f"\nSaved a plain picture (no matplotlib, so no titles): {OUTPUT}")
        print("Top row: MNIST images. Bottom row: robustness heatmaps (brighter = more important).")


if __name__ == "__main__":
    main()