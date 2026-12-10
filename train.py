"""Train DualScatNet using the sample IDs in dataset/train.txt and val.txt.

python train.py --output runs/run01
python train.py --data-dir /path/to/dataset --output runs/run02
Explicit --train/--val paths may be TXT index files or the original NPZ format.
Each TXT line is a sample filename stem, e.g. 1001 (1001.mat is also accepted).
MAT layout: dem/<ID>.mat, graz/<ID>.mat, shadow/<ID>.mat, sig_aiem/<ID>.mat;
each file stores its 2-D patch in the variable "data". Geometry order: GA, SP.
Only sig_aiem is normalized by dividing by -70; DEM, GA and SP are unchanged.
The same fixed rule applies to training/validation. test.txt is reserved for testing.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.io import loadmat


DEFAULT_DATA_DIR = Path(__file__).resolve().parent / "dataset"
SIG_DIVISOR = -70.0


def read_indices(index_path):
    """Read filename stems in TXT order, without treating IDs as row offsets."""
    index_path = Path(index_path)
    indices, seen = [], set()
    with index_path.open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            name = line.strip()
            if not name:
                continue
            if name.lower().endswith(".mat"):
                name = name[:-4]
            if (not name or name in (".", "..") or "/" in name or "\\" in name
                    or ":" in name or len(name.split()) != 1):
                raise ValueError("{}:{}: expected one sample ID per line".format(
                    index_path, line_number))
            if name in seen:
                raise ValueError("{}:{}: duplicate sample ID {!r}".format(
                    index_path, line_number, name))
            seen.add(name)
            indices.append(name)
    if not indices:
        raise ValueError("Index file is empty: {}".format(index_path))
    return indices


def load_mat_patch(path):
    """Load the data field only; ignore cleanInfo and other MAT metadata."""
    if not path.is_file():
        raise FileNotFoundError("Missing sample file: {}".format(path))
    contents = loadmat(str(path), variable_names=["data"])
    if "data" not in contents:
        raise ValueError("MAT file has no 'data' variable: {}".format(path))
    patch = contents["data"]
    if patch.ndim == 3 and patch.shape[-1] == 1:
        patch = patch[..., 0]
    if (patch.ndim != 2 or 0 in patch.shape
            or patch.dtype.kind not in "buif"):
        raise ValueError("Expected a real numeric HxW patch in {}".format(path))
    patch = np.asarray(patch, dtype=np.float32)
    if not np.isfinite(patch).all():
        raise ValueError("Data contain NaN/Inf in {}".format(path))
    return patch


def load_indexed_arrays(index_path, data_dir=None):
    """Match all four modalities by ID and return DEM, GA/SP, target in NHWC."""
    index_path = Path(index_path)
    data_dir = Path(data_dir) if data_dir is not None else index_path.parent
    indices = read_indices(index_path)
    arrays = None
    folders = ("dem", "graz", "shadow", "sig_aiem")
    for i, sample_id in enumerate(indices):
        patches = [load_mat_patch(data_dir / folder / (sample_id + ".mat"))
                   for folder in folders]
        shape = patches[0].shape
        if any(patch.shape != shape for patch in patches):
            raise ValueError("DEM, GA, SP and target shapes differ for ID {}".format(sample_id))
        if arrays is None:
            # Preallocate to avoid keeping a second full copy when stacking samples.
            arrays = [np.empty((len(indices),) + shape + (c,), dtype=np.float32)
                      for c in (1, 2, 1)]
        elif shape != arrays[0].shape[1:3]:
            raise ValueError("Patch size differs from previous samples for ID {}".format(sample_id))
        arrays[0][i, ..., 0] = patches[0]
        arrays[1][i, ..., 0] = patches[1]  # GA: grazing angle
        arrays[1][i, ..., 1] = patches[2]  # SP: shadowing probability
        arrays[2][i, ..., 0] = patches[3]  # simulated backscatter, sig_aiem
    return arrays


def load_arrays(path, data_dir=None):
    """Load indexed MAT patches or the original aligned NPZ arrays."""
    path = Path(path)
    if path.suffix.lower() == ".txt":
        arrays = load_indexed_arrays(path, data_dir)
    elif path.suffix.lower() == ".npz":
        with np.load(str(path), allow_pickle=False) as data:
            arrays = [np.asarray(data[k], dtype=np.float32) for k in ("dem", "geometry", "target")]
    else:
        raise ValueError("Expected a TXT index file or NPZ archive: {}".format(path))
    for x, c in zip(arrays, (1, 2, 1)):
        if x.ndim != 4 or x.shape[-1] != c or x.shape[0] == 0:
            raise ValueError("Expected nonempty NHWC arrays with channels 1/2/1")
        if not np.isfinite(x).all():
            raise ValueError("Data contain NaN/Inf; handle invalid radar/DEM pixels explicitly")
    if any(x.shape[:3] != arrays[0].shape[:3] for x in arrays):
        raise ValueError("DEM, GA/SP and target must have matching N,H,W")
    return arrays


def fit_normalization(arrays):
    """Return fixed scaling rules; arrays is kept for API compatibility.

    No data statistics are fitted. DEM, GA and SP retain their original values.
    """
    return [{"method": "identity"},
            {"method": "identity", "channels": ["GA", "SP"]},
            {"method": "divide", "divisor": SIG_DIVISOR}]


def normalize(arrays, stats):
    """Only scale sig_aiem: sig_normalized = sig_aiem / (-70)."""
    return [arrays[0], arrays[1], arrays[2] / np.float32(stats[2]["divisor"])]


def denormalize_target(prediction, stats):
    """Restore sig_aiem to its original scale: sig = prediction * (-70)."""
    return prediction * np.float32(stats[2]["divisor"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR),
                        help="Dataset root containing MAT subfolders and index TXT files")
    parser.add_argument("--train", default=None,
                        help="Training TXT/NPZ path; defaults to <data-dir>/train.txt")
    parser.add_argument("--val", default=None,
                        help="Validation TXT/NPZ path; defaults to <data-dir>/val.txt")
    parser.add_argument("--output", required=True, help="New run directory; must not exist")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=6e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--modulated-dconv", action="store_true", help="Optional DCNv2 variant")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        parser.error("epochs, batch-size and learning-rate must be positive")
    data_dir = Path(args.data_dir).expanduser().resolve()
    args.data_dir = str(data_dir)
    for split in ("train", "val"):
        split_arg = getattr(args, split)
        split_path = Path(split_arg).expanduser() if split_arg else data_dir / (split + ".txt")
        if not split_path.is_absolute() and not split_path.is_file():
            split_path = data_dir / split_path
        setattr(args, split, str(split_path.resolve()))
    if Path(args.train).suffix.lower() == Path(args.val).suffix.lower() == ".txt":
        overlap = set(read_indices(args.train)) & set(read_indices(args.val))
        if overlap:
            raise ValueError("Training and validation indices overlap ({} IDs); examples: {}".format(
                len(overlap), ", ".join(sorted(overlap)[:10])))
    # Keep data-loading utilities importable without initializing TensorFlow/GPU.
    import tensorflow as tf
    from dualscatnet import DualScatNet, compile_model

    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)
    train = load_arrays(args.train, data_dir)
    val = load_arrays(args.val, data_dir)
    if train[0].shape[1:] != val[0].shape[1:]:
        raise ValueError("Training and validation patch shapes differ")
    print("Training samples: {}; validation samples: {}; patch shape: {}".format(
        train[0].shape[0], val[0].shape[0], train[0].shape[1:3]))
    stats = fit_normalization(train)
    train, val = normalize(train, stats), normalize(val, stats)
    model = compile_model(DualScatNet(train[0].shape[1:], train[1].shape[1:],
                                     modulated_dconv=args.modulated_dconv), args.learning_rate)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "normalization.json").open("w", encoding="utf-8") as stream:
        json.dump(stats, stream, ensure_ascii=False, indent=2)
    with (output / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, ensure_ascii=False, indent=2)
    callbacks = [tf.keras.callbacks.ModelCheckpoint(str(output / "best.h5"),
                 monitor="val_loss", save_best_only=True),
                 tf.keras.callbacks.CSVLogger(str(output / "history.csv")),
                 tf.keras.callbacks.TerminateOnNaN()]
    model.fit(train[:2], train[2], validation_data=(val[:2], val[2]),
              epochs=args.epochs, batch_size=args.batch_size, callbacks=callbacks, shuffle=True)
    model.save(str(output / "final.h5"))


if __name__ == "__main__":
    main()
