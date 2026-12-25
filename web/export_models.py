"""
export_models.py - I use this script to export my trained MNIST .npz models for the website.

Whenever I train a new model in one of my notebooks, I run:
    python web/export_models.py

It scans my models folder for valid .npz files and writes web/models_data.js
so the browser can load all of them directly.
"""

import json
import os
import numpy as np

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(WEB_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_JS = os.path.join(WEB_DIR, "models_data.js")
MLP_KEYS = {"w1", "b1", "w2", "b2"}
CNN_KEYS = {"conv_Weights", "conv_bias", "fc_Weights", "fc_bias"}
VIT_KEYS = {
    "W_embed", "b_embed", "pos_embed",
    "W_q", "W_k", "W_v",
    "W_ff1", "b_ff1", "W_ff2", "b_ff2",
    "fc_Weights", "fc_bias",
}
RNN_KEYS = {
    "W_xz", "W_hz", "b_z",
    "W_xr", "W_hr", "b_r",
    "W_xg", "W_hg", "b_g",
    "fc_Weights", "fc_bias",
}


ARCH_PREFIX = {
    "mlp": "MLP",
    "cnn": "CNN",
    "vit": "ViT",
    "rnn": "RNN",
}


# I clean up filenames like "MNIST_model_MLP_30_epochs_128_neurons.npz" into "MLP 30 epochs 128 neurons".
def format_display_name(filename, model_type=None):
    name = os.path.splitext(filename)[0]
    if name.lower().startswith("mnist_model_"):
        name = name[len("mnist_model_"):]
    cleaned = name.replace("_", " ").strip()
    prefix = ARCH_PREFIX.get(model_type)
    if prefix:
        lower_cleaned = cleaned.lower()
        lower_prefix = prefix.lower()
        if lower_cleaned.startswith(lower_prefix + " "):
            cleaned = prefix + cleaned[len(prefix):]
        elif lower_cleaned != lower_prefix:
            cleaned = f"{prefix} {cleaned}"
    return cleaned


# I round weights to 4 decimals to keep my JS bundle small without losing accuracy.
def round_list(arr, decimals=4):
    return np.round(arr.astype(np.float64), decimals).tolist()


# I scan my models folder for valid .npz checkpoints and write them into models_data.js.
def export_all_models():
    candidates = []
    if not os.path.isdir(MODELS_DIR):
        print(f"Models folder not found: {MODELS_DIR}")
        return
    for name in os.listdir(MODELS_DIR):
        if not name.lower().endswith(".npz"):
            continue
        path = os.path.join(MODELS_DIR, name)
        if not os.path.isfile(path):
            continue
        try:
            with np.load(path) as data:
                keys = set(data.files)
                if VIT_KEYS.issubset(keys):
                    candidates.append((os.path.getmtime(path), "vit", name, path))
                elif RNN_KEYS.issubset(keys):
                    candidates.append((os.path.getmtime(path), "rnn", name, path))
                elif CNN_KEYS.issubset(keys):
                    candidates.append((os.path.getmtime(path), "cnn", name, path))
                elif MLP_KEYS.issubset(keys):
                    candidates.append((os.path.getmtime(path), "mlp", name, path))
        except Exception:
            continue

    candidates.sort(key=lambda item: item[0], reverse=True)

    models = []
    for _, model_type, name, path in candidates:
        with np.load(path) as data:
            def stat(key):
                return data[key].item() if key in data.files else None

            base_stats = {
                "training_images": int(stat("training_images")) if stat("training_images") is not None else None,
                "training_iterations": int(stat("training_iterations")) if stat("training_iterations") is not None else None,
                "training_accuracy": float(stat("training_accuracy")) if stat("training_accuracy") is not None else None,
                "training_time_seconds": float(stat("training_time_seconds")) if stat("training_time_seconds") is not None else None,
            }

            if model_type == "vit":
                w_embed = data["W_embed"]
                b_embed = data["b_embed"].reshape(-1)
                pos_embed = data["pos_embed"]
                w_ff1 = data["W_ff1"]
                b_ff1 = data["b_ff1"].reshape(-1)
                w_ff2 = data["W_ff2"]
                b_ff2 = data["b_ff2"].reshape(-1)
                fc_w = data["fc_Weights"]
                fc_b = data["fc_bias"].reshape(-1)
                patch_size = int(stat("patch_size")) if stat("patch_size") is not None else int(round(np.sqrt(w_embed.shape[0])))

                models.append({
                    "id": name,
                    "name": format_display_name(name, "vit"),
                    "type": "vit",
                    "stats": {
                        "patch_size": patch_size,
                        "num_patches": int(pos_embed.shape[0]),
                        "embed_dim": int(w_embed.shape[1]),
                        "ff_dim": int(w_ff1.shape[1]),
                        **base_stats,
                    },
                    "W_embed": round_list(w_embed),
                    "b_embed": round_list(b_embed),
                    "pos_embed": round_list(pos_embed),
                    "W_q": round_list(data["W_q"]),
                    "W_k": round_list(data["W_k"]),
                    "W_v": round_list(data["W_v"]),
                    "W_ff1": round_list(w_ff1),
                    "b_ff1": round_list(b_ff1),
                    "W_ff2": round_list(w_ff2),
                    "b_ff2": round_list(b_ff2),
                    "fc_Weights": round_list(fc_w),
                    "fc_bias": round_list(fc_b),
                })
            elif model_type == "rnn":
                b_z = data["b_z"].reshape(-1)
                b_r = data["b_r"].reshape(-1)
                b_g = data["b_g"].reshape(-1)
                fc_w = data["fc_Weights"]
                fc_b = data["fc_bias"].reshape(-1)
                hidden_size = int(b_z.shape[0])
                seq_len = int(stat("seq_len")) if stat("seq_len") is not None else 28

                models.append({
                    "id": name,
                    "name": format_display_name(name, "rnn"),
                    "type": "rnn",
                    "stats": {
                        "hidden_size": hidden_size,
                        "seq_len": seq_len,
                        **base_stats,
                    },
                    "W_xz": round_list(data["W_xz"]),
                    "W_hz": round_list(data["W_hz"]),
                    "b_z": round_list(b_z),
                    "W_xr": round_list(data["W_xr"]),
                    "W_hr": round_list(data["W_hr"]),
                    "b_r": round_list(b_r),
                    "W_xg": round_list(data["W_xg"]),
                    "W_hg": round_list(data["W_hg"]),
                    "b_g": round_list(b_g),
                    "fc_Weights": round_list(fc_w),
                    "fc_bias": round_list(fc_b),
                })
            elif model_type == "cnn":
                conv_w = data["conv_Weights"]
                conv_b = data["conv_bias"].reshape(-1)
                fc_w = data["fc_Weights"]
                fc_b = data["fc_bias"].reshape(-1)

                models.append({
                    "id": name,
                    "name": format_display_name(name, "cnn"),
                    "type": "cnn",
                    "stats": {
                        "filters": int(conv_w.shape[0]),
                        "filter_size": int(conv_w.shape[1]),
                        **base_stats,
                    },
                    "conv_Weights": round_list(conv_w),
                    "conv_bias": round_list(conv_b),
                    "fc_Weights": round_list(fc_w),
                    "fc_bias": round_list(fc_b),
                })
            else:
                w1 = data["w1"]
                b1 = data["b1"].reshape(-1)
                w2 = data["w2"]
                b2 = data["b2"].reshape(-1)

                models.append({
                    "id": name,
                    "name": format_display_name(name, "mlp"),
                    "type": "mlp",
                    "stats": {
                        "hidden_neurons": int(w1.shape[0]),
                        **base_stats,
                    },
                    "w1": round_list(w1),
                    "b1": round_list(b1),
                    "w2": round_list(w2),
                    "b2": round_list(b2),
                })

    # I sort every model from highest training accuracy to lowest across all architectures.
    models.sort(
        key=lambda m: (
            m["stats"]["training_accuracy"] if m["stats"]["training_accuracy"] is not None else -1.0,
            m["stats"]["training_iterations"] if m["stats"]["training_iterations"] is not None else -1,
            m["stats"].get("filters", m["stats"].get("embed_dim", m["stats"].get("hidden_size", m["stats"].get("hidden_neurons", -1)))),
        ),
        reverse=True,
    )

    payload = json.dumps(models, separators=(",", ":"))
    with open(OUTPUT_JS, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Exported by web/export_models.py. Re-run after training new models.\n")
        f.write(f"window.MNIST_MODELS = {payload};\n")

    size_kb = os.path.getsize(OUTPUT_JS) / 1024
    print(f"Exported {len(models)} model(s) to {OUTPUT_JS} ({size_kb:.1f} KB):")
    for m in models:
        if m["type"] == "vit":
            print(f"  - [ViT] {m['name']} (dim={m['stats']['embed_dim']}, {m['stats']['num_patches']} patches)")
        elif m["type"] == "rnn":
            print(f"  - [RNN] {m['name']} (hidden={m['stats']['hidden_size']}, {m['stats']['seq_len']} rows)")
        elif m["type"] == "cnn":
            print(f"  - [CNN] {m['name']} ({m['stats']['filters']} filters)")
        else:
            print(f"  - [MLP] {m['name']} ({m['stats']['hidden_neurons']} neurons)")


if __name__ == "__main__":
    export_all_models()
