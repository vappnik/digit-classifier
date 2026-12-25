"""
export_benchmarks.py - I use this script to test all of my exported MNIST models on the
full 10,000-image test set (../data/mnist_test_10000.csv) in NumPy and write
web/benchmarks_data.js for my benchmarks page.

I run it with:
    python3 web/export_benchmarks.py
"""

import base64
import json
import os
import time
import numpy as np

WEB_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(WEB_DIR)
ROOT_DIR = os.path.dirname(PROJECT_DIR)
MODELS_DIR = os.path.join(PROJECT_DIR, "models")
TEST_CSV = os.path.join(ROOT_DIR, "data", "mnist_test_10000.csv")
MODELS_JS = os.path.join(WEB_DIR, "models_data.js")
OUTPUT_JS = os.path.join(WEB_DIR, "benchmarks_data.js")


def softmax(logits):
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -25.0, 25.0)))


def load_models_json():
    with open(MODELS_JS, "r", encoding="utf-8") as f:
        text = f.read()
    prefix = "window.MNIST_MODELS = "
    idx = text.index(prefix) + len(prefix)
    raw = text[idx:].strip()
    if raw.endswith(";"):
        raw = raw[:-1]
    return json.loads(raw)


def load_mnist_test():
    data = np.loadtxt(TEST_CSV, delimiter=",", skiprows=1, dtype=np.uint8)
    labels = data[:, 0].astype(np.int32)
    pixels_u8 = data[:, 1:]
    x = pixels_u8.astype(np.float64) / 255.0
    return labels, pixels_u8, x


def count_params_and_flops(m):
    t = m["type"]
    if t == "mlp":
        H = len(m["w1"])
        params = H * 784 + H + 10 * H + 10
        flops = 2 * (784 * H + H * 10)
        return params, flops
    if t == "cnn":
        F = len(m["conv_Weights"])
        K = len(m["conv_Weights"][0])
        out_side = 28 - K + 1
        pool_area = (out_side // 2) ** 2
        params = F * K * K + F + 10 * F * pool_area + 10
        flops = 2 * (F * out_side * out_side * K * K + F * pool_area * 10)
        return params, flops
    if t == "vit":
        PD = len(m["W_embed"])
        D = len(m["W_embed"][0])
        N = len(m["pos_embed"])
        FF = len(m["W_ff1"][0])
        params = (PD * D + D) + (N * D) + (3 * D * D) + (D * FF + FF) + (FF * D + D) + (10 * D + 10)
        flops = 2 * (N * PD * D + 3 * N * D * D + 2 * N * N * D + 2 * N * D * FF + D * 10)
        return params, flops
    if t == "rnn":
        H = len(m["b_z"])
        T = m["stats"].get("seq_len", 28)
        D = len(m["W_xz"])
        params = 3 * (D * H + H * H + H) + (10 * H + 10)
        flops = 2 * (T * 3 * (D * H + H * H) + H * 10)
        return params, flops
    return 0, 0


def forward_batch(m, x):
    """I run the same NumPy forward pass as my web/common.js code across all 10,000 test images."""
    N = x.shape[0]
    t = m["type"]

    if t == "mlp":
        w1 = np.asarray(m["w1"], dtype=np.float64)
        b1 = np.asarray(m["b1"], dtype=np.float64)
        w2 = np.asarray(m["w2"], dtype=np.float64)
        b2 = np.asarray(m["b2"], dtype=np.float64)
        a1 = np.maximum(0.0, x @ w1.T + b1)
        logits = a1 @ w2.T + b2
        return softmax(logits)

    if t == "cnn":
        conv_w = np.asarray(m["conv_Weights"], dtype=np.float64)  # Shape (F, K, K).
        conv_b = np.asarray(m["conv_bias"], dtype=np.float64)
        fc_w = np.asarray(m["fc_Weights"], dtype=np.float64)
        fc_b = np.asarray(m["fc_bias"], dtype=np.float64)
        F, K, _ = conv_w.shape
        out_side = 28 - K + 1
        pool_side = out_side // 2
        imgs = x.reshape(N, 28, 28)

        # I run the test set in chunks so my RAM usage stays low.
        probs = np.empty((N, 10), dtype=np.float64)
        chunk = 1000
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sub = imgs[s:e]
            win = np.lib.stride_tricks.sliding_window_view(sub, (K, K), axis=(1, 2))
            z1 = np.einsum("nhwrc,frc->nfhw", win, conv_w) + conv_b[None, :, None, None]
            a1 = np.maximum(0.0, z1)
            pooled = a1.reshape(e - s, F, pool_side, 2, pool_side, 2).max(axis=(3, 5))
            flat = pooled.reshape(e - s, F * pool_side * pool_side)
            probs[s:e] = softmax(flat @ fc_w.T + fc_b)
        return probs

    if t == "vit":
        W_embed = np.asarray(m["W_embed"], dtype=np.float64)
        b_embed = np.asarray(m["b_embed"], dtype=np.float64)
        pos_embed = np.asarray(m["pos_embed"], dtype=np.float64)
        W_q = np.asarray(m["W_q"], dtype=np.float64)
        W_k = np.asarray(m["W_k"], dtype=np.float64)
        W_v = np.asarray(m["W_v"], dtype=np.float64)
        W_ff1 = np.asarray(m["W_ff1"], dtype=np.float64)
        b_ff1 = np.asarray(m["b_ff1"], dtype=np.float64)
        W_ff2 = np.asarray(m["W_ff2"], dtype=np.float64)
        b_ff2 = np.asarray(m["b_ff2"], dtype=np.float64)
        fc_w = np.asarray(m["fc_Weights"], dtype=np.float64)
        fc_b = np.asarray(m["fc_bias"], dtype=np.float64)

        P = m["stats"].get("patch_size", 7)
        G = 28 // P
        D = W_embed.shape[1]
        scale = 1.0 / np.sqrt(D)
        imgs = x.reshape(N, 28, 28)

        probs = np.empty((N, 10), dtype=np.float64)
        chunk = 1000
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sub = imgs[s:e]
            patches = sub.reshape(e - s, G, P, G, P).transpose(0, 1, 3, 2, 4).reshape(e - s, G * G, P * P)
            E = patches @ W_embed + b_embed + pos_embed
            Q = E @ W_q
            K_mat = E @ W_k
            V = E @ W_v
            scores = np.matmul(Q, K_mat.transpose(0, 2, 1)) * scale
            attn = softmax(scores)
            H1 = E + np.matmul(attn, V)
            a_ff = np.maximum(0.0, H1 @ W_ff1 + b_ff1)
            H2 = H1 + a_ff @ W_ff2 + b_ff2
            pooled = H2.mean(axis=1)
            probs[s:e] = softmax(pooled @ fc_w.T + fc_b)
        return probs

    if t == "rnn":
        W_xz = np.asarray(m["W_xz"], dtype=np.float64)
        W_hz = np.asarray(m["W_hz"], dtype=np.float64)
        b_z = np.asarray(m["b_z"], dtype=np.float64)
        W_xr = np.asarray(m["W_xr"], dtype=np.float64)
        W_hr = np.asarray(m["W_hr"], dtype=np.float64)
        b_r = np.asarray(m["b_r"], dtype=np.float64)
        W_xg = np.asarray(m["W_xg"], dtype=np.float64)
        W_hg = np.asarray(m["W_hg"], dtype=np.float64)
        b_g = np.asarray(m["b_g"], dtype=np.float64)
        fc_w = np.asarray(m["fc_Weights"], dtype=np.float64)
        fc_b = np.asarray(m["fc_bias"], dtype=np.float64)

        T = m["stats"].get("seq_len", 28)
        H = b_z.shape[0]
        imgs = x.reshape(N, T, 28)

        probs = np.empty((N, 10), dtype=np.float64)
        chunk = 1000
        for s in range(0, N, chunk):
            e = min(N, s + chunk)
            sub = imgs[s:e]
            h = np.zeros((e - s, H), dtype=np.float64)
            for step in range(T):
                xt = sub[:, step, :]
                z = sigmoid(xt @ W_xz + h @ W_hz + b_z)
                r = sigmoid(xt @ W_xr + h @ W_hr + b_r)
                g = np.tanh(xt @ W_xg + (r * h) @ W_hg + b_g)
                h = (1.0 - z) * h + z * g
            probs[s:e] = softmax(h @ fc_w.T + fc_b)
        return probs

    raise ValueError(f"Unknown model type: {t}")


def main():
    t0 = time.time()
    print(f"Loading 10,000 MNIST test images from {TEST_CSV}...")
    labels, pixels_u8, x = load_mnist_test()
    N = len(labels)
    print(f"Loaded {N} test digits in {time.time() - t0:.2f}s")

    models = load_models_json()
    print(f"Evaluating {len(models)} exported models from {MODELS_JS}...")

    # I group models by architecture so I can tag the best, medium, and weak tiers.
    arch_groups = {"mlp": [], "cnn": [], "vit": [], "rnn": []}
    for idx, m in enumerate(models):
        arch_groups[m["type"]].append((idx, m))

    tier_by_id = {}
    best_by_arch = {}
    for arch, items in arch_groups.items():
        # My models_data.js list is already sorted from best to worst.
        for rank, (_, m) in enumerate(items):
            if rank == 0:
                tier_by_id[m["id"]] = "best"
                best_by_arch[arch] = m["id"]
            elif rank == len(items) - 1 and len(items) > 1:
                tier_by_id[m["id"]] = "weak"
            else:
                tier_by_id[m["id"]] = "medium"

    all_probs = {}
    all_preds = {}
    all_confs = {}
    all_runner_up = {}
    all_runner_conf = {}
    model_reports = []

    for idx, m in enumerate(models):
        ts = time.time()
        probs = forward_batch(m, x)
        preds = np.argmax(probs, axis=1)
        confs = probs[np.arange(N), preds]

        # I also grab each image's second-place guess and confidence.
        part = np.argpartition(probs, -2, axis=1)[:, -2:]
        top2_vals = probs[np.arange(N)[:, None], part]
        order = np.argsort(top2_vals, axis=1)
        runner_up = part[np.arange(N), order[:, 0]]
        runner_conf = top2_vals[np.arange(N), order[:, 0]]

        mid = m["id"]
        all_probs[mid] = probs
        all_preds[mid] = preds
        all_confs[mid] = confs
        all_runner_up[mid] = runner_up
        all_runner_conf[mid] = runner_conf

        # I build the 10x10 confusion matrix and compute cross-entropy loss.
        cm = np.zeros((10, 10), dtype=np.int32)
        np.add.at(cm, (labels, preds), 1)
        correct = int(np.trace(cm))
        errors = N - correct
        test_acc = correct / N
        true_probs = np.clip(probs[np.arange(N), labels], 1e-12, 1.0)
        test_loss = float(-np.mean(np.log(true_probs)))

        # I calculate precision, recall, and F1 separately for each digit.
        per_class = []
        for d in range(10):
            tp = int(cm[d, d])
            support = int(cm[d, :].sum())
            pred_sum = int(cm[:, d].sum())
            recall = tp / support if support > 0 else 0.0
            precision = tp / pred_sum if pred_sum > 0 else 0.0
            f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
            per_class.append({
                "digit": d,
                "tp": tp,
                "support": support,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "f1": round(f1, 4),
            })

        # I find the single most common wrong true-to-predicted digit pair.
        off_cm = cm.copy()
        np.fill_diagonal(off_cm, 0)
        flat_worst = int(np.argmax(off_cm))
        wt, wp = divmod(flat_worst, 10)
        worst_pair = {"true": wt, "pred": wp, "count": int(off_cm[wt, wp])}

        # I save the most confident mistakes for each confusion cell and the overall top blunders.
        is_best = (tier_by_id[mid] == "best")
        max_per_cell = 5 if is_best else 2
        cell_samples = {}
        wrong_mask = preds != labels
        wrong_indices = np.where(wrong_mask)[0]
        # I sort wrong predictions by confidence so the biggest blunders come first.
        wrong_sorted = wrong_indices[np.argsort(-confs[wrong_indices])]

        for ti in wrong_sorted:
            key = f"{int(labels[ti])}_{int(preds[ti])}"
            lst = cell_samples.setdefault(key, [])
            if len(lst) < max_per_cell:
                lst.append(int(ti))

        top_blunders = [int(i) for i in wrong_sorted[: (24 if is_best else 12)]]
        params, flops = count_params_and_flops(m)

        model_reports.append({
            "id": mid,
            "name": m["name"],
            "type": m["type"],
            "modelIndex": idx,
            "tier": tier_by_id[mid],
            "params": int(params),
            "flops": int(flops),
            "trainAcc": round(float(m["stats"]["training_accuracy"]), 4) if m["stats"].get("training_accuracy") is not None else None,
            "epochs": m["stats"].get("training_iterations"),
            "testAcc": round(test_acc, 4),
            "testErrors": int(errors),
            "testLoss": round(test_loss, 4),
            "cm": cm.tolist(),
            "perClass": per_class,
            "worstPair": worst_pair,
            "cellSamples": cell_samples,
            "topBlunders": top_blunders,
        })
        print(
            f"  [{m['type'].upper():3s}] {m['name']:<28s} | "
            f"Test Acc: {test_acc * 100:5.2f}% ({errors:4d} errs) | "
            f"Worst: {wt}->{wp} ({worst_pair['count']}) | {time.time() - ts:.2f}s"
        )

    # I compare the top model from each of my four architectures on every test digit.
    best_arch_list = [a for a in ("mlp", "cnn", "vit", "rnn") if a in best_by_arch]
    consensus_candidates = []
    disagreement_candidates = []

    for i in range(N):
        y = int(labels[i])
        n_wrong = 0
        wrong_conf_sum = 0.0
        right_conf_max = 0.0
        wrong_conf_max = 0.0
        for a in best_arch_list:
            mid = best_by_arch[a]
            p = int(all_preds[mid][i])
            c = float(all_confs[mid][i])
            if p != y:
                n_wrong += 1
                wrong_conf_sum += c
                if c > wrong_conf_max:
                    wrong_conf_max = c
            else:
                if c > right_conf_max:
                    right_conf_max = c

        if n_wrong == len(best_arch_list):
            consensus_candidates.append((wrong_conf_sum / len(best_arch_list), i))
        elif 1 <= n_wrong < len(best_arch_list):
            # I score disagreements highest when one model is very sure and right while another is very sure and wrong.
            disagreement_candidates.append((right_conf_max * wrong_conf_max, i))

    consensus_candidates.sort(reverse=True)
    disagreement_candidates.sort(reverse=True)

    consensus_failures = [int(i) for _, i in consensus_candidates[:36]]
    disagreements = [int(i) for _, i in disagreement_candidates[:40]]
    consensus_total = len(consensus_candidates)

    print(f"Consensus failures (all {len(best_arch_list)} best models wrong): {consensus_total} / {N}")

    # I gather every test index referenced above and base64-encode its pixels once.
    needed_indices = set(consensus_failures) | set(disagreements)
    for rep in model_reports:
        needed_indices.update(rep["topBlunders"])
        for lst in rep["cellSamples"].values():
            needed_indices.update(lst)

    samples_dict = {}
    for ti in sorted(needed_indices):
        b64 = base64.b64encode(pixels_u8[ti].tobytes()).decode("ascii")
        votes = {}
        for a in best_arch_list:
            mid = best_by_arch[a]
            votes[a] = [
                int(all_preds[mid][ti]),
                round(float(all_confs[mid][ti]), 3),
                int(all_runner_up[mid][ti]),
                round(float(all_runner_conf[mid][ti]), 3),
            ]
        # I attach predictions from weaker models too whenever this image shows up in their error lists.
        extra = {}
        for rep in model_reports:
            if rep["tier"] == "best":
                continue
            mid = rep["id"]
            if ti in rep["topBlunders"] or any(ti in lst for lst in rep["cellSamples"].values()):
                extra[mid] = [
                    int(all_preds[mid][ti]),
                    round(float(all_confs[mid][ti]), 3),
                ]
        entry = {
            "label": int(labels[ti]),
            "b64": b64,
            "best": votes,
        }
        if extra:
            entry["extra"] = extra
        samples_dict[str(ti)] = entry

    output_obj = {
        "testCount": N,
        "bestIds": best_by_arch,
        "models": model_reports,
        "consensusTotal": consensus_total,
        "consensusFailures": consensus_failures,
        "disagreements": disagreements,
        "samples": samples_dict,
    }

    payload = json.dumps(output_obj, separators=(",", ":"))
    with open(OUTPUT_JS, "w", encoding="utf-8", newline="\n") as f:
        f.write("// Exported by web/export_benchmarks.py from ../data/mnist_test_10000.csv.\n")
        f.write(f"window.MNIST_BENCHMARKS = {payload};\n")

    size_kb = os.path.getsize(OUTPUT_JS) / 1024
    print(f"Wrote {OUTPUT_JS} ({size_kb:.1f} KB, {len(samples_dict)} unique hard test samples) in {time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
