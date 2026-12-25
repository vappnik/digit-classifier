/* common.js - Shared neural network math, image preprocessing, and canvas helpers I load on all the app pages so I don't have to copy-paste the core logic. */


// Core neural network math matching the equations in my MNIST notebook.

const CANVAS_PX = 360;
const BRUSH_RADIUS = 12;
const SELECTED_MODEL_KEY = "mnist_selected_model_idx";

// I deep-copy a model's weights here so live retraining on the page doesn't mutate the original export.
function cloneModel(raw) {
    if (raw.type === "vit") {
        const patchSize = (raw.stats && raw.stats.patch_size) || 7;
        const gridSize = Math.floor(28 / patchSize);
        const numPatches = raw.pos_embed.length;
        const patchDim = raw.W_embed.length;
        const embedDim = raw.W_embed[0].length;
        const ffDim = raw.W_ff1[0].length;

        return {
            id: raw.id,
            name: raw.name,
            type: "vit",
            stats: { ...raw.stats },
            H: numPatches,
            patchSize,
            gridSize,
            numPatches,
            patchDim,
            embedDim,
            ffDim,
            W_embed: raw.W_embed.map((row) => Float64Array.from(row)),
            b_embed: Float64Array.from(raw.b_embed),
            pos_embed: raw.pos_embed.map((row) => Float64Array.from(row)),
            W_q: raw.W_q.map((row) => Float64Array.from(row)),
            W_k: raw.W_k.map((row) => Float64Array.from(row)),
            W_v: raw.W_v.map((row) => Float64Array.from(row)),
            W_ff1: raw.W_ff1.map((row) => Float64Array.from(row)),
            b_ff1: Float64Array.from(raw.b_ff1),
            W_ff2: raw.W_ff2.map((row) => Float64Array.from(row)),
            b_ff2: Float64Array.from(raw.b_ff2),
            fc_Weights: raw.fc_Weights.map((row) => Float64Array.from(row)),
            fc_bias: Float64Array.from(raw.fc_bias),
        };
    }

    if (raw.type === "rnn") {
        const hiddenSize = raw.b_z.length;
        const seqLen = (raw.stats && raw.stats.seq_len) || 28;
        const inputDim = raw.W_xz.length;

        return {
            id: raw.id,
            name: raw.name,
            type: "rnn",
            stats: { ...raw.stats },
            H: seqLen,
            seqLen,
            inputDim,
            hiddenSize,
            W_xz: raw.W_xz.map((row) => Float64Array.from(row)),
            W_hz: raw.W_hz.map((row) => Float64Array.from(row)),
            b_z: Float64Array.from(raw.b_z),
            W_xr: raw.W_xr.map((row) => Float64Array.from(row)),
            W_hr: raw.W_hr.map((row) => Float64Array.from(row)),
            b_r: Float64Array.from(raw.b_r),
            W_xg: raw.W_xg.map((row) => Float64Array.from(row)),
            W_hg: raw.W_hg.map((row) => Float64Array.from(row)),
            b_g: Float64Array.from(raw.b_g),
            fc_Weights: raw.fc_Weights.map((row) => Float64Array.from(row)),
            fc_bias: Float64Array.from(raw.fc_bias),
        };
    }

    if (raw.type === "cnn") {
        const numFilters = raw.conv_Weights.length;
        const filterSize = raw.conv_Weights[0].length;
        const conv_Weights = raw.conv_Weights.map((grid) => {
            const flat = new Float64Array(filterSize * filterSize);
            for (let r = 0; r < filterSize; r++) {
                for (let c = 0; c < filterSize; c++) {
                    flat[r * filterSize + c] = grid[r][c];
                }
            }
            return flat;
        });

        return {
            id: raw.id,
            name: raw.name,
            type: "cnn",
            stats: { ...raw.stats },
            H: numFilters,
            numFilters,
            filterSize,
            conv_Weights,
            conv_bias: Float64Array.from(raw.conv_bias),
            fc_Weights: raw.fc_Weights.map((row) => Float64Array.from(row)),
            fc_bias: Float64Array.from(raw.fc_bias),
        };
    }

    return {
        id: raw.id,
        name: raw.name,
        type: "mlp",
        stats: { ...raw.stats },
        H: raw.w1.length,
        w1: raw.w1.map((row) => Float64Array.from(row)),
        b1: Float64Array.from(raw.b1),
        w2: raw.w2.map((row) => Float64Array.from(row)),
        b2: Float64Array.from(raw.b2),
    };
}

// Save and restore whichever model was picked when switching between the single-digit and multi-digit pages.
function getSavedModelIndex(totalModels) {
    try {
        const idx = parseInt(sessionStorage.getItem(SELECTED_MODEL_KEY), 10);
        if (!Number.isNaN(idx) && idx >= 0 && idx < totalModels) return idx;
    } catch (_) {
        // Skip if sessionStorage is blocked in the browser.
    }
    return 0;
}

function saveModelIndex(idx) {
    try {
        sessionStorage.setItem(SELECTED_MODEL_KEY, String(idx));
    } catch (_) {
        // Skip if sessionStorage is blocked in the browser.
    }
}

// Subtract the max logit for numerical stability before turning raw scores into probabilities that sum to 1.
function softmax(z) {
    let maxVal = -Infinity;
    for (let i = 0; i < z.length; i++) {
        if (z[i] > maxVal) maxVal = z[i];
    }

    const exps = new Float64Array(z.length);
    let sum = 0;
    for (let i = 0; i < z.length; i++) {
        exps[i] = Math.exp(z[i] - maxVal);
        sum += exps[i];
    }
    for (let i = 0; i < z.length; i++) {
        exps[i] /= sum;
    }
    return exps;
}

// Run a 28x28 image forward through my CNN (convolution, ReLU, 2x2 max pooling, flatten, dense layer, and softmax).
function forwardPropCnn(model, x) {
    const F = model.numFilters;
    const K = model.filterSize;
    const outH = 28 - K + 1;
    const outW = 28 - K + 1;
    const outArea = outH * outW;
    const poolH = outH >> 1;
    const poolW = outW >> 1;
    const poolArea = poolH * poolW;

    const z1 = new Array(F);
    const a1Maps = new Array(F);
    const pooled = new Array(F);
    const maxIdx = new Array(F);
    const flat = new Float64Array(F * poolArea);
    const filterEnergies = new Float64Array(F);

    for (let f = 0; f < F; f++) {
        const filt = model.conv_Weights[f];
        const bias = model.conv_bias[f];
        const zMap = new Float64Array(outArea);
        const aMap = new Float64Array(outArea);

        for (let r = 0; r < outH; r++) {
            for (let c = 0; c < outW; c++) {
                let sum = bias;
                for (let dr = 0; dr < K; dr++) {
                    const imgRow = (r + dr) * 28 + c;
                    const filtRow = dr * K;
                    for (let dc = 0; dc < K; dc++) {
                        sum += filt[filtRow + dc] * x[imgRow + dc];
                    }
                }
                const idx = r * outW + c;
                zMap[idx] = sum;
                aMap[idx] = sum > 0 ? sum : 0;
            }
        }

        z1[f] = zMap;
        a1Maps[f] = aMap;

        const pMap = new Float64Array(poolArea);
        const mMap = new Int32Array(poolArea);
        const flatOffset = f * poolArea;
        let energySum = 0;

        for (let i = 0; i < poolH; i++) {
            const r0 = i * 2;
            const r1 = r0 + 1;
            for (let j = 0; j < poolW; j++) {
                const c0 = j * 2;
                const c1 = c0 + 1;
                const i00 = r0 * outW + c0;
                const i01 = r0 * outW + c1;
                const i10 = r1 * outW + c0;
                const i11 = r1 * outW + c1;

                let bestIdx = i00;
                let bestVal = aMap[i00];
                if (aMap[i01] > bestVal) {
                    bestVal = aMap[i01];
                    bestIdx = i01;
                }
                if (aMap[i10] > bestVal) {
                    bestVal = aMap[i10];
                    bestIdx = i10;
                }
                if (aMap[i11] > bestVal) {
                    bestVal = aMap[i11];
                    bestIdx = i11;
                }

                const pIdx = i * poolW + j;
                pMap[pIdx] = bestVal;
                mMap[pIdx] = bestIdx;
                flat[flatOffset + pIdx] = bestVal;
                energySum += bestVal;
            }
        }

        pooled[f] = pMap;
        maxIdx[f] = mMap;
        filterEnergies[f] = energySum / poolArea;
    }

    const z3 = new Float64Array(10);
    const filterVotes = new Array(10);
    for (let d = 0; d < 10; d++) {
        const row = model.fc_Weights[d];
        const votes = new Float64Array(F);
        let sum = model.fc_bias[d];
        for (let f = 0; f < F; f++) {
            const offset = f * poolArea;
            let fVote = 0;
            for (let k = 0; k < poolArea; k++) {
                fVote += row[offset + k] * flat[offset + k];
            }
            votes[f] = fVote;
            sum += fVote;
        }
        filterVotes[d] = votes;
        z3[d] = sum;
    }

    return {
        z1,
        a1Maps,
        a1: filterEnergies,
        pooled,
        maxIdx,
        flat,
        filterVotes,
        a2: softmax(z3),
    };
}

// Run a 28x28 image forward through my Mini-ViT by splitting it into 16 patches, running self-attention and the FFN, mean-pooling, and scoring each digit.
function forwardPropVit(model, x) {
    const P = model.patchSize;
    const G = model.gridSize;
    const N = model.numPatches;
    const PD = model.patchDim;
    const D = model.embedDim;
    const F = model.ffDim;
    const scale = 1.0 / Math.sqrt(D);

    // Slice the 28x28 input into 16 non-overlapping 7x7 patches.
    const patches = new Array(N);
    for (let pr = 0; pr < G; pr++) {
        for (let pc = 0; pc < G; pc++) {
            const pIdx = pr * G + pc;
            const patch = new Float64Array(PD);
            let k = 0;
            for (let dr = 0; dr < P; dr++) {
                const rowOff = (pr * P + dr) * 28 + pc * P;
                for (let dc = 0; dc < P; dc++) {
                    patch[k++] = x[rowOff + dc];
                }
            }
            patches[pIdx] = patch;
        }
    }

    // Project each flattened patch into the embedding dimension and add its learned position vector.
    const E = new Array(N);
    for (let p = 0; p < N; p++) {
        const patch = patches[p];
        const pos = model.pos_embed[p];
        const vec = new Float64Array(D);
        for (let d = 0; d < D; d++) {
            vec[d] = model.b_embed[d] + pos[d];
        }
        for (let k = 0; k < PD; k++) {
            const px = patch[k];
            if (px === 0) continue;
            const wRow = model.W_embed[k];
            for (let d = 0; d < D; d++) {
                vec[d] += px * wRow[d];
            }
        }
        E[p] = vec;
    }

    // Compute Q, K, and V projections and apply scaled dot-product self-attention with a residual skip.
    const Q = new Array(N);
    const K = new Array(N);
    const V = new Array(N);
    for (let p = 0; p < N; p++) {
        const eVec = E[p];
        const qVec = new Float64Array(D);
        const kVec = new Float64Array(D);
        const vVec = new Float64Array(D);
        for (let i = 0; i < D; i++) {
            const ev = eVec[i];
            const wq = model.W_q[i];
            const wk = model.W_k[i];
            const wv = model.W_v[i];
            for (let j = 0; j < D; j++) {
                qVec[j] += ev * wq[j];
                kVec[j] += ev * wk[j];
                vVec[j] += ev * wv[j];
            }
        }
        Q[p] = qVec;
        K[p] = kVec;
        V[p] = vVec;
    }

    const attn = new Array(N);
    const attnReceived = new Float64Array(N);
    const H1 = new Array(N);
    const scoreRow = new Float64Array(N);

    for (let i = 0; i < N; i++) {
        const qi = Q[i];
        for (let j = 0; j < N; j++) {
            const kj = K[j];
            let dot = 0;
            for (let d = 0; d < D; d++) {
                dot += qi[d] * kj[d];
            }
            scoreRow[j] = dot * scale;
        }
        const aRow = softmax(scoreRow);
        attn[i] = aRow;

        const h1 = new Float64Array(D);
        for (let d = 0; d < D; d++) {
            h1[d] = E[i][d];
        }
        for (let j = 0; j < N; j++) {
            const w = aRow[j];
            attnReceived[j] += w / N;
            const vj = V[j];
            for (let d = 0; d < D; d++) {
                h1[d] += w * vj[d];
            }
        }
        H1[i] = h1;
    }

    // Pass each patch token through the two-layer feed-forward network with another residual connection.
    const z_ff = new Array(N);
    const a_ff = new Array(N);
    const H2 = new Array(N);
    const tokenEnergy = new Float64Array(N);
    const pooled = new Float64Array(D);

    for (let p = 0; p < N; p++) {
        const h1 = H1[p];
        const zf = new Float64Array(F);
        const af = new Float64Array(F);
        for (let f = 0; f < F; f++) {
            zf[f] = model.b_ff1[f];
        }
        for (let d = 0; d < D; d++) {
            const hv = h1[d];
            const wRow = model.W_ff1[d];
            for (let f = 0; f < F; f++) {
                zf[f] += hv * wRow[f];
            }
        }
        for (let f = 0; f < F; f++) {
            af[f] = zf[f] > 0 ? zf[f] : 0;
        }
        z_ff[p] = zf;
        a_ff[p] = af;

        const h2 = new Float64Array(D);
        for (let d = 0; d < D; d++) {
            h2[d] = h1[d] + model.b_ff2[d];
        }
        for (let f = 0; f < F; f++) {
            const av = af[f];
            if (av === 0) continue;
            const wRow = model.W_ff2[f];
            for (let d = 0; d < D; d++) {
                h2[d] += av * wRow[d];
            }
        }
        H2[p] = h2;

        let sqSum = 0;
        for (let d = 0; d < D; d++) {
            sqSum += h2[d] * h2[d];
            pooled[d] += h2[d] / N;
        }
        tokenEnergy[p] = Math.sqrt(sqSum / D);
    }

    // Compute the final 10 digit logits and track how much each individual patch voted for each digit.
    const logits = new Float64Array(10);
    const patchVotes = new Array(10);
    for (let digit = 0; digit < 10; digit++) {
        const wRow = model.fc_Weights[digit];
        const votes = new Float64Array(N);
        let sum = model.fc_bias[digit];
        for (let p = 0; p < N; p++) {
            const h2 = H2[p];
            let pVote = 0;
            for (let d = 0; d < D; d++) {
                pVote += wRow[d] * h2[d];
            }
            pVote /= N;
            votes[p] = pVote;
            sum += pVote;
        }
        patchVotes[digit] = votes;
        logits[digit] = sum;
    }

    return {
        patches,
        E,
        Q,
        K,
        V,
        attn,
        attnReceived,
        H1,
        z_ff,
        a_ff,
        H2,
        pooled,
        tokenEnergy,
        patchVotes,
        a1: attnReceived,
        a2: softmax(logits),
    };
}

function sigmoidScalar(v) {
    if (v > 25) return 1.0 / (1.0 + Math.exp(-25));
    if (v < -25) return 1.0 / (1.0 + Math.exp(25));
    return 1.0 / (1.0 + Math.exp(-v));
}

// Run a 28x28 image through my GRU by feeding it one 28-pixel row at a time from top to bottom.
function forwardPropRnn(model, x) {
    const T = model.seqLen || 28;
    const D = model.inputDim || 28;
    const H = model.hiddenSize;

    const hAll = new Array(T + 1);
    hAll[0] = new Float64Array(H);
    const zAll = new Array(T);
    const rAll = new Array(T);
    const gAll = new Array(T);
    const rowUpdateMean = new Float64Array(T);
    const rowResetMean = new Float64Array(T);
    const stepProbs = new Array(T);
    const stepGuess = new Int32Array(T);
    const rowDeltaVotes = Array.from({ length: 10 }, () => new Float64Array(T));

    let prevLogits = Float64Array.from(model.fc_bias);

    for (let t = 0; t < T; t++) {
        const hp = hAll[t];
        const rowOff = t * D;

        const preZ = Float64Array.from(model.b_z);
        const preR = Float64Array.from(model.b_r);
        const preG = Float64Array.from(model.b_g);

        for (let k = 0; k < D; k++) {
            const xv = x[rowOff + k];
            if (xv === 0) continue;
            const wxz = model.W_xz[k];
            const wxr = model.W_xr[k];
            const wxg = model.W_xg[k];
            for (let j = 0; j < H; j++) {
                preZ[j] += xv * wxz[j];
                preR[j] += xv * wxr[j];
                preG[j] += xv * wxg[j];
            }
        }

        for (let i = 0; i < H; i++) {
            const hv = hp[i];
            if (hv === 0) continue;
            const whz = model.W_hz[i];
            const whr = model.W_hr[i];
            for (let j = 0; j < H; j++) {
                preZ[j] += hv * whz[j];
                preR[j] += hv * whr[j];
            }
        }

        const zt = new Float64Array(H);
        const rt = new Float64Array(H);
        let zSum = 0;
        let rSum = 0;
        for (let j = 0; j < H; j++) {
            zt[j] = sigmoidScalar(preZ[j]);
            rt[j] = sigmoidScalar(preR[j]);
            zSum += zt[j];
            rSum += rt[j];
        }
        rowUpdateMean[t] = zSum / H;
        rowResetMean[t] = rSum / H;

        for (let i = 0; i < H; i++) {
            const rhv = rt[i] * hp[i];
            if (rhv === 0) continue;
            const whg = model.W_hg[i];
            for (let j = 0; j < H; j++) {
                preG[j] += rhv * whg[j];
            }
        }

        const gt = new Float64Array(H);
        const ht = new Float64Array(H);
        for (let j = 0; j < H; j++) {
            gt[j] = Math.tanh(preG[j]);
            ht[j] = (1.0 - zt[j]) * hp[j] + zt[j] * gt[j];
        }

        zAll[t] = zt;
        rAll[t] = rt;
        gAll[t] = gt;
        hAll[t + 1] = ht;

        // Record the digit probabilities after each row so I can visualize how the RNN updates its guess as it scans down.
        const logitsT = new Float64Array(10);
        for (let d = 0; d < 10; d++) {
            let sum = model.fc_bias[d];
            const wRow = model.fc_Weights[d];
            for (let j = 0; j < H; j++) sum += wRow[j] * ht[j];
            logitsT[d] = sum;
            rowDeltaVotes[d][t] = sum - prevLogits[d];
        }
        prevLogits = logitsT;

        const probsT = softmax(logitsT);
        stepProbs[t] = probsT;
        let best = 0;
        for (let d = 1; d < 10; d++) {
            if (probsT[d] > probsT[best]) best = d;
        }
        stepGuess[t] = best;
    }

    return {
        hAll,
        zAll,
        rAll,
        gAll,
        rowUpdateMean,
        rowResetMean,
        stepProbs,
        stepGuess,
        rowDeltaVotes,
        a1: rowUpdateMean,
        a2: stepProbs[T - 1],
    };
}

// Dispatch forward propagation to whichever model architecture is currently loaded.
function forwardProp(model, x) {
    if (model.type === "vit") {
        return forwardPropVit(model, x);
    }
    if (model.type === "rnn") {
        return forwardPropRnn(model, x);
    }
    if (model.type === "cnn") {
        return forwardPropCnn(model, x);
    }

    const H = model.H;
    const z1 = new Float64Array(H);
    const a1 = new Float64Array(H);

    // Compute hidden layer pre-activations and apply ReLU.
    for (let j = 0; j < H; j++) {
        const row = model.w1[j];
        let sum = model.b1[j];
        for (let k = 0; k < 784; k++) {
            sum += row[k] * x[k];
        }
        z1[j] = sum;
        a1[j] = sum > 0 ? sum : 0;
    }

    // Compute the 10 output logits and pass them through softmax.
    const z2 = new Float64Array(10);
    for (let d = 0; d < 10; d++) {
        const row = model.w2[d];
        let sum = model.b2[d];
        for (let j = 0; j < H; j++) {
            sum += row[j] * a1[j];
        }
        z2[d] = sum;
    }

    return { z1, a1, a2: softmax(z2) };
}

// Fine-tune my CNN weights on a single user-corrected drawing using backpropagation.
function learnFromSampleCnn(model, x, trueDigit, alpha = 0.005, maxSteps = 20, targetConf = 0.70) {
    const F = model.numFilters;
    const K = model.filterSize;
    const outW = 28 - K + 1;
    const poolArea = (outW >> 1) * (outW >> 1);
    const flatLen = F * poolArea;
    const dz3 = new Float64Array(10);
    const da2 = new Float64Array(flatLen);

    for (let step = 0; step < maxSteps; step++) {
        const { z1, maxIdx, flat, a2 } = forwardPropCnn(model, x);
        if (a2[trueDigit] >= targetConf) break;

        for (let d = 0; d < 10; d++) {
            dz3[d] = a2[d] - (d === trueDigit ? 1 : 0);
        }

        // Propagate the output gradient back to the flattened pool layer before I overwrite fc_Weights.
        da2.fill(0);
        for (let d = 0; d < 10; d++) {
            const err = dz3[d];
            const row = model.fc_Weights[d];
            for (let k = 0; k < flatLen; k++) {
                da2[k] += row[k] * err;
            }
        }

        // Apply gradient descent to the dense output layer.
        for (let d = 0; d < 10; d++) {
            const g = alpha * dz3[d];
            model.fc_bias[d] -= g;
            const row = model.fc_Weights[d];
            for (let k = 0; k < flatLen; k++) {
                if (flat[k] !== 0) {
                    row[k] -= g * flat[k];
                }
            }
        }

        // Send gradients back only through the winning max-pool positions and positive ReLU cells to update each 3x3 filter.
        for (let f = 0; f < F; f++) {
            const zMap = z1[f];
            const winners = maxIdx[f];
            const filt = model.conv_Weights[f];
            const offset = f * poolArea;
            let db = 0;
            const dFilt = new Float64Array(K * K);

            for (let p = 0; p < poolArea; p++) {
                const grad = da2[offset + p];
                if (grad === 0) continue;
                const winIdx = winners[p];
                if (zMap[winIdx] <= 0) continue;

                db += grad;
                const r = Math.floor(winIdx / outW);
                const c = winIdx - r * outW;
                for (let dr = 0; dr < K; dr++) {
                    const imgRow = (r + dr) * 28 + c;
                    const filtRow = dr * K;
                    for (let dc = 0; dc < K; dc++) {
                        const px = x[imgRow + dc];
                        if (px !== 0) {
                            dFilt[filtRow + dc] += grad * px;
                        }
                    }
                }
            }

            model.conv_bias[f] -= alpha * db;
            for (let i = 0; i < K * K; i++) {
                filt[i] -= alpha * dFilt[i];
            }
        }
    }
}

// Fine-tune my Mini-ViT weights on one user-corrected drawing using full backpropagation.
function learnFromSampleVit(model, x, trueDigit, alpha = 0.005, maxSteps = 20, targetConf = 0.70) {
    const N = model.numPatches;
    const PD = model.patchDim;
    const D = model.embedDim;
    const F = model.ffDim;
    const scale = 1.0 / Math.sqrt(D);
    const dLogits = new Float64Array(10);

    for (let step = 0; step < maxSteps; step++) {
        const res = forwardPropVit(model, x);
        if (res.a2[trueDigit] >= targetConf) break;

        for (let d = 0; d < 10; d++) {
            dLogits[d] = res.a2[d] - (d === trueDigit ? 1 : 0);
        }

        // Backpropagate through the classification head before updating fc_Weights.
        const dPooled = new Float64Array(D);
        for (let digit = 0; digit < 10; digit++) {
            const err = dLogits[digit];
            const wRow = model.fc_Weights[digit];
            for (let d = 0; d < D; d++) {
                dPooled[d] += wRow[d] * err;
            }
        }

        const dH2 = new Array(N);
        for (let p = 0; p < N; p++) {
            const dh = new Float64Array(D);
            for (let d = 0; d < D; d++) dh[d] = dPooled[d] / N;
            dH2[p] = dh;
        }

        // Backpropagate through the feed-forward MLP and its residual path.
        const dWff2 = Array.from({ length: F }, () => new Float64Array(D));
        const dbff2 = new Float64Array(D);
        const dWff1 = Array.from({ length: D }, () => new Float64Array(F));
        const dbff1 = new Float64Array(F);
        const dH1 = new Array(N);

        for (let p = 0; p < N; p++) {
            const dh2 = dH2[p];
            const af = res.a_ff[p];
            const zf = res.z_ff[p];
            const h1 = res.H1[p];

            for (let d = 0; d < D; d++) dbff2[d] += dh2[d];
            for (let f = 0; f < F; f++) {
                const av = af[f];
                if (av !== 0) {
                    const row = dWff2[f];
                    for (let d = 0; d < D; d++) row[d] += av * dh2[d];
                }
            }

            const dzf = new Float64Array(F);
            for (let f = 0; f < F; f++) {
                if (zf[f] <= 0) continue;
                const wRow = model.W_ff2[f];
                let sum = 0;
                for (let d = 0; d < D; d++) sum += dh2[d] * wRow[d];
                dzf[f] = sum;
                dbff1[f] += sum;
            }

            const dh1 = Float64Array.from(dh2);
            for (let d = 0; d < D; d++) {
                const hv = h1[d];
                const wRow = model.W_ff1[d];
                const dwRow = dWff1[d];
                let sum = 0;
                for (let f = 0; f < F; f++) {
                    const gz = dzf[f];
                    if (gz === 0) continue;
                    dwRow[f] += hv * gz;
                    sum += gz * wRow[f];
                }
                dh1[d] += sum;
            }
            dH1[p] = dh1;
        }

        // Backpropagate through the self-attention block and its residual path.
        const dAttn = Array.from({ length: N }, () => new Float64Array(N));
        const dV = Array.from({ length: N }, () => new Float64Array(D));
        for (let i = 0; i < N; i++) {
            const dh1 = dH1[i];
            const aRow = res.attn[i];
            for (let j = 0; j < N; j++) {
                const vj = res.V[j];
                let dot = 0;
                for (let d = 0; d < D; d++) dot += dh1[d] * vj[d];
                dAttn[i][j] = dot;

                const aij = aRow[j];
                const dvj = dV[j];
                for (let d = 0; d < D; d++) dvj[d] += aij * dh1[d];
            }
        }

        const dScores = Array.from({ length: N }, () => new Float64Array(N));
        for (let i = 0; i < N; i++) {
            const aRow = res.attn[i];
            const daRow = dAttn[i];
            let weightedSum = 0;
            for (let j = 0; j < N; j++) weightedSum += daRow[j] * aRow[j];
            for (let j = 0; j < N; j++) {
                dScores[i][j] = aRow[j] * (daRow[j] - weightedSum);
            }
        }

        const dQ = Array.from({ length: N }, () => new Float64Array(D));
        const dK = Array.from({ length: N }, () => new Float64Array(D));
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                const ds = dScores[i][j] * scale;
                const kj = res.K[j];
                const qi = res.Q[i];
                for (let d = 0; d < D; d++) {
                    dQ[i][d] += ds * kj[d];
                    dK[j][d] += ds * qi[d];
                }
            }
        }

        const dWq = Array.from({ length: D }, () => new Float64Array(D));
        const dWk = Array.from({ length: D }, () => new Float64Array(D));
        const dWv = Array.from({ length: D }, () => new Float64Array(D));
        const dE = new Array(N);
        for (let p = 0; p < N; p++) {
            const ep = res.E[p];
            const dq = dQ[p];
            const dk = dK[p];
            const dv = dV[p];
            const de = Float64Array.from(dH1[p]);
            for (let i = 0; i < D; i++) {
                const ev = ep[i];
                let sum = 0;
                for (let j = 0; j < D; j++) {
                    dWq[i][j] += ev * dq[j];
                    dWk[i][j] += ev * dk[j];
                    dWv[i][j] += ev * dv[j];
                    sum += dq[j] * model.W_q[i][j] + dk[j] * model.W_k[i][j] + dv[j] * model.W_v[i][j];
                }
                de[i] += sum;
            }
            dE[p] = de;
        }

        // Apply the accumulated SGD updates to all ViT weights and embeddings.
        for (let digit = 0; digit < 10; digit++) {
            const g = alpha * dLogits[digit];
            model.fc_bias[digit] -= g;
            const wRow = model.fc_Weights[digit];
            for (let d = 0; d < D; d++) wRow[d] -= g * res.pooled[d];
        }
        for (let f = 0; f < F; f++) {
            model.b_ff1[f] -= alpha * dbff1[f];
            for (let d = 0; d < D; d++) model.W_ff2[f][d] -= alpha * dWff2[f][d];
        }
        for (let d = 0; d < D; d++) {
            model.b_ff2[d] -= alpha * dbff2[d];
            for (let f = 0; f < F; f++) model.W_ff1[d][f] -= alpha * dWff1[d][f];
            for (let j = 0; j < D; j++) {
                model.W_q[d][j] -= alpha * dWq[d][j];
                model.W_k[d][j] -= alpha * dWk[d][j];
                model.W_v[d][j] -= alpha * dWv[d][j];
            }
        }
        for (let p = 0; p < N; p++) {
            const de = dE[p];
            const patch = res.patches[p];
            for (let d = 0; d < D; d++) {
                const gd = alpha * de[d];
                model.pos_embed[p][d] -= gd;
                model.b_embed[d] -= gd;
            }
            for (let k = 0; k < PD; k++) {
                const px = patch[k];
                if (px === 0) continue;
                const wRow = model.W_embed[k];
                for (let d = 0; d < D; d++) {
                    wRow[d] -= alpha * px * de[d];
                }
            }
        }
    }
}

// Fine-tune my GRU on one user-corrected drawing with backpropagation through time.
function learnFromSampleRnn(model, x, trueDigit, alpha = 0.005, maxSteps = 20, targetConf = 0.70) {
    const T = model.seqLen || 28;
    const D = model.inputDim || 28;
    const H = model.hiddenSize;
    const dLogits = new Float64Array(10);

    for (let step = 0; step < maxSteps; step++) {
        const res = forwardPropRnn(model, x);
        if (res.a2[trueDigit] >= targetConf) break;

        for (let d = 0; d < 10; d++) {
            dLogits[d] = res.a2[d] - (d === trueDigit ? 1 : 0);
        }

        const dh = new Float64Array(H);
        for (let d = 0; d < 10; d++) {
            const err = dLogits[d];
            const wRow = model.fc_Weights[d];
            for (let j = 0; j < H; j++) dh[j] += wRow[j] * err;
        }

        const dWxz = Array.from({ length: D }, () => new Float64Array(H));
        const dWhz = Array.from({ length: H }, () => new Float64Array(H));
        const dbz = new Float64Array(H);
        const dWxr = Array.from({ length: D }, () => new Float64Array(H));
        const dWhr = Array.from({ length: H }, () => new Float64Array(H));
        const dbr = new Float64Array(H);
        const dWxg = Array.from({ length: D }, () => new Float64Array(H));
        const dWhg = Array.from({ length: H }, () => new Float64Array(H));
        const dbg = new Float64Array(H);

        const dz = new Float64Array(H);
        const dg = new Float64Array(H);
        const drh = new Float64Array(H);
        const dr = new Float64Array(H);
        const nextDh = new Float64Array(H);

        for (let t = T - 1; t >= 0; t--) {
            const rowOff = t * D;
            const hp = res.hAll[t];
            const zt = res.zAll[t];
            const rt = res.rAll[t];
            const gt = res.gAll[t];

            for (let j = 0; j < H; j++) {
                dz[j] = dh[j] * (gt[j] - hp[j]) * zt[j] * (1.0 - zt[j]);
                dg[j] = dh[j] * zt[j] * (1.0 - gt[j] * gt[j]);
                dbz[j] += dz[j];
                dbg[j] += dg[j];
            }

            for (let k = 0; k < D; k++) {
                const xv = x[rowOff + k];
                if (xv === 0) continue;
                for (let j = 0; j < H; j++) {
                    dWxz[k][j] += xv * dz[j];
                    dWxg[k][j] += xv * dg[j];
                }
            }

            for (let i = 0; i < H; i++) {
                const hv = hp[i];
                const rhv = rt[i] * hv;
                const whgRow = model.W_hg[i];
                let sumDrh = 0;
                for (let j = 0; j < H; j++) {
                    dWhz[i][j] += hv * dz[j];
                    dWhg[i][j] += rhv * dg[j];
                    sumDrh += dg[j] * whgRow[j];
                }
                drh[i] = sumDrh;
                dr[i] = sumDrh * hv * rt[i] * (1.0 - rt[i]);
                dbr[i] += dr[i];
            }

            for (let k = 0; k < D; k++) {
                const xv = x[rowOff + k];
                if (xv === 0) continue;
                for (let j = 0; j < H; j++) dWxr[k][j] += xv * dr[j];
            }

            for (let i = 0; i < H; i++) {
                const hv = hp[i];
                let acc = dh[i] * (1.0 - zt[i]) + drh[i] * rt[i];
                const whzRow = model.W_hz[i];
                const whrRow = model.W_hr[i];
                for (let j = 0; j < H; j++) {
                    dWhr[i][j] += hv * dr[j];
                    acc += dz[j] * whzRow[j] + dr[j] * whrRow[j];
                }
                nextDh[i] = acc;
            }
            for (let i = 0; i < H; i++) dh[i] = nextDh[i];
        }

        const hLast = res.hAll[T];
        for (let d = 0; d < 10; d++) {
            const g = alpha * dLogits[d];
            model.fc_bias[d] -= g;
            const wRow = model.fc_Weights[d];
            for (let j = 0; j < H; j++) wRow[j] -= g * hLast[j];
        }
        for (let k = 0; k < D; k++) {
            for (let j = 0; j < H; j++) {
                model.W_xz[k][j] -= alpha * dWxz[k][j];
                model.W_xr[k][j] -= alpha * dWxr[k][j];
                model.W_xg[k][j] -= alpha * dWxg[k][j];
            }
        }
        for (let i = 0; i < H; i++) {
            model.b_z[i] -= alpha * dbz[i];
            model.b_r[i] -= alpha * dbr[i];
            model.b_g[i] -= alpha * dbg[i];
            for (let j = 0; j < H; j++) {
                model.W_hz[i][j] -= alpha * dWhz[i][j];
                model.W_hr[i][j] -= alpha * dWhr[i][j];
                model.W_hg[i][j] -= alpha * dWhg[i][j];
            }
        }
    }
}

// Fine-tune the active model on a single corrected drawing with backpropagation.
// I stop once confidence hits 70% so one correction doesn't wreck its accuracy on other digits.
function learnFromSample(model, x, trueDigit, alpha = 0.005, maxSteps = 20, targetConf = 0.70) {
    if (model.type === "vit") {
        learnFromSampleVit(model, x, trueDigit, alpha, maxSteps, targetConf);
        return;
    }
    if (model.type === "rnn") {
        learnFromSampleRnn(model, x, trueDigit, alpha, maxSteps, targetConf);
        return;
    }
    if (model.type === "cnn") {
        learnFromSampleCnn(model, x, trueDigit, alpha, maxSteps, targetConf);
        return;
    }

    const H = model.H;
    const dz2 = new Float64Array(10);
    const dz1 = new Float64Array(H);

    for (let step = 0; step < maxSteps; step++) {
        const { z1, a1, a2 } = forwardProp(model, x);
        if (a2[trueDigit] >= targetConf) break;

        for (let d = 0; d < 10; d++) {
            dz2[d] = a2[d] - (d === trueDigit ? 1 : 0);
        }

        for (let j = 0; j < H; j++) {
            if (z1[j] <= 0) {
                dz1[j] = 0;
                continue;
            }
            let sum = 0;
            for (let d = 0; d < 10; d++) {
                sum += model.w2[d][j] * dz2[d];
            }
            dz1[j] = sum;
        }

        for (let d = 0; d < 10; d++) {
            const g = alpha * dz2[d];
            model.b2[d] -= g;
            const row = model.w2[d];
            for (let j = 0; j < H; j++) {
                row[j] -= g * a1[j];
            }
        }

        for (let j = 0; j < H; j++) {
            if (dz1[j] === 0) continue;
            const g = alpha * dz1[j];
            model.b1[j] -= g;
            const row = model.w1[j];
            for (let k = 0; k < 784; k++) {
                if (x[k] !== 0) {
                    row[k] -= g * x[k];
                }
            }
        }
    }
}


// Image preprocessing helpers that crop, scale, and center canvas ink to match MNIST.

const cropCanvas = document.createElement("canvas");
const cropCtx = cropCanvas.getContext("2d");
const box28Canvas = document.createElement("canvas");
box28Canvas.width = 28;
box28Canvas.height = 28;
const box28Ctx = box28Canvas.getContext("2d", { willReadFrequently: true });

// Convert a cropped ink bounding box into a centered 28x28 array scaled between 0 and 1.
function boxTo28x28(gray, canvasW, minX, minY, maxX, maxY, labels, shouldKeep) {
    const cropW = maxX - minX + 1;
    const cropH = maxY - minY + 1;
    cropCanvas.width = cropW;
    cropCanvas.height = cropH;
    const cropImg = cropCtx.createImageData(cropW, cropH);
    const cd = cropImg.data;

    for (let y = 0; y < cropH; y++) {
        const srcRow = (minY + y) * canvasW + minX;
        const dstRow = y * cropW;
        for (let x = 0; x < cropW; x++) {
            const idx = srcRow + x;
            const val = shouldKeep(labels[idx]) ? gray[idx] : 0;
            const p = (dstRow + x) * 4;
            cd[p] = val;
            cd[p + 1] = val;
            cd[p + 2] = val;
            cd[p + 3] = 255;
        }
    }
    cropCtx.putImageData(cropImg, 0, 0);

    // Scale the digit so its longest side fits in 20 pixels, then drop it into the middle of a 28x28 canvas.
    const scale = 20 / Math.max(cropW, cropH);
    const newW = Math.max(1, Math.round(cropW * scale));
    const newH = Math.max(1, Math.round(cropH * scale));
    const offX = Math.floor((28 - newW) / 2);
    const offY = Math.floor((28 - newH) / 2);

    box28Ctx.fillStyle = "#000000";
    box28Ctx.fillRect(0, 0, 28, 28);
    box28Ctx.imageSmoothingEnabled = true;
    box28Ctx.imageSmoothingQuality = "high";
    box28Ctx.drawImage(cropCanvas, 0, 0, cropW, cropH, offX, offY, newW, newH);

    // Read back the 28x28 pixels and calculate the ink's center of mass.
    const b28 = box28Ctx.getImageData(0, 0, 28, 28).data;
    const pixels28 = new Float32Array(784);
    let mass = 0;
    let sumX = 0;
    let sumY = 0;

    for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
            const v = b28[(y * 28 + x) * 4];
            pixels28[y * 28 + x] = v;
            mass += v;
            sumX += x * v;
            sumY += y * v;
        }
    }

    if (mass === 0) {
        return new Float32Array(784);
    }

    // Shift the image so its center of mass lands on (13.5, 13.5) and normalize pixel values to 0-1.
    const shiftX = Math.round(13.5 - sumX / mass);
    const shiftY = Math.round(13.5 - sumY / mass);
    const output = new Float32Array(784);

    for (let y = 0; y < 28; y++) {
        const sy = ((y - shiftY) % 28 + 28) % 28;
        for (let x = 0; x < 28; x++) {
            const sx = ((x - shiftX) % 28 + 28) % 28;
            output[y * 28 + x] = pixels28[sy * 28 + sx] / 255.0;
        }
    }

    return output;
}

// Preprocess the 360x360 single-digit drawing canvas into a 784-element MNIST vector.
function canvasToInput(drawCtx) {
    const imgData = drawCtx.getImageData(0, 0, CANVAS_PX, CANVAS_PX).data;
    const totalPixels = CANVAS_PX * CANVAS_PX;
    const gray = new Float32Array(totalPixels);

    let maxVal = 0;
    for (let i = 0; i < totalPixels; i++) {
        const v = imgData[i * 4];
        gray[i] = v;
        if (v > maxVal) maxVal = v;
    }

    if (maxVal < 20) {
        return new Float32Array(784);
    }

    const thresh = 0.4 * maxVal;
    const mask = new Uint8Array(totalPixels);
    for (let i = 0; i < totalPixels; i++) {
        if (gray[i] > thresh) mask[i] = 1;
    }

    // Run flood-fill to find connected ink blobs so I can drop tiny stray dots.
    const labels = new Int32Array(totalPixels);
    const sizes = [0];
    const queue = new Int32Array(totalPixels);
    let numLabels = 0;

    for (let i = 0; i < totalPixels; i++) {
        if (mask[i] === 1 && labels[i] === 0) {
            numLabels++;
            let head = 0;
            let tail = 0;
            queue[tail++] = i;
            labels[i] = numLabels;
            let count = 0;

            while (head < tail) {
                const idx = queue[head++];
                count++;
                const x = idx % CANVAS_PX;
                const y = (idx - x) / CANVAS_PX;

                if (x > 0 && mask[idx - 1] && !labels[idx - 1]) {
                    labels[idx - 1] = numLabels;
                    queue[tail++] = idx - 1;
                }
                if (x + 1 < CANVAS_PX && mask[idx + 1] && !labels[idx + 1]) {
                    labels[idx + 1] = numLabels;
                    queue[tail++] = idx + 1;
                }
                if (y > 0 && mask[idx - CANVAS_PX] && !labels[idx - CANVAS_PX]) {
                    labels[idx - CANVAS_PX] = numLabels;
                    queue[tail++] = idx - CANVAS_PX;
                }
                if (y + 1 < CANVAS_PX && mask[idx + CANVAS_PX] && !labels[idx + CANVAS_PX]) {
                    labels[idx + CANVAS_PX] = numLabels;
                    queue[tail++] = idx + CANVAS_PX;
                }
            }
            sizes.push(count);
        }
    }

    if (numLabels === 0) {
        return new Float32Array(784);
    }

    let maxSize = 0;
    for (let k = 1; k <= numLabels; k++) {
        if (sizes[k] > maxSize) maxSize = sizes[k];
    }

    const keepLabel = new Uint8Array(numLabels + 1);
    for (let k = 1; k <= numLabels; k++) {
        if (sizes[k] >= 0.1 * maxSize) keepLabel[k] = 1;
    }

    let minX = CANVAS_PX;
    let maxX = -1;
    let minY = CANVAS_PX;
    let maxY = -1;
    for (let y = 0; y < CANVAS_PX; y++) {
        const rowOff = y * CANVAS_PX;
        for (let x = 0; x < CANVAS_PX; x++) {
            if (keepLabel[labels[rowOff + x]]) {
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }
    }

    if (maxX < minX || maxY < minY) {
        return new Float32Array(784);
    }

    return boxTo28x28(gray, CANVAS_PX, minX, minY, maxX, maxY, labels, (lbl) => keepLabel[lbl] === 1);
}

// Find all individual digits on the wide canvas, sort them left to right, and return their 28x28 arrays.
function segmentDigits(ctx, width, height) {
    const imgData = ctx.getImageData(0, 0, width, height).data;
    const totalPixels = width * height;
    const gray = new Float32Array(totalPixels);

    let maxVal = 0;
    for (let i = 0; i < totalPixels; i++) {
        const v = imgData[i * 4];
        gray[i] = v;
        if (v > maxVal) maxVal = v;
    }

    // Bail out early if the canvas is blank or only has tiny pixel noise.
    if (maxVal < 20) {
        return [];
    }

    const thresh = 0.4 * maxVal;
    const mask = new Uint8Array(totalPixels);
    for (let i = 0; i < totalPixels; i++) {
        if (gray[i] > thresh) mask[i] = 1;
    }

    const labels = new Int32Array(totalPixels);
    const queue = new Int32Array(totalPixels);
    const blobs = [];
    let numLabels = 0;

    for (let i = 0; i < totalPixels; i++) {
        if (mask[i] === 1 && labels[i] === 0) {
            numLabels++;
            let head = 0;
            let tail = 0;
            queue[tail++] = i;
            labels[i] = numLabels;

            let minX = width;
            let maxX = -1;
            let minY = height;
            let maxY = -1;
            let size = 0;

            while (head < tail) {
                const idx = queue[head++];
                size++;
                const x = idx % width;
                const y = (idx - x) / width;

                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;

                if (x > 0 && mask[idx - 1] && !labels[idx - 1]) {
                    labels[idx - 1] = numLabels;
                    queue[tail++] = idx - 1;
                }
                if (x + 1 < width && mask[idx + 1] && !labels[idx + 1]) {
                    labels[idx + 1] = numLabels;
                    queue[tail++] = idx + 1;
                }
                if (y > 0 && mask[idx - width] && !labels[idx - width]) {
                    labels[idx - width] = numLabels;
                    queue[tail++] = idx - width;
                }
                if (y + 1 < height && mask[idx + width] && !labels[idx + width]) {
                    labels[idx + width] = numLabels;
                    queue[tail++] = idx + width;
                }
            }

            blobs.push({ label: numLabels, minX, maxX, minY, maxY, size });
        }
    }

    if (blobs.length === 0) {
        return [];
    }

    let maxSize = 0;
    for (const b of blobs) {
        if (b.size > maxSize) maxSize = b.size;
    }
    const kept = blobs.filter((b) => b.size >= 25 && b.size >= 0.05 * maxSize);
    if (kept.length === 0) {
        return [];
    }

    // Check if two disconnected ink blobs are part of the same digit, like a two-stroke 4 or 5.
    // I want those pieces merged without accidentally combining separate diagonal or stacked digits.
    function shouldMergeBlobs(a, b) {
        const wA = a.maxX - a.minX + 1;
        const hA = a.maxY - a.minY + 1;
        const wB = b.maxX - b.minX + 1;
        const hB = b.maxY - b.minY + 1;

        const minW = Math.min(wA, wB);
        const minH = Math.min(hA, hB);
        const maxH = Math.max(hA, hB);

        const horizOverlap = Math.min(a.maxX, b.maxX) - Math.max(a.minX, b.minX) + 1;
        const vertOverlap = Math.min(a.maxY, b.maxY) - Math.max(a.minY, b.minY) + 1;
        const vertGap = vertOverlap < 0 ? -vertOverlap : 0;

        // Merge blobs that strongly overlap in both X and Y, like a crossed 7 or two-stroke 4.
        if (horizOverlap >= 0.35 * minW && vertOverlap >= 0.35 * minH) {
            return true;
        }

        // Also merge a smaller secondary stroke, like the top bar of a 5, if it sits right above or inside a larger digit.
        const small = a.size <= b.size ? a : b;
        const big = a.size <= b.size ? b : a;
        const smallW = small.maxX - small.minX + 1;
        const smallH = small.maxY - small.minY + 1;
        const bigH = big.maxY - big.minY + 1;

        const isSecondaryStroke = small.size < 0.35 * big.size || smallH < 0.38 * bigH;
        if (isSecondaryStroke) {
            const smallCx = (small.minX + small.maxX) * 0.5;
            const insideBigX = smallCx >= big.minX - 6 && smallCx <= big.maxX + 6;
            const goodXOverlap = horizOverlap >= 0.35 * smallW || insideBigX;
            const closeY = vertGap <= Math.max(14, 0.32 * maxH);
            if (goodXOverlap && closeY) {
                return true;
            }
        }

        return false;
    }

    // Use union-find to cluster strokes into digits in 2D without merging separate neighboring digits.
    const parent = kept.map((_, idx) => idx);
    function findRoot(i) {
        while (parent[i] !== i) {
            parent[i] = parent[parent[i]];
            i = parent[i];
        }
        return i;
    }
    for (let i = 0; i < kept.length; i++) {
        for (let j = i + 1; j < kept.length; j++) {
            if (shouldMergeBlobs(kept[i], kept[j])) {
                const ri = findRoot(i);
                const rj = findRoot(j);
                if (ri !== rj) parent[rj] = ri;
            }
        }
    }

    const groupMap = new Map();
    for (let i = 0; i < kept.length; i++) {
        const root = findRoot(i);
        const b = kept[i];
        let g = groupMap.get(root);
        if (!g) {
            g = {
                minX: b.minX,
                maxX: b.maxX,
                minY: b.minY,
                maxY: b.maxY,
                labels: new Set([b.label]),
            };
            groupMap.set(root, g);
        } else {
            g.minX = Math.min(g.minX, b.minX);
            g.maxX = Math.max(g.maxX, b.maxX);
            g.minY = Math.min(g.minY, b.minY);
            g.maxY = Math.max(g.maxY, b.maxY);
            g.labels.add(b.label);
        }
    }

    const merged = Array.from(groupMap.values());

    // Sort digits left to right by center X, falling back to top to bottom if two are stacked vertically.
    merged.sort((a, b) => {
        const cxA = (a.minX + a.maxX) * 0.5;
        const cxB = (b.minX + b.maxX) * 0.5;
        const minW = Math.min(a.maxX - a.minX + 1, b.maxX - b.minX + 1);
        if (Math.abs(cxA - cxB) < 0.4 * minW) {
            return (a.minY + a.maxY) * 0.5 - (b.minY + b.maxY) * 0.5;
        }
        return cxA - cxB;
    });

    return merged.map((box) =>
        boxTo28x28(gray, width, box.minX, box.minY, box.maxX, box.maxY, labels, (lbl) => box.labels.has(lbl))
    );
}


// Small formatting, color, and canvas drawing helpers.

function fmtInt(v) {
    return v == null ? "-" : Math.round(v).toLocaleString("en-US");
}

function fmtPct(v) {
    return v == null ? "-" : `${(v * 100).toFixed(2)}%`;
}

function fmtTime(v) {
    if (v == null) return "-";
    const total = Math.floor(v);
    const h = Math.floor(total / 3600);
    const m = Math.floor((total % 3600) / 60);
    const s = total % 60;
    if (h) return `${h}h ${m}m ${s}s`;
    if (m) return `${m}m ${s}s`;
    return `${s}s`;
}

// Linearly interpolate between two hex colors where t = 0 returns c1 and t = 1 returns c2.
function lerpHex(c1, c2, t) {
    const k = Math.max(0, Math.min(1, t));
    const r1 = parseInt(c1.slice(1, 3), 16);
    const g1 = parseInt(c1.slice(3, 5), 16);
    const b1 = parseInt(c1.slice(5, 7), 16);
    const r2 = parseInt(c2.slice(1, 3), 16);
    const g2 = parseInt(c2.slice(3, 5), 16);
    const b2 = parseInt(c2.slice(5, 7), 16);
    const r = Math.round(r1 + (r2 - r1) * k);
    const g = Math.round(g1 + (g2 - g1) * k);
    const b = Math.round(b1 + (b2 - b1) * k);
    return `rgb(${r},${g},${b})`;
}

// Downsample a 28x28 array into a 4x4 grid by averaging each 7x7 block.
function average4x4(arr784) {
    const grid16 = new Float32Array(16);
    for (let pr = 0; pr < 4; pr++) {
        for (let pc = 0; pc < 4; pc++) {
            let sum = 0;
            for (let r = 0; r < 7; r++) {
                const rowStart = (pr * 7 + r) * 28 + pc * 7;
                for (let c = 0; c < 7; c++) {
                    sum += arr784[rowStart + c];
                }
            }
            grid16[pr * 4 + pc] = sum / 49;
        }
    }
    return grid16;
}

// Render a normalized 28x28 float array onto a 28x28 preview canvas.
function renderPreviewTo(ctx, x) {
    const img = ctx.createImageData(28, 28);
    const d = img.data;
    for (let i = 0; i < 784; i++) {
        const v = Math.round(x[i] * 255);
        const p = i * 4;
        d[p] = v;
        d[p + 1] = v;
        d[p + 2] = v;
        d[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
}

// Draw a cubic Bezier connector between two nodes on a network canvas.
function drawCurvedEdge(ctx, x0, y0, x1, y1, color, width) {
    const midX = (x0 + x1) * 0.5;
    ctx.beginPath();
    ctx.moveTo(x0, y0);
    ctx.bezierCurveTo(midX, y0, midX, y1, x1, y1);
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.stroke();
}


// Shared spotlight tour overlay I use on single.html and multi.html.

function initSpotlightGuide(steps) {
    const overlay = document.getElementById("guideOverlay");
    const spotlight = document.getElementById("guideSpotlight");
    const maskClear = document.getElementById("guideMaskClear");
    const maskHalo = document.getElementById("guideMaskHalo");
    const blurNode = document.getElementById("guideBlurNode");
    const card = document.getElementById("guideCard");
    const titleEl = document.getElementById("guideTitle");
    const textEl = document.getElementById("guideText");
    const nextBtn = document.getElementById("guideNextBtn");
    if (!Array.isArray(steps) || steps.length === 0) return;
    if (!overlay || !spotlight || !card || !titleEl || !textEl || !nextBtn) return;

    // Build a straight SVG line connecting the guide card to the highlighted element.
    const svgNs = "http://www.w3.org/2000/svg";
    let connSvg = overlay.querySelector(".guide-connector-svg");
    if (!connSvg) {
        connSvg = document.createElementNS(svgNs, "svg");
        connSvg.setAttribute("class", "guide-connector-svg");
        connSvg.innerHTML = `<line class="guide-connector-line" x1="0" y1="0" x2="0" y2="0" />`;
        overlay.insertBefore(connSvg, card);
    }
    const connLine = connSvg.querySelector(".guide-connector-line");

    let stepIndex = 0;
    let isFinishing = false;

    // Merge bounding boxes when a guide callout highlights multiple DOM elements at once.
    function getCombinedRect(ids) {
        const rects = ids
            .map((id) => document.getElementById(id))
            .filter(Boolean)
            .map((el) => el.getBoundingClientRect());
        if (rects.length === 0) return null;

        const left = Math.min(...rects.map((r) => r.left));
        const top = Math.min(...rects.map((r) => r.top));
        const right = Math.max(...rects.map((r) => r.right));
        const bottom = Math.max(...rects.map((r) => r.bottom));
        return { left, top, right, bottom, width: right - left, height: bottom - top };
    }

    function positionStep() {
        const step = steps[stepIndex];
        const rect = getCombinedRect(step.targetIds);
        if (!rect) {
            finishGuide();
            return;
        }

        const pad = 4;
        const boxLeft = rect.left - pad;
        const boxTop = rect.top - pad;
        const boxWidth = rect.width + pad * 2;
        const boxHeight = rect.height + pad * 2;

        spotlight.style.left = `${boxLeft}px`;
        spotlight.style.top = `${boxTop}px`;
        spotlight.style.width = `${boxWidth}px`;
        spotlight.style.height = `${boxHeight}px`;

        // Size the SVG mask and blur halo around the highlighted box so the rest of the page stays dimmed.
        if (maskClear && maskHalo && blurNode) {
            maskClear.setAttribute("x", String(boxLeft));
            maskClear.setAttribute("y", String(boxTop));
            maskClear.setAttribute("width", String(boxWidth));
            maskClear.setAttribute("height", String(boxHeight));

            const haloPad = Math.max(24, Math.min(72, rect.width * 0.12));
            const blurStd = Math.max(24, Math.min(72, rect.width * 0.16));
            blurNode.setAttribute("stdDeviation", blurStd.toFixed(1));
            maskHalo.setAttribute("x", String(boxLeft - haloPad));
            maskHalo.setAttribute("y", String(boxTop - haloPad));
            maskHalo.setAttribute("width", String(boxWidth + haloPad * 2));
            maskHalo.setAttribute("height", String(boxHeight + haloPad * 2));
        }

        titleEl.textContent = step.title;
        textEl.textContent = step.text;
        const isLast = stepIndex === steps.length - 1;
        nextBtn.innerHTML = isLast
            ? "Press <kbd>Enter</kbd> to finish"
            : "Press <kbd>Enter</kbd> to continue";

        const cardRect = card.getBoundingClientRect();
        const margin = 28;
        const spaceRight = window.innerWidth - rect.right;
        const spaceLeft = rect.left;
        const spaceBottom = window.innerHeight - rect.bottom;

        card.classList.remove("arrow-right", "arrow-top", "arrow-bottom");

        let cardLeft = 0;
        let cardTop = 0;
        let placement = "right";

        if (spaceRight >= cardRect.width + margin + 12) {
            placement = "right";
            cardLeft = rect.right + margin;
            const centeredTop = rect.top + rect.height / 2 - cardRect.height / 2;
            cardTop = Math.max(16, Math.min(window.innerHeight - cardRect.height - 16, centeredTop));
        } else if (spaceLeft >= cardRect.width + margin + 12) {
            placement = "left";
            card.classList.add("arrow-right");
            cardLeft = rect.left - cardRect.width - margin;
            const centeredTop = rect.top + rect.height / 2 - cardRect.height / 2;
            cardTop = Math.max(16, Math.min(window.innerHeight - cardRect.height - 16, centeredTop));
        } else if (spaceBottom >= cardRect.height + margin + 12) {
            placement = "bottom";
            card.classList.add("arrow-top");
            const centeredLeft = rect.left + rect.width / 2 - cardRect.width / 2;
            cardLeft = Math.max(16, Math.min(window.innerWidth - cardRect.width - 16, centeredLeft));
            cardTop = rect.bottom + margin;
        } else {
            placement = "top";
            card.classList.add("arrow-bottom");
            const centeredLeft = rect.left + rect.width / 2 - cardRect.width / 2;
            cardLeft = Math.max(16, Math.min(window.innerWidth - cardRect.width - 16, centeredLeft));
            cardTop = Math.max(16, rect.top - cardRect.height - margin);
        }

        card.style.left = `${cardLeft}px`;
        card.style.top = `${cardTop}px`;

        // Draw a straight horizontal or vertical line from the card edge to the center of the element's edge.
        const boxMidX = rect.left + rect.width / 2;
        const boxMidY = rect.top + rect.height / 2;
        const cardRight = cardLeft + cardRect.width;
        const cardBottom = cardTop + cardRect.height;
        const gap = 3;

        let x1 = 0, y1 = 0, x2 = 0, y2 = 0;
        if (placement === "right") {
            const y = Math.max(cardTop + 6, Math.min(cardBottom - 6, boxMidY));
            x1 = cardLeft;
            y1 = y;
            x2 = rect.right + gap;
            y2 = y;
        } else if (placement === "left") {
            const y = Math.max(cardTop + 6, Math.min(cardBottom - 6, boxMidY));
            x1 = cardRight;
            y1 = y;
            x2 = rect.left - gap;
            y2 = y;
        } else if (placement === "bottom") {
            const x = Math.max(cardLeft + 6, Math.min(cardRight - 6, boxMidX));
            x1 = x;
            y1 = cardTop;
            x2 = x;
            y2 = rect.bottom + gap;
        } else {
            const x = Math.max(cardLeft + 6, Math.min(cardRight - 6, boxMidX));
            x1 = x;
            y1 = cardBottom;
            x2 = x;
            y2 = rect.top - gap;
        }

        if (connLine) {
            connLine.setAttribute("x1", String(x1));
            connLine.setAttribute("y1", String(y1));
            connLine.setAttribute("x2", String(x2));
            connLine.setAttribute("y2", String(y2));
        }
    }

    function showCurrentStep() {
        const firstTarget = document.getElementById(steps[stepIndex].targetIds[0]);
        if (firstTarget && !document.documentElement.classList.contains("app-fit-viewport")) {
            firstTarget.scrollIntoView({ behavior: "instant", block: "nearest" });
        }
        requestAnimationFrame(positionStep);
    }

    function advanceGuide() {
        stepIndex++;
        if (stepIndex >= steps.length) {
            finishGuide();
        } else {
            showCurrentStep();
        }
    }

    function onKeyDown(e) {
        if (e.key === "Enter") {
            e.preventDefault();
            advanceGuide();
        }
    }

    function finishGuide() {
        if (isFinishing) return;
        isFinishing = true;

        document.removeEventListener("keydown", onKeyDown);
        window.removeEventListener("resize", positionStep);
        window.removeEventListener("scroll", positionStep);
        overlay.classList.add("is-fading");

        setTimeout(() => {
            overlay.classList.add("hidden");
        }, 560);
    }

    overlay.classList.add("is-initializing");
    overlay.classList.remove("hidden");
    const firstTarget = document.getElementById(steps[0].targetIds[0]);
    if (firstTarget && !document.documentElement.classList.contains("app-fit-viewport")) {
        firstTarget.scrollIntoView({ behavior: "instant", block: "nearest" });
    }
    positionStep();
    // Force a reflow before turning transitions back on so the first callout appears in place instead of sliding in from (0, 0).
    void card.offsetWidth;
    overlay.classList.remove("is-initializing");

    document.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", positionStep);
    window.addEventListener("scroll", positionStep);
    nextBtn.addEventListener("click", () => {
        advanceGuide();
        nextBtn.blur();
    });
}


// Auto-scale the .app container so single.html and multi.html fit on desktop screens without scrolling.

function setupViewportFit(options) {
    const opts = options || {};
    const appEl = document.querySelector(".app");
    if (!appEl) return () => 1;

    const minDesktopWidth = opts.minDesktopWidth || 900;
    const pad = typeof opts.pad === "number" ? opts.pad : 16;

    function fit() {
        const vw = window.innerWidth;
        const vh = window.innerHeight;

        if (vw < minDesktopWidth) {
            document.documentElement.classList.remove("app-fit-viewport");
            appEl.style.width = "";
            appEl.style.position = "";
            appEl.style.left = "";
            appEl.style.top = "";
            appEl.style.margin = "";
            appEl.style.transform = "";
            appEl.style.transformOrigin = "";
            if (typeof opts.onAfterFit === "function") opts.onAfterFit(1);
            return 1;
        }

        const designWidth = typeof opts.getDesignWidth === "function"
            ? opts.getDesignWidth(appEl)
            : (appEl.classList.contains("cnn-expanded") ? 1520 : 1140);

        document.documentElement.classList.add("app-fit-viewport");
        if (window.scrollX !== 0 || window.scrollY !== 0) {
            window.scrollTo(0, 0);
        }

        appEl.style.transform = "none";
        appEl.style.position = "relative";
        appEl.style.left = "0";
        appEl.style.top = "0";
        appEl.style.margin = "0";
        appEl.style.width = designWidth + "px";

        const contentH = appEl.scrollHeight;
        const availW = Math.max(320, vw - pad * 2);
        const availH = Math.max(240, vh - pad * 2);
        const scale = Math.min(1, availW / designWidth, availH / contentH);

        const scaledW = designWidth * scale;
        const scaledH = contentH * scale;
        const left = Math.max(pad, Math.round((vw - scaledW) / 2));
        const top = scale < 1
            ? Math.max(pad, Math.round((vh - scaledH) / 2))
            : pad;

        appEl.style.left = left + "px";
        appEl.style.top = top + "px";
        appEl.style.transformOrigin = "top left";
        appEl.style.transform = scale < 1 ? `scale(${scale})` : "none";

        if (typeof opts.onAfterFit === "function") opts.onAfterFit(scale);
        return scale;
    }

    window.addEventListener("resize", fit);
    if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(fit);
    }

    return fit;
}
