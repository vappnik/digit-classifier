/* multi.js - Wide drawing pad, digit segmentation, and per-digit mini network graphs I built for multi.html using models_data.js and common.js. */


// Canvas constants, DOM references, and drawing state.

const MULTI_W = 760;
const MULTI_H = 240;
const MULTI_BRUSH_RADIUS = 9;

const multiCanvas = document.getElementById("multiCanvas");
const multiCtx = multiCanvas.getContext("2d", { willReadFrequently: true });
const multiClearBtn = document.getElementById("multiClearBtn");
const multiResultEl = document.getElementById("multiResult");
const multiSubtextEl = document.getElementById("multiSubtext");
const multiDigitsRow = document.getElementById("multiDigitsRow");

const state = {
    models: Array.isArray(window.MNIST_MODELS) ? window.MNIST_MODELS : [],
    model: null,
    drawing: false,
    erasing: false,
    lastPos: null,
    timer: null,
};


// Wide canvas drawing, erasing, and pointer event handlers.

function clearMultiCanvas() {
    multiCtx.fillStyle = "#000000";
    multiCtx.fillRect(0, 0, MULTI_W, MULTI_H);
}

function getMultiCoords(e) {
    const rect = multiCanvas.getBoundingClientRect();
    return {
        x: ((e.clientX - rect.left) / rect.width) * MULTI_W,
        y: ((e.clientY - rect.top) / rect.height) * MULTI_H,
    };
}

function paintMultiStroke(pos, erasing) {
    const color = erasing ? "#000000" : "#ffffff";
    multiCtx.strokeStyle = color;
    multiCtx.fillStyle = color;
    multiCtx.lineWidth = MULTI_BRUSH_RADIUS * 2;
    multiCtx.lineCap = "round";
    multiCtx.lineJoin = "round";

    if (state.lastPos) {
        multiCtx.beginPath();
        multiCtx.moveTo(state.lastPos.x, state.lastPos.y);
        multiCtx.lineTo(pos.x, pos.y);
        multiCtx.stroke();
    }

    multiCtx.beginPath();
    multiCtx.arc(pos.x, pos.y, MULTI_BRUSH_RADIUS, 0, Math.PI * 2);
    multiCtx.fill();

    state.lastPos = pos;
    if (state.timer === null) {
        state.timer = setTimeout(() => {
            state.timer = null;
            runMultiPredict();
        }, 45);
    }
}

multiCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

multiCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.button !== 2) return;
    e.preventDefault();
    multiCanvas.setPointerCapture(e.pointerId);
    state.drawing = true;
    state.erasing = e.button === 2;
    state.lastPos = null;
    paintMultiStroke(getMultiCoords(e), state.erasing);
});

multiCanvas.addEventListener("pointermove", (e) => {
    if (!state.drawing) return;
    e.preventDefault();
    paintMultiStroke(getMultiCoords(e), state.erasing);
});

function finishMultiStroke() {
    if (!state.drawing) return;
    state.drawing = false;
    state.lastPos = null;
    if (state.timer !== null) {
        clearTimeout(state.timer);
        state.timer = null;
    }
    runMultiPredict();
}

multiCanvas.addEventListener("pointerup", finishMultiStroke);
multiCanvas.addEventListener("pointercancel", finishMultiStroke);

multiClearBtn.addEventListener("click", () => {
    if (state.timer !== null) {
        clearTimeout(state.timer);
        state.timer = null;
    }
    clearMultiCanvas();
    state.lastPos = null;
    runMultiPredict();
});


// Mini network graph renderers for each separated digit card.

function renderMiniCnnNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit) {
    const F = model.numFilters;
    const poolSide = (28 - model.filterSize + 1) >> 1;
    const topY = 32;
    const botY = h - 12;
    const spanY = Math.max(120, botY - topY);

    const imgSize = 62;
    const imgLeft = 14;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const mapGap = 4;
    const mapSize = Math.min(28, Math.max(20, Math.floor((spanY - (F - 1) * mapGap) / F)));
    const totalMapsH = F * mapSize + (F - 1) * mapGap;
    const mapsTop = topY + (spanY - totalMapsH) / 2;
    const mapCx = Math.round(w * 0.54);
    const mapLeft = mapCx - mapSize / 2;
    const mapRight = mapLeft + mapSize;

    const outX = w - 28;
    const outR = 11;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 9px 'Electrolize', 'Roboto', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("IMAGE", inCenterX, 14);
    ctx.fillText(`FILTERS (${F})`, mapCx, 14);
    ctx.fillText("GUESS", outX, 14);

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 10 + (d * (spanY - 20)) / 9, r: outR });
    }

    const energies = fwdRes.a1;
    let maxEnergy = 1e-6;
    for (let f = 0; f < F; f++) {
        if (energies[f] > maxEnergy) maxEnergy = energies[f];
    }

    const votes = fwdRes.filterVotes[bestDigit];
    let maxAbsVote = 1e-6;
    for (let f = 0; f < F; f++) {
        if (Math.abs(votes[f]) > maxAbsVote) maxAbsVote = Math.abs(votes[f]);
    }

    for (let f = 0; f < F; f++) {
        const cy = mapsTop + f * (mapSize + mapGap) + mapSize / 2;
        const se = Math.min(1, energies[f] / maxEnergy);
        drawCurvedEdge(ctx, inRightX, inMidY, mapLeft, cy, lerpHex("#1c4a4c", "#5eead4", se), 0.8 + se * 0.9);

        const v = votes[f];
        const sv = Math.abs(v) / maxAbsVote;
        if (sv >= 0.05) {
            const color = v >= 0 ? lerpHex("#1f5a5c", "#ffffff", sv) : lerpHex("#452125", "#f27c72", sv);
            drawCurvedEdge(ctx, mapRight, cy, outNodes[bestDigit].x - outR, outNodes[bestDigit].y, color, 0.9 + sv * 1.4);
        }
    }

    ctx.fillStyle = "#000000";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    const pxSize = imgSize / 28;
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const v = x[r * 28 + c];
            if (v <= 0.02) continue;
            const shade = Math.round(v * 255);
            ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
            ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
        }
    }
    ctx.strokeStyle = "#4a4a4a";
    ctx.lineWidth = 1;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    let globalMax = 1e-6;
    for (let f = 0; f < F; f++) {
        const pMap = fwdRes.pooled[f];
        for (let k = 0; k < pMap.length; k++) {
            if (pMap[k] > globalMax) globalMax = pMap[k];
        }
    }

    const cellPx = mapSize / poolSide;
    for (let f = 0; f < F; f++) {
        const y = mapsTop + f * (mapSize + mapGap);
        ctx.fillStyle = "#000000";
        ctx.fillRect(mapLeft, y, mapSize, mapSize);
        const pMap = fwdRes.pooled[f];
        for (let r = 0; r < poolSide; r++) {
            for (let c = 0; c < poolSide; c++) {
                const v = pMap[r * poolSide + c];
                if (v <= 0) continue;
                const shade = Math.min(255, Math.round((v / globalMax) * 255));
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(mapLeft + c * cellPx, y + r * cellPx, cellPx + 0.4, cellPx + 0.4);
            }
        }
        ctx.strokeStyle = energies[f] > 0.01 ? "#6a6a6a" : "#3a3a3a";
        ctx.lineWidth = 0.9;
        ctx.strokeRect(mapLeft, y, mapSize, mapSize);
    }

    ctx.font = "700 10px 'Electrolize', 'Roboto Mono', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = probs[d];
        const isWinner = d === bestDigit;

        if (isWinner) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
            ctx.strokeStyle = "#38d9c8";
            ctx.lineWidth = 1.6;
            ctx.stroke();
        }

        const fill = isWinner ? "#ffffff" : lerpHex("#101824", "#64748b", p);
        const stroke = isWinner ? "#ffffff" : lerpHex("#334559", "#cbd5e1", p);
        const txtColor = (isWinner || p > 0.45) ? "#090d12" : "#e2e8f0";

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }
}

function vitMiniHeatColor(t) {
    const c = Math.max(0, Math.min(1, t));
    if (c < 0.5) return lerpHex("#0b1220", "#8b5cf6", c * 2);
    return lerpHex("#8b5cf6", "#5eead4", (c - 0.5) * 2);
}

function renderMiniVitNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit) {
    const G = model.gridSize || 4;
    const N = model.numPatches || 16;
    const topY = 32;
    const botY = h - 12;
    const spanY = Math.max(120, botY - topY);

    const imgSize = 62;
    const imgLeft = 14;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const gridSizePx = Math.min(92, Math.max(68, Math.round(w * 0.28)));
    const gridCx = Math.round(w * 0.52);
    const gridLeft = gridCx - gridSizePx / 2;
    const gridRight = gridLeft + gridSizePx;
    const gridTop = topY + (spanY - gridSizePx) / 2;
    const cellPx = gridSizePx / G;

    const outX = w - 28;
    const outR = 11;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 9px 'Electrolize', 'Roboto', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("4x4 PATCHES", inCenterX, 14);
    ctx.fillText("ATTN FOCUS", gridCx, 14);
    ctx.fillText("GUESS", outX, 14);

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 10 + (d * (spanY - 20)) / 9, r: outR });
    }

    const received = fwdRes.attnReceived;
    let maxRecv = 1e-6;
    for (let p = 0; p < N; p++) {
        if (received[p] > maxRecv) maxRecv = received[p];
    }

    const votes = fwdRes.patchVotes[bestDigit];
    let maxAbsVote = 1e-6;
    for (let p = 0; p < N; p++) {
        if (Math.abs(votes[p]) > maxAbsVote) maxAbsVote = Math.abs(votes[p]);
    }

    // Draw the connector from the input patches to the 4x4 attention grid.
    drawCurvedEdge(ctx, inRightX, inMidY, gridLeft, inMidY, "#6d50b8", 1.4);

    // Draw edges from each row of the attention grid to the winning digit node.
    for (let r = 0; r < G; r++) {
        const cy = gridTop + r * cellPx + cellPx / 2;
        let rowVote = 0;
        for (let c = 0; c < G; c++) rowVote += votes[r * G + c];
        const sv = Math.min(1, Math.abs(rowVote) / (maxAbsVote * 2));
        if (sv >= 0.05) {
            const color = rowVote >= 0 ? lerpHex("#1f5a5c", "#ffffff", sv) : lerpHex("#452125", "#f27c72", sv);
            drawCurvedEdge(ctx, gridRight, cy, outNodes[bestDigit].x - outR, outNodes[bestDigit].y, color, 0.9 + sv * 1.5);
        }
    }

    // Draw the 28x28 digit with the 4x4 patch boundaries overlaid.
    ctx.fillStyle = "#000000";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    const pxSize = imgSize / 28;
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const v = x[r * 28 + c];
            if (v <= 0.02) continue;
            const shade = Math.round(v * 255);
            ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
            ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
        }
    }
    const inPatch = imgSize / G;
    ctx.strokeStyle = "rgba(167, 139, 250, 0.35)";
    ctx.lineWidth = 0.7;
    for (let g = 1; g < G; g++) {
        ctx.beginPath();
        ctx.moveTo(imgLeft + g * inPatch, imgTop);
        ctx.lineTo(imgLeft + g * inPatch, imgTop + imgSize);
        ctx.moveTo(imgLeft, imgTop + g * inPatch);
        ctx.lineTo(imgLeft + imgSize, imgTop + g * inPatch);
        ctx.stroke();
    }
    ctx.strokeStyle = "#8b5cf6";
    ctx.lineWidth = 1;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    // Draw the 4x4 attention heatmap showing which patches the ViT focused on.
    for (let r = 0; r < G; r++) {
        for (let c = 0; c < G; c++) {
            const p = r * G + c;
            const t = received[p] / maxRecv;
            ctx.fillStyle = vitMiniHeatColor(t);
            ctx.fillRect(gridLeft + c * cellPx, gridTop + r * cellPx, cellPx, cellPx);
            ctx.strokeStyle = "rgba(255,255,255,0.12)";
            ctx.lineWidth = 0.6;
            ctx.strokeRect(gridLeft + c * cellPx, gridTop + r * cellPx, cellPx, cellPx);
        }
    }
    ctx.strokeStyle = "rgba(56, 217, 200, 0.65)";
    ctx.lineWidth = 1;
    ctx.strokeRect(gridLeft, gridTop, gridSizePx, gridSizePx);

    // Draw the 0-9 output digit circles.
    ctx.textAlign = "center";
    ctx.font = "700 10px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = probs[d];
        const isWinner = d === bestDigit;

        if (isWinner) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
            ctx.strokeStyle = "#38d9c8";
            ctx.lineWidth = 1.6;
            ctx.stroke();
        }

        const fill = isWinner ? "#ffffff" : lerpHex("#101824", "#64748b", p);
        const stroke = isWinner ? "#ffffff" : lerpHex("#334559", "#cbd5e1", p);
        const txtColor = (isWinner || p > 0.45) ? "#090d12" : "#e2e8f0";

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }
}

function rnnMiniMemColor(v) {
    const c = Math.max(-1, Math.min(1, v));
    if (c >= 0) return lerpHex("#0b1220", "#5eead4", c);
    return lerpHex("#0b1220", "#f27c72", -c);
}

function renderMiniRnnNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit) {
    const T = model.seqLen || 28;
    const H = model.hiddenSize || 48;
    const topY = 32;
    const botY = h - 12;
    const spanY = Math.max(120, botY - topY);

    const imgSize = 62;
    const imgLeft = 14;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const memW = Math.min(92, Math.max(66, Math.round(w * 0.28)));
    const memH = Math.min(spanY - 12, 224);
    const memCx = Math.round(w * 0.52);
    const memLeft = memCx - memW / 2;
    const memRight = memLeft + memW;
    const memTop = topY + (spanY - memH) / 2;

    const outX = w - 28;
    const outR = 11;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 9px 'Electrolize', 'Roboto', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("ROW SCAN", inCenterX, 14);
    ctx.fillText(`MEMORY (${H})`, memCx, 14);
    ctx.fillText("GUESS", outX, 14);

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 10 + (d * (spanY - 20)) / 9, r: outR });
    }

    drawCurvedEdge(ctx, inRightX, inMidY, memLeft, inMidY, "#d97706", 1.4);

    const deltas = fwdRes.rowDeltaVotes[bestDigit];
    let maxAbs = 1e-6;
    for (let t = 0; t < T; t++) if (Math.abs(deltas[t]) > maxAbs) maxAbs = Math.abs(deltas[t]);
    const rowH = memH / T;
    for (let t = 0; t < T; t += 2) {
        const val = deltas[t] + (t + 1 < T ? deltas[t + 1] : 0);
        const sv = Math.min(1, Math.abs(val) / (maxAbs * 1.5));
        if (sv >= 0.1) {
            const color = val >= 0 ? lerpHex("#1f5a5c", "#ffffff", sv) : lerpHex("#452125", "#f27c72", sv);
            drawCurvedEdge(ctx, memRight, memTop + (t + 1) * rowH, outNodes[bestDigit].x - outR, outNodes[bestDigit].y, color, 0.8 + sv * 1.4);
        }
    }

    // Draw the 28x28 input digit.
    ctx.fillStyle = "#000000";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    const pxSize = imgSize / 28;
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const v = x[r * 28 + c];
            if (v <= 0.02) continue;
            const shade = Math.round(v * 255);
            ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
            ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
        }
    }
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 1;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    // Draw the 28xH GRU hidden-state heatmap row by row.
    const uW = memW / H;
    for (let t = 0; t < T; t++) {
        const ht = fwdRes.hAll[t + 1];
        for (let u = 0; u < H; u++) {
            ctx.fillStyle = rnnMiniMemColor(ht[u]);
            ctx.fillRect(memLeft + u * uW, memTop + t * rowH, uW + 0.35, rowH + 0.35);
        }
    }
    ctx.strokeStyle = "rgba(245, 158, 11, 0.65)";
    ctx.lineWidth = 1;
    ctx.strokeRect(memLeft, memTop, memW, memH);

    // Draw the 0-9 output digit circles.
    ctx.textAlign = "center";
    ctx.font = "700 10px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = probs[d];
        const isWinner = d === bestDigit;

        if (isWinner) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
            ctx.strokeStyle = "#38d9c8";
            ctx.lineWidth = 1.6;
            ctx.stroke();
        }

        const fill = isWinner ? "#ffffff" : lerpHex("#101824", "#64748b", p);
        const stroke = isWinner ? "#ffffff" : lerpHex("#334559", "#cbd5e1", p);
        const txtColor = (isWinner || p > 0.45) ? "#090d12" : "#e2e8f0";

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }
}

function renderMiniNetwork(canvas, model, x, fwdRes, probs, bestDigit) {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(290, canvas.clientWidth);
    const h = Math.max(300, canvas.clientHeight);
    canvas.width = Math.round(w * dpr);
    canvas.height = Math.round(h * dpr);

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#0a1017";
    ctx.fillRect(0, 0, w, h);

    if (model.type === "vit") {
        renderMiniVitNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit);
        return;
    }

    if (model.type === "rnn") {
        renderMiniRnnNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit);
        return;
    }

    if (model.type === "cnn") {
        renderMiniCnnNetwork(ctx, w, h, model, x, fwdRes, probs, bestDigit);
        return;
    }

    const a1 = fwdRes.a1;

    const H = model.H;
    const topY = 36;
    const botY = h - 14;
    const spanY = Math.max(100, botY - topY);

    const gridCell = 15;
    const gridGap = 3;
    const gridSize = gridCell * 4 + gridGap * 3;
    const gridLeft = 14;
    const gridTop = topY + (spanY - gridSize) / 2;
    const inCenterX = gridLeft + gridSize / 2;
    const hidCx = Math.round(w * 0.54);
    const outX = w - 30;
    const outR = 11;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 9px 'Electrolize', 'Roboto', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#94a3b8";
    ctx.fillText("IMAGE", inCenterX, 14);
    ctx.fillText(`DETECTORS (${H})`, hidCx, 14);
    ctx.fillText("GUESS", outX, 14);

    const inNodes = [];
    for (let pr = 0; pr < 4; pr++) {
        for (let pc = 0; pc < 4; pc++) {
            const nx = gridLeft + pc * (gridCell + gridGap);
            const ny = gridTop + pr * (gridCell + gridGap);
            inNodes.push({ x: nx, y: ny, cy: ny + gridCell / 2, rx: nx + gridCell, size: gridCell });
        }
    }

    const hidNodes = [];
    if (H <= 32) {
        const step = H > 1 ? spanY / (H - 1) : 0;
        const r = Math.min(7, Math.max(3.2, spanY / (H * 3.2)));
        for (let j = 0; j < H; j++) {
            const ny = H === 1 ? topY + spanY / 2 : topY + j * step;
            hidNodes.push({ x: hidCx, y: ny, r });
        }
    } else {
        const rows = Math.ceil(H / 2);
        const colGap = 16;
        const step = spanY / Math.max(1, rows - 1);
        const r = Math.min(3.2, Math.max(1.9, spanY / (rows * 2.8)));
        for (let j = 0; j < H; j++) {
            const col = Math.floor(j / rows);
            const row = j % rows;
            hidNodes.push({ x: hidCx - colGap / 2 + col * colGap, y: topY + row * step, r });
        }
    }

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 10 + (d * (spanY - 20)) / 9, r: outR });
    }

    const patches = average4x4(x);
    const contribs = [];
    for (let j = 0; j < H; j++) {
        if (a1[j] <= 0) continue;
        contribs.push({ j, val: model.w2[bestDigit][j] * a1[j] });
    }

    const posEdges = contribs.filter((e) => e.val > 0).sort((a, b) => b.val - a.val).slice(0, 14);
    const negEdges = contribs.filter((e) => e.val < 0).sort((a, b) => a.val - b.val).slice(0, 6);

    const inEdges = [];
    for (const edge of posEdges.slice(0, 8)) {
        const wPatch = average4x4(model.w1[edge.j]);
        const scores = [];
        for (let p = 0; p < 16; p++) {
            if (patches[p] <= 0.02) continue;
            const val = wPatch[p] * patches[p];
            if (val > 0) scores.push({ p, j: edge.j, val });
        }
        scores.sort((a, b) => b.val - a.val);
        inEdges.push(...scores.slice(0, 2));
    }

    if (inEdges.length > 0) {
        const maxIn = Math.max(...inEdges.map((e) => e.val));
        inEdges.sort((a, b) => a.val - b.val);
        for (const e of inEdges) {
            const s = e.val / maxIn;
            drawCurvedEdge(ctx, inNodes[e.p].rx, inNodes[e.p].cy, hidNodes[e.j].x, hidNodes[e.j].y, lerpHex("#1c4a4c", "#5eead4", s), 0.8 + s * 0.9);
        }
    }

    if (negEdges.length > 0) {
        const maxNeg = Math.max(...negEdges.map((e) => -e.val));
        for (let i = negEdges.length - 1; i >= 0; i--) {
            const e = negEdges[i];
            const s = -e.val / maxNeg;
            drawCurvedEdge(ctx, hidNodes[e.j].x, hidNodes[e.j].y, outNodes[bestDigit].x - outR, outNodes[bestDigit].y, lerpHex("#452125", "#f27c72", s), 0.8 + s * 0.8);
        }
    }

    if (posEdges.length > 0) {
        const maxPos = posEdges[0].val;
        for (let i = posEdges.length - 1; i >= 0; i--) {
            const e = posEdges[i];
            const s = e.val / maxPos;
            drawCurvedEdge(ctx, hidNodes[e.j].x, hidNodes[e.j].y, outNodes[bestDigit].x - outR, outNodes[bestDigit].y, lerpHex("#1f5a5c", "#ffffff", s), 0.9 + s * 1.4);
        }
    }

    let pMax = 0;
    for (let i = 0; i < 16; i++) {
        if (patches[i] > pMax) pMax = patches[i];
    }
    if (pMax === 0) pMax = 1;

    ctx.strokeStyle = "#263344";
    ctx.lineWidth = 1;
    ctx.strokeRect(gridLeft - 3, gridTop - 3, gridSize + 6, gridSize + 6);

    for (let i = 0; i < 16; i++) {
        const n = inNodes[i];
        const val = patches[i] / pMax;
        ctx.fillStyle = lerpHex("#111924", "#ffffff", val);
        ctx.strokeStyle = lerpHex("#2c3c4f", "#ffffff", val);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.size, n.size, 2);
        ctx.fill();
        ctx.stroke();
    }

    let a1Max = 0;
    for (let j = 0; j < H; j++) {
        if (a1[j] > a1Max) a1Max = a1[j];
    }
    if (a1Max === 0) a1Max = 1;

    for (let j = 0; j < H; j++) {
        const n = hidNodes[j];
        let fill = "#111a24";
        let stroke = "#2a394b";
        if (a1[j] > 0) {
            const t = a1[j] / a1Max;
            fill = t < 0.65
                ? lerpHex("#1e5b5c", "#38d9c8", t / 0.65)
                : lerpHex("#38d9c8", "#ffffff", (t - 0.65) / 0.35);
            stroke = fill;
        }
        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 0.8;
        ctx.stroke();
    }

    ctx.font = "700 10px 'Electrolize', 'Roboto Mono', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = probs[d];
        const isWinner = d === bestDigit;

        if (isWinner) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 3, 0, Math.PI * 2);
            ctx.strokeStyle = "#38d9c8";
            ctx.lineWidth = 1.6;
            ctx.stroke();
        }

        const fill = isWinner ? "#ffffff" : lerpHex("#101824", "#64748b", p);
        const stroke = isWinner ? "#ffffff" : lerpHex("#334559", "#cbd5e1", p);
        const txtColor = (isWinner || p > 0.45) ? "#090d12" : "#e2e8f0";

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1.2;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }
}


// Split the wide drawing into separate digits, classify each one, and build its result card.

function runMultiPredict() {
    if (!state.model) return;

    const digits = segmentDigits(multiCtx, MULTI_W, MULTI_H);
    multiDigitsRow.innerHTML = "";

    if (digits.length === 0) {
        multiResultEl.textContent = "-";
        multiSubtextEl.textContent = `draw a number above (${state.model.name})`;
        multiDigitsRow.innerHTML = `<div class="multi-empty">Draw a number above to see each digit's live neural network graph here.</div>`;
        return;
    }

    let fullNumber = "";
    let confSum = 0;
    const graphsToDraw = [];

    digits.forEach((x, idx) => {
        const fwdRes = forwardProp(state.model, x);
        const { a1, a2 } = fwdRes;
        let best = 0;
        for (let d = 1; d < 10; d++) {
            if (a2[d] > a2[best]) best = d;
        }

        const confPct = a2[best] * 100;
        const activeThresh = state.model.type === "vit"
            ? (1 / state.model.H)
            : (state.model.type === "rnn" ? 0.35 : (state.model.type === "cnn" ? 0.005 : 0));
        const activeCount = a1.reduce((acc, v) => acc + (v > activeThresh ? 1 : 0), 0);
        const activeLabel = state.model.type === "vit"
            ? `${activeCount} / ${state.model.H} focus`
            : (state.model.type === "rnn"
                ? `${activeCount} / ${state.model.H} rows`
                : (state.model.type === "cnn"
                    ? `${activeCount} / ${state.model.H} filters`
                    : `${activeCount} / ${state.model.H} active`));
        fullNumber += String(best);
        confSum += confPct;

        const card = document.createElement("div");
        card.className = "multi-digit-card";

        const header = document.createElement("div");
        header.className = "multi-card-header";

        const left = document.createElement("div");
        left.className = "multi-card-left";

        const previewCv = document.createElement("canvas");
        previewCv.className = "multi-preview-cv";
        previewCv.width = 28;
        previewCv.height = 28;
        renderPreviewTo(previewCv.getContext("2d"), x);

        const titleWrap = document.createElement("div");
        titleWrap.innerHTML = `
            <div class="multi-card-title">DIGIT #${idx + 1}</div>
            <div class="multi-digit-guess">${best}</div>
        `;

        left.appendChild(previewCv);
        left.appendChild(titleWrap);

        const right = document.createElement("div");
        right.className = "multi-card-right";
        right.innerHTML = `
            <div class="multi-digit-conf">${confPct.toFixed(1)}%</div>
            <div class="multi-digit-active">${activeLabel}</div>
        `;

        header.appendChild(left);
        header.appendChild(right);

        const netCv = document.createElement("canvas");
        netCv.className = "multi-net-cv";

        card.appendChild(header);
        card.appendChild(netCv);
        multiDigitsRow.appendChild(card);

        graphsToDraw.push({ canvas: netCv, x, fwdRes, a2, best });
    });

    for (const g of graphsToDraw) {
        renderMiniNetwork(g.canvas, state.model, g.x, g.fwdRes, g.a2, g.best);
    }

    const avgConf = confSum / digits.length;
    const noun = digits.length === 1 ? "digit" : "digits";
    multiResultEl.textContent = fullNumber;
    multiSubtextEl.textContent = `${digits.length} ${noun} detected, avg ${avgConf.toFixed(1)}% (${state.model.name})`;
}

const fitMultiViewport = setupViewportFit({
    getDesignWidth() {
        return 1140;
    },
    onAfterFit() {
        if (state.model) {
            runMultiPredict();
        }
    },
});


// Initialize the canvas, load the saved model, and start the spotlight guide.

function initMultiPage() {
    clearMultiCanvas();

    if (state.models.length === 0) {
        multiSubtextEl.textContent = "No models found - run python web/export_models.py";
        fitMultiViewport();
        document.documentElement.classList.remove("page-loading");
        return;
    }

    const idx = getSavedModelIndex(state.models.length);
    state.model = cloneModel(state.models[idx]);
    fitMultiViewport();
    initSpotlightGuide(MULTI_GUIDE_STEPS);
    document.documentElement.classList.remove("page-loading");
}


// Callout definitions for the multi.html spotlight guide.

const MULTI_GUIDE_STEPS = [
    {
        targetIds: ["multiCanvasFrame"],
        title: "Draw a Multi-Digit Number",
        text: "Left-click and drag to write a number like 123 with a small space between digits. Right-click to erase."
    },
    {
        targetIds: ["multiClearBtn"],
        title: "Clear the Canvas",
        text: "Click Clear anytime to wipe the canvas and write a new number."
    },
    {
        targetIds: ["multiResultPanel"],
        title: "Predicted Number",
        text: "Each digit you write is separated from left to right and combined here into the full predicted number."
    },
    {
        targetIds: ["multiDigitsPanel"],
        title: "Detected Digits & Neural Networks",
        text: "Every separated digit appears here with its own 28x28 input preview and live neural network graph."
    }
];

initMultiPage();
