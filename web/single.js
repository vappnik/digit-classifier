/* single.js - Drawing canvas, live predictions, history, model comparison, and network visualizers for single.html. I keep all single-digit sandbox logic here. */


// Page elements and shared state I reuse across the sandbox.

const STORAGE_KEY = "mnist_custom_digits_v1";
const HISTORY_STORAGE_KEY = "mnist_draw_history_v1";
const HISTORY_MAX_ITEMS = 40;

const appContainer = document.querySelector(".app");
const mainHeader = document.getElementById("mainHeader");
const mainView = document.getElementById("mainView");
const drawCanvas = document.getElementById("drawCanvas");
const drawCtx = drawCanvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.getElementById("previewCanvas");
const previewCtx = previewCanvas.getContext("2d");

const clearBtn = document.getElementById("clearBtn");
const resultDigitEl = document.getElementById("resultDigit");
const confTextEl = document.getElementById("confText");
const wrongBtn = document.getElementById("wrongBtn");
const correctPopup = document.getElementById("correctPopup");
const digitGrid = document.getElementById("digitGrid");

const barsContainer = document.getElementById("barsContainer");
const modelDropdownWrap = document.getElementById("modelDropdownWrap");
const modelSelectorBtn = document.getElementById("modelSelectorBtn");
const modelLabelEl = document.getElementById("modelLabel");
const modelMenu = document.getElementById("modelMenu");

const statSizeLabel = document.getElementById("statSizeLabel");
const statNeurons = document.getElementById("statNeurons");
const statImages = document.getElementById("statImages");
const statIters = document.getElementById("statIters");
const statAcc = document.getElementById("statAcc");
const statTime = document.getElementById("statTime");

const netCanvas = document.getElementById("netCanvas");
const netCtx = netCanvas.getContext("2d");
const netStatusEl = document.getElementById("netStatus");
const rnnReplayBtn = document.getElementById("rnnReplayBtn");
const netSummaryEl = document.getElementById("netSummary");
const neuronTooltip = document.getElementById("neuronTooltip");
const weightTemplateCanvas = document.getElementById("weightTemplateCanvas");
const weightTemplateCtx = weightTemplateCanvas.getContext("2d");
const tooltipTitle = document.getElementById("tooltipTitle");
const tooltipSub = document.getElementById("tooltipSub");
const tooltipVotes = document.getElementById("tooltipVotes");

// Modal elements for zooming into CNN, ViT, and RNN feature maps.
const cnnMapModal = document.getElementById("cnnMapModal");
const cnnModalTitle = document.getElementById("cnnModalTitle");
const cnnModalSub = document.getElementById("cnnModalSub");
const cnnModalClose = document.getElementById("cnnModalClose");
const cnnModalCanvas = document.getElementById("cnnModalCanvas");
const cnnModalCtx = cnnModalCanvas ? cnnModalCanvas.getContext("2d") : null;

// Elements for the drawing history modal on this page.
const openHistoryBtn = document.getElementById("openHistoryBtn");
const historyCountEl = document.getElementById("historyCount");
const historyModal = document.getElementById("historyModal");
const historyModalSub = document.getElementById("historyModalSub");
const historyModalClose = document.getElementById("historyModalClose");
const clearHistoryBtn = document.getElementById("clearHistoryBtn");
const historyListEl = document.getElementById("historyList");

// Elements for the side-by-side model comparison mode.
const openCompareBtn = document.getElementById("openCompareBtn");
const compareView = document.getElementById("compareView");
const backToMainBtn = document.getElementById("backToMainBtn");
const compareModelPills = document.getElementById("compareModelPills");
const compareDrawCanvas = document.getElementById("compareDrawCanvas");
const compareDrawCtx = compareDrawCanvas.getContext("2d", { willReadFrequently: true });
const compareClearBtn = document.getElementById("compareClearBtn");
const comparePreviewCanvas = document.getElementById("comparePreviewCanvas");
const comparePreviewCtx = comparePreviewCanvas.getContext("2d");
const compareVerdict = document.getElementById("compareVerdict");
const compareCards = document.getElementById("compareCards");

const state = {
    models: Array.isArray(window.MNIST_MODELS) ? window.MNIST_MODELS : [],
    activeIndex: 0,
    model: null,
    drawing: false,
    erasing: false,
    lastPos: null,
    predictTimer: null,
    lastInput: null,
    lastA1: null,
    lastCnn: null,
    lastVit: null,
    lastRnn: null,
    lastProbs: null,
    lastPredicted: null,
    rnnPlayRow: 27,
    rnnPlayTimer: null,
    rnnPlaying: false,
    feedbackTimer: null,
    hover: null,       // Tracks the hovered node as { type, index }.
    cnnModal: null,    // Holds the open preview modal state as { filterIdx, stage }.
    netLayout: null,
    savedSamples: [],
    history: [],
    lastCorrectedDigit: null,
    // State I track for Compare Models mode.
    compareModels: [],
    compareSelected: new Set(),
    compareDrawing: false,
    compareErasing: false,
    compareLastPos: null,
    compareTimer: null,
    compareCardRefs: [],
    // Track whether the user jumped straight into Compare Mode from the homepage.
    directCompareEntry: false,
};

// Build the ten 0-9 confidence bar rows once on startup.
const barRows = [];
for (let d = 0; d < 10; d++) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
        <span class="bar-digit">${d}</span>
        <div class="bar-track"><div class="bar-fill"></div></div>
        <span class="bar-pct">0.0%</span>
    `;
    barsContainer.appendChild(row);
    barRows.push({
        row,
        fill: row.querySelector(".bar-fill"),
        pct: row.querySelector(".bar-pct"),
    });
}

// Build the 0-9 correction buttons inside the wrong-guess popup.
const digitButtons = [];
for (let d = 0; d < 10; d++) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "digit-btn";
    btn.textContent = String(d);
    btn.addEventListener("click", () => submitCorrection(d));
    digitGrid.appendChild(btn);
    digitButtons.push(btn);
}

function clearDrawCanvas() {
    drawCtx.fillStyle = "#000000";
    drawCtx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
}


// Model switcher dropdown and stats panel helpers.

function formatModelShortName(m) {
    const s = m.stats || {};
    const ep = s.training_iterations;
    const epWord = ep === 1 ? "epoch" : "epochs";
    if (m.type === "vit" && ep && s.embed_dim) {
        return `${ep} ${epWord}, dim ${s.embed_dim}`;
    }
    if (m.type === "rnn" && ep && s.hidden_size) {
        return `${ep} ${epWord}, ${s.hidden_size} hidden`;
    }
    if (m.type === "cnn" && ep && s.filters) {
        return `${ep} ${epWord}, ${s.filters} filters`;
    }
    if (m.type !== "cnn" && m.type !== "vit" && m.type !== "rnn" && ep && s.hidden_neurons) {
        return `${ep} ${epWord}, ${s.hidden_neurons} neurons`;
    }
    return m.name;
}

function updateStatsPanel() {
    const s = state.model.stats;
    const isCnn = state.model.type === "cnn";
    const isVit = state.model.type === "vit";
    const isRnn = state.model.type === "rnn";
    const archTag = isVit ? "VIT" : (isRnn ? "RNN" : (isCnn ? "CNN" : "MLP"));
    const tagClass = isVit ? " is-vit" : (isRnn ? " is-rnn" : (isCnn ? " is-cnn" : ""));
    modelLabelEl.innerHTML =
        `<span class="selector-arch-tag${tagClass}">${archTag}</span>` +
        `<span class="selector-model-name">${formatModelShortName(state.model)}</span>`;
    if (appContainer) {
        appContainer.classList.toggle("cnn-expanded", isCnn || isVit || isRnn);
    }
    if (isVit) {
        if (statSizeLabel) statSizeLabel.textContent = `Patches (${s.patch_size || 7}x${s.patch_size || 7}) / dim`;
        statNeurons.textContent = `${fmtInt(s.num_patches || 16)} / D=${fmtInt(s.embed_dim)}`;
    } else if (isRnn) {
        if (statSizeLabel) statSizeLabel.textContent = "GRU memory (28 rows)";
        statNeurons.textContent = `${fmtInt(s.hidden_size)} units`;
    } else if (isCnn) {
        if (statSizeLabel) statSizeLabel.textContent = `Conv filters (${s.filter_size || 3}x${s.filter_size || 3})`;
        statNeurons.textContent = fmtInt(s.filters);
    } else {
        if (statSizeLabel) statSizeLabel.textContent = "Hidden neurons";
        statNeurons.textContent = fmtInt(s.hidden_neurons);
    }
    statImages.textContent = fmtInt(s.training_images);
    statIters.textContent = fmtInt(s.training_iterations);
    statAcc.textContent = fmtPct(s.training_accuracy);
    statTime.textContent = fmtTime(s.training_time_seconds);
}

function openModelMenu() {
    closeCorrectPopup();
    modelMenu.innerHTML = "";

    const groups = [
        {
            title: "RNN (RECURRENT GRU)",
            cls: " is-rnn",
            items: state.models
                .map((m, idx) => ({ m, idx }))
                .filter(({ m }) => m.type === "rnn"),
        },
        {
            title: "VIT (TRANSFORMER)",
            cls: " is-vit",
            items: state.models
                .map((m, idx) => ({ m, idx }))
                .filter(({ m }) => m.type === "vit"),
        },
        {
            title: "CNN (CONVOLUTIONAL)",
            cls: " is-cnn",
            items: state.models
                .map((m, idx) => ({ m, idx }))
                .filter(({ m }) => m.type === "cnn"),
        },
        {
            title: "BASIC NETWORK (MLP)",
            cls: "",
            items: state.models
                .map((m, idx) => ({ m, idx }))
                .filter(({ m }) => m.type !== "cnn" && m.type !== "vit" && m.type !== "rnn"),
        },
    ].filter((g) => g.items.length > 0);

    groups.forEach((group, gIdx) => {
        const header = document.createElement("div");
        header.className = "dropdown-group-label" +
            group.cls +
            (gIdx > 0 ? " has-divider" : "");
        header.textContent = group.title;
        modelMenu.appendChild(header);

        group.items.forEach(({ m, idx }) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "dropdown-item" + (idx === state.activeIndex ? " active" : "");
            const accVal = m.stats && typeof m.stats.training_accuracy === "number"
                ? `${(m.stats.training_accuracy * 100).toFixed(1)}%`
                : "";
            btn.innerHTML =
                `<span class="dropdown-item-name">${formatModelShortName(m)}</span>` +
                `<span class="dropdown-item-acc">${accVal}</span>`;
            btn.addEventListener("click", () => {
                selectModel(idx);
                closeModelMenu();
            });
            modelMenu.appendChild(btn);
        });
    });

    modelMenu.classList.remove("hidden");
}

function closeModelMenu() {
    modelMenu.classList.add("hidden");
}

function selectModel(idx) {
    stopRnnPlayback();
    state.activeIndex = idx;
    saveModelIndex(idx);
    state.model = cloneModel(state.models[idx]);
    state.hover = null;
    state.lastCorrectedDigit = null;
    closeCnnModal();
    neuronTooltip.classList.add("hidden");
    updateStatsPanel();
    fitSingleViewport();
    runPredict({ animateRnn: true });
}

modelSelectorBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (modelMenu.classList.contains("hidden")) {
        openModelMenu();
    } else {
        closeModelMenu();
    }
});


// Drawing canvas input handling and live prediction loop.

function getCanvasCoords(e) {
    const rect = drawCanvas.getBoundingClientRect();
    return {
        x: ((e.clientX - rect.left) / rect.width) * CANVAS_PX,
        y: ((e.clientY - rect.top) / rect.height) * CANVAS_PX,
    };
}

function paintStroke(pos, erasing) {
    const color = erasing ? "#000000" : "#ffffff";
    drawCtx.strokeStyle = color;
    drawCtx.fillStyle = color;
    drawCtx.lineWidth = BRUSH_RADIUS * 2;
    drawCtx.lineCap = "round";
    drawCtx.lineJoin = "round";

    if (state.lastPos) {
        drawCtx.beginPath();
        drawCtx.moveTo(state.lastPos.x, state.lastPos.y);
        drawCtx.lineTo(pos.x, pos.y);
        drawCtx.stroke();
    }

    drawCtx.beginPath();
    drawCtx.arc(pos.x, pos.y, BRUSH_RADIUS, 0, Math.PI * 2);
    drawCtx.fill();

    state.lastPos = pos;
    if (state.predictTimer === null) {
        state.predictTimer = setTimeout(() => {
            state.predictTimer = null;
            runPredict({ animateRnn: false });
        }, 40);
    }
}

drawCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

drawCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.button !== 2) return;
    e.preventDefault();
    stopRnnPlayback();
    closeCorrectPopup();
    closeModelMenu();
    drawCanvas.setPointerCapture(e.pointerId);
    state.drawing = true;
    state.erasing = e.button === 2;
    state.lastPos = null;
    paintStroke(getCanvasCoords(e), state.erasing);
});

drawCanvas.addEventListener("pointermove", (e) => {
    if (!state.drawing) return;
    e.preventDefault();
    paintStroke(getCanvasCoords(e), state.erasing);
});

function finishStroke() {
    if (!state.drawing) return;
    state.drawing = false;
    state.lastPos = null;
    if (state.predictTimer !== null) {
        clearTimeout(state.predictTimer);
        state.predictTimer = null;
    }
    state.lastCorrectedDigit = null;
    runPredict({ animateRnn: true });
}

drawCanvas.addEventListener("pointerup", finishStroke);
drawCanvas.addEventListener("pointercancel", finishStroke);

function resetBars() {
    for (let d = 0; d < 10; d++) {
        barRows[d].row.classList.remove("best");
        barRows[d].fill.style.width = "0%";
        barRows[d].pct.textContent = "0.0%";
    }
}

function updateBars(probs, best) {
    for (let d = 0; d < 10; d++) {
        const pct = probs[d] * 100;
        barRows[d].row.classList.toggle("best", d === best);
        barRows[d].fill.style.width = `${Math.max(1, pct).toFixed(1)}%`;
        barRows[d].pct.textContent = `${pct.toFixed(1)}%`;
    }
}

function updateRnnReplayButton() {
    if (!rnnReplayBtn) return;
    const show = state.model && state.model.type === "rnn" && state.lastRnn !== null;
    rnnReplayBtn.classList.toggle("hidden", !show);
    if (!show) return;
    const T = (state.model && state.model.seqLen) || 28;
    if (state.rnnPlaying) {
        rnnReplayBtn.textContent = "Pause";
    } else if (state.rnnPlayRow < T - 1) {
        rnnReplayBtn.textContent = "Resume Scan";
    } else {
        rnnReplayBtn.textContent = "Replay Scan";
    }
}

function stopRnnPlayback() {
    if (state.rnnPlayTimer !== null) {
        clearInterval(state.rnnPlayTimer);
        state.rnnPlayTimer = null;
    }
    state.rnnPlaying = false;
    updateRnnReplayButton();
}

function renderRnnPreviewAtRow(rowIdx) {
    if (!state.lastInput) return;
    const T = (state.model && state.model.seqLen) || 28;
    const img = previewCtx.createImageData(28, 28);
    const d = img.data;
    const isFinished = rowIdx >= T - 1 && !state.rnnPlaying && !(state.hover && state.hover.type === "hidden");
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const v = state.lastInput[r * 28 + c];
            const p = (r * 28 + c) * 4;
            if (!isFinished && r === rowIdx) {
                d[p] = 251;
                d[p + 1] = Math.min(255, Math.round(165 + v * 75));
                d[p + 2] = Math.min(255, Math.round(35 + v * 90));
                d[p + 3] = 255;
            } else if (!isFinished && r > rowIdx) {
                d[p] = 0;
                d[p + 1] = 0;
                d[p + 2] = 0;
                d[p + 3] = 255;
            } else {
                const sh = Math.round(v * 255);
                d[p] = sh;
                d[p + 1] = sh;
                d[p + 2] = sh;
                d[p + 3] = 255;
            }
        }
    }
    previewCtx.putImageData(img, 0, 0);
}

function applyRnnRowUI(rowIdx) {
    if (!state.lastRnn || !state.model || state.model.type !== "rnn") return;
    const T = state.model.seqLen || 28;
    const r = Math.max(0, Math.min(T - 1, rowIdx));
    const probs = state.lastRnn.stepProbs[r];
    const guess = state.lastRnn.stepGuess[r];

    renderRnnPreviewAtRow(r);
    resultDigitEl.textContent = String(guess);
    if (r < T - 1) {
        confTextEl.textContent = `Row ${r + 1}/${T} (${(probs[guess] * 100).toFixed(1)}%)`;
    } else {
        confTextEl.textContent = `${(probs[guess] * 100).toFixed(1)} % confident`;
    }
    updateBars(probs, guess);
}

function startRnnPlayback(fromRow = 0) {
    if (!state.lastRnn || !state.model || state.model.type !== "rnn") return;
    stopRnnPlayback();
    const T = state.model.seqLen || 28;
    state.rnnPlayRow = Math.max(0, Math.min(T - 1, fromRow));
    state.rnnPlaying = true;
    updateRnnReplayButton();
    applyRnnRowUI(state.rnnPlayRow);
    drawNetwork();

    state.rnnPlayTimer = setInterval(() => {
        if (!state.lastRnn || !state.model || state.model.type !== "rnn") {
            stopRnnPlayback();
            return;
        }
        state.rnnPlayRow++;
        if (state.rnnPlayRow >= T - 1) {
            state.rnnPlayRow = T - 1;
            stopRnnPlayback();
            applyRnnRowUI(state.rnnPlayRow);
            drawNetwork();
            return;
        }
        applyRnnRowUI(state.rnnPlayRow);
        drawNetwork();
    }, 185);
}

if (rnnReplayBtn) {
    rnnReplayBtn.addEventListener("click", () => {
        if (!state.lastRnn || !state.model || state.model.type !== "rnn") return;
        const T = state.model.seqLen || 28;
        if (state.rnnPlaying) {
            stopRnnPlayback();
            drawNetwork();
        } else {
            const startAt = state.rnnPlayRow < T - 1 ? state.rnnPlayRow : 0;
            startRnnPlayback(startAt);
        }
        rnnReplayBtn.blur();
    });
}

function runPredict(options) {
    const animateRnn = Boolean(options && options.animateRnn);
    const x = canvasToInput(drawCtx);
    renderPreviewTo(previewCtx, x);

    let maxX = 0;
    for (let i = 0; i < 784; i++) {
        if (x[i] > maxX) maxX = x[i];
    }

    if (maxX === 0) {
        stopRnnPlayback();
        state.lastInput = null;
        state.lastA1 = null;
        state.lastCnn = null;
        state.lastVit = null;
        state.lastRnn = null;
        state.lastProbs = null;
        state.lastPredicted = null;
        state.rnnPlayRow = 27;
        updateRnnReplayButton();
        resultDigitEl.textContent = "-";
        confTextEl.textContent = "draw something!";
        resetBars();
        drawNetwork();
        return;
    }

    const res = forwardProp(state.model, x);
    const { a1, a2 } = res;
    let best = 0;
    for (let d = 1; d < 10; d++) {
        if (a2[d] > a2[best]) best = d;
    }

    state.lastInput = x;
    state.lastA1 = a1;
    state.lastCnn = state.model.type === "cnn" ? res : null;
    state.lastVit = state.model.type === "vit" ? res : null;
    state.lastRnn = state.model.type === "rnn" ? res : null;
    state.lastProbs = a2;
    state.lastPredicted = best;

    if (state.model.type === "rnn") {
        if (animateRnn) {
            startRnnPlayback(0);
            return;
        }
        stopRnnPlayback();
        state.rnnPlayRow = (state.model.seqLen || 28) - 1;
        updateRnnReplayButton();
        applyRnnRowUI(state.rnnPlayRow);
        drawNetwork();
        return;
    }

    stopRnnPlayback();
    updateRnnReplayButton();
    resultDigitEl.textContent = String(best);
    confTextEl.textContent = `${(a2[best] * 100).toFixed(1)} % confident`;
    updateBars(a2, best);
    drawNetwork();
}

clearBtn.addEventListener("click", () => {
    if (state.predictTimer !== null) {
        clearTimeout(state.predictTimer);
        state.predictTimer = null;
    }
    if (state.lastInput) {
        recordHistoryEntry();
    }
    closeCorrectPopup();
    closeModelMenu();
    clearDrawCanvas();
    state.lastPos = null;
    state.hover = null;
    state.lastCorrectedDigit = null;
    neuronTooltip.classList.add("hidden");
    runPredict();
});


// Wrong-guess feedback and quick online learning.

function flashWrongBtn(msg, highlight = false) {
    if (state.feedbackTimer !== null) clearTimeout(state.feedbackTimer);
    wrongBtn.textContent = msg;
    wrongBtn.classList.toggle("highlight", highlight);
    state.feedbackTimer = setTimeout(() => {
        state.feedbackTimer = null;
        wrongBtn.textContent = "Wrong guess?";
        wrongBtn.classList.remove("highlight");
    }, 2200);
}

function openCorrectPopup() {
    closeModelMenu();
    digitButtons.forEach((btn, d) => {
        btn.disabled = d === state.lastPredicted;
    });
    correctPopup.classList.remove("hidden");
}

function closeCorrectPopup() {
    correctPopup.classList.add("hidden");
}

wrongBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    if (!correctPopup.classList.contains("hidden")) {
        closeCorrectPopup();
        return;
    }
    if (!state.lastInput) {
        flashWrongBtn("Draw a digit first!");
        return;
    }
    openCorrectPopup();
});

function submitCorrection(trueDigit) {
    closeCorrectPopup();
    if (!state.lastInput || trueDigit === state.lastPredicted) return;

    const pixels = Array.from(state.lastInput, (v) => Math.max(0, Math.min(255, Math.round(v * 255))));
    state.savedSamples.push({ label: trueDigit, pixels });
    try {
        localStorage.setItem(STORAGE_KEY, JSON.stringify(state.savedSamples));
    } catch (_) {
        // Skip saving if browser storage is full or disabled.
    }

    learnFromSample(state.model, state.lastInput, trueDigit);
    state.lastCorrectedDigit = trueDigit;
    runPredict();
    flashWrongBtn(`Learned ${trueDigit}! (${state.savedSamples.length} saved)`, true);
}

// Drawing history capture on Clear, localStorage persistence, and modal rendering.

const historyThumbCanvas = document.createElement("canvas");
historyThumbCanvas.width = 96;
historyThumbCanvas.height = 96;
const historyThumbCtx = historyThumbCanvas.getContext("2d");

const historyInputCanvas = document.createElement("canvas");
historyInputCanvas.width = 28;
historyInputCanvas.height = 28;
const historyInputCtx = historyInputCanvas.getContext("2d");

function saveHistoryToStorage() {
    try {
        localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
    } catch (_) {
        // Trim the oldest history entries if I hit the browser storage quota.
        try {
            state.history = state.history.slice(0, 15);
            localStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(state.history));
        } catch (__) {
            // Ignore if storage is disabled.
        }
    }
}

function updateHistoryBadge() {
    const count = state.history.length;
    if (historyCountEl) historyCountEl.textContent = String(count);
    if (historyModalSub) {
        historyModalSub.textContent = count === 1 ? "1 drawing recorded" : `${count} drawings recorded`;
    }
    if (clearHistoryBtn) {
        clearHistoryBtn.classList.toggle("hidden", count === 0);
    }
}

function formatHistoryTime(ts) {
    try {
        return new Date(ts).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
    } catch (_) {
        return "";
    }
}

function recordHistoryEntry() {
    if (!state.lastInput || !state.lastProbs || state.lastPredicted === null || !state.model) return;

    historyThumbCtx.fillStyle = "#000000";
    historyThumbCtx.fillRect(0, 0, 96, 96);
    historyThumbCtx.drawImage(drawCanvas, 0, 0, 96, 96);
    const drawingUrl = historyThumbCanvas.toDataURL("image/png");

    renderPreviewTo(historyInputCtx, state.lastInput);
    const inputUrl = historyInputCanvas.toDataURL("image/png");

    const m = state.model;
    const isVit = m.type === "vit";
    const isRnn = m.type === "rnn";
    const isCnn = m.type === "cnn";
    const archTag = isVit ? "VIT" : (isRnn ? "RNN" : (isCnn ? "CNN" : "MLP"));
    const archClass = isVit ? " is-vit" : (isRnn ? " is-rnn" : (isCnn ? " is-cnn" : ""));
    const modelName = formatModelShortName(m);
    const confidence = state.lastProbs[state.lastPredicted];

    const entry = {
        id: `${Date.now()}_${Math.random().toString(36).slice(2, 7)}`,
        drawingUrl,
        inputUrl,
        prediction: state.lastPredicted,
        confidence,
        archTag,
        archClass,
        modelName,
        correctedTo: state.lastCorrectedDigit,
        timestamp: Date.now(),
    };
    state.history.unshift(entry);
    if (state.history.length > HISTORY_MAX_ITEMS) {
        state.history = state.history.slice(0, HISTORY_MAX_ITEMS);
    }

    saveHistoryToStorage();
    updateHistoryBadge();
    if (historyModal && !historyModal.classList.contains("hidden")) {
        renderHistoryList();
    }
}

function loadHistoryDrawing(entry) {
    if (!entry || !entry.drawingUrl) return;
    const img = new Image();
    img.onload = () => {
        closeHistoryModal();
        stopRnnPlayback();
        clearDrawCanvas();
        drawCtx.drawImage(img, 0, 0, CANVAS_PX, CANVAS_PX);
        state.lastCorrectedDigit = null;
        runPredict({ animateRnn: true });
    };
    img.src = entry.drawingUrl;
}

function renderHistoryList() {
    if (!historyListEl) return;
    updateHistoryBadge();
    historyListEl.innerHTML = "";

    if (state.history.length === 0) {
        const empty = document.createElement("div");
        empty.className = "history-empty";
        empty.textContent = "No drawings recorded yet. Draw a digit and press Clear to save your drawing, the 28x28 model input, the prediction, and the model used.";
        historyListEl.appendChild(empty);
        return;
    }

    state.history.forEach((entry) => {
        const card = document.createElement("div");
        card.className = "history-item";

        const drawCol = document.createElement("div");
        drawCol.className = "history-thumb-col";
        drawCol.innerHTML =
            `<div class="history-thumb-box"><img alt="Your drawing" /></div>` +
            `<span class="history-thumb-label">DRAWING</span>`;
        drawCol.querySelector("img").src = entry.drawingUrl;

        const inputCol = document.createElement("div");
        inputCol.className = "history-thumb-col";
        inputCol.innerHTML =
            `<div class="history-thumb-box is-pixelated"><img alt="28x28 model input" /></div>` +
            `<span class="history-thumb-label">MODEL INPUT</span>`;
        inputCol.querySelector("img").src = entry.inputUrl;

        const info = document.createElement("div");
        info.className = "history-info";

        const predRow = document.createElement("div");
        predRow.className = "history-pred-row";

        const predDigit = document.createElement("span");
        predDigit.className = "history-pred-digit";
        predDigit.textContent = String(entry.prediction);

        const predConf = document.createElement("span");
        predConf.className = "history-pred-conf";
        const confPct = typeof entry.confidence === "number" ? (entry.confidence * 100).toFixed(1) : "0.0";
        predConf.textContent = `${confPct}% confident`;

        predRow.appendChild(predDigit);
        predRow.appendChild(predConf);

        if (entry.correctedTo !== null && entry.correctedTo !== undefined) {
            const corr = document.createElement("span");
            corr.className = "history-corrected";
            corr.textContent = `Corrected: ${entry.correctedTo}`;
            predRow.appendChild(corr);
        }

        const modelRow = document.createElement("div");
        modelRow.className = "history-model-row";

        const tag = document.createElement("span");
        tag.className = `selector-arch-tag${entry.archClass || ""}`;
        tag.textContent = entry.archTag || "MLP";

        const mName = document.createElement("span");
        mName.className = "history-model-name";
        mName.textContent = entry.modelName || "Model";

        modelRow.appendChild(tag);
        modelRow.appendChild(mName);

        const timeEl = document.createElement("div");
        timeEl.className = "history-time";
        timeEl.textContent = formatHistoryTime(entry.timestamp);

        info.appendChild(predRow);
        info.appendChild(modelRow);
        info.appendChild(timeEl);

        const loadBtn = document.createElement("button");
        loadBtn.type = "button";
        loadBtn.className = "btn-compare history-load-btn";
        loadBtn.textContent = "Load";
        loadBtn.addEventListener("click", () => loadHistoryDrawing(entry));

        card.appendChild(drawCol);
        card.appendChild(inputCol);
        card.appendChild(info);
        card.appendChild(loadBtn);
        historyListEl.appendChild(card);
    });
}

function openHistoryModal() {
    closeCorrectPopup();
    closeModelMenu();
    renderHistoryList();
    if (historyModal) historyModal.classList.remove("hidden");
}

function closeHistoryModal() {
    if (historyModal) historyModal.classList.add("hidden");
}

if (openHistoryBtn) {
    openHistoryBtn.addEventListener("click", openHistoryModal);
}
if (historyModalClose) {
    historyModalClose.addEventListener("click", closeHistoryModal);
}
if (historyModal) {
    historyModal.addEventListener("click", (e) => {
        if (e.target === historyModal) closeHistoryModal();
    });
}
if (clearHistoryBtn) {
    clearHistoryBtn.addEventListener("click", () => {
        state.history = [];
        saveHistoryToStorage();
        renderHistoryList();
    });
}

document.addEventListener("click", (e) => {
    if (!correctPopup.classList.contains("hidden") && !correctPopup.contains(e.target) && e.target !== wrongBtn) {
        closeCorrectPopup();
    }
    if (!modelMenu.classList.contains("hidden") && !modelDropdownWrap.contains(e.target)) {
        closeModelMenu();
    }
});

document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
        if (historyModal && !historyModal.classList.contains("hidden")) {
            closeHistoryModal();
            return;
        }
        if (state.cnnModal) {
            closeCnnModal();
            return;
        }
        if (!compareView.classList.contains("hidden")) {
            closeCompareView();
            return;
        }
        closeCorrectPopup();
        closeModelMenu();
    }
});


// Live neural network visualizer canvas for MLP, CNN, ViT, and RNN models.

function resizeNetCanvas() {
    const wrap = netCanvas.parentElement;
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(360, wrap.clientWidth);
    const h = Math.max(520, wrap.clientHeight);
    if (netCanvas.width !== Math.round(w * dpr) || netCanvas.height !== Math.round(h * dpr)) {
        netCanvas.width = Math.round(w * dpr);
        netCanvas.height = Math.round(h * dpr);
    }
    netCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { w, h };
}

function drawWeightTemplate(neuronIdx) {
    const wRow = state.model.w1[neuronIdx];
    let maxAbs = 1e-6;
    for (let i = 0; i < 784; i++) {
        const a = Math.abs(wRow[i]);
        if (a > maxAbs) maxAbs = a;
    }

    const img = weightTemplateCtx.createImageData(28, 28);
    const d = img.data;
    for (let i = 0; i < 784; i++) {
        const v = wRow[i] / maxAbs;
        const p = i * 4;
        if (v >= 0) {
            d[p] = Math.round(40 + v * 170);
            d[p + 1] = Math.round(40 + v * 205);
            d[p + 2] = Math.round(45 + v * 210);
        } else {
            const nv = -v;
            d[p] = Math.round(40 + nv * 165);
            d[p + 1] = Math.round(32 - nv * 12);
            d[p + 2] = Math.round(32 - nv * 12);
        }
        d[p + 3] = 255;
    }
    weightTemplateCtx.putImageData(img, 0, 0);
}

function drawCnnFilterToCtx(ctx, filterIdx) {
    const K = state.model.filterSize;
    const filt = state.model.conv_Weights[filterIdx];
    let minW = Infinity;
    let maxW = -Infinity;
    for (let i = 0; i < K * K; i++) {
        if (filt[i] < minW) minW = filt[i];
        if (filt[i] > maxW) maxW = filt[i];
    }
    const span = Math.max(1e-6, maxW - minW);

    const img = ctx.createImageData(28, 28);
    const d = img.data;
    for (let y = 0; y < 28; y++) {
        const fr = Math.min(K - 1, Math.floor((y * K) / 28));
        for (let x = 0; x < 28; x++) {
            const fc = Math.min(K - 1, Math.floor((x * K) / 28));
            const shade = Math.round(((filt[fr * K + fc] - minW) / span) * 255);
            const p = (y * 28 + x) * 4;
            d[p] = shade;
            d[p + 1] = shade;
            d[p + 2] = shade;
            d[p + 3] = 255;
        }
    }
    ctx.putImageData(img, 0, 0);
}

function drawCnnFilterTemplate(filterIdx) {
    drawCnnFilterToCtx(weightTemplateCtx, filterIdx);
}

function drawVitPatchTemplate(patchIdx) {
    const P = state.model.patchSize || 7;
    const img = weightTemplateCtx.createImageData(28, 28);
    const d = img.data;
    const patch = state.lastVit ? state.lastVit.patches[patchIdx] : null;
    const pos = state.model.pos_embed[patchIdx];
    let minPos = Infinity;
    let maxPos = -Infinity;
    for (let i = 0; i < pos.length; i++) {
        if (pos[i] < minPos) minPos = pos[i];
        if (pos[i] > maxPos) maxPos = pos[i];
    }
    const spanPos = Math.max(1e-6, maxPos - minPos);

    for (let y = 0; y < 28; y++) {
        const pr = Math.min(P - 1, Math.floor((y * P) / 28));
        for (let x = 0; x < 28; x++) {
            const pc = Math.min(P - 1, Math.floor((x * P) / 28));
            const idx = (y * 28 + x) * 4;
            if (patch) {
                const v = Math.min(255, Math.round(patch[pr * P + pc] * 255));
                d[idx] = v;
                d[idx + 1] = v;
                d[idx + 2] = v;
            } else {
                const pv = (pos[(pr * P + pc) % pos.length] - minPos) / spanPos;
                d[idx] = Math.round(35 + pv * 130);
                d[idx + 1] = Math.round(30 + pv * 105);
                d[idx + 2] = Math.round(60 + pv * 185);
            }
            d[idx + 3] = 255;
        }
    }
    weightTemplateCtx.putImageData(img, 0, 0);
}

function vitHeatColor(t) {
    const c = Math.max(0, Math.min(1, t));
    if (c < 0.5) {
        return lerpHex("#0b1220", "#8b5cf6", c * 2);
    }
    return lerpHex("#8b5cf6", "#5eead4", (c - 0.5) * 2);
}

function renderVitModal() {
    if (!state.cnnModal || !cnnMapModal || !cnnModalCtx || state.model.type !== "vit") {
        return;
    }

    const { stage } = state.cnnModal;
    const model = state.model;
    const N = model.numPatches;
    const G = model.gridSize;
    const vitRes = state.lastVit;
    const size = cnnModalCanvas.width;

    cnnModalCtx.fillStyle = "#080d14";
    cnnModalCtx.fillRect(0, 0, size, size);

    if (stage === "vit-attn") {
        cnnModalTitle.textContent = `Self-Attention Matrix (${N}x${N})`;
        cnnModalSub.textContent = vitRes
            ? "Rows = Query Patch (P0-P15)  |  Cols = Attended Key Patch (P0-P15)"
            : "Draw a digit first to see live Q*K^T attention weights";
        if (!vitRes) return;

        const padL = 28;
        const padT = 24;
        const gridPx = size - padL - 10;
        const cell = gridPx / N;
        let maxVal = 1e-6;
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                if (vitRes.attn[i][j] > maxVal) maxVal = vitRes.attn[i][j];
            }
        }

        cnnModalCtx.font = "600 9px 'Electrolize', 'Roboto Mono', Consolas, monospace";
        cnnModalCtx.textAlign = "center";
        cnnModalCtx.textBaseline = "middle";
        for (let i = 0; i < N; i++) {
            cnnModalCtx.fillStyle = "#94a3b8";
            cnnModalCtx.fillText(`P${i}`, padL + i * cell + cell / 2, 12);
            cnnModalCtx.textAlign = "right";
            cnnModalCtx.fillText(`P${i}`, padL - 5, padT + i * cell + cell / 2);
            cnnModalCtx.textAlign = "center";
            for (let j = 0; j < N; j++) {
                const v = vitRes.attn[i][j];
                cnnModalCtx.fillStyle = vitHeatColor(v / maxVal);
                cnnModalCtx.fillRect(padL + j * cell, padT + i * cell, cell, cell);
                cnnModalCtx.strokeStyle = "rgba(255, 255, 255, 0.06)";
                cnnModalCtx.lineWidth = 0.6;
                cnnModalCtx.strokeRect(padL + j * cell, padT + i * cell, cell, cell);
            }
        }
    } else if (stage === "vit-focus") {
        cnnModalTitle.textContent = `Spatial Attention Focus (${G}x${G} patches)`;
        cnnModalSub.textContent = vitRes
            ? "Average attention received by each 7x7 patch across the image"
            : "Draw a digit first to inspect spatial patch focus";
        if (!vitRes) return;

        const cell = size / G;
        let maxVal = 1e-6;
        for (let p = 0; p < N; p++) {
            if (vitRes.attnReceived[p] > maxVal) maxVal = vitRes.attnReceived[p];
        }
        cnnModalCtx.textAlign = "center";
        cnnModalCtx.textBaseline = "middle";
        for (let r = 0; r < G; r++) {
            for (let c = 0; c < G; c++) {
                const p = r * G + c;
                const val = vitRes.attnReceived[p];
                const t = val / maxVal;
                cnnModalCtx.fillStyle = vitHeatColor(t);
                cnnModalCtx.fillRect(c * cell, r * cell, cell, cell);
                cnnModalCtx.strokeStyle = "rgba(255, 255, 255, 0.16)";
                cnnModalCtx.lineWidth = 1.2;
                cnnModalCtx.strokeRect(c * cell, r * cell, cell, cell);

                cnnModalCtx.fillStyle = t > 0.62 ? "#090d12" : "#f8fafc";
                cnnModalCtx.font = "700 15px 'Electrolize', 'Roboto Mono', Consolas, monospace";
                cnnModalCtx.fillText(`P${p}`, c * cell + cell / 2, r * cell + cell / 2 - 10);
                cnnModalCtx.font = "600 12px 'Electrolize', 'Roboto Mono', Consolas, monospace";
                cnnModalCtx.fillText(`${(val * 100).toFixed(1)}%`, c * cell + cell / 2, r * cell + cell / 2 + 12);
            }
        }
    }
}

function openVitModal(stage) {
    if (!cnnMapModal || state.model.type !== "vit") return;
    state.cnnModal = { filterIdx: 0, stage };
    neuronTooltip.classList.add("hidden");
    renderVitModal();
    cnnMapModal.classList.remove("hidden");
}

function rnnMemColor(v) {
    const c = Math.max(-1, Math.min(1, v));
    if (c >= 0) return lerpHex("#0b1220", "#5eead4", c);
    return lerpHex("#0b1220", "#f27c72", -c);
}

function drawRnnRowTemplate(rowIdx) {
    const img = weightTemplateCtx.createImageData(28, 28);
    const d = img.data;
    const x = state.lastInput;
    for (let r = 0; r < 28; r++) {
        for (let c = 0; c < 28; c++) {
            const p = (r * 28 + c) * 4;
            const v = x ? x[r * 28 + c] : 0;
            if (r === rowIdx) {
                const boost = Math.round(90 + v * 165);
                d[p] = 251;
                d[p + 1] = Math.min(255, Math.round(170 + v * 70));
                d[p + 2] = Math.min(255, Math.round(35 + v * 90));
                d[p + 3] = 255;
            } else if (r < rowIdx) {
                const shade = Math.round(v * 255);
                d[p] = shade;
                d[p + 1] = shade;
                d[p + 2] = shade;
                d[p + 3] = 255;
            } else {
                const shade = Math.round(v * 65);
                d[p] = shade;
                d[p + 1] = shade;
                d[p + 2] = shade;
                d[p + 3] = 255;
            }
        }
    }
    weightTemplateCtx.putImageData(img, 0, 0);
}

function renderRnnModal() {
    if (!state.cnnModal || !cnnMapModal || !cnnModalCtx || state.model.type !== "rnn") {
        return;
    }

    const model = state.model;
    const T = model.seqLen || 28;
    const H = model.hiddenSize;
    const rnnRes = state.lastRnn;
    const size = cnnModalCanvas.width;

    cnnModalCtx.fillStyle = "#080d14";
    cnnModalCtx.fillRect(0, 0, size, size);

    cnnModalTitle.textContent = `GRU Memory Timeline (${T} rows × ${H} units)`;
    cnnModalSub.textContent = rnnRes
        ? "Rows = Top-to-Bottom Scan (R0-R27)  |  Cyan = +memory, Coral = -memory"
        : "Draw a digit first to inspect the recurrent memory timeline";
    if (!rnnRes) return;

    const padL = 32;
    const padT = 18;
    const plotW = size - padL - 10;
    const plotH = size - padT - 10;
    const cellW = plotW / H;
    const cellH = plotH / T;

    cnnModalCtx.font = "600 9px 'Electrolize', 'Roboto Mono', Consolas, monospace";
    cnnModalCtx.textAlign = "right";
    cnnModalCtx.textBaseline = "middle";
    for (let t = 0; t < T; t++) {
        if (t % 3 === 0 || t === T - 1) {
            cnnModalCtx.fillStyle = "#94a3b8";
            cnnModalCtx.fillText(`R${t}`, padL - 5, padT + t * cellH + cellH / 2);
        }
        const ht = rnnRes.hAll[t + 1];
        for (let u = 0; u < H; u++) {
            cnnModalCtx.fillStyle = rnnMemColor(ht[u]);
            cnnModalCtx.fillRect(padL + u * cellW, padT + t * cellH, cellW + 0.4, cellH + 0.4);
        }
    }
}

function openRnnModal() {
    if (!cnnMapModal || state.model.type !== "rnn") return;
    state.cnnModal = { filterIdx: 0, stage: "rnn-mem" };
    neuronTooltip.classList.add("hidden");
    renderRnnModal();
    cnnMapModal.classList.remove("hidden");
}

function renderCnnModal() {
    if (!state.cnnModal || !cnnMapModal || !cnnModalCtx || state.model.type !== "cnn") {
        return;
    }

    const { filterIdx, stage } = state.cnnModal;
    const model = state.model;
    const K = model.filterSize;
    const convSide = 28 - K + 1;
    const poolSide = convSide >> 1;
    const isConv = stage === "conv";
    const side = isConv ? convSide : poolSide;
    const cnnRes = state.lastCnn;

    cnnModalTitle.textContent = isConv
        ? `Convolutional layer (${convSide}x${convSide})`
        : `Max Pool layer (${poolSide}x${poolSide})`;

    const act = cnnRes ? cnnRes.a1[filterIdx] : 0;
    cnnModalSub.textContent = cnnRes
        ? `Filter ${filterIdx + 1} of ${model.numFilters}`
        : `Draw a digit first  |  Filter ${filterIdx + 1} of ${model.numFilters}`;

    const size = cnnModalCanvas.width;
    cnnModalCtx.fillStyle = "#000000";
    cnnModalCtx.fillRect(0, 0, size, size);

    if (cnnRes) {
        const maps = isConv ? cnnRes.a1Maps : cnnRes.pooled;
        const map = maps[filterIdx];

        let globalMax = 1e-6;
        for (let f = 0; f < model.numFilters; f++) {
            const m = maps[f];
            for (let k = 0; k < m.length; k++) {
                if (m[k] > globalMax) globalMax = m[k];
            }
        }

        const cell = size / side;
        for (let r = 0; r < side; r++) {
            for (let c = 0; c < side; c++) {
                const v = map[r * side + c];
                const shade = v > 0 ? Math.min(255, Math.round((v / globalMax) * 255)) : 0;
                cnnModalCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
                cnnModalCtx.fillRect(c * cell, r * cell, cell, cell);
                cnnModalCtx.strokeStyle = "rgba(255, 255, 255, 0.05)";
                cnnModalCtx.lineWidth = 0.6;
                cnnModalCtx.strokeRect(c * cell, r * cell, cell, cell);
            }
        }
    }
}

function openCnnModal(filterIdx, stage) {
    if (!cnnMapModal || state.model.type !== "cnn") return;
    state.cnnModal = { filterIdx, stage };
    neuronTooltip.classList.add("hidden");
    renderCnnModal();
    cnnMapModal.classList.remove("hidden");
}

function closeCnnModal() {
    if (!cnnMapModal) return;
    state.cnnModal = null;
    cnnMapModal.classList.add("hidden");
}

if (cnnMapModal) {
    cnnMapModal.addEventListener("click", (e) => {
        if (e.target === cnnMapModal) {
            closeCnnModal();
        }
    });
    cnnModalClose.addEventListener("click", closeCnnModal);
}

function getCnnFilterDigitVote(model, filterIdx, digit, cnnRes) {
    if (cnnRes && cnnRes.filterVotes) {
        return cnnRes.filterVotes[digit][filterIdx];
    }
    const poolArea = ((28 - model.filterSize + 1) >> 1) ** 2;
    const offset = filterIdx * poolArea;
    const row = model.fc_Weights[digit];
    let sum = 0;
    for (let k = 0; k < poolArea; k++) {
        sum += row[offset + k];
    }
    return sum / poolArea;
}

function updateNeuronTooltip() {
    const h = state.hover;
    if (!h || h.type !== "hidden") {
        neuronTooltip.classList.add("hidden");
        return;
    }

    const idx = h.index;
    const isCnn = state.model.type === "cnn";
    const isVit = state.model.type === "vit";
    const isRnn = state.model.type === "rnn";
    if (isRnn) {
        drawRnnRowTemplate(idx);
        const guess = state.lastRnn ? state.lastRnn.stepGuess[idx] : "-";
        tooltipTitle.textContent = `Row #${idx + 1} / 28  (Guess: ${guess})`;
    } else if (isVit) {
        const G = state.model.gridSize || 4;
        const pr = Math.floor(idx / G);
        const pc = idx % G;
        drawVitPatchTemplate(idx);
        tooltipTitle.textContent = `Patch P${idx} (row ${pr + 1}, col ${pc + 1})`;
    } else if (isCnn) {
        drawCnnFilterTemplate(idx);
        tooltipTitle.textContent = `Filter #${idx + 1} (${state.model.filterSize}x${state.model.filterSize})`;
    } else {
        drawWeightTemplate(idx);
        tooltipTitle.textContent = `Detector #${idx + 1}`;
    }

    const act = state.lastA1 ? state.lastA1[idx] : 0;
    if (isRnn) {
        if (state.lastRnn) {
            const g = state.lastRnn.stepGuess[idx];
            const conf = (state.lastRnn.stepProbs[idx][g] * 100).toFixed(1);
            const zPct = (state.lastRnn.rowUpdateMean[idx] * 100).toFixed(0);
            tooltipSub.textContent = `Row guess: ${g} (${conf}%)  |  Update gate z: ${zPct}%`;
        } else {
            tooltipSub.textContent = "Draw a digit to inspect row memory";
        }
    } else if (isVit) {
        if (state.lastVit) {
            const row = state.lastVit.attn[idx];
            let topJ = 0;
            for (let j = 1; j < row.length; j++) {
                if (row[j] > row[topJ]) topJ = j;
            }
            tooltipSub.textContent = `Focus: ${(act * 100).toFixed(1)}%  |  Attends most to P${topJ} (${(row[topJ] * 100).toFixed(0)}%)`;
        } else {
            tooltipSub.textContent = "Draw a digit to inspect attention";
        }
    } else {
        tooltipSub.textContent = state.lastA1
            ? (act > 0 ? (isCnn ? `Avg activation: ${act.toFixed(2)}` : `Firing: ${act.toFixed(2)}`) : "Inactive (ReLU = 0)")
            : "Draw a digit to test";
    }

    const votes = [];
    for (let d = 0; d < 10; d++) {
        let w;
        if (isRnn) {
            w = state.lastRnn ? state.lastRnn.rowDeltaVotes[d][idx] : 0;
        } else if (isVit) {
            w = state.lastVit ? state.lastVit.patchVotes[d][idx] : 0;
        } else if (isCnn) {
            w = getCnnFilterDigitVote(state.model, idx, d, state.lastCnn);
        } else {
            w = state.model.w2[d][idx];
        }
        votes.push({ d, w });
    }
    votes.sort((a, b) => b.w - a.w);
    const topPos = votes.slice(0, 2).filter((v) => v.w > 0).map((v) => `${v.d} (+${v.w.toFixed(2)})`);
    const topNeg = votes.slice(-2).reverse().filter((v) => v.w < 0).map((v) => `${v.d} (${v.w.toFixed(2)})`);
    tooltipVotes.innerHTML =
        `<div>Boosts: <strong style="color:#7ee4ff">${topPos.join(", ") || "-"}</strong></div>` +
        `<div>Suppresses: <strong style="color:#d67373">${topNeg.join(", ") || "-"}</strong></div>`;

    neuronTooltip.classList.remove("hidden");
}

function drawCnnNetwork(ctx, w, h) {
    const model = state.model;
    const F = model.numFilters;
    const K = model.filterSize;
    const convSide = 28 - K + 1;
    const poolSide = convSide >> 1;
    const isActive = state.lastInput !== null && state.lastCnn !== null && state.lastProbs !== null;
    const cnnRes = state.lastCnn;
    const probs = state.lastProbs;
    const bestDigit = isActive ? state.lastPredicted : -1;

    const topY = 58;
    const botY = h - 22;
    const spanY = Math.max(240, botY - topY);

    // Compute the five-column CNN layout from the 28x28 input through filters, conv, max pool, and the 0-9 guesses.
    const imgSize = Math.min(116, Math.max(80, Math.round(w * 0.135)));
    const imgLeft = 18;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const rowGap = 10;
    const convSize = Math.min(72, Math.max(44, Math.floor((spanY - (F - 1) * rowGap) / F)));
    const poolSize = Math.max(30, Math.round(convSize * 0.72));
    const filtSize = Math.min(34, Math.max(24, Math.round(convSize * 0.48)));

    const totalRowsH = F * convSize + (F - 1) * rowGap;
    const rowsTop = topY + (spanY - totalRowsH) / 2;

    const filtCx = Math.round(w * 0.27);
    const filtLeft = filtCx - filtSize / 2;
    const filtRight = filtLeft + filtSize;

    const convCx = Math.round(w * 0.46);
    const convLeft = convCx - convSize / 2;
    const convRight = convLeft + convSize;

    const poolCx = Math.round(w * 0.69);
    const poolLeft = poolCx - poolSize / 2;
    const poolRight = poolLeft + poolSize;

    const outX = w - 42;
    const outR = 16;

    // Column headers
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 10px 'Electrolize', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#9a9a9a";
    ctx.fillText("1. INPUT", inCenterX, 18);
    ctx.fillText(`2. ${K}x${K} FILTERS`, filtCx, 18);
    ctx.fillText("3. CONV + RELU", convCx, 18);
    ctx.fillText("4. MAX POOL", poolCx, 18);
    ctx.fillText("5. GUESS", outX, 18);

    ctx.font = "10px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#666666";
    ctx.fillText("28x28 pixels", inCenterX, 34);
    ctx.fillText(`${F} edge kernels`, filtCx, 34);
    ctx.fillText(`${F} x ${convSide}x${convSide}`, convCx, 34);
    ctx.fillText(`${F} x ${poolSide}x${poolSide}`, poolCx, 34);
    ctx.fillText("0 - 9", outX, 34);

    // I make each filter row's hitbox span across the filter, conv map, and max-pool thumbnail.
    const hidNodes = [];
    const cnnClickBoxes = [];
    for (let f = 0; f < F; f++) {
        const rowTop = rowsTop + f * (convSize + rowGap);
        const cy = rowTop + convSize / 2;
        const poolTop = cy - poolSize / 2;
        hidNodes.push({
            isBox: true,
            left: filtLeft - 18,
            top: rowTop - 2,
            width: poolRight - (filtLeft - 18) + 6,
            height: convSize + 4,
            rowTop,
            cy,
            x: poolCx,
            y: cy,
            r: convSize / 2,
        });
        cnnClickBoxes.push({
            filterIdx: f,
            stage: "conv",
            left: convLeft,
            top: rowTop,
            width: convSize,
            height: convSize,
        });
        cnnClickBoxes.push({
            filterIdx: f,
            stage: "pool",
            left: poolLeft,
            top: poolTop,
            width: poolSize,
            height: poolSize,
        });
    }

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 14 + (d * (spanY - 28)) / 9, r: outR });
    }

    state.netLayout = { hidNodes, outNodes, cnnClickBoxes };

    const energies = isActive ? cnnRes.a1 : new Float64Array(F);
    const activeCount = isActive ? energies.reduce((acc, v) => acc + (v > 0.005 ? 1 : 0), 0) : 0;
    netStatusEl.textContent = `${activeCount} / ${F} filters active`;

    const hover = state.hover;
    if (!isActive) {
        netSummaryEl.textContent = "Draw a digit to see how each 3x3 filter finds edges (26x26), shrinks them via Max Pool (13x13), and votes for 0-9.";
    } else if (hover && hover.type === "output") {
        const d = hover.index;
        netSummaryEl.textContent = `Inspecting digit ${d} (${(probs[d] * 100).toFixed(1)}%): cyan paths boost ${d}, red paths suppress ${d}.`;
    } else if (hover && hover.type === "hidden") {
        netSummaryEl.textContent = `Inspecting Filter F${hover.index}: click the Conv or Max Pool image to open a full centered preview.`;
    } else {
        netSummaryEl.textContent = `Winning path: ${activeCount} of ${F} filters detected edges and voted strongest for ${bestDigit} (${(probs[bestDigit] * 100).toFixed(1)}%).`;
    }

    let maxEnergy = 1e-6;
    for (let f = 0; f < F; f++) {
        if (energies[f] > maxEnergy) maxEnergy = energies[f];
    }

    // Highlight the hovered filter row subtly so it is easy to trace.
    if (hover && hover.type === "hidden") {
        const hn = hidNodes[hover.index];
        ctx.fillStyle = "rgba(56, 217, 200, 0.08)";
        ctx.strokeStyle = "rgba(56, 217, 200, 0.4)";
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(hn.left - 4, hn.rowTop - 3, hn.width + 8, convSize + 6, 3);
        ctx.fill();
        ctx.stroke();
    }

    // Draw the connections from the input box through the filters, conv maps, and max-pool maps.
    for (let f = 0; f < F; f++) {
        const hn = hidNodes[f];
        const isHovered = hover && hover.type === "hidden" && hover.index === f;
        const dimOther = hover && hover.type === "hidden" && !isHovered;

        if (!isActive && !isHovered) {
            drawCurvedEdge(ctx, inRightX, inMidY, filtLeft - 22, hn.cy, "#182230", 1);
            drawCurvedEdge(ctx, filtRight + 2, hn.cy, convLeft - 2, hn.cy, "#1c2736", 1);
            drawCurvedEdge(ctx, convRight + 2, hn.cy, poolLeft - 2, hn.cy, "#1c2736", 1);
        } else {
            const s = isHovered ? 1 : Math.min(1, energies[f] / maxEnergy);
            const inColor = dimOther ? "#141d26" : lerpHex("#1c4a4c", "#5eead4", s);
            const stageColor = dimOther ? "#17202a" : lerpHex("#21595c", "#5eead4", s);
            const lw = dimOther ? 0.8 : (1 + s * 1.5);
            drawCurvedEdge(ctx, inRightX, inMidY, filtLeft - 22, hn.cy, inColor, lw);
            drawCurvedEdge(ctx, filtRight + 2, hn.cy, convLeft - 2, hn.cy, stageColor, lw);
            drawCurvedEdge(ctx, convRight + 2, hn.cy, poolLeft - 2, hn.cy, stageColor, lw);
        }
    }

    // Draw the weighted vote lines from each max-pool map to the 0-9 output digits.
    if (!isActive && !(hover && hover.type === "hidden")) {
        for (let f = 0; f < F; f++) {
            for (let d = 0; d < 10; d += 2) {
                drawCurvedEdge(ctx, poolRight + 2, hidNodes[f].cy, outNodes[d].x - outR, outNodes[d].y, "#17212e", 0.9);
            }
        }
    } else if (hover && hover.type === "hidden") {
        const f = hover.index;
        const hn = hidNodes[f];
        let maxVote = 1e-6;
        const vals = [];
        for (let d = 0; d < 10; d++) {
            const val = getCnnFilterDigitVote(model, f, d, cnnRes);
            vals.push(val);
            if (Math.abs(val) > maxVote) maxVote = Math.abs(val);
        }
        for (let d = 0; d < 10; d++) {
            const val = vals[d];
            const s = Math.abs(val) / maxVote;
            const color = val >= 0 ? lerpHex("#1d4f52", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, poolRight + 2, hn.cy, outNodes[d].x - outR, outNodes[d].y, color, 1 + s * 2.0);
        }
    } else if (isActive) {
        const focusDigit = (hover && hover.type === "output") ? hover.index : bestDigit;

        if (!hover) {
            for (let d = 0; d < 10; d++) {
                if (d === focusDigit) continue;
                for (let f = 0; f < F; f++) {
                    if (cnnRes.filterVotes[d][f] > 0.25) {
                        drawCurvedEdge(ctx, poolRight + 2, hidNodes[f].cy, outNodes[d].x - outR, outNodes[d].y, "#1b2836", 0.85);
                    }
                }
            }
        }

        const votes = cnnRes.filterVotes[focusDigit];
        let maxAbsVote = 1e-6;
        for (let f = 0; f < F; f++) {
            if (Math.abs(votes[f]) > maxAbsVote) maxAbsVote = Math.abs(votes[f]);
        }
        for (let f = 0; f < F; f++) {
            const val = votes[f];
            const s = Math.abs(val) / maxAbsVote;
            if (s < 0.04) continue;
            const color = val >= 0 ? lerpHex("#1f5a5c", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, poolRight + 2, hidNodes[f].cy, outNodes[focusDigit].x - outR, outNodes[focusDigit].y, color, 1.1 + s * 2.0);
        }
    }

    // Draw the 28x28 grayscale input box on the left.
    ctx.fillStyle = "#101010";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    if (isActive) {
        const pxSize = imgSize / 28;
        for (let r = 0; r < 28; r++) {
            for (let c = 0; c < 28; c++) {
                const v = state.lastInput[r * 28 + c];
                if (v <= 0.02) continue;
                const shade = Math.round(v * 255);
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
            }
        }
    }
    ctx.strokeStyle = isActive ? "#7a7a7a" : "#3a3a3a";
    ctx.lineWidth = 1.5;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    // Find the global max across conv and max-pool maps so the brightness contrast stays consistent.
    let globalConvMax = 1e-6;
    let globalPoolMax = 1e-6;
    if (isActive) {
        for (let f = 0; f < F; f++) {
            const aMap = cnnRes.a1Maps[f];
            for (let k = 0; k < aMap.length; k++) {
                if (aMap[k] > globalConvMax) globalConvMax = aMap[k];
            }
            const pMap = cnnRes.pooled[f];
            for (let k = 0; k < pMap.length; k++) {
                if (pMap[k] > globalPoolMax) globalPoolMax = pMap[k];
            }
        }
    }

    const convCellPx = convSize / convSide;
    const poolCellPx = poolSize / poolSide;
    const filtCellPx = filtSize / K;

    for (let f = 0; f < F; f++) {
        const hn = hidNodes[f];
        const isHovered = hover && hover.type === "hidden" && hover.index === f;
        const filtTop = hn.cy - filtSize / 2;
        const poolTop = hn.cy - poolSize / 2;

        // Draw the filter index label like F0 through F7.
        ctx.font = "700 9.5px 'Electrolize', Consolas, 'Courier New', monospace";
        ctx.fillStyle = isHovered ? "#ffffff" : "#888888";
        ctx.textAlign = "right";
        ctx.fillText(`F${f}`, filtLeft - 5, hn.cy);

        // Draw the learned 3x3 filter weights in grayscale to match matplotlib's gray colormap.
        const filt = model.conv_Weights[f];
        let minW = Infinity;
        let maxW = -Infinity;
        for (let k = 0; k < K * K; k++) {
            if (filt[k] < minW) minW = filt[k];
            if (filt[k] > maxW) maxW = filt[k];
        }
        const spanW = Math.max(1e-6, maxW - minW);
        for (let fr = 0; fr < K; fr++) {
            for (let fc = 0; fc < K; fc++) {
                const shade = Math.round(((filt[fr * K + fc] - minW) / spanW) * 255);
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(filtLeft + fc * filtCellPx, filtTop + fr * filtCellPx, filtCellPx, filtCellPx);
            }
        }
        ctx.strokeStyle = isHovered ? "#ffffff" : "#4a4a4a";
        ctx.lineWidth = isHovered ? 1.8 : 1;
        ctx.strokeRect(filtLeft, filtTop, filtSize, filtSize);

        // Draw the live 26x26 Conv + ReLU feature map in grayscale.
        ctx.fillStyle = "#000000";
        ctx.fillRect(convLeft, hn.rowTop, convSize, convSize);
        if (isActive) {
            const aMap = cnnRes.a1Maps[f];
            for (let r = 0; r < convSide; r++) {
                for (let c = 0; c < convSide; c++) {
                    const v = aMap[r * convSide + c];
                    if (v <= 0) continue;
                    const shade = Math.min(255, Math.round((v / globalConvMax) * 255));
                    ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                    ctx.fillRect(convLeft + c * convCellPx, hn.rowTop + r * convCellPx, convCellPx + 0.4, convCellPx + 0.4);
                }
            }
        }
        ctx.strokeStyle = isHovered ? "#ffffff" : (isActive && energies[f] > 0.01 ? "#6a6a6a" : "#383838");
        ctx.lineWidth = isHovered ? 1.8 : 1.1;
        ctx.strokeRect(convLeft, hn.rowTop, convSize, convSize);

        // Draw the live 13x13 MaxPool feature map in grayscale.
        ctx.fillStyle = "#000000";
        ctx.fillRect(poolLeft, poolTop, poolSize, poolSize);
        if (isActive) {
            const pMap = cnnRes.pooled[f];
            for (let r = 0; r < poolSide; r++) {
                for (let c = 0; c < poolSide; c++) {
                    const v = pMap[r * poolSide + c];
                    if (v <= 0) continue;
                    const shade = Math.min(255, Math.round((v / globalPoolMax) * 255));
                    ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                    ctx.fillRect(poolLeft + c * poolCellPx, poolTop + r * poolCellPx, poolCellPx + 0.4, poolCellPx + 0.4);
                }
            }
        }
        ctx.strokeStyle = isHovered ? "#ffffff" : (isActive && energies[f] > 0.01 ? "#7a7a7a" : "#383838");
        ctx.lineWidth = isHovered ? 1.8 : 1.1;
        ctx.strokeRect(poolLeft, poolTop, poolSize, poolSize);
    }

    // Draw the 0-9 output digit nodes on the right.
    ctx.textAlign = "center";
    ctx.font = "700 13px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = isActive ? probs[d] : 0;
        const isWinner = d === bestDigit;
        const isHovered = hover && hover.type === "output" && hover.index === d;

        if (isWinner || isHovered) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = isHovered ? "#ffffff" : "#38d9c8";
            ctx.lineWidth = 2;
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
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }

    updateNeuronTooltip();
}

function drawVitNetwork(ctx, w, h) {
    const model = state.model;
    const G = model.gridSize || 4;
    const P = model.patchSize || 7;
    const N = model.numPatches || 16;
    const D = model.embedDim || 32;
    const isActive = state.lastInput !== null && state.lastVit !== null && state.lastProbs !== null;
    const vitRes = state.lastVit;
    const probs = state.lastProbs;
    const bestDigit = isActive ? state.lastPredicted : -1;

    const topY = 58;
    const botY = h - 22;
    const spanY = Math.max(240, botY - topY);

    // Lay out the five-column ViT view from 4x4 patches through self-attention, attention focus, and token FFN bars to the 0-9 guesses.
    const imgSize = Math.min(120, Math.max(88, Math.round(w * 0.145)));
    const imgLeft = 18;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const attnSize = Math.min(168, Math.max(118, Math.round(w * 0.19)));
    const attnCx = Math.round(w * 0.31);
    const attnLeft = attnCx - attnSize / 2;
    const attnRight = attnLeft + attnSize;
    const attnTop = topY + (spanY - attnSize) / 2;

    const focusSize = Math.min(124, Math.max(92, Math.round(w * 0.145)));
    const focusCx = Math.round(w * 0.545);
    const focusLeft = focusCx - focusSize / 2;
    const focusRight = focusLeft + focusSize;
    const focusTop = topY + (spanY - focusSize) / 2;

    const tokW = Math.min(82, Math.max(64, Math.round(w * 0.095)));
    const tokCx = Math.round(w * 0.745);
    const tokLeft = tokCx - tokW / 2;
    const tokRight = tokLeft + tokW;

    const outX = w - 40;
    const outR = 16;

    // Column headers
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 10px 'Electrolize', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#9a9a9a";
    ctx.fillText("1. 4x4 PATCHES", inCenterX, 18);
    ctx.fillText("2. SELF-ATTENTION", attnCx, 18);
    ctx.fillText("3. ATTN FOCUS", focusCx, 18);
    ctx.fillText("4. TOKEN FFN", tokCx, 18);
    ctx.fillText("5. GUESS", outX, 18);

    ctx.font = "10px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#666666";
    ctx.fillText(`${N} x ${P}x${P} px`, inCenterX, 34);
    ctx.fillText(`${N}x${N} Q*K^T`, attnCx, 34);
    ctx.fillText("4x4 map", focusCx, 34);
    ctx.fillText(`${N} x D=${D}`, tokCx, 34);
    ctx.fillText("0 - 9", outX, 34);

    // Set up hitboxes for all 16 patch tokens across the FFN bars, input grid, focus grid, and attention rows.
    const rowGap = 5;
    const rowH = Math.min(28, Math.max(16, Math.floor((spanY - (N - 1) * rowGap) / N)));
    const totalTokH = N * rowH + (N - 1) * rowGap;
    const tokStartY = topY + (spanY - totalTokH) / 2;

    const hidNodes = [];
    for (let p = 0; p < N; p++) {
        const yTop = tokStartY + p * (rowH + rowGap);
        const cy = yTop + rowH / 2;
        hidNodes.push({
            isBox: true,
            patchIdx: p,
            left: tokLeft - 18,
            top: yTop - 1,
            width: tokW + 22,
            height: rowH + 2,
            yTop,
            cy,
            x: tokCx,
            y: cy,
            r: rowH / 2,
        });
    }

    // Extra hover targets so I can hover directly over the 4x4 patches, focus cells, or attention matrix rows.
    const extraPatchBoxes = [];
    const inPatchPx = imgSize / G;
    const focusPatchPx = focusSize / G;
    const attnRowPx = attnSize / N;
    for (let p = 0; p < N; p++) {
        const pr = Math.floor(p / G);
        const pc = p % G;
        extraPatchBoxes.push({ patchIdx: p, left: imgLeft + pc * inPatchPx, top: imgTop + pr * inPatchPx, width: inPatchPx, height: inPatchPx });
        extraPatchBoxes.push({ patchIdx: p, left: focusLeft + pc * focusPatchPx, top: focusTop + pr * focusPatchPx, width: focusPatchPx, height: focusPatchPx });
        extraPatchBoxes.push({ patchIdx: p, left: attnLeft, top: attnTop + p * attnRowPx, width: attnSize, height: attnRowPx });
    }

    const vitClickBoxes = [
        { stage: "vit-attn", left: attnLeft, top: attnTop, width: attnSize, height: attnSize },
        { stage: "vit-focus", left: focusLeft, top: focusTop, width: focusSize, height: focusSize },
    ];

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 14 + (d * (spanY - 28)) / 9, r: outR });
    }

    state.netLayout = { hidNodes, outNodes, extraPatchBoxes, vitClickBoxes };

    const hover = state.hover;
    const hoveredPatch = (hover && hover.type === "hidden") ? hover.index : -1;

    const received = isActive ? vitRes.attnReceived : new Float64Array(N);
    const activeCount = isActive ? received.reduce((acc, v) => acc + (v > (1 / N) ? 1 : 0), 0) : 0;
    netStatusEl.textContent = `${activeCount} / ${N} high-focus patches`;

    if (!isActive) {
        netSummaryEl.textContent = "Draw a digit to watch 16 patches (7x7) exchange Self-Attention (16x16), run through Token FFN, and vote for 0-9.";
    } else if (hover && hover.type === "output") {
        const d = hover.index;
        netSummaryEl.textContent = `Inspecting digit ${d} (${(probs[d] * 100).toFixed(1)}%): cyan patches boost ${d}, coral patches suppress ${d}.`;
    } else if (hoveredPatch !== -1) {
        const row = vitRes.attn[hoveredPatch];
        let topJ = 0;
        for (let j = 1; j < N; j++) if (row[j] > row[topJ]) topJ = j;
        netSummaryEl.textContent = `Inspecting Patch P${hoveredPatch}: attends strongest to P${topJ} (${(row[topJ] * 100).toFixed(1)}%). Click the 16x16 or 4x4 map to zoom in.`;
    } else {
        netSummaryEl.textContent = `Winning path: 16 patches shared Self-Attention and voted strongest for ${bestDigit} (${(probs[bestDigit] * 100).toFixed(1)}%). Click maps to zoom.`;
    }

    // Draw the stage-to-stage flow curves linking patches, attention, and focus.
    drawCurvedEdge(ctx, inRightX + 2, inMidY, attnLeft - 4, inMidY, isActive ? "#4c3b8a" : "#1c2736", isActive ? 1.8 : 1.1);
    drawCurvedEdge(ctx, attnRight + 4, inMidY, focusLeft - 4, inMidY, isActive ? "#2a6e6b" : "#1c2736", isActive ? 1.8 : 1.1);

    let maxFocusVal = 1e-6;
    const focusVec = isActive
        ? (hoveredPatch !== -1 ? vitRes.attn[hoveredPatch] : vitRes.attnReceived)
        : new Float64Array(N);
    for (let p = 0; p < N; p++) {
        if (focusVec[p] > maxFocusVal) maxFocusVal = focusVec[p];
    }

    // Connect the attention focus panel into each of the 16 token FFN rows.
    for (let p = 0; p < N; p++) {
        const hn = hidNodes[p];
        const isHov = hoveredPatch === p;
        const dimOther = hoveredPatch !== -1 && !isHov;
        if (!isActive && !isHov) {
            drawCurvedEdge(ctx, focusRight + 3, inMidY, tokLeft - 22, hn.cy, "#17212e", 0.85);
        } else {
            const s = isHov ? 1 : Math.min(1, focusVec[p] / maxFocusVal);
            const col = dimOther ? "#151d28" : (isHov ? "#c4b5fd" : lerpHex("#232946", "#5eead4", s));
            drawCurvedEdge(ctx, focusRight + 3, inMidY, tokLeft - 22, hn.cy, col, dimOther ? 0.7 : 0.9 + s * 1.4);
        }
    }

    // Draw vote edges from the 16 token FFN rows to the 0-9 output digits.
    if (!isActive && hoveredPatch === -1) {
        for (let p = 0; p < N; p += 2) {
            for (let d = 0; d < 10; d += 3) {
                drawCurvedEdge(ctx, tokRight + 2, hidNodes[p].cy, outNodes[d].x - outR, outNodes[d].y, "#17212e", 0.8);
            }
        }
    } else if (isActive && hoveredPatch !== -1) {
        const hn = hidNodes[hoveredPatch];
        let maxVote = 1e-6;
        const vals = [];
        for (let d = 0; d < 10; d++) {
            const val = vitRes.patchVotes[d][hoveredPatch];
            vals.push(val);
            if (Math.abs(val) > maxVote) maxVote = Math.abs(val);
        }
        for (let d = 0; d < 10; d++) {
            const val = vals[d];
            const s = Math.abs(val) / maxVote;
            const color = val >= 0 ? lerpHex("#1d4f52", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, tokRight + 2, hn.cy, outNodes[d].x - outR, outNodes[d].y, color, 1 + s * 2.0);
        }
    } else if (isActive) {
        const focusDigit = (hover && hover.type === "output") ? hover.index : bestDigit;
        const votes = vitRes.patchVotes[focusDigit];
        let maxAbsVote = 1e-6;
        for (let p = 0; p < N; p++) {
            if (Math.abs(votes[p]) > maxAbsVote) maxAbsVote = Math.abs(votes[p]);
        }
        for (let p = 0; p < N; p++) {
            const val = votes[p];
            const s = Math.abs(val) / maxAbsVote;
            if (s < 0.08) continue;
            const color = val >= 0 ? lerpHex("#1f5a5c", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, tokRight + 2, hidNodes[p].cy, outNodes[focusDigit].x - outR, outNodes[focusDigit].y, color, 1.0 + s * 2.0);
        }
    }

    // Draw the 28x28 input box with its 4x4 patch grid and hover attention tint.
    ctx.fillStyle = "#090d14";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    if (isActive) {
        const pxSize = imgSize / 28;
        for (let r = 0; r < 28; r++) {
            for (let c = 0; c < 28; c++) {
                const v = state.lastInput[r * 28 + c];
                if (v <= 0.02) continue;
                const shade = Math.round(v * 255);
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
            }
        }
    }
    for (let pr = 0; pr < G; pr++) {
        for (let pc = 0; pc < G; pc++) {
            const p = pr * G + pc;
            const x0 = imgLeft + pc * inPatchPx;
            const y0 = imgTop + pr * inPatchPx;
            if (isActive && hoveredPatch !== -1) {
                const att = vitRes.attn[hoveredPatch][p] / maxFocusVal;
                if (p === hoveredPatch) {
                    ctx.fillStyle = "rgba(196, 181, 253, 0.25)";
                    ctx.fillRect(x0, y0, inPatchPx, inPatchPx);
                } else if (att > 0.2) {
                    ctx.fillStyle = `rgba(94, 234, 212, ${(att * 0.35).toFixed(2)})`;
                    ctx.fillRect(x0, y0, inPatchPx, inPatchPx);
                }
            }
            ctx.strokeStyle = p === hoveredPatch ? "#c4b5fd" : "rgba(167, 139, 250, 0.28)";
            ctx.lineWidth = p === hoveredPatch ? 1.8 : 0.8;
            ctx.strokeRect(x0, y0, inPatchPx, inPatchPx);
        }
    }
    ctx.strokeStyle = isActive ? "#8b5cf6" : "#3a3a3a";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    // Draw the 16x16 self-attention heatmap matrix.
    ctx.fillStyle = "#080c13";
    ctx.fillRect(attnLeft, attnTop, attnSize, attnSize);
    if (isActive) {
        let maxAttn = 1e-6;
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                if (vitRes.attn[i][j] > maxAttn) maxAttn = vitRes.attn[i][j];
            }
        }
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                ctx.fillStyle = vitHeatColor(vitRes.attn[i][j] / maxAttn);
                ctx.fillRect(attnLeft + j * attnRowPx, attnTop + i * attnRowPx, attnRowPx + 0.3, attnRowPx + 0.3);
            }
        }
    } else {
        for (let i = 0; i < N; i++) {
            for (let j = 0; j < N; j++) {
                ctx.strokeStyle = "rgba(255,255,255,0.04)";
                ctx.lineWidth = 0.5;
                ctx.strokeRect(attnLeft + j * attnRowPx, attnTop + i * attnRowPx, attnRowPx, attnRowPx);
            }
        }
    }
    if (hoveredPatch !== -1) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.4;
        ctx.strokeRect(attnLeft, attnTop + hoveredPatch * attnRowPx, attnSize, attnRowPx);
    }
    ctx.strokeStyle = isActive ? "rgba(167, 139, 250, 0.7)" : "#3a3a3a";
    ctx.lineWidth = 1.3;
    ctx.strokeRect(attnLeft, attnTop, attnSize, attnSize);

    ctx.font = "9px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#7c8ea4";
    ctx.textAlign = "center";
    ctx.fillText(isActive ? "Click to zoom" : "16x16 weights", attnCx, attnTop + attnSize + 13);

    // Draw the 4x4 spatial attention focus map.
    ctx.fillStyle = "#080c13";
    ctx.fillRect(focusLeft, focusTop, focusSize, focusSize);
    for (let pr = 0; pr < G; pr++) {
        for (let pc = 0; pc < G; pc++) {
            const p = pr * G + pc;
            const x0 = focusLeft + pc * focusPatchPx;
            const y0 = focusTop + pr * focusPatchPx;
            const t = isActive ? (focusVec[p] / maxFocusVal) : 0;
            ctx.fillStyle = isActive ? vitHeatColor(t) : "#0c131f";
            ctx.fillRect(x0, y0, focusPatchPx, focusPatchPx);
            ctx.strokeStyle = p === hoveredPatch ? "#ffffff" : "rgba(255,255,255,0.12)";
            ctx.lineWidth = p === hoveredPatch ? 1.8 : 0.8;
            ctx.strokeRect(x0, y0, focusPatchPx, focusPatchPx);

            ctx.font = "700 8.5px 'Electrolize', Consolas, 'Courier New', monospace";
            ctx.fillStyle = (isActive && t > 0.62) ? "#090d12" : "#cbd5e1";
            ctx.textAlign = "center";
            ctx.fillText(`P${p}`, x0 + focusPatchPx / 2, y0 + focusPatchPx / 2 + 0.5);
        }
    }
    ctx.strokeStyle = isActive ? "rgba(56, 217, 200, 0.65)" : "#3a3a3a";
    ctx.lineWidth = 1.3;
    ctx.strokeRect(focusLeft, focusTop, focusSize, focusSize);

    ctx.font = "9px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#7c8ea4";
    ctx.textAlign = "center";
    ctx.fillText(
        hoveredPatch !== -1 ? `P${hoveredPatch} looks at` : (isActive ? "Mean focus (click)" : "4x4 grid"),
        focusCx,
        focusTop + focusSize + 13
    );

    // Draw the 16 token FFN energy bars (P0 through P15).
    let maxEnergy = 1e-6;
    if (isActive) {
        for (let p = 0; p < N; p++) {
            if (vitRes.tokenEnergy[p] > maxEnergy) maxEnergy = vitRes.tokenEnergy[p];
        }
    }
    for (let p = 0; p < N; p++) {
        const hn = hidNodes[p];
        const isHov = hoveredPatch === p;
        const eRatio = isActive ? Math.min(1, vitRes.tokenEnergy[p] / maxEnergy) : 0;
        const barH = Math.max(8, rowH - 5);
        const barTop = hn.cy - barH / 2;

        ctx.font = "700 9px 'Electrolize', Consolas, 'Courier New', monospace";
        ctx.fillStyle = isHov ? "#ffffff" : "#8b9cb2";
        ctx.textAlign = "right";
        ctx.fillText(`P${p}`, tokLeft - 5, hn.cy + 0.5);

        ctx.fillStyle = "#0e1521";
        ctx.fillRect(tokLeft, barTop, tokW, barH);
        if (isActive) {
            ctx.fillStyle = isHov ? "#c4b5fd" : vitHeatColor(focusVec[p] / maxFocusVal);
            ctx.fillRect(tokLeft, barTop, Math.max(3, tokW * eRatio), barH);
        }
        ctx.strokeStyle = isHov ? "#ffffff" : "rgba(255,255,255,0.12)";
        ctx.lineWidth = isHov ? 1.5 : 0.9;
        ctx.strokeRect(tokLeft, barTop, tokW, barH);
    }

    // Draw the 0-9 output nodes the same way I do for the CNN and MLP views.
    ctx.textAlign = "center";
    ctx.font = "700 13px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = isActive ? probs[d] : 0;
        const isWinner = d === bestDigit;
        const isHovered = hover && hover.type === "output" && hover.index === d;

        if (isWinner || isHovered) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = isHovered ? "#ffffff" : "#38d9c8";
            ctx.lineWidth = 2;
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
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }

    updateNeuronTooltip();
}

function drawRnnNetwork(ctx, w, h) {
    const model = state.model;
    const T = model.seqLen || 28;
    const H = model.hiddenSize || 48;
    const isActive = state.lastInput !== null && state.lastRnn !== null && state.lastProbs !== null;
    const rnnRes = state.lastRnn;
    const probs = state.lastProbs;
    const bestDigit = isActive ? state.lastPredicted : -1;

    const topY = 58;
    const botY = h - 22;
    const spanY = Math.max(240, botY - topY);

    // Lay out the five-column GRU view from row scanning through hidden memory, update gate bars, and live row predictions to the final 0-9 guesses.
    const imgSize = Math.min(126, Math.max(92, Math.round(w * 0.15)));
    const imgLeft = 18;
    const imgTop = topY + (spanY - imgSize) / 2;
    const inCenterX = imgLeft + imgSize / 2;
    const inRightX = imgLeft + imgSize;
    const inMidY = imgTop + imgSize / 2;

    const memW = Math.min(164, Math.max(112, Math.round(w * 0.19)));
    const memH = Math.min(spanY - 24, 448);
    const memCx = Math.round(w * 0.325);
    const memLeft = memCx - memW / 2;
    const memRight = memLeft + memW;
    const memTop = topY + (spanY - memH) / 2;

    const gateW = Math.min(92, Math.max(66, Math.round(w * 0.105)));
    const gateCx = Math.round(w * 0.545);
    const gateLeft = gateCx - gateW / 2;
    const gateRight = gateLeft + gateW;

    const mindW = Math.min(96, Math.max(72, Math.round(w * 0.11)));
    const mindCx = Math.round(w * 0.74);
    const mindLeft = mindCx - mindW / 2;
    const mindRight = mindLeft + mindW;

    const outX = w - 40;
    const outR = 16;

    // Column headers
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 10px 'Electrolize', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#9a9a9a";
    ctx.fillText("1. ROW SCAN", inCenterX, 18);
    ctx.fillText("2. GRU MEMORY", memCx, 18);
    ctx.fillText("3. UPDATE GATE", gateCx, 18);
    ctx.fillText("4. LIVE MIND", mindCx, 18);
    ctx.fillText("5. GUESS", outX, 18);

    ctx.font = "10px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#666666";
    ctx.fillText("Row 0 -> 27", inCenterX, 34);
    ctx.fillText(`28 x ${H} units`, memCx, 34);
    ctx.fillText("z_t write rate", gateCx, 34);
    ctx.fillText("guess per row", mindCx, 34);
    ctx.fillText("0 - 9", outX, 34);

    const rowH = memH / T;
    const hidNodes = [];
    const extraPatchBoxes = [];
    const imgRowPx = imgSize / T;

    for (let t = 0; t < T; t++) {
        const yTop = memTop + t * rowH;
        const cy = yTop + rowH / 2;
        hidNodes.push({
            isBox: true,
            left: memLeft - 20,
            top: yTop,
            width: mindRight - (memLeft - 20) + 6,
            height: rowH,
            yTop,
            cy,
            x: mindCx,
            y: cy,
            r: rowH / 2,
        });
        extraPatchBoxes.push({
            patchIdx: t,
            left: imgLeft,
            top: imgTop + t * imgRowPx,
            width: imgSize,
            height: imgRowPx,
        });
    }

    const rnnClickBoxes = [
        { stage: "rnn-mem", left: memLeft, top: memTop, width: memW, height: memH },
    ];

    const outNodes = [];
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 14 + (d * (spanY - 28)) / 9, r: outR });
    }

    state.netLayout = { hidNodes, outNodes, extraPatchBoxes, rnnClickBoxes };

    const hover = state.hover;
    const hoveredRow = (hover && hover.type === "hidden") ? hover.index : -1;
    const viewRow = hoveredRow !== -1 ? hoveredRow : (isActive ? Math.min(T - 1, state.rnnPlayRow) : T - 1);
    const viewProbs = isActive ? rnnRes.stepProbs[viewRow] : null;
    const viewBest = isActive ? rnnRes.stepGuess[viewRow] : -1;
    const isScanning = isActive && (state.rnnPlaying || viewRow < T - 1);
    const activeLineRow = hoveredRow !== -1 ? hoveredRow : (isScanning ? viewRow : -1);

    if (!isActive) {
        netStatusEl.textContent = `0 / ${T} rows scanned`;
    } else if (hoveredRow !== -1) {
        netStatusEl.textContent = `Row ${hoveredRow + 1} / ${T} (paused)`;
    } else if (isScanning) {
        netStatusEl.textContent = `Scanning row ${viewRow + 1} / ${T}...`;
    } else {
        const updates = rnnRes.rowUpdateMean;
        const activeRows = updates.reduce((acc, v) => acc + (v > 0.35 ? 1 : 0), 0);
        netStatusEl.textContent = `${activeRows} / ${T} high-write rows`;
    }

    if (!isActive) {
        netSummaryEl.textContent = "Draw a digit to watch the GRU scan all 28 rows top-to-bottom, update its memory, and refine its guess row by row.";
    } else if (hover && hover.type === "output") {
        const d = hover.index;
        netSummaryEl.textContent = `Inspecting digit ${d} (${(viewProbs[d] * 100).toFixed(1)}%): cyan rows pushed the GRU toward ${d}, coral rows pushed it away.`;
    } else if (hoveredRow !== -1) {
        const g = rnnRes.stepGuess[hoveredRow];
        const conf = (rnnRes.stepProbs[hoveredRow][g] * 100).toFixed(1);
        netSummaryEl.textContent = `At Row ${hoveredRow + 1}/${T}, the GRU guesses ${g} (${conf}% confident). Click the memory heatmap to zoom in.`;
    } else if (isScanning) {
        const conf = (viewProbs[viewBest] * 100).toFixed(1);
        netSummaryEl.textContent = `Scanning Row ${viewRow + 1}/${T} → currently guessing ${viewBest} (${conf}% confident) as more of the digit appears...`;
    } else {
        netSummaryEl.textContent = `After scanning all ${T} rows into ${H} memory units, the GRU finalized on ${bestDigit} (${(probs[bestDigit] * 100).toFixed(1)}%). Click Replay Scan or hover any row!`;
    }

    // Draw the horizontal flow connectors between the input scan, GRU memory, gate bars, and live mind panel.
    drawCurvedEdge(ctx, inRightX + 2, inMidY, memLeft - 22, inMidY, isActive ? "#b45309" : "#1c2736", isActive ? 1.8 : 1.1);
    drawCurvedEdge(ctx, memRight + 4, inMidY, gateLeft - 4, inMidY, isActive ? "#2a6e6b" : "#1c2736", isActive ? 1.5 : 1.0);
    drawCurvedEdge(ctx, gateRight + 4, inMidY, mindLeft - 4, inMidY, isActive ? "#b45309" : "#1c2736", isActive ? 1.5 : 1.0);

    // Draw vote lines from the revealed rows up to viewRow into the 0-9 output nodes.
    if (!isActive && hoveredRow === -1) {
        for (let t = 0; t < T; t += 4) {
            for (let d = 0; d < 10; d += 3) {
                drawCurvedEdge(ctx, mindRight + 2, hidNodes[t].cy, outNodes[d].x - outR, outNodes[d].y, "#17212e", 0.8);
            }
        }
    } else if (isActive && activeLineRow !== -1 && (hoveredRow !== -1 || state.rnnPlaying)) {
        const hn = hidNodes[activeLineRow];
        let maxAbs = 1e-6;
        for (let d = 0; d < 10; d++) {
            const v = Math.abs(rnnRes.rowDeltaVotes[d][activeLineRow]);
            if (v > maxAbs) maxAbs = v;
        }
        for (let d = 0; d < 10; d++) {
            const val = rnnRes.rowDeltaVotes[d][activeLineRow];
            const s = Math.abs(val) / maxAbs;
            const color = val >= 0 ? lerpHex("#1d4f52", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, mindRight + 2, hn.cy, outNodes[d].x - outR, outNodes[d].y, color, 0.9 + s * 2.0);
        }
    } else if (isActive) {
        const focusDigit = (hover && hover.type === "output") ? hover.index : viewBest;
        const deltas = rnnRes.rowDeltaVotes[focusDigit];
        let maxAbs = 1e-6;
        for (let t = 0; t <= viewRow; t++) {
            if (Math.abs(deltas[t]) > maxAbs) maxAbs = Math.abs(deltas[t]);
        }
        for (let t = 0; t <= viewRow; t++) {
            const val = deltas[t];
            const s = Math.abs(val) / maxAbs;
            if (s < 0.12) continue;
            const color = val >= 0 ? lerpHex("#1f5a5c", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, mindRight + 2, hidNodes[t].cy, outNodes[focusDigit].x - outR, outNodes[focusDigit].y, color, 0.9 + s * 2.0);
        }
    }

    // Draw the 28x28 input revealed down to viewRow with an amber scanline.
    ctx.fillStyle = "#090d14";
    ctx.fillRect(imgLeft, imgTop, imgSize, imgSize);
    if (isActive) {
        const pxSize = imgSize / 28;
        for (let r = 0; r < 28; r++) {
            const unscanned = r > viewRow;
            if (unscanned && state.rnnPlaying) continue;
            for (let c = 0; c < 28; c++) {
                const v = state.lastInput[r * 28 + c];
                if (v <= 0.02) continue;
                const shade = Math.round(v * (unscanned ? 55 : 255));
                ctx.fillStyle = `rgb(${shade},${shade},${shade})`;
                ctx.fillRect(imgLeft + c * pxSize, imgTop + r * pxSize, pxSize + 0.4, pxSize + 0.4);
            }
        }
    }
    if (activeLineRow !== -1) {
        ctx.fillStyle = "rgba(245, 158, 11, 0.28)";
        ctx.fillRect(imgLeft, imgTop + activeLineRow * imgRowPx, imgSize, Math.max(3, imgRowPx));
        ctx.strokeStyle = "#fbbf24";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(imgLeft, imgTop + activeLineRow * imgRowPx, imgSize, Math.max(3, imgRowPx));
    }
    ctx.strokeStyle = isActive ? "#f59e0b" : "#3a3a3a";
    ctx.lineWidth = 1.4;
    ctx.strokeRect(imgLeft, imgTop, imgSize, imgSize);

    // Draw the 28xH GRU hidden memory heatmap up to viewRow.
    ctx.fillStyle = "#080c13";
    ctx.fillRect(memLeft, memTop, memW, memH);
    const unitPx = memW / H;
    for (let t = 0; t < T; t++) {
        const yTop = memTop + t * rowH;
        if (t % 4 === 0 || t === T - 1) {
            ctx.font = "700 8.5px 'Electrolize', Consolas, 'Courier New', monospace";
            ctx.fillStyle = activeLineRow === t ? "#ffffff" : "#7c8ea4";
            ctx.textAlign = "right";
            ctx.fillText(`R${t}`, memLeft - 4, yTop + rowH / 2 + 0.5);
        }
        if (isActive && t <= viewRow) {
            const ht = rnnRes.hAll[t + 1];
            for (let u = 0; u < H; u++) {
                ctx.fillStyle = rnnMemColor(ht[u]);
                ctx.fillRect(memLeft + u * unitPx, yTop, unitPx + 0.35, rowH + 0.35);
            }
        }
    }
    if (activeLineRow !== -1) {
        ctx.strokeStyle = "#ffffff";
        ctx.lineWidth = 1.6;
        ctx.strokeRect(memLeft, memTop + activeLineRow * rowH, memW, rowH);
    }
    ctx.strokeStyle = isActive ? "rgba(245, 158, 11, 0.65)" : "#3a3a3a";
    ctx.lineWidth = 1.3;
    ctx.strokeRect(memLeft, memTop, memW, memH);
    ctx.font = "9px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#7c8ea4";
    ctx.textAlign = "center";
    ctx.fillText(isActive ? "Click to zoom" : "Memory h_t", memCx, memTop + memH + 12);

    // Draw the 28-row update gate z_t bars up to viewRow.
    ctx.fillStyle = "#080c13";
    ctx.fillRect(gateLeft, memTop, gateW, memH);
    for (let t = 0; t < T; t++) {
        const yTop = memTop + t * rowH;
        const z = isActive ? rnnRes.rowUpdateMean[t] : 0;
        const barH = Math.max(2, rowH - 2);
        if (isActive && t <= viewRow) {
            ctx.fillStyle = activeLineRow === t ? "#ffffff" : lerpHex("#78350f", "#fbbf24", z);
            ctx.fillRect(gateLeft + 2, yTop + 1, Math.max(2, (gateW - 4) * z), barH);
        }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.strokeRect(gateLeft, memTop, gateW, memH);

    // Draw the row-by-row prediction timeline up to viewRow.
    ctx.fillStyle = "#080c13";
    ctx.fillRect(mindLeft, memTop, mindW, memH);
    for (let t = 0; t < T; t++) {
        const yTop = memTop + t * rowH;
        const isCurrent = activeLineRow === t;
        if (isActive && t <= viewRow) {
            const g = rnnRes.stepGuess[t];
            const conf = rnnRes.stepProbs[t][g];
            const matchesView = g === viewBest;
            const fillCol = isCurrent ? "#fbbf24" : (matchesView ? "rgba(56, 217, 200, 0.55)" : "rgba(242, 124, 114, 0.48)");
            ctx.fillStyle = fillCol;
            ctx.fillRect(mindLeft + 2, yTop + 1, Math.max(3, (mindW - 22) * conf), Math.max(2, rowH - 2));

            ctx.font = "700 9px 'Electrolize', Consolas, 'Courier New', monospace";
            ctx.fillStyle = isCurrent ? "#ffffff" : (matchesView ? "#5eead4" : "#fca5a5");
            ctx.textAlign = "right";
            ctx.fillText(String(g), mindRight - 5, yTop + rowH / 2 + 0.5);
        }
        if (isCurrent) {
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.3;
            ctx.strokeRect(mindLeft, yTop, mindW, rowH);
        }
    }
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.strokeRect(mindLeft, memTop, mindW, memH);

    // Draw the 0-9 output nodes using the live probabilities at viewRow.
    ctx.textAlign = "center";
    ctx.font = "700 13px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = isActive ? viewProbs[d] : 0;
        const isWinner = d === viewBest;
        const isHovered = hover && hover.type === "output" && hover.index === d;

        if (isWinner || isHovered) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = isHovered ? "#ffffff" : (isScanning ? "#fbbf24" : "#38d9c8");
            ctx.lineWidth = 2;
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
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }

    updateNeuronTooltip();
}

function drawNetwork() {
    const { w, h } = resizeNetCanvas();
    const ctx = netCtx;

    ctx.fillStyle = "#0a1017";
    ctx.fillRect(0, 0, w, h);

    if (state.model.type === "vit") {
        drawVitNetwork(ctx, w, h);
        return;
    }

    if (state.model.type === "rnn") {
        drawRnnNetwork(ctx, w, h);
        return;
    }

    if (state.model.type === "cnn") {
        drawCnnNetwork(ctx, w, h);
        return;
    }

    const H = state.model.H;
    const isActive = state.lastInput !== null && state.lastA1 !== null && state.lastProbs !== null;
    const a1 = state.lastA1;
    const probs = state.lastProbs;
    const bestDigit = isActive ? state.lastPredicted : -1;

    const topY = 58;
    const botY = h - 24;
    const spanY = Math.max(120, botY - topY);

    const gridCell = 22;
    const gridGap = 4;
    const gridSize = gridCell * 4 + gridGap * 3;
    const gridLeft = 22;
    const gridTop = topY + (spanY - gridSize) / 2;
    const inCenterX = gridLeft + gridSize / 2;
    const hidCx = Math.round(w * 0.54);
    const outX = w - 48;

    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.font = "700 10px 'Electrolize', 'Segoe UI', Helvetica, sans-serif";
    ctx.fillStyle = "#9a9a9a";
    ctx.fillText("1. IMAGE", inCenterX, 18);
    ctx.fillText("2. DETECTORS", hidCx, 18);
    ctx.fillText("3. GUESS", outX, 18);

    ctx.font = "10px 'Electrolize', Consolas, 'Courier New', monospace";
    ctx.fillStyle = "#666666";
    ctx.fillText("4×4 regions", inCenterX, 34);
    ctx.fillText(`${H} neurons`, hidCx, 34);
    ctx.fillText("0 - 9", outX, 34);

    const inNodes = [];
    for (let pr = 0; pr < 4; pr++) {
        for (let pc = 0; pc < 4; pc++) {
            const x = gridLeft + pc * (gridCell + gridGap);
            const y = gridTop + pr * (gridCell + gridGap);
            inNodes.push({ x, y, cy: y + gridCell / 2, rx: x + gridCell, size: gridCell });
        }
    }

    const hidNodes = [];
    if (H <= 32) {
        const step = H > 1 ? spanY / (H - 1) : 0;
        const r = Math.min(10, Math.max(5.5, spanY / (H * 3.0)));
        for (let j = 0; j < H; j++) {
            const y = H === 1 ? topY + spanY / 2 : topY + j * step;
            hidNodes.push({ x: hidCx, y, r });
        }
    } else {
        const rows = Math.ceil(H / 2);
        const colGap = 24;
        const step = spanY / Math.max(1, rows - 1);
        const r = Math.min(4.6, Math.max(2.9, spanY / (rows * 2.8)));
        for (let j = 0; j < H; j++) {
            const col = Math.floor(j / rows);
            const row = j % rows;
            hidNodes.push({ x: hidCx - colGap / 2 + col * colGap, y: topY + row * step, r });
        }
    }

    const outNodes = [];
    const outR = 16;
    for (let d = 0; d < 10; d++) {
        outNodes.push({ x: outX, y: topY + 14 + (d * (spanY - 28)) / 9, r: outR });
    }

    state.netLayout = { hidNodes, outNodes };

    const activeCount = isActive ? a1.reduce((acc, v) => acc + (v > 0 ? 1 : 0), 0) : 0;
    netStatusEl.textContent = `${activeCount} / ${H} active`;

    const hover = state.hover;
    if (!isActive) {
        netSummaryEl.textContent = "Draw a digit to watch signals flow from the 4×4 image through active detectors.";
    } else if (hover && hover.type === "output") {
        const d = hover.index;
        netSummaryEl.textContent = `Inspecting digit ${d} (${(probs[d] * 100).toFixed(1)}%): cyan lines boost ${d}, red lines suppress ${d}.`;
    } else if (hover && hover.type === "hidden") {
        netSummaryEl.textContent = `Inspecting Detector #${hover.index + 1}: see the 28×28 shape it looks for and its digit votes.`;
    } else {
        netSummaryEl.textContent = `Winning path: ${activeCount} of ${H} detectors lit up and voted strongest for ${bestDigit} (${(probs[bestDigit] * 100).toFixed(1)}%).`;
    }

    const patches = isActive ? average4x4(state.lastInput) : new Float32Array(16);

    if (!isActive && !(hover && hover.type === "hidden")) {
        const stepH = Math.max(1, Math.floor(H / 12));
        for (let p = 0; p < 16; p += 3) {
            for (let j = 0; j < H; j += stepH * 2) {
                drawCurvedEdge(ctx, inNodes[p].rx, inNodes[p].cy, hidNodes[j].x, hidNodes[j].y, "#17212e", 1);
            }
        }
        for (let j = 0; j < H; j += stepH) {
            for (let d = 0; d < 10; d += 2) {
                drawCurvedEdge(ctx, hidNodes[j].x, hidNodes[j].y, outNodes[d].x - outR, outNodes[d].y, "#17212e", 1);
            }
        }
    } else if (hover && hover.type === "hidden") {
        const j = hover.index;
        const hn = hidNodes[j];
        const wPatch = average4x4(state.model.w1[j]);

        let maxIn = 1e-6;
        for (let p = 0; p < 16; p++) {
            if (Math.abs(wPatch[p]) > maxIn) maxIn = Math.abs(wPatch[p]);
        }
        for (let p = 0; p < 16; p++) {
            const s = Math.abs(wPatch[p]) / maxIn;
            if (s < 0.25) continue;
            const color = wPatch[p] >= 0 ? lerpHex("#1c4a4c", "#5eead4", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, inNodes[p].rx, inNodes[p].cy, hn.x, hn.y, color, 0.9 + s * 1.5);
        }

        let maxOut = 1e-6;
        for (let d = 0; d < 10; d++) {
            if (Math.abs(state.model.w2[d][j]) > maxOut) maxOut = Math.abs(state.model.w2[d][j]);
        }
        for (let d = 0; d < 10; d++) {
            const val = state.model.w2[d][j];
            const s = Math.abs(val) / maxOut;
            const color = val >= 0 ? lerpHex("#1d4f52", "#ffffff", s) : lerpHex("#452125", "#f27c72", s);
            drawCurvedEdge(ctx, hn.x, hn.y, outNodes[d].x - outR, outNodes[d].y, color, 1 + s * 1.8);
        }
    } else if (isActive) {
        const focusDigit = (hover && hover.type === "output") ? hover.index : bestDigit;

        const contribs = [];
        for (let j = 0; j < H; j++) {
            if (a1[j] <= 0) continue;
            contribs.push({ j, val: state.model.w2[focusDigit][j] * a1[j] });
        }

        const posEdges = contribs.filter((e) => e.val > 0).sort((a, b) => b.val - a.val).slice(0, 18);
        const negEdges = contribs.filter((e) => e.val < 0).sort((a, b) => a.val - b.val).slice(0, 8);

        if (!hover) {
            const otherEdges = [];
            for (let d = 0; d < 10; d++) {
                if (d === focusDigit) continue;
                for (let j = 0; j < H; j++) {
                    if (a1[j] <= 0) continue;
                    const val = state.model.w2[d][j] * a1[j];
                    if (val > 0) otherEdges.push({ d, j, val });
                }
            }
            otherEdges.sort((a, b) => b.val - a.val);
            for (let i = 0; i < Math.min(12, otherEdges.length); i++) {
                const e = otherEdges[i];
                drawCurvedEdge(ctx, hidNodes[e.j].x, hidNodes[e.j].y, outNodes[e.d].x - outR, outNodes[e.d].y, "#1b2836", 0.9);
            }
        }

        const inEdges = [];
        for (const edge of posEdges.slice(0, 10)) {
            const wPatch = average4x4(state.model.w1[edge.j]);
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
                drawCurvedEdge(ctx, inNodes[e.p].rx, inNodes[e.p].cy, hidNodes[e.j].x, hidNodes[e.j].y, lerpHex("#1c4a4c", "#5eead4", s), 0.9 + s * 1.1);
            }
        }

        if (negEdges.length > 0) {
            const maxNeg = Math.max(...negEdges.map((e) => -e.val));
            for (let i = negEdges.length - 1; i >= 0; i--) {
                const e = negEdges[i];
                const s = -e.val / maxNeg;
                drawCurvedEdge(ctx, hidNodes[e.j].x, hidNodes[e.j].y, outNodes[focusDigit].x - outR, outNodes[focusDigit].y, lerpHex("#452125", "#f27c72", s), 1 + s * 0.9);
            }
        }

        if (posEdges.length > 0) {
            const maxPos = posEdges[0].val;
            for (let i = posEdges.length - 1; i >= 0; i--) {
                const e = posEdges[i];
                const s = e.val / maxPos;
                drawCurvedEdge(ctx, hidNodes[e.j].x, hidNodes[e.j].y, outNodes[focusDigit].x - outR, outNodes[focusDigit].y, lerpHex("#1f5a5c", "#ffffff", s), 1.1 + s * 1.6);
            }
        }
    }

    let pMax = 0;
    for (let i = 0; i < 16; i++) {
        if (patches[i] > pMax) pMax = patches[i];
    }
    if (pMax === 0) pMax = 1;

    ctx.strokeStyle = "#263344";
    ctx.lineWidth = 1;
    ctx.strokeRect(gridLeft - 4, gridTop - 4, gridSize + 8, gridSize + 8);

    for (let i = 0; i < 16; i++) {
        const n = inNodes[i];
        const val = isActive ? patches[i] / pMax : 0;
        ctx.fillStyle = lerpHex("#111924", "#ffffff", val);
        ctx.strokeStyle = lerpHex("#2c3c4f", "#ffffff", val);
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(n.x, n.y, n.size, n.size, 2);
        ctx.fill();
        ctx.stroke();
    }

    let a1Max = 0;
    if (isActive) {
        for (let j = 0; j < H; j++) {
            if (a1[j] > a1Max) a1Max = a1[j];
        }
    }
    if (a1Max === 0) a1Max = 1;

    for (let j = 0; j < H; j++) {
        const n = hidNodes[j];
        const isHovered = hover && hover.type === "hidden" && hover.index === j;
        let fill = "#111a24";
        let stroke = "#2a394b";

        if (isActive && a1[j] > 0) {
            const t = a1[j] / a1Max;
            fill = t < 0.65
                ? lerpHex("#1e5b5c", "#38d9c8", t / 0.65)
                : lerpHex("#38d9c8", "#ffffff", (t - 0.65) / 0.35);
            stroke = fill;
        }

        if (isHovered) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 3.5, 0, Math.PI * 2);
            ctx.strokeStyle = "#ffffff";
            ctx.lineWidth = 1.8;
            ctx.stroke();
        }

        ctx.beginPath();
        ctx.arc(n.x, n.y, n.r, 0, Math.PI * 2);
        ctx.fillStyle = fill;
        ctx.fill();
        ctx.strokeStyle = stroke;
        ctx.lineWidth = 1;
        ctx.stroke();
    }

    ctx.font = "700 13px 'Electrolize', Consolas, 'Courier New', monospace";
    for (let d = 0; d < 10; d++) {
        const n = outNodes[d];
        const p = isActive ? probs[d] : 0;
        const isWinner = d === bestDigit;
        const isHovered = hover && hover.type === "output" && hover.index === d;

        if (isWinner || isHovered) {
            ctx.beginPath();
            ctx.arc(n.x, n.y, n.r + 4, 0, Math.PI * 2);
            ctx.strokeStyle = isHovered ? "#ffffff" : "#38d9c8";
            ctx.lineWidth = 2;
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
        ctx.lineWidth = 1.5;
        ctx.stroke();

        ctx.fillStyle = txtColor;
        ctx.fillText(String(d), n.x, n.y + 0.5);
    }

    updateNeuronTooltip();
}

netCanvas.addEventListener("mousemove", (e) => {
    if (!state.netLayout) return;
    const rect = netCanvas.getBoundingClientRect();
    const scaleX = rect.width ? (netCanvas.clientWidth / rect.width) : 1;
    const scaleY = rect.height ? (netCanvas.clientHeight / rect.height) : 1;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;

    let nextHover = null;

    for (let d = 0; d < 10; d++) {
        const n = state.netLayout.outNodes[d];
        if (Math.hypot(mx - n.x, my - n.y) <= n.r + 5) {
            nextHover = { type: "output", index: d };
            break;
        }
    }

    if (!nextHover) {
        let bestDist = Infinity;
        let bestIdx = -1;
        for (let j = 0; j < state.netLayout.hidNodes.length; j++) {
            const n = state.netLayout.hidNodes[j];
            if (n.isBox) {
                if (mx >= n.left - 4 && mx <= n.left + n.width + 4 && my >= n.top - 4 && my <= n.top + n.height + 4) {
                    bestIdx = j;
                    break;
                }
            } else {
                const dist = Math.hypot(mx - n.x, my - n.y);
                if (dist <= Math.max(8, n.r + 4) && dist < bestDist) {
                    bestDist = dist;
                    bestIdx = j;
                }
            }
        }
        if (bestIdx !== -1) {
            nextHover = { type: "hidden", index: bestIdx };
        }
    }

    if (!nextHover && state.netLayout.extraPatchBoxes) {
        for (const box of state.netLayout.extraPatchBoxes) {
            if (mx >= box.left && mx <= box.left + box.width && my >= box.top && my <= box.top + box.height) {
                nextHover = { type: "hidden", index: box.patchIdx };
                break;
            }
        }
    }

    const changed =
        (nextHover === null) !== (state.hover === null) ||
        (nextHover && state.hover && (nextHover.type !== state.hover.type || nextHover.index !== state.hover.index));

    if (changed) {
        if (state.model && state.model.type === "rnn" && nextHover && nextHover.type === "hidden" && state.lastRnn) {
            stopRnnPlayback();
            applyRnnRowUI(nextHover.index);
        } else if (state.model && state.model.type === "rnn" && !nextHover && state.lastRnn) {
            applyRnnRowUI(state.rnnPlayRow);
        }
        state.hover = nextHover;
        netCanvas.style.cursor = nextHover ? "pointer" : "default";
        drawNetwork();
    }
});

netCanvas.addEventListener("mouseleave", () => {
    if (state.hover !== null) {
        state.hover = null;
        netCanvas.style.cursor = "default";
        if (state.model && state.model.type === "rnn" && state.lastRnn) {
            applyRnnRowUI(state.rnnPlayRow);
        }
        drawNetwork();
    }
});

netCanvas.addEventListener("click", (e) => {
    if (!state.netLayout) return;

    const rect = netCanvas.getBoundingClientRect();
    const scaleX = rect.width ? (netCanvas.clientWidth / rect.width) : 1;
    const scaleY = rect.height ? (netCanvas.clientHeight / rect.height) : 1;
    const mx = (e.clientX - rect.left) * scaleX;
    const my = (e.clientY - rect.top) * scaleY;

    if (state.model.type === "vit" && state.netLayout.vitClickBoxes && state.lastVit) {
        for (const box of state.netLayout.vitClickBoxes) {
            if (mx >= box.left && mx <= box.left + box.width && my >= box.top && my <= box.top + box.height) {
                openVitModal(box.stage);
                return;
            }
        }
        return;
    }

    if (state.model.type === "rnn" && state.netLayout.rnnClickBoxes && state.lastRnn) {
        for (const box of state.netLayout.rnnClickBoxes) {
            if (mx >= box.left && mx <= box.left + box.width && my >= box.top && my <= box.top + box.height) {
                openRnnModal();
                return;
            }
        }
        return;
    }

    if (!state.netLayout.cnnClickBoxes || state.model.type !== "cnn" || !state.lastCnn) return;

    for (const box of state.netLayout.cnnClickBoxes) {
        if (mx >= box.left && mx <= box.left + box.width && my >= box.top && my <= box.top + box.height) {
            openCnnModal(box.filterIdx, box.stage);
            return;
        }
    }
});

const fitSingleViewport = setupViewportFit({
    getDesignWidth(appEl) {
        if (!compareView.classList.contains("hidden")) return 1140;
        return appEl.classList.contains("cnn-expanded") ? 1520 : 1140;
    },
    onAfterFit() {
        if (state.model && !mainView.classList.contains("hidden")) {
            drawNetwork();
        }
    },
});


// Side-by-side model comparison view.

function clearCompareCanvas() {
    compareDrawCtx.fillStyle = "#000000";
    compareDrawCtx.fillRect(0, 0, CANVAS_PX, CANVAS_PX);
}

const COMPARE_ARCH_GROUPS = [
    { type: "mlp", label: "MLP", dotClass: "is-mlp" },
    { type: "cnn", label: "CNN", dotClass: "is-cnn" },
    { type: "vit", label: "ViT", dotClass: "is-vit" },
    { type: "rnn", label: "RNN (GRU)", dotClass: "is-rnn" }
];

function formatComparePillLabel(m) {
    // Strip the repeated architecture prefix since each model sits under its own architecture column.
    let label = m.name.replace(/^(CNN|ViT|RNN|MLP)\s+/i, "");
    label = label.replace(/\b1 epochs\b/i, "1 epoch");
    return label;
}

function renderComparePills() {
    compareModelPills.innerHTML = "";
    compareModelPills.classList.add("compare-arch-grid");

    COMPARE_ARCH_GROUPS.forEach((group) => {
        const items = [];
        state.models.forEach((m, idx) => {
            if (m.type === group.type) items.push({ m, idx });
        });
        if (items.length === 0) return;

        // Order checkpoints from strongest down to weakest inside each architecture column.
        items.sort((a, b) => {
            const accA = a.m.stats && typeof a.m.stats.training_accuracy === "number" ? a.m.stats.training_accuracy : -1;
            const accB = b.m.stats && typeof b.m.stats.training_accuracy === "number" ? b.m.stats.training_accuracy : -1;
            return accB - accA;
        });

        const col = document.createElement("div");
        col.className = "compare-arch-col";

        const head = document.createElement("div");
        head.className = "compare-arch-head";
        head.innerHTML = `<span class="compare-arch-dot ${group.dotClass}"></span><span>${group.label}</span>`;
        col.appendChild(head);

        const list = document.createElement("div");
        list.className = "compare-arch-list";

        items.forEach(({ m, idx }) => {
            const isSelected = state.compareSelected.has(idx);
            const pill = document.createElement("button");
            pill.type = "button";
            pill.className = "model-pill compare-arch-pill" + (isSelected ? " selected" : "");

            const acc = m.stats && typeof m.stats.training_accuracy === "number"
                ? `${(m.stats.training_accuracy * 100).toFixed(1)}%`
                : "";

            const left = document.createElement("span");
            left.className = "compare-pill-left";
            left.innerHTML = `<span class="pill-dot"></span><span>${formatComparePillLabel(m)}</span>`;

            const right = document.createElement("span");
            right.className = "compare-pill-acc";
            right.textContent = acc;

            pill.appendChild(left);
            pill.appendChild(right);

            pill.addEventListener("click", () => {
                if (state.compareSelected.has(idx)) {
                    state.compareSelected.delete(idx);
                } else {
                    state.compareSelected.add(idx);
                }
                renderComparePills();
                rebuildCompareCards();
                runComparePredict();
                fitSingleViewport();
            });
            list.appendChild(pill);
        });

        col.appendChild(list);
        compareModelPills.appendChild(col);
    });
}

function rebuildCompareCards() {
    compareCards.innerHTML = "";
    state.compareCardRefs = [];

    const archOrder = { mlp: 0, cnn: 1, vit: 2, rnn: 3 };
    const chosen = Array.from(state.compareSelected).sort((a, b) => {
        const ma = state.models[a];
        const mb = state.models[b];
        const oa = archOrder[ma.type] ?? 9;
        const ob = archOrder[mb.type] ?? 9;
        if (oa !== ob) return oa - ob;
        return a - b;
    });
    if (chosen.length === 0) {
        compareCards.innerHTML = `<div class="compare-empty">Select at least one model above to start comparing.</div>`;
        return;
    }

    for (const idx of chosen) {
        const m = state.compareModels[idx];
        const s = m.stats;
        const sizeMeta = m.type === "vit"
            ? `${fmtInt(s.num_patches)} patches, D=${fmtInt(s.embed_dim)} (ViT)`
            : (m.type === "rnn"
                ? `${fmtInt(s.hidden_size)} hidden (GRU)`
                : (m.type === "cnn"
                    ? `${fmtInt(s.filters)} filters (CNN)`
                    : `${fmtInt(s.hidden_neurons)} neurons (MLP)`));
        const meta = `${sizeMeta}, ${fmtInt(s.training_iterations)} epochs, ${fmtPct(s.training_accuracy)}`;

        const card = document.createElement("div");
        card.className = "compare-card";
        card.innerHTML = `
            <div class="compare-card-head">
                <div class="compare-card-name">${m.name}</div>
                <div class="compare-card-meta">${meta}</div>
            </div>
            <div class="compare-card-result">
                <span class="compare-card-digit">-</span>
                <span class="compare-card-conf">waiting...</span>
            </div>
            <div class="compare-card-bars"></div>
        `;

        const barsWrap = card.querySelector(".compare-card-bars");
        const miniBars = [];
        for (let d = 0; d < 10; d++) {
            const row = document.createElement("div");
            row.className = "mini-bar-row";
            row.innerHTML = `
                <span class="mini-bar-digit">${d}</span>
                <div class="mini-bar-track"><div class="mini-bar-fill"></div></div>
                <span class="mini-bar-pct">0.0%</span>
            `;
            barsWrap.appendChild(row);
            miniBars.push({
                row,
                fill: row.querySelector(".mini-bar-fill"),
                pct: row.querySelector(".mini-bar-pct"),
            });
        }

        compareCards.appendChild(card);
        state.compareCardRefs.push({
            idx,
            digitEl: card.querySelector(".compare-card-digit"),
            confEl: card.querySelector(".compare-card-conf"),
            miniBars,
        });
    }
}

function runComparePredict() {
    const x = canvasToInput(compareDrawCtx);
    renderPreviewTo(comparePreviewCtx, x);

    let maxX = 0;
    for (let i = 0; i < 784; i++) {
        if (x[i] > maxX) maxX = x[i];
    }

    compareVerdict.classList.remove("agree", "disagree");

    if (state.compareCardRefs.length === 0) {
        compareVerdict.textContent = "Pick models above to compare them side-by-side.";
        return;
    }

    if (maxX === 0) {
        compareVerdict.textContent = "Draw a digit to start comparing models.";
        for (const ref of state.compareCardRefs) {
            ref.digitEl.textContent = "-";
            ref.confEl.textContent = "waiting...";
            for (let d = 0; d < 10; d++) {
                ref.miniBars[d].row.classList.remove("best");
                ref.miniBars[d].fill.style.width = "0%";
                ref.miniBars[d].pct.textContent = "0.0%";
            }
        }
        return;
    }

    const predictions = [];
    for (const ref of state.compareCardRefs) {
        const model = state.compareModels[ref.idx];
        const { a2 } = forwardProp(model, x);

        let best = 0;
        for (let d = 1; d < 10; d++) {
            if (a2[d] > a2[best]) best = d;
        }
        predictions.push(best);

        ref.digitEl.textContent = String(best);
        ref.confEl.textContent = `${(a2[best] * 100).toFixed(1)}%`;

        for (let d = 0; d < 10; d++) {
            const pct = a2[d] * 100;
            ref.miniBars[d].row.classList.toggle("best", d === best);
            ref.miniBars[d].fill.style.width = `${Math.max(1, pct).toFixed(1)}%`;
            ref.miniBars[d].pct.textContent = `${pct.toFixed(1)}%`;
        }
    }

    const unique = new Set(predictions);
    if (predictions.length === 1) {
        compareVerdict.textContent = `1 model selected: predicted ${predictions[0]}. Pick another model above to battle!`;
    } else if (unique.size === 1) {
        compareVerdict.classList.add("agree");
        compareVerdict.textContent = `All ${predictions.length} models agree: ${predictions[0]}`;
    } else {
        compareVerdict.classList.add("disagree");
        compareVerdict.textContent = `Models disagree! Guesses: ${Array.from(unique).join(" vs ")}`;
    }
}

function getCompareCoords(e) {
    const rect = compareDrawCanvas.getBoundingClientRect();
    return {
        x: ((e.clientX - rect.left) / rect.width) * CANVAS_PX,
        y: ((e.clientY - rect.top) / rect.height) * CANVAS_PX,
    };
}

function paintCompareStroke(pos, erasing) {
    const color = erasing ? "#000000" : "#ffffff";
    compareDrawCtx.strokeStyle = color;
    compareDrawCtx.fillStyle = color;
    compareDrawCtx.lineWidth = BRUSH_RADIUS * 2;
    compareDrawCtx.lineCap = "round";
    compareDrawCtx.lineJoin = "round";

    if (state.compareLastPos) {
        compareDrawCtx.beginPath();
        compareDrawCtx.moveTo(state.compareLastPos.x, state.compareLastPos.y);
        compareDrawCtx.lineTo(pos.x, pos.y);
        compareDrawCtx.stroke();
    }

    compareDrawCtx.beginPath();
    compareDrawCtx.arc(pos.x, pos.y, BRUSH_RADIUS, 0, Math.PI * 2);
    compareDrawCtx.fill();

    state.compareLastPos = pos;
    if (state.compareTimer === null) {
        state.compareTimer = setTimeout(() => {
            state.compareTimer = null;
            runComparePredict();
        }, 40);
    }
}

compareDrawCanvas.addEventListener("contextmenu", (e) => e.preventDefault());

compareDrawCanvas.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.button !== 2) return;
    e.preventDefault();
    compareDrawCanvas.setPointerCapture(e.pointerId);
    state.compareDrawing = true;
    state.compareErasing = e.button === 2;
    state.compareLastPos = null;
    paintCompareStroke(getCompareCoords(e), state.compareErasing);
});

compareDrawCanvas.addEventListener("pointermove", (e) => {
    if (!state.compareDrawing) return;
    e.preventDefault();
    paintCompareStroke(getCompareCoords(e), state.compareErasing);
});

function finishCompareStroke() {
    if (!state.compareDrawing) return;
    state.compareDrawing = false;
    state.compareLastPos = null;
    if (state.compareTimer !== null) {
        clearTimeout(state.compareTimer);
        state.compareTimer = null;
    }
    runComparePredict();
}

compareDrawCanvas.addEventListener("pointerup", finishCompareStroke);
compareDrawCanvas.addEventListener("pointercancel", finishCompareStroke);

compareClearBtn.addEventListener("click", () => {
    if (state.compareTimer !== null) {
        clearTimeout(state.compareTimer);
        state.compareTimer = null;
    }
    clearCompareCanvas();
    state.compareLastPos = null;
    runComparePredict();
});

function openCompareView() {
    stopRnnPlayback();
    closeCorrectPopup();
    closeModelMenu();
    mainHeader.classList.add("hidden");
    mainView.classList.add("hidden");
    compareView.classList.remove("hidden");

    compareDrawCtx.drawImage(drawCanvas, 0, 0);
    renderComparePills();
    rebuildCompareCards();
    runComparePredict();
    fitSingleViewport();
}

function closeCompareView() {
    if (state.directCompareEntry) {
        window.location.href = "homepage.html";
        return;
    }
    compareView.classList.add("hidden");
    mainHeader.classList.remove("hidden");
    mainView.classList.remove("hidden");
    fitSingleViewport();
}

openCompareBtn.addEventListener("click", openCompareView);
backToMainBtn.addEventListener("click", closeCompareView);


// Startup

function initSinglePage() {
    clearDrawCanvas();
    clearCompareCanvas();

    try {
        const saved = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
        if (Array.isArray(saved)) state.savedSamples = saved;
    } catch (_) {
        state.savedSamples = [];
    }

    try {
        const savedHist = JSON.parse(localStorage.getItem(HISTORY_STORAGE_KEY) || "[]");
        if (Array.isArray(savedHist)) state.history = savedHist.slice(0, HISTORY_MAX_ITEMS);
    } catch (_) {
        state.history = [];
    }
    updateHistoryBadge();

    if (state.models.length === 0) {
        confTextEl.textContent = "No models found - run python web/export_models.py";
        document.documentElement.classList.remove("page-loading");
        return;
    }

    state.activeIndex = getSavedModelIndex(state.models.length);
    state.model = cloneModel(state.models[state.activeIndex]);
    state.compareModels = state.models.map(cloneModel);

    // Pick my strongest and weakest models by default when Compare Mode opens.
    state.compareSelected.add(0);
    if (state.models.length > 1) state.compareSelected.add(state.models.length - 1);

    updateStatsPanel();
    renderPreviewTo(previewCtx, new Float32Array(784));
    renderPreviewTo(comparePreviewCtx, new Float32Array(784));

    // If I came here from benchmarks.html via Inspect in Sandbox, preload that exact MNIST test digit.
    try {
        const rawPreload = sessionStorage.getItem("mnist_preload_digit");
        if (rawPreload) {
            sessionStorage.removeItem("mnist_preload_digit");
            const preload = JSON.parse(rawPreload);
            if (preload && typeof preload.b64 === "string") {
                const bin = atob(preload.b64);
                const off = document.createElement("canvas");
                off.width = 28;
                off.height = 28;
                const oCtx = off.getContext("2d");
                const imgData = oCtx.createImageData(28, 28);
                for (let i = 0; i < 784; i++) {
                    const v = bin.charCodeAt(i);
                    const k = i * 4;
                    imgData.data[k] = v;
                    imgData.data[k + 1] = v;
                    imgData.data[k + 2] = v;
                    imgData.data[k + 3] = 255;
                }
                oCtx.putImageData(imgData, 0, 0);
                clearDrawCanvas();
                drawCtx.save();
                drawCtx.imageSmoothingEnabled = true;
                drawCtx.drawImage(off, 0, 0, CANVAS_PX, CANVAS_PX);
                drawCtx.restore();
                runPredict({ animateRnn: true });
            }
        }
    } catch (_) {
        // Ignore if sessionStorage is unavailable or the payload is malformed.
    }

    const openCompareDirectly = window.location.hash === "#compare" || new URLSearchParams(window.location.search).get("compare") === "1";
    if (openCompareDirectly) {
        state.directCompareEntry = true;
        backToMainBtn.textContent = "Home";
        openCompareView();
    } else {
        fitSingleViewport();
        initSpotlightGuide(GUIDE_STEPS);
    }
    document.documentElement.classList.remove("page-loading");
}


// Spotlight walkthrough items shown when single.html opens.

const GUIDE_STEPS = [
    {
        targetIds: ["drawCanvasFrame"],
        title: "Your drawing Canvas",
        text: "Left-click and drag inside this box to draw any digit from 0 to 9. Right-click to erase."
    },
    {
        targetIds: ["previewCanvasFrame"],
        title: "A preview of what the model sees",
        text: "Your drawing is automatically centered and shrunk down to this 28x28 pixel grid. This is the exact image the neural network sees."
    },
    {
        targetIds: ["clearBtn"],
        title: "Clear the Canvas",
        text: "Click Clear anytime to wipe the canvas and test a new handwritten digit. Clearing automatically saves your previous drawing to History."
    },
    {
        targetIds: ["openHistoryBtn"],
        title: "Drawing History",
        text: "Click History to review every drawing you cleared, along with its 28x28 model input, the model's prediction, and which model was used. You can also reload any past drawing onto the canvas."
    },
    {
        targetIds: ["predictionPanel", "confidencePanel"],
        title: "Prediction and Confidence",
        text: "See the model's live guess and how confident it is for every digit from 0 to 9. If it guesses wrong, click 'Wrong guess?' to teach it on the spot."
    },
    {
        targetIds: ["modelPanel"],
        title: "Models and Stats",
        text: "Switch between models trained with different sizes and epochs, and inspect how each model was trained."
    },
    {
        targetIds: ["netPanel"],
        title: "Live Neural Network",
        text: "Watch your neural network come to life. Hover over any hidden neuron to inspect what pattern it detects."
    }
];

initSinglePage();
