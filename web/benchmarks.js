/* benchmarks.js - Drives the confusion matrix, mistake explorer, and accuracy-vs-size chart on benchmarks.html using my precomputed benchmarks_data.js results. */

(function initBenchmarksPage() {
    "use strict";

    const DATA = window.MNIST_BENCHMARKS;
    if (!DATA || !Array.isArray(DATA.models) || DATA.models.length === 0) {
        const sub = document.querySelector(".bm-subtitle");
        if (sub) sub.textContent = "Benchmark data missing. Run python3 web/export_benchmarks.py to generate web/benchmarks_data.js.";
        return;
    }

    const ARCH_ORDER = ["mlp", "cnn", "vit", "rnn"];
    const ARCH_META = {
        mlp: { label: "MLP", color: "#e07070" },
        cnn: { label: "CNN", color: "#4cc9f0" },
        vit: { label: "ViT", color: "#a78bfa" },
        rnn: { label: "RNN", color: "#e0a938" }
    };

    // Grab the page elements I need to update.
    const archTabsEl = document.getElementById("bmArchTabs");
    const tierTabsEl = document.getElementById("bmTierTabs");
    const metricToggleEl = document.getElementById("bmMetricToggle");
    const explorerTabsEl = document.getElementById("bmExplorerTabs");

    const kpiTestAcc = document.getElementById("kpiTestAcc");
    const kpiTrainDelta = document.getElementById("kpiTrainDelta");
    const kpiErrors = document.getElementById("kpiErrors");
    const kpiLoss = document.getElementById("kpiLoss");
    const kpiWorstCard = document.getElementById("kpiWorstCard");
    const kpiWorstPair = document.getElementById("kpiWorstPair");
    const kpiWorstSub = document.getElementById("kpiWorstSub");
    const kpiParams = document.getElementById("kpiParams");
    const kpiFlops = document.getElementById("kpiFlops");

    const cmTitle = document.getElementById("cmTitle");
    const cmGrid = document.getElementById("cmGrid");
    const cmReadout = document.getElementById("cmReadout");

    const explorerSub = document.getElementById("explorerSub");
    const spotlightCanvas = document.getElementById("bmSpotlightCanvas");
    const spotlightCtx = spotlightCanvas.getContext("2d");
    const spotlightIdxEl = document.getElementById("bmSpotlightIdx");
    const spotlightHeadlineEl = document.getElementById("bmSpotlightHeadline");
    const verdictGridEl = document.getElementById("bmVerdictGrid");
    const openSandboxBtn = document.getElementById("bmOpenSandboxBtn");

    const galleryLabelEl = document.getElementById("bmGalleryLabel");
    const galleryCountEl = document.getElementById("bmGalleryCount");
    const galleryEl = document.getElementById("bmGallery");

    const tableBodyEl = document.getElementById("bmTableBody");
    const chartWrap = document.getElementById("bmChartWrap");
    const chartCanvas = document.getElementById("bmEfficiencyCanvas");
    const chartCtx = chartCanvas.getContext("2d");
    const chartTooltip = document.getElementById("bmChartTooltip");

    const pixelCache = new Map();
    function getSamplePixels(testIdx) {
        const key = String(testIdx);
        if (pixelCache.has(key)) return pixelCache.get(key);
        const entry = DATA.samples[key];
        if (!entry || !entry.b64) return null;
        const bin = atob(entry.b64);
        const out = new Uint8Array(784);
        for (let i = 0; i < 784; i++) {
            out[i] = bin.charCodeAt(i);
        }
        pixelCache.set(key, out);
        return out;
    }

    function drawDigitToCanvas(ctx, pixels) {
        const img = ctx.createImageData(28, 28);
        const d = img.data;
        for (let i = 0; i < 784; i++) {
            const v = pixels[i];
            const k = i * 4;
            d[k] = v;
            d[k + 1] = v;
            d[k + 2] = v;
            d[k + 3] = 255;
        }
        ctx.putImageData(img, 0, 0);
    }

    function fmtParams(p) {
        if (p >= 1000000) return (p / 1000000).toFixed(2) + "M";
        if (p >= 1000) return (p / 1000).toFixed(1) + "k";
        return String(p);
    }

    function findModel(arch, tier) {
        return (
            DATA.models.find((m) => m.type === arch && m.tier === tier) ||
            DATA.models.find((m) => m.type === arch) ||
            DATA.models[0]
        );
    }

    const sortedByTest = DATA.models.slice().sort((a, b) => b.testAcc - a.testAcc);
    const initialModel = sortedByTest[0];

    const state = {
        model: initialModel,
        cmMode: "count",
        selectedCell: {
            trueDigit: initialModel.worstPair.true,
            predDigit: initialModel.worstPair.pred
        },
        explorerTab: "cell",
        activeSampleIdx: null,
        chartPoints: []
    };

    function getActiveVote(sampleEntry, model) {
        if (!sampleEntry) return null;
        if (model.tier === "best" && sampleEntry.best && sampleEntry.best[model.type]) {
            const v = sampleEntry.best[model.type];
            return { pred: v[0], conf: v[1] };
        }
        if (sampleEntry.extra && sampleEntry.extra[model.id]) {
            const v = sampleEntry.extra[model.id];
            return { pred: v[0], conf: v[1] };
        }
        if (sampleEntry.best && sampleEntry.best[model.type]) {
            const v = sampleEntry.best[model.type];
            return { pred: v[0], conf: v[1] };
        }
        return null;
    }

    function getExplorerList() {
        const m = state.model;
        if (state.explorerTab === "cell") {
            const { trueDigit, predDigit } = state.selectedCell;
            if (trueDigit === predDigit) {
                const out = [];
                for (let p = 0; p < 10; p++) {
                    if (p === trueDigit) continue;
                    const arr = m.cellSamples[`${trueDigit}_${p}`];
                    if (arr) out.push(...arr);
                }
                return {
                    title: `Mistakes on real digit ${trueDigit}`,
                    sub: `Showing stored test drawings of "${trueDigit}" that ${m.name} misread.`,
                    list: out
                };
            }
            const arr = m.cellSamples[`${trueDigit}_${predDigit}`] || [];
            const totalErrs = m.cm[trueDigit][predDigit];
            return {
                title: `Real ${trueDigit} guessed as ${predDigit}`,
                sub: totalErrs > arr.length
                    ? `Top ${arr.length} most confident mistakes out of ${totalErrs} in this square.`
                    : `All ${arr.length} test digits where this model mistook a ${trueDigit} for a ${predDigit}.`,
                list: arr
            };
        }

        if (state.explorerTab === "blunders") {
            return {
                title: `Most confident wrong guesses`,
                sub: `Digits where ${m.name} was very sure of its answer, yet got it wrong.`,
                list: m.topBlunders || []
            };
        }

        if (state.explorerTab === "consensus") {
            return {
                title: `Fooled all 4 best models (${DATA.consensusTotal} total in MNIST)`,
                sub: `The hardest handwritten digits in the 10,000-image test set: every architecture missed these.`,
                list: DATA.consensusFailures || []
            };
        }

        return {
            title: `Where architectures disagree`,
            sub: `Digits that some architectures got right with high confidence while others failed.`,
            list: DATA.disagreements || []
        };
    }

    function selectModel(model) {
        state.model = model;
        state.selectedCell = {
            trueDigit: model.worstPair.true,
            predDigit: model.worstPair.pred
        };
        if (state.explorerTab === "cell" || state.explorerTab === "blunders") {
            state.activeSampleIdx = null;
        }
        renderAll();
    }

    function renderHeaderControls() {
        archTabsEl.querySelectorAll(".bm-seg-btn").forEach((btn) => {
            btn.classList.toggle("is-active", btn.dataset.arch === state.model.type);
        });
        tierTabsEl.querySelectorAll(".bm-seg-btn").forEach((btn) => {
            btn.classList.toggle("is-active", btn.dataset.tier === state.model.tier);
        });
        metricToggleEl.querySelectorAll("button").forEach((btn) => {
            btn.classList.toggle("is-active", btn.dataset.mode === state.cmMode);
        });
        explorerTabsEl.querySelectorAll(".bm-mode-tab").forEach((btn) => {
            btn.classList.toggle("is-active", btn.dataset.tab === state.explorerTab);
        });
    }

    function renderKpis() {
        const m = state.model;
        const correct = DATA.testCount - m.testErrors;
        kpiTestAcc.textContent = (m.testAcc * 100).toFixed(2) + "%";
        kpiTrainDelta.textContent = `${correct.toLocaleString()} correct out of 10,000`;

        kpiErrors.textContent = m.testErrors.toLocaleString();
        kpiLoss.textContent = `${((m.testErrors / DATA.testCount) * 100).toFixed(2)}% error rate, loss ${m.testLoss.toFixed(3)}`;

        kpiWorstPair.textContent = `${m.worstPair.true} → ${m.worstPair.pred}`;
        kpiWorstSub.textContent = `${m.worstPair.count} times (click to inspect)`;

        kpiParams.textContent = fmtParams(m.params) + " weights";
        const ep = m.epochs || "?";
        kpiFlops.textContent = `Trained for ${ep} ${ep === 1 ? "epoch" : "epochs"}`;
    }

    function renderConfusionMatrix() {
        const m = state.model;
        cmTitle.textContent = `Confusion Matrix - ${m.name}`;

        let maxOff = 1;
        for (let t = 0; t < 10; t++) {
            for (let p = 0; p < 10; p++) {
                if (t !== p && m.cm[t][p] > maxOff) maxOff = m.cm[t][p];
            }
        }

        cmGrid.innerHTML = "";

        const corner = document.createElement("div");
        corner.className = "bm-cm-hdr";
        cmGrid.appendChild(corner);

        for (let p = 0; p < 10; p++) {
            const h = document.createElement("div");
            h.className = "bm-cm-hdr";
            h.textContent = String(p);
            cmGrid.appendChild(h);
        }

        for (let t = 0; t < 10; t++) {
            const rowLbl = document.createElement("div");
            rowLbl.className = "bm-cm-row-lbl";
            rowLbl.textContent = String(t);
            cmGrid.appendChild(rowLbl);

            const support = m.perClass[t].support || 1;
            for (let p = 0; p < 10; p++) {
                const count = m.cm[t][p];
                const pct = (count / support) * 100;
                const isDiag = t === p;
                const isSelected = state.selectedCell.trueDigit === t && state.selectedCell.predDigit === p;

                const cell = document.createElement("button");
                cell.type = "button";
                cell.className = "bm-cm-cell";
                if (count === 0) cell.classList.add("is-zero");
                if (isSelected) cell.classList.add("is-selected");

                if (isDiag) {
                    const ratio = count / support;
                    const alpha = (0.14 + Math.pow(ratio, 3) * 0.40).toFixed(2);
                    cell.style.background = `rgba(76, 201, 240, ${alpha})`;
                    cell.style.borderColor = `rgba(76, 201, 240, ${(0.20 + ratio * 0.34).toFixed(2)})`;
                    cell.style.color = "#f2f2f2";
                } else if (count > 0) {
                    const heat = Math.pow(count / maxOff, 0.62);
                    const alpha = (0.15 + heat * 0.72).toFixed(2);
                    cell.style.background = `rgba(224, 82, 82, ${alpha})`;
                    cell.style.borderColor = `rgba(224, 82, 82, ${(0.28 + heat * 0.56).toFixed(2)})`;
                    cell.style.color = heat > 0.45 ? "#ffffff" : "#ffb5b5";
                }

                cell.textContent = state.cmMode === "pct"
                    ? (count === 0 ? "-" : (isDiag ? pct.toFixed(0) + "%" : pct.toFixed(1) + "%"))
                    : (count === 0 ? "-" : String(count));

                cell.addEventListener("mouseenter", () => {
                    if (isDiag) {
                        const pc = m.perClass[t];
                        cmReadout.textContent = `Real ${t}: ${count} of ${support} correct (${(pc.recall * 100).toFixed(1)}% recall, ${(pc.precision * 100).toFixed(1)}% precision)`;
                    } else {
                        cmReadout.textContent = `Real ${t}, guessed ${p}: ${count} mistake${count === 1 ? "" : "s"} (${pct.toFixed(1)}% of all ${t}s)`;
                    }
                });

                cell.addEventListener("click", () => {
                    if (count === 0) return;
                    state.selectedCell = { trueDigit: t, predDigit: p };
                    state.explorerTab = "cell";
                    state.activeSampleIdx = null;
                    renderAll();
                });

                cmGrid.appendChild(cell);
            }
        }

        const st = state.selectedCell.trueDigit;
        const sp = state.selectedCell.predDigit;
        const sc = m.cm[st][sp];
        const sup = m.perClass[st].support || 1;
        cmReadout.textContent = st === sp
            ? `Real ${st}: ${sc} of ${sup} correct (${(m.perClass[st].recall * 100).toFixed(1)}% recall)`
            : `Real ${st}, guessed ${sp}: ${sc} mistake${sc === 1 ? "" : "s"} (${((sc / sup) * 100).toFixed(1)}% of all ${st}s)`;
    }

    function renderSpotlight(testIdx) {
        if (testIdx == null || !DATA.samples[String(testIdx)]) {
            spotlightCtx.fillStyle = "#000000";
            spotlightCtx.fillRect(0, 0, 28, 28);
            spotlightIdxEl.textContent = "Test #--";
            spotlightHeadlineEl.textContent = "No mistakes in this selection";
            verdictGridEl.innerHTML = "";
            openSandboxBtn.disabled = true;
            return;
        }

        const entry = DATA.samples[String(testIdx)];
        const pixels = getSamplePixels(testIdx);
        if (pixels) drawDigitToCanvas(spotlightCtx, pixels);

        spotlightIdxEl.textContent = `Test #${testIdx}`;
        const activeVote = getActiveVote(entry, state.model);
        const isCorrect = activeVote && activeVote.pred === entry.label;

        if (activeVote) {
            spotlightHeadlineEl.innerHTML = `
                <span>Real <strong>${entry.label}</strong></span>
                <span style="color:#555;">→</span>
                <span class="${isCorrect ? "" : "bm-wrong-pill"}">Guessed ${activeVote.pred} (${(activeVote.conf * 100).toFixed(0)}%)</span>
            `;
        } else {
            spotlightHeadlineEl.innerHTML = `<span>Real digit <strong>${entry.label}</strong></span>`;
        }

        verdictGridEl.innerHTML = "";
        ARCH_ORDER.forEach((arch) => {
            const v = entry.best && entry.best[arch];
            if (!v) return;
            const ok = v[0] === entry.label;
            const cell = document.createElement("div");
            cell.className = "bm-verdict-cell " + (ok ? "is-ok" : "is-fail");
            cell.innerHTML = `
                <div class="bm-verdict-arch ${arch}">
                    <span>${ARCH_META[arch].label}</span>
                    <span>${ok ? "✓" : "✗"}</span>
                </div>
                <div class="bm-verdict-pred">${v[0]}</div>
                <div class="bm-verdict-conf">${(v[1] * 100).toFixed(0)}% sure</div>
            `;
            verdictGridEl.appendChild(cell);
        });

        openSandboxBtn.disabled = false;
    }

    function renderExplorer() {
        const info = getExplorerList();
        explorerSub.textContent = info.sub;
        galleryLabelEl.textContent = info.title;
        galleryCountEl.textContent = `${info.list.length} digit${info.list.length === 1 ? "" : "s"}`;

        if (info.list.length > 0 && (state.activeSampleIdx == null || !info.list.includes(state.activeSampleIdx))) {
            state.activeSampleIdx = info.list[0];
        } else if (info.list.length === 0) {
            state.activeSampleIdx = null;
        }

        renderSpotlight(state.activeSampleIdx);

        galleryEl.innerHTML = "";
        if (info.list.length === 0) {
            const empty = document.createElement("div");
            empty.className = "bm-empty-msg";
            empty.textContent = "No mistakes stored for this square. Click any red square in the matrix on the left.";
            galleryEl.appendChild(empty);
            return;
        }

        info.list.forEach((testIdx) => {
            const entry = DATA.samples[String(testIdx)];
            const pixels = getSamplePixels(testIdx);
            if (!entry || !pixels) return;

            const tile = document.createElement("button");
            tile.type = "button";
            tile.className = "bm-sample-tile" + (testIdx === state.activeSampleIdx ? " is-selected" : "");

            const cv = document.createElement("canvas");
            cv.width = 28;
            cv.height = 28;
            cv.className = "bm-sample-canvas";
            drawDigitToCanvas(cv.getContext("2d"), pixels);

            const vote = getActiveVote(entry, state.model);
            const cap = document.createElement("div");
            cap.className = "bm-sample-caption";
            if (vote) {
                const wrongCls = vote.pred !== entry.label ? "err-dig" : "";
                cap.innerHTML = `${entry.label}→<span class="${wrongCls}">${vote.pred}</span> (${(vote.conf * 100).toFixed(0)}%)`;
            } else {
                cap.textContent = `Real ${entry.label}`;
            }

            tile.appendChild(cv);
            tile.appendChild(cap);
            tile.addEventListener("click", () => {
                state.activeSampleIdx = testIdx;
                renderSpotlight(testIdx);
                galleryEl.querySelectorAll(".bm-sample-tile").forEach((el) => el.classList.remove("is-selected"));
                tile.classList.add("is-selected");
            });

            galleryEl.appendChild(tile);
        });
    }

    function renderLeaderboardTable() {
        tableBodyEl.innerHTML = "";
        sortedByTest.forEach((m) => {
            const tr = document.createElement("tr");
            if (m.id === state.model.id) tr.classList.add("is-active");
            tr.innerHTML = `
                <td><span class="bm-arch-pill"><span class="bm-arch-dot bm-dot-${m.type}"></span>${ARCH_META[m.type].label}</span></td>
                <td>${m.name}</td>
                <td class="num">${fmtParams(m.params)}</td>
                <td class="num">${typeof m.trainAcc === "number" ? (m.trainAcc * 100).toFixed(1) + "%" : "--"}</td>
                <td class="num bm-acc-strong">${(m.testAcc * 100).toFixed(2)}%</td>
                <td class="num">${m.testErrors.toLocaleString()}</td>
            `;
            tr.addEventListener("click", () => selectModel(m));
            tableBodyEl.appendChild(tr);
        });
    }

    function renderEfficiencyChart() {
        const rect = chartCanvas.getBoundingClientRect();
        const cssW = Math.max(320, Math.round(rect.width || 480));
        const cssH = Math.max(280, Math.round(rect.height || 310));
        const dpr = Math.min(window.devicePixelRatio || 1, 2);

        if (chartCanvas.width !== Math.round(cssW * dpr) || chartCanvas.height !== Math.round(cssH * dpr)) {
            chartCanvas.width = Math.round(cssW * dpr);
            chartCanvas.height = Math.round(cssH * dpr);
        }

        chartCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
        chartCtx.clearRect(0, 0, cssW, cssH);

        const padL = 50;
        const padR = 24;
        const padT = 22;
        const padB = 40;
        const plotW = cssW - padL - padR;
        const plotH = cssH - padT - padB;

        const minLogP = Math.log10(700);
        const maxLogP = Math.log10(140000);
        const minAcc = 50;
        const maxAcc = 100;

        const xOf = (p) => padL + ((Math.log10(Math.max(700, p)) - minLogP) / (maxLogP - minLogP)) * plotW;
        const yOf = (accPct) => padT + (1 - (accPct - minAcc) / (maxAcc - minAcc)) * plotH;

        chartCtx.strokeStyle = "rgba(255, 255, 255, 0.07)";
        chartCtx.lineWidth = 1;
        chartCtx.font = '500 10.5px "Electrolize", Consolas, "Courier New", monospace';
        chartCtx.fillStyle = "#6e6e6e";

        [50, 60, 70, 80, 90, 100].forEach((v) => {
            const y = Math.round(yOf(v)) + 0.5;
            chartCtx.beginPath();
            chartCtx.moveTo(padL, y);
            chartCtx.lineTo(padL + plotW, y);
            chartCtx.stroke();
            chartCtx.textAlign = "right";
            chartCtx.textBaseline = "middle";
            chartCtx.fillText(v + "%", padL - 8, y);
        });

        [1000, 3000, 10000, 30000, 100000].forEach((p) => {
            const x = Math.round(xOf(p)) + 0.5;
            chartCtx.beginPath();
            chartCtx.moveTo(x, padT);
            chartCtx.lineTo(x, padT + plotH);
            chartCtx.stroke();
            chartCtx.textAlign = "center";
            chartCtx.textBaseline = "top";
            chartCtx.fillText(fmtParams(p), x, padT + plotH + 7);
        });

        chartCtx.strokeStyle = "rgba(255, 255, 255, 0.24)";
        chartCtx.beginPath();
        chartCtx.moveTo(padL, padT);
        chartCtx.lineTo(padL, padT + plotH);
        chartCtx.lineTo(padL + plotW, padT + plotH);
        chartCtx.stroke();

        chartCtx.font = '500 11px "Electrolize", "Segoe UI", Helvetica, Arial, sans-serif';
        chartCtx.fillStyle = "#7c7c7c";
        chartCtx.textAlign = "center";
        chartCtx.fillText("Model size (number of weights)", padL + plotW * 0.5, cssH - 12);

        ARCH_ORDER.forEach((arch) => {
            const pts = DATA.models
                .filter((m) => m.type === arch)
                .sort((a, b) => a.params - b.params);
            if (pts.length < 2) return;
            chartCtx.strokeStyle = ARCH_META[arch].color;
            chartCtx.globalAlpha = 0.35;
            chartCtx.lineWidth = 1.4;
            chartCtx.beginPath();
            pts.forEach((m, idx) => {
                const x = xOf(m.params);
                const y = yOf(m.testAcc * 100);
                if (idx === 0) chartCtx.moveTo(x, y);
                else chartCtx.lineTo(x, y);
            });
            chartCtx.stroke();
            chartCtx.globalAlpha = 1;
        });

        state.chartPoints = [];
        DATA.models.forEach((m) => {
            const x = xOf(m.params);
            const y = yOf(m.testAcc * 100);
            const isSel = m.id === state.model.id;
            const col = ARCH_META[m.type].color;

            state.chartPoints.push({ x, y, model: m });

            if (isSel) {
                chartCtx.strokeStyle = "#ffffff";
                chartCtx.lineWidth = 1.6;
                chartCtx.beginPath();
                chartCtx.arc(x, y, 8.5, 0, Math.PI * 2);
                chartCtx.stroke();
            }

            chartCtx.fillStyle = col;
            chartCtx.beginPath();
            chartCtx.arc(x, y, m.tier === "best" ? 5 : 3.8, 0, Math.PI * 2);
            chartCtx.fill();

            if (m.tier === "best") {
                chartCtx.font = '600 10px "Electrolize", Consolas, "Courier New", monospace';
                chartCtx.fillStyle = isSel ? "#ffffff" : col;
                chartCtx.textAlign = x > padL + plotW * 0.72 ? "right" : "left";
                chartCtx.textBaseline = "middle";
                const dx = x > padL + plotW * 0.72 ? -10 : 10;
                const dy = m.type === "cnn" ? -8 : (m.type === "vit" ? 10 : 0);
                chartCtx.fillText(`${ARCH_META[m.type].label} ${(m.testAcc * 100).toFixed(1)}%`, x + dx, y + dy);
            }
        });
    }

    function renderAll() {
        renderHeaderControls();
        renderKpis();
        renderConfusionMatrix();
        renderExplorer();
        renderLeaderboardTable();
        renderEfficiencyChart();
        syncBenchmarksScale();
    }

    // Show a tooltip on hover and switch models when clicking a point on the scatter plot.
    chartCanvas.addEventListener("mousemove", (e) => {
        const rect = chartCanvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * (chartCanvas.width / Math.min(window.devicePixelRatio || 1, 2));
        const my = ((e.clientY - rect.top) / rect.height) * (chartCanvas.height / Math.min(window.devicePixelRatio || 1, 2));

        let nearest = null;
        let bestDist = 18;
        for (const pt of state.chartPoints) {
            const dist = Math.hypot(pt.x - mx, pt.y - my);
            if (dist < bestDist) {
                bestDist = dist;
                nearest = pt;
            }
        }

        if (!nearest) {
            chartTooltip.style.display = "none";
            chartCanvas.style.cursor = "default";
            return;
        }

        const m = nearest.model;
        chartCanvas.style.cursor = "pointer";
        chartTooltip.style.display = "block";
        chartTooltip.innerHTML = `
            <strong>${m.name}</strong><br/>
            Test: ${(m.testAcc * 100).toFixed(2)}% (${m.testErrors} mistakes)<br/>
            Weights: ${fmtParams(m.params)} | Loss: ${m.testLoss.toFixed(4)}
        `;

        const wrapW = chartWrap.clientWidth || 400;
        const left = nearest.x > wrapW * 0.55 ? nearest.x - 210 : nearest.x + 14;
        const top = Math.max(8, nearest.y - 30);
        chartTooltip.style.left = Math.max(8, left) + "px";
        chartTooltip.style.top = top + "px";
    });

    chartCanvas.addEventListener("mouseleave", () => {
        chartTooltip.style.display = "none";
    });

    chartCanvas.addEventListener("click", (e) => {
        const rect = chartCanvas.getBoundingClientRect();
        const mx = ((e.clientX - rect.left) / rect.width) * (chartCanvas.width / Math.min(window.devicePixelRatio || 1, 2));
        const my = ((e.clientY - rect.top) / rect.height) * (chartCanvas.height / Math.min(window.devicePixelRatio || 1, 2));
        for (const pt of state.chartPoints) {
            if (Math.hypot(pt.x - mx, pt.y - my) < 16) {
                selectModel(pt.model);
                return;
            }
        }
    });

    // Wire up the architecture, checkpoint tier, matrix mode, and explorer tab buttons.
    archTabsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".bm-seg-btn");
        if (!btn) return;
        selectModel(findModel(btn.dataset.arch, state.model.tier));
    });

    tierTabsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".bm-seg-btn");
        if (!btn) return;
        selectModel(findModel(state.model.type, btn.dataset.tier));
    });

    metricToggleEl.addEventListener("click", (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        state.cmMode = btn.dataset.mode;
        renderHeaderControls();
        renderConfusionMatrix();
    });

    explorerTabsEl.addEventListener("click", (e) => {
        const btn = e.target.closest(".bm-mode-tab");
        if (!btn) return;
        state.explorerTab = btn.dataset.tab;
        state.activeSampleIdx = null;
        renderHeaderControls();
        renderExplorer();
    });

    kpiWorstCard.addEventListener("click", () => {
        state.selectedCell = {
            trueDigit: state.model.worstPair.true,
            predDigit: state.model.worstPair.pred
        };
        state.explorerTab = "cell";
        state.activeSampleIdx = null;
        renderAll();
    });

    openSandboxBtn.addEventListener("click", () => {
        if (state.activeSampleIdx == null) return;
        const entry = DATA.samples[String(state.activeSampleIdx)];
        if (!entry || !entry.b64) return;
        try {
            sessionStorage.setItem("mnist_selected_model_idx", String(state.model.modelIndex));
            sessionStorage.setItem("mnist_preload_digit", JSON.stringify({
                testIdx: state.activeSampleIdx,
                label: entry.label,
                b64: entry.b64
            }));
        } catch (_) {}
        window.location.href = "single.html";
    });

    // Match the desktop viewport scaling used on homepage.html and about.html so the top navbar stays the same size.
    const vpEl = document.getElementById("bmViewport");
    const shellEl = document.getElementById("bmShell");
    function syncBenchmarksScale() {
        if (!vpEl || !shellEl) return;
        const vw = window.innerWidth;
        const vh = window.innerHeight;
        const BASE_WIDTH = 1420;
        const BASE_HP_HEIGHT = 860;
        const MIN_DESKTOP_WIDTH = 900;

        if (vw < MIN_DESKTOP_WIDTH) {
            document.documentElement.style.removeProperty("--bm-scale");
            document.documentElement.style.removeProperty("--bm-width");
            shellEl.style.transform = "";
            shellEl.style.width = "";
            vpEl.style.height = "";
            return;
        }

        let scale = Math.min(1, vw / BASE_WIDTH, vh / BASE_HP_HEIGHT);
        try {
            const saved = JSON.parse(sessionStorage.getItem("hp_viewport_scale") || "null");
            if (
                saved &&
                typeof saved.scale === "number" &&
                saved.scale > 0.3 &&
                saved.scale <= 1 &&
                Math.abs(saved.vw - vw) <= 24 &&
                Math.abs(saved.vh - vh) <= 40
            ) {
                scale = saved.scale;
            }
        } catch (_) {}

        if (scale < 1) {
            shellEl.style.width = (vw / scale) + "px";
            shellEl.style.transform = "scale(" + scale + ")";
            vpEl.style.height = Math.ceil(shellEl.scrollHeight * scale) + "px";
        } else {
            shellEl.style.width = vw + "px";
            shellEl.style.transform = "none";
            vpEl.style.height = "";
        }
    }

    renderAll();
    window.addEventListener("resize", () => {
        syncBenchmarksScale();
        renderEfficiencyChart();
    });
    if (document.fonts && document.fonts.ready) {
        document.fonts.ready.then(() => {
            syncBenchmarksScale();
            renderEfficiencyChart();
        });
    }
})();
