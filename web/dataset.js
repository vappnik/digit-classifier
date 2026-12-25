/* dataset.js - Canvas-based virtual scroller I wrote to browse all 60,000 MNIST images smoothly from 6 grayscale PNG sprite sheets. */

(function initDatasetExplorer() {
    const meta = window.MNIST_DATASET_META;
    const headerEl = document.getElementById("dsHeader");
    const countLabel = document.getElementById("dsCountLabel");
    const filterRow = document.getElementById("dsFilterRow");
    const scrollSpacer = document.getElementById("dsScrollSpacer");
    const canvasWrap = document.getElementById("dsCanvasWrap");
    const canvas = document.getElementById("dsGridCanvas");
    const ctx = canvas.getContext("2d");

    const modal = document.getElementById("dsZoomModal");
    const modalTitle = document.getElementById("dsModalTitle");
    const modalSub = document.getElementById("dsModalSub");
    const modalClose = document.getElementById("dsModalClose");
    const modalCanvas = document.getElementById("dsModalCanvas");
    const modalCtx = modalCanvas.getContext("2d");

    if (!meta || !meta.labels || !canvas) {
        if (countLabel) {
            countLabel.textContent = "Dataset missing - run python web/export_dataset.py";
        }
        return;
    }

    const TOTAL = meta.count;
    const LABELS = meta.labels;
    const SHEET_COLS = meta.sheetCols;
    const PER_SHEET = meta.perSheet;
    const NUM_SHEETS = meta.sheets;
    const TILE = meta.tileSize;

    // Cache the PNG sprite sheets so I only load each one when it scrolls into view.
    const sheets = new Array(NUM_SHEETS).fill(null);
    const sheetLoaded = new Array(NUM_SHEETS).fill(false);

    function ensureSheet(sheetIdx) {
        if (sheetIdx < 0 || sheetIdx >= NUM_SHEETS) return null;
        if (sheets[sheetIdx]) return sheetLoaded[sheetIdx] ? sheets[sheetIdx] : null;

        const img = new Image();
        img.decoding = "async";
        img.onload = () => {
            sheetLoaded[sheetIdx] = true;
            scheduleRender();
            if (activeModalGlobalIdx !== null && Math.floor(activeModalGlobalIdx / PER_SHEET) === sheetIdx) {
                renderModalDigit(activeModalGlobalIdx);
            }
        };
        img.src = `dataset/mnist_sheet_${sheetIdx}.png`;
        sheets[sheetIdx] = img;
        return null;
    }

    // Precompute index arrays for all images and for each individual digit 0 through 9.
    const allIndices = new Int32Array(TOTAL);
    const digitBuckets = Array.from({ length: 10 }, () => []);
    for (let i = 0; i < TOTAL; i++) {
        allIndices[i] = i;
        const d = LABELS.charCodeAt(i) - 48;
        if (d >= 0 && d <= 9) digitBuckets[d].push(i);
    }
    const digitIndices = digitBuckets.map((arr) => Int32Array.from(arr));

    // Load 400 digits at a time and extend the list as the user scrolls near the bottom.
    const BATCH_SIZE = 400;
    const LOAD_THRESHOLD_PX = 650;

    let activeFilter = "all";
    let activeList = allIndices;
    let loadedCount = Math.min(BATCH_SIZE, activeList.length);
    let hoverPos = null; // Index in activeList.
    let activeModalGlobalIdx = null;
    let rafPending = false;

    // Grid layout values that I recalculate whenever the window resizes or the filter changes.
    const PAD_TOP = 16;
    const PAD_BOTTOM = 24;
    const GAP = 8;
    const MIN_CELL = 76;

    let viewW = 1200;
    let viewH = 700;
    let cols = 12;
    let cellSize = 84;
    let rowPitch = 92;
    let gridOffsetX = 0;

    function syncHeaderHeight() {
        const h = headerEl ? Math.ceil(headerEl.getBoundingClientRect().height) : 112;
        document.documentElement.style.setProperty("--ds-header-h", `${h}px`);
    }

    function updateSpacerHeight() {
        const totalRows = Math.ceil(loadedCount / cols);
        const totalHeight = Math.max(viewH, PAD_TOP + totalRows * rowPitch + PAD_BOTTOM);
        scrollSpacer.style.height = `${totalHeight}px`;
        return totalHeight;
    }

    function maybeGrowList() {
        let totalHeight = PAD_TOP + Math.ceil(loadedCount / cols) * rowPitch + PAD_BOTTOM;
        const scrollY = getScrollTopInsideStage();
        let grew = false;

        while (loadedCount < activeList.length && scrollY + viewH >= totalHeight - LOAD_THRESHOLD_PX) {
            loadedCount = Math.min(activeList.length, loadedCount + BATCH_SIZE);
            totalHeight = PAD_TOP + Math.ceil(loadedCount / cols) * rowPitch + PAD_BOTTOM;
            grew = true;
        }

        if (grew) {
            updateSpacerHeight();
        }
    }

    function updateLayout() {
        syncHeaderHeight();
        const rect = canvasWrap.getBoundingClientRect();
        viewW = Math.max(240, Math.floor(rect.width));
        viewH = Math.max(200, Math.floor(rect.height));

        cols = Math.max(4, Math.floor((viewW + GAP) / (MIN_CELL + GAP)));
        cellSize = Math.floor((viewW - (cols - 1) * GAP) / cols);
        rowPitch = cellSize + GAP;
        const usedW = cols * cellSize + (cols - 1) * GAP;
        gridOffsetX = Math.floor((viewW - usedW) / 2);

        updateSpacerHeight();

        const dpr = Math.min(2, window.devicePixelRatio || 1);
        canvas.width = Math.round(viewW * dpr);
        canvas.height = Math.round(viewH * dpr);
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

        maybeGrowList();
    }

    function getScrollTopInsideStage() {
        const stageTop = scrollSpacer.getBoundingClientRect().top + window.scrollY;
        const headerH = headerEl ? headerEl.getBoundingClientRect().height : 0;
        return Math.max(0, window.scrollY + headerH - stageTop);
    }

    function renderGrid() {
        rafPending = false;
        maybeGrowList();
        ctx.clearRect(0, 0, viewW, viewH);

        const count = loadedCount;
        if (count === 0) return;

        const scrollY = getScrollTopInsideStage();
        const firstRow = Math.max(0, Math.floor((scrollY - PAD_TOP) / rowPitch));
        const lastRow = Math.min(
            Math.ceil(count / cols) - 1,
            Math.ceil((scrollY + viewH - PAD_TOP) / rowPitch)
        );

        const innerPad = 6;
        const imgDrawSize = Math.max(28, cellSize - innerPad * 2);

        for (let r = firstRow; r <= lastRow; r++) {
            const y = PAD_TOP + r * rowPitch - scrollY;
            if (y + cellSize < 0 || y > viewH) continue;

            for (let c = 0; c < cols; c++) {
                const pos = r * cols + c;
                if (pos >= count) break;

                const globalIdx = activeList[pos];
                const x = gridOffsetX + c * rowPitch;
                const isHover = pos === hoverPos;

                // Draw the tile background and border, highlighting the tile under the mouse.
                ctx.fillStyle = isHover ? "#1c1c1c" : "#0a0a0a";
                ctx.fillRect(x, y, cellSize, cellSize);
                ctx.strokeStyle = isHover ? "rgba(255, 255, 255, 0.85)" : "rgba(255, 255, 255, 0.12)";
                ctx.lineWidth = 1;
                ctx.strokeRect(x + 0.5, y + 0.5, cellSize - 1, cellSize - 1);

                // Slice out the 28x28 digit from its sprite sheet and draw it without smoothing.
                const sheetIdx = Math.floor(globalIdx / PER_SHEET);
                const localIdx = globalIdx - sheetIdx * PER_SHEET;
                const sheetImg = ensureSheet(sheetIdx);

                if (sheetImg) {
                    const sr = Math.floor(localIdx / SHEET_COLS);
                    const sc = localIdx - sr * SHEET_COLS;
                    ctx.imageSmoothingEnabled = false;
                    ctx.drawImage(
                        sheetImg,
                        sc * TILE,
                        sr * TILE,
                        TILE,
                        TILE,
                        x + innerPad,
                        y + innerPad,
                        imgDrawSize,
                        imgDrawSize
                    );
                } else {
                    // Show a faint placeholder box while the sprite sheet is still loading.
                    ctx.fillStyle = "rgba(255, 255, 255, 0.03)";
                    ctx.fillRect(x + innerPad, y + innerPad, imgDrawSize, imgDrawSize);
                }

                // Draw the small label tag in the top-left corner of the tile.
                const digitChar = LABELS[globalIdx];
                ctx.fillStyle = isHover ? "#ffffff" : "rgba(7, 7, 7, 0.82)";
                ctx.fillRect(x + 3, y + 3, 16, 15);
                ctx.fillStyle = isHover ? "#0d0d0d" : "#9a9a9a";
                ctx.font = "700 10.5px 'Electrolize', Consolas, Courier New, monospace";
                ctx.textAlign = "center";
                ctx.textBaseline = "middle";
                ctx.fillText(digitChar, x + 11, y + 11);
            }
        }
    }

    function scheduleRender() {
        if (rafPending) return;
        rafPending = true;
        requestAnimationFrame(renderGrid);
    }

    function hitTestCanvas(clientX, clientY) {
        const rect = canvas.getBoundingClientRect();
        const mx = clientX - rect.left;
        const my = clientY - rect.top;
        const scrollY = getScrollTopInsideStage();

        const relX = mx - gridOffsetX;
        const relY = my + scrollY - PAD_TOP;
        if (relX < 0 || relY < 0) return null;

        const c = Math.floor(relX / rowPitch);
        const r = Math.floor(relY / rowPitch);
        if (c < 0 || c >= cols) return null;
        if (relX - c * rowPitch > cellSize || relY - r * rowPitch > cellSize) return null;

        const pos = r * cols + c;
        if (pos < 0 || pos >= loadedCount) return null;
        return pos;
    }

    // Helpers for the click-to-zoom modal.
    function renderModalDigit(globalIdx) {
        modalCtx.fillStyle = "#000000";
        modalCtx.fillRect(0, 0, modalCanvas.width, modalCanvas.height);

        const sheetIdx = Math.floor(globalIdx / PER_SHEET);
        const localIdx = globalIdx - sheetIdx * PER_SHEET;
        const sheetImg = ensureSheet(sheetIdx);
        if (!sheetImg) return;

        const sr = Math.floor(localIdx / SHEET_COLS);
        const sc = localIdx - sr * SHEET_COLS;
        modalCtx.imageSmoothingEnabled = false;
        modalCtx.drawImage(
            sheetImg,
            sc * TILE,
            sr * TILE,
            TILE,
            TILE,
            0,
            0,
            modalCanvas.width,
            modalCanvas.height
        );
    }

    function openZoomModal(globalIdx) {
        activeModalGlobalIdx = globalIdx;
        const digit = LABELS[globalIdx];
        modalTitle.textContent = `Label: ${digit}`;
        modalSub.textContent = `Image ${(globalIdx + 1).toLocaleString()} out of ${TOTAL.toLocaleString()}`;
        renderModalDigit(globalIdx);
        modal.classList.remove("hidden");
    }

    function closeZoomModal() {
        activeModalGlobalIdx = null;
        modal.classList.add("hidden");
    }

    // Create the filter buttons for All and digits 0 through 9.
    function buildFilters() {
        filterRow.innerHTML = "";
        const items = [{ key: "all", label: `All (${TOTAL.toLocaleString()})` }];
        for (let d = 0; d < 10; d++) {
            const cnt = meta.digitCounts ? meta.digitCounts[d] : digitIndices[d].length;
            items.push({ key: String(d), label: `${d} (${cnt.toLocaleString()})` });
        }

        items.forEach((item) => {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "ds-filter-pill" + (item.key === activeFilter ? " is-active" : "");
            btn.textContent = item.label;
            btn.addEventListener("click", () => {
                activeFilter = item.key;
                activeList = item.key === "all" ? allIndices : digitIndices[Number(item.key)];
                loadedCount = Math.min(BATCH_SIZE, activeList.length);
                hoverPos = null;
                filterRow.querySelectorAll(".ds-filter-pill").forEach((b) => b.classList.remove("is-active"));
                btn.classList.add("is-active");
                if (countLabel) {
                    countLabel.textContent = item.key === "all"
                        ? `${TOTAL.toLocaleString()} images, 28x28 grayscale`
                        : `${activeList.length.toLocaleString()} images of digit ${item.key}, 28x28 grayscale`;
                }
                window.scrollTo({ top: 0, behavior: "instant" });
                updateLayout();
                scheduleRender();
                btn.blur();
            });
            filterRow.appendChild(btn);
        });
    }

    // Hook up scroll, resize, mouse, and modal keyboard events.
    window.addEventListener("scroll", scheduleRender, { passive: true });
    window.addEventListener("resize", () => {
        updateLayout();
        scheduleRender();
    });

    canvas.addEventListener("mousemove", (e) => {
        const hit = hitTestCanvas(e.clientX, e.clientY);
        if (hit !== hoverPos) {
            hoverPos = hit;
            scheduleRender();
        }
    });

    canvas.addEventListener("mouseleave", () => {
        if (hoverPos !== null) {
            hoverPos = null;
            scheduleRender();
        }
    });

    canvas.addEventListener("click", (e) => {
        const hit = hitTestCanvas(e.clientX, e.clientY);
        if (hit !== null) {
            openZoomModal(activeList[hit]);
        }
    });

    modalClose.addEventListener("click", closeZoomModal);
    modal.addEventListener("click", (e) => {
        if (e.target === modal) closeZoomModal();
    });
    document.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && activeModalGlobalIdx !== null) {
            closeZoomModal();
        }
    });

    // Initialize the page and only fetch sheet 0 upfront; the other sheets load lazily as needed.
    buildFilters();
    updateLayout();
    ensureSheet(0);
    scheduleRender();
})();
