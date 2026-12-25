/* training.js - Progressive walkthrough chapters, drag-only 50-digit cover flow, and interactive MLP/CNN/ViT/RNN demos for training.html. I keep all training walkthrough logic here. */

// Ordered walkthrough chapters for my MLP, CNN, ViT, and RNN tracks.
const mlpStages = [
    {
        type: "intro",
        el: document.getElementById("trainIntro"),
        hint: document.getElementById("trainIntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainContent"),
        hint: document.getElementById("trainContinueHint"),
        hintText: document.getElementById("trainContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainContent .train-block")),
        shown: 0
    },
    {
        type: "intro",
        el: document.getElementById("trainStage2Intro"),
        hint: document.getElementById("trainStage2IntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainStage2Content"),
        hint: document.getElementById("trainStage2ContinueHint"),
        hintText: document.getElementById("trainStage2ContinueText"),
        nextLabel: "Press <kbd>Enter</kbd> to enter the Hidden Layer",
        blocks: Array.from(document.querySelectorAll("#trainStage2Content .train-block")),
        shown: 0
    },
    {
        type: "zoom",
        el: document.getElementById("hiddenZoomOverlay"),
        hint: document.getElementById("hiddenZoomHint"),
        sourceId: "netSkeletonHiddenRect"
    },
    {
        type: "content",
        el: document.getElementById("trainStage3Content"),
        hint: document.getElementById("trainStage3ContinueHint"),
        hintText: document.getElementById("trainStage3ContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainStage3Content .train-block")),
        shown: 0
    },
    {
        type: "intro",
        el: document.getElementById("trainStage4Intro"),
        hint: document.getElementById("trainStage4IntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainStage4Content"),
        hint: document.getElementById("trainStage4ContinueHint"),
        hintText: document.getElementById("trainStage4ContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainStage4Content .train-block")),
        shown: 0
    }
].filter((s) => s.el);

const cnnStages = [
    {
        type: "intro",
        el: document.getElementById("trainCnnIntro"),
        hint: document.getElementById("trainCnnIntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainCnnContent"),
        hint: document.getElementById("trainCnnContinueHint"),
        hintText: document.getElementById("trainCnnContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainCnnContent .train-block")),
        shown: 0
    }
].filter((s) => s.el);

const vitStages = [
    {
        type: "intro",
        el: document.getElementById("trainVitIntro"),
        hint: document.getElementById("trainVitIntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainVitContent"),
        hint: document.getElementById("trainVitContinueHint"),
        hintText: document.getElementById("trainVitContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainVitContent .train-block")),
        shown: 0
    }
].filter((s) => s.el);

const rnnStages = [
    {
        type: "intro",
        el: document.getElementById("trainRnnIntro"),
        hint: document.getElementById("trainRnnIntroHint")
    },
    {
        type: "content",
        el: document.getElementById("trainRnnContent"),
        hint: document.getElementById("trainRnnContinueHint"),
        hintText: document.getElementById("trainRnnContinueText"),
        blocks: Array.from(document.querySelectorAll("#trainRnnContent .train-block")),
        shown: 0
    }
].filter((s) => s.el);

const tracks = { mlp: mlpStages, cnn: cnnStages, vit: vitStages, rnn: rnnStages };
const allStages = [...mlpStages, ...cnnStages, ...vitStages, ...rnnStages];
const trackMlpBtn = document.getElementById("trackMlpBtn");
const trackCnnBtn = document.getElementById("trackCnnBtn");
const trackVitBtn = document.getElementById("trackVitBtn");
const trackRnnBtn = document.getElementById("trackRnnBtn");
const jumpToCnnBtn = document.getElementById("jumpToCnnBtn");
const jumpToVitBtn = document.getElementById("jumpToVitBtn");
const jumpToRnnBtn = document.getElementById("jumpToRnnBtn");
const backToMlpBtn = document.getElementById("backToMlpBtn");
const vitBackToCnnBtn = document.getElementById("vitBackToCnnBtn");
const vitBackToMlpBtn = document.getElementById("vitBackToMlpBtn");
const rnnBackToVitBtn = document.getElementById("rnnBackToVitBtn");
const rnnBackToCnnBtn = document.getElementById("rnnBackToCnnBtn");

let activeTrack = "mlp";
let stages = tracks.mlp;
let stageIdx = 0;
let isTransitioning = false;
let activeTypeTimer = null;
let stopCnnSlide = null;
let stopVitScan = null;
let stopRnnScan = null;
let stopRnnMind = null;

function stopIntroTypewriter() {
    if (activeTypeTimer !== null) {
        clearInterval(activeTypeTimer);
        activeTypeTimer = null;
    }
}

// Run a typewriter animation with a blinking caret for each intro greeting.
function runIntroTypewriter(introEl) {
    stopIntroTypewriter();
    const heading = introEl ? introEl.querySelector(".train-greeting") : null;
    if (!heading) return;

    const fullText = heading.dataset.fullText || heading.textContent.replace(/\s+/g, " ").trim();
    heading.dataset.fullText = fullText;

    // Measure and lock the final height first so the centered heading never jumps while typing.
    heading.textContent = fullText;
    const finalHeight = heading.offsetHeight;
    if (finalHeight > 0) {
        heading.style.minHeight = `${finalHeight}px`;
    }

    const span = document.createElement("span");
    span.className = "train-typewriter";
    heading.textContent = "";
    heading.appendChild(span);

    let charIdx = 0;
    activeTypeTimer = setInterval(() => {
        charIdx++;
        span.textContent = fullText.slice(0, charIdx);
        if (charIdx >= fullText.length) {
            stopIntroTypewriter();
        }
    }, 70);
}

function updateContentHint(stage, hasNextStage) {
    if (!stage.hint) return;
    if (stage.shown < stage.blocks.length) {
        if (stage.hintText) {
            stage.hintText.innerHTML = "Press <kbd>Enter</kbd> to continue";
        }
        stage.hint.classList.remove("hidden");
    } else if (hasNextStage) {
        if (stage.hintText) {
            stage.hintText.innerHTML = stage.nextLabel || "Press <kbd>Enter</kbd> for the next stage";
        }
        stage.hint.classList.remove("hidden");
    } else {
        stage.hint.classList.add("hidden");
    }
}

// Reveal the next hidden block inside a content chapter with a top-to-bottom fade.
function revealNextBlock(stage) {
    if (stage.shown >= stage.blocks.length) return;

    const next = stage.blocks[stage.shown];
    next.classList.remove("hidden");
    requestAnimationFrame(() => {
        next.classList.add("is-visible");
        next.scrollIntoView({ behavior: "smooth", block: "nearest" });
        if (typeof next._onReveal === "function") {
            next._onReveal();
        }
    });

    stage.shown++;
    updateContentHint(stage, stageIdx < stages.length - 1);
}

// Expand a zoom transition straight out of its source box on screen until it fills the viewport.
function enterZoomStage(prevStage, zoomStage) {
    const overlay = zoomStage.el;
    const sourceEl = document.getElementById(zoomStage.sourceId);
    const rect = sourceEl
        ? sourceEl.getBoundingClientRect()
        : { left: window.innerWidth * 0.35, top: window.innerHeight * 0.3, width: window.innerWidth * 0.3, height: window.innerHeight * 0.4 };

    isTransitioning = true;
    document.body.style.overflow = "hidden";

    // Position the overlay right on top of the Hidden Layer box before starting the animation.
    overlay.style.transition = "none";
    overlay.style.left = `${rect.left}px`;
    overlay.style.top = `${rect.top}px`;
    overlay.style.width = `${rect.width}px`;
    overlay.style.height = `${rect.height}px`;
    overlay.style.borderRadius = "4px";
    overlay.classList.remove("hidden", "is-expanded", "is-entering");

    // Force a reflow so the browser registers the starting bounds before animating to full screen.
    overlay.getBoundingClientRect();

    const ease = "0.65s cubic-bezier(0.22, 1, 0.36, 1)";
    overlay.style.transition =
        `left ${ease}, top ${ease}, width ${ease}, height ${ease}, ` +
        `border-radius ${ease}, border-color ${ease}, background-color ${ease}`;
    overlay.style.left = "0px";
    overlay.style.top = "0px";
    overlay.style.width = "100vw";
    overlay.style.height = "100vh";
    overlay.style.borderRadius = "0px";
    overlay.classList.add("is-expanded");

    setTimeout(() => {
        prevStage.el.classList.add("hidden");
        stageIdx++;
        isTransitioning = false;
    }, 680);
}

// Fade out the full-screen zoom overlay to uncover the next chapter underneath.
function exitZoomStage(zoomStage, nextStage) {
    const overlay = zoomStage.el;
    isTransitioning = true;

    window.scrollTo(0, 0);
    nextStage.el.classList.remove("hidden");
    overlay.classList.add("is-entering");

    setTimeout(() => {
        overlay.classList.add("hidden");
        overlay.classList.remove("is-expanded", "is-entering");
        document.body.style.overflow = "";
        stageIdx++;
        isTransitioning = false;

        if (nextStage.type === "content" && nextStage.shown === 0) {
            revealNextBlock(nextStage);
        }
    }, 420);
}

// Fade out the current chapter and transition into the next intro, zoom screen, or content view.
function goToNextStage() {
    if (isTransitioning || stageIdx >= stages.length - 1) return;
    const current = stages[stageIdx];
    const next = stages[stageIdx + 1];

    if (next.type === "zoom") {
        enterZoomStage(current, next);
        return;
    }

    if (current.type === "zoom") {
        exitZoomStage(current, next);
        return;
    }

    isTransitioning = true;
    stopIntroTypewriter();
    current.el.classList.add("is-leaving");

    setTimeout(() => {
        current.el.classList.add("hidden");
        current.el.classList.remove("is-leaving");

        stageIdx++;
        window.scrollTo(0, 0);
        next.el.classList.remove("hidden");
        isTransitioning = false;

        if (next.type === "intro") {
            runIntroTypewriter(next.el);
        } else if (next.type === "content" && next.shown === 0) {
            revealNextBlock(next);
        }
    }, 350);
}

// Switch between the MLP, CNN, ViT, and RNN tracks whenever the user picks one.
function switchTrack(trackName) {
    if (!tracks[trackName] || tracks[trackName].length === 0) return;

    stopIntroTypewriter();
    if (typeof stopCnnSlide === "function") stopCnnSlide();
    if (typeof stopVitScan === "function") stopVitScan();
    if (typeof stopRnnScan === "function") stopRnnScan();
    if (typeof stopRnnMind === "function") stopRnnMind();
    isTransitioning = false;
    document.body.style.overflow = "";

    // Hide every chapter across all tracks and reset the blocks in the track I am switching to.
    for (const s of allStages) {
        s.el.classList.add("hidden");
        s.el.classList.remove("is-leaving", "is-expanded", "is-entering");
    }

    activeTrack = trackName;
    stages = tracks[trackName];
    stageIdx = 0;

    for (const s of stages) {
        if (s.type === "content") {
            s.shown = 0;
            for (const blk of s.blocks) {
                blk.classList.add("hidden");
                blk.classList.remove("is-visible");
            }
        }
    }

    if (trackMlpBtn) {
        trackMlpBtn.classList.toggle("is-active", trackName === "mlp");
        trackMlpBtn.setAttribute("aria-selected", trackName === "mlp" ? "true" : "false");
    }
    if (trackCnnBtn) {
        trackCnnBtn.classList.toggle("is-active", trackName === "cnn");
        trackCnnBtn.setAttribute("aria-selected", trackName === "cnn" ? "true" : "false");
    }
    if (trackVitBtn) {
        trackVitBtn.classList.toggle("is-active", trackName === "vit");
        trackVitBtn.setAttribute("aria-selected", trackName === "vit" ? "true" : "false");
    }
    if (trackRnnBtn) {
        trackRnnBtn.classList.toggle("is-active", trackName === "rnn");
        trackRnnBtn.setAttribute("aria-selected", trackName === "rnn" ? "true" : "false");
    }

    window.scrollTo(0, 0);
    const first = stages[0];
    if (first) {
        first.el.classList.remove("hidden");
        if (first.type === "intro") {
            runIntroTypewriter(first.el);
        } else if (first.type === "content") {
            revealNextBlock(first);
        }
    }
}

function advanceStage() {
    if (isTransitioning) return;
    const current = stages[stageIdx];
    if (!current) return;

    if (current.type === "intro" || current.type === "zoom") {
        goToNextStage();
    } else if (current.shown < current.blocks.length) {
        revealNextBlock(current);
    } else if (stageIdx < stages.length - 1) {
        goToNextStage();
    }
}

// Let the user press Enter anywhere on the page to advance.
document.addEventListener("keydown", (e) => {
    if (e.key === "Enter") {
        const active = document.activeElement;
        if (active && (active.tagName === "A" || active.tagName === "INPUT" || active.classList.contains("train-track-btn"))) {
            return;
        }
        e.preventDefault();
        advanceStage();
    }
});

// Wire up the continue button on every chapter across all tracks.
for (const stage of allStages) {
    if (stage.hint) {
        stage.hint.addEventListener("click", () => {
            advanceStage();
            stage.hint.blur();
        });
    }
}

if (trackMlpBtn) {
    trackMlpBtn.addEventListener("click", () => {
        switchTrack("mlp");
        trackMlpBtn.blur();
    });
}
if (trackCnnBtn) {
    trackCnnBtn.addEventListener("click", () => {
        switchTrack("cnn");
        trackCnnBtn.blur();
    });
}
if (trackVitBtn) {
    trackVitBtn.addEventListener("click", () => {
        switchTrack("vit");
        trackVitBtn.blur();
    });
}
if (trackRnnBtn) {
    trackRnnBtn.addEventListener("click", () => {
        switchTrack("rnn");
        trackRnnBtn.blur();
    });
}
if (jumpToCnnBtn) {
    jumpToCnnBtn.addEventListener("click", () => {
        switchTrack("cnn");
        jumpToCnnBtn.blur();
    });
}
if (jumpToVitBtn) {
    jumpToVitBtn.addEventListener("click", () => {
        switchTrack("vit");
        jumpToVitBtn.blur();
    });
}
if (jumpToRnnBtn) {
    jumpToRnnBtn.addEventListener("click", () => {
        switchTrack("rnn");
        jumpToRnnBtn.blur();
    });
}
if (backToMlpBtn) {
    backToMlpBtn.addEventListener("click", () => {
        switchTrack("mlp");
        backToMlpBtn.blur();
    });
}
if (vitBackToCnnBtn) {
    vitBackToCnnBtn.addEventListener("click", () => {
        switchTrack("cnn");
        vitBackToCnnBtn.blur();
    });
}
if (vitBackToMlpBtn) {
    vitBackToMlpBtn.addEventListener("click", () => {
        switchTrack("mlp");
        vitBackToMlpBtn.blur();
    });
}
if (rnnBackToVitBtn) {
    rnnBackToVitBtn.addEventListener("click", () => {
        switchTrack("vit");
        rnnBackToVitBtn.blur();
    });
}
if (rnnBackToCnnBtn) {
    rnnBackToCnnBtn.addEventListener("click", () => {
        switchTrack("cnn");
        rnnBackToCnnBtn.blur();
    });
}

// Start the opening chapter with the typewriter intro or the first content block.
if (stages[0]) {
    if (stages[0].type === "intro") {
        runIntroTypewriter(stages[0].el);
    } else if (stages[0].type === "content") {
        stages[0].el.classList.remove("hidden");
        revealNextBlock(stages[0]);
    }
}
document.documentElement.classList.remove("page-loading");


// Draw a 784-element grayscale pixel array onto a 28x28 canvas.
function drawDigitToCanvas(canvas, pixels) {
    canvas.width = 28;
    canvas.height = 28;
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
        const v = pixels[i];
        const p = i * 4;
        img.data[p] = v;
        img.data[p + 1] = v;
        img.data[p + 2] = v;
        img.data[p + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
}


// My drag-only 50-digit cover flow carousel that shows about eight cards at a time.

function initCoverFlow() {
    const samples = window.MNIST_SAMPLES;
    const viewport = document.getElementById("coverflowViewport");
    const track = document.getElementById("coverflowTrack");
    const labelEl = document.getElementById("cfLabel");
    const metaEl = document.getElementById("cfMeta");

    if (!Array.isArray(samples) || samples.length === 0 || !viewport || !track) {
        return;
    }

    const total = samples.length;
    const VISIBLE_CUTOFF = 4.35; // Keeps about eight cards visible across the viewport.
    const DRAG_PX_PER_CARD = 105;

    // Create all 50 digit cards once and paint each 28x28 image onto its canvas.
    const cards = samples.map((sample) => {
        const card = document.createElement("div");
        card.className = "coverflow-card";

        const canvas = document.createElement("canvas");
        drawDigitToCanvas(canvas, sample.pixels);

        card.appendChild(canvas);
        track.appendChild(card);
        return card;
    });

    // Continuous wheel position that wraps smoothly around 0 to total.
    let position = 0;
    let targetPos = 0;
    let velocity = 0;
    let isDragging = false;
    let isSpinning = false;
    let rafId = null;
    let activeIndex = -1;

    // Positive modulo helper so negative wheel positions still wrap into 0..total-1.
    function wrapIndex(n) {
        return ((n % total) + total) % total;
    }

    // Shortest signed circular distance from my current wheel position to a card index.
    function circularOffset(idx, pos) {
        let diff = idx - pos;
        diff = ((diff + total / 2) % total + total) % total - total / 2;
        return diff;
    }

    function updateReadout(centerIdx) {
        if (centerIdx === activeIndex) return;
        activeIndex = centerIdx;
        labelEl.textContent = String(samples[centerIdx].label);
        metaEl.textContent = `Image ${centerIdx + 1} / ${total}`;
    }

    function renderCards() {
        const nearestIdx = wrapIndex(Math.round(position));
        updateReadout(nearestIdx);

        for (let i = 0; i < total; i++) {
            const card = cards[i];
            const offset = circularOffset(i, position);
            const abs = Math.abs(offset);

            if (abs > VISIBLE_CUTOFF) {
                if (card.style.display !== "none") {
                    card.style.display = "none";
                }
                continue;
            }

            if (card.style.display === "none") {
                card.style.display = "flex";
            }

            const sign = offset < 0 ? -1 : 1;
            let x;
            let z;
            let rotateY;
            let scale;

            if (abs <= 1) {
                // Blend smoothly between the flat center card and the angled cards fanned out on the sides.
                x = offset * 124;
                z = 70 - 95 * abs;
                rotateY = -offset * 52;
                scale = 1.24 - 0.30 * abs;
            } else {
                const extra = abs - 1;
                x = sign * (124 + extra * 76);
                z = -25 - extra * 34;
                rotateY = -sign * (52 + Math.min(extra, 3) * 2);
                scale = Math.max(0.68, 0.94 - extra * 0.07);
            }

            // Fade the outer cards out softly near the edges of the visible window.
            let opacity;
            if (abs <= 3.2) {
                opacity = 1 - abs * 0.12;
            } else {
                opacity = Math.max(0, 0.616 * (1 - (abs - 3.2) / (VISIBLE_CUTOFF - 3.2)));
            }

            const zIndex = Math.round(100 - abs * 10);
            card.style.transform =
                `translate3d(${x.toFixed(1)}px, 0px, ${z.toFixed(1)}px) ` +
                `rotateY(${rotateY.toFixed(1)}deg) ` +
                `scale(${scale.toFixed(3)})`;
            card.style.opacity = opacity.toFixed(3);
            card.style.zIndex = String(zIndex);
            card.classList.toggle("is-center", i === nearestIdx && abs < 0.45);
        }
    }

    function tick() {
        rafId = null;

        if (!isDragging) {
            if (isSpinning) {
                // Let the wheel coast with flick momentum before snapping to the nearest digit.
                position += velocity;
                velocity *= 0.92;
                if (Math.abs(velocity) < 0.015) {
                    velocity = 0;
                    isSpinning = false;
                    targetPos = Math.round(position);
                }
            } else {
                // Ease smoothly into the snapped digit position.
                const delta = targetPos - position;
                if (Math.abs(delta) < 0.001) {
                    position = targetPos;
                } else {
                    position += delta * 0.16;
                }
            }
        }

        renderCards();

        const stillMoving =
            isDragging ||
            isSpinning ||
            Math.abs(targetPos - position) >= 0.001;

        if (stillMoving) {
            rafId = requestAnimationFrame(tick);
        }
    }

    function scheduleTick() {
        if (rafId === null) {
            rafId = requestAnimationFrame(tick);
        }
    }

    // Handle left/right pointer dragging with flick momentum.
    let pointerId = null;
    let lastX = 0;
    let lastMoveTime = 0;

    viewport.addEventListener("pointerdown", (e) => {
        if (e.button !== 0 && e.pointerType === "mouse") return;
        pointerId = e.pointerId;
        isDragging = true;
        isSpinning = false;
        velocity = 0;
        lastX = e.clientX;
        lastMoveTime = performance.now();

        viewport.classList.add("is-dragging");
        viewport.setPointerCapture(pointerId);
        scheduleTick();
    });

    viewport.addEventListener("pointermove", (e) => {
        if (!isDragging || e.pointerId !== pointerId) return;
        const dx = e.clientX - lastX;
        lastX = e.clientX;
        lastMoveTime = performance.now();

        const step = -dx / DRAG_PX_PER_CARD;
        position += step;
        targetPos = position;
        velocity = velocity * 0.55 + step * 0.45;
        scheduleTick();
    });

    function endDrag(e) {
        if (!isDragging || e.pointerId !== pointerId) return;
        isDragging = false;
        viewport.classList.remove("is-dragging");
        if (viewport.hasPointerCapture(pointerId)) {
            viewport.releasePointerCapture(pointerId);
        }
        pointerId = null;

        // Drop the flick velocity if the pointer paused before letting go.
        const idleMs = performance.now() - lastMoveTime;
        if (idleMs > 90 || Math.abs(velocity) < 0.04) {
            velocity = 0;
            isSpinning = false;
            targetPos = Math.round(position);
        } else {
            velocity = Math.max(-1.6, Math.min(1.6, velocity * 1.15));
            isSpinning = true;
        }
        scheduleTick();
    }

    viewport.addEventListener("pointerup", endDrag);
    viewport.addEventListener("pointercancel", endDrag);

    // Render once up front so the cards are already in place before the block fades in.
    renderCards();
}

initCoverFlow();


// Flattened CSV table preview built from the first ten dataset rows.

function initCsvTable() {
    const samples = window.MNIST_SAMPLES;
    const table = document.getElementById("csvPreviewTable");
    if (!Array.isArray(samples) || samples.length === 0 || !table) {
        return;
    }

    // Show a few dark corner pixels alongside an active center slice with real ink values.
    const columns = [
        { type: "img", title: "Image" },
        { type: "label", title: "label" },
        { type: "pixel", index: 0, title: "pixel0" },
        { type: "pixel", index: 1, title: "pixel1" },
        { type: "pixel", index: 2, title: "pixel2" },
        { type: "dots", title: "…" },
        { type: "pixel", index: 380, title: "pixel380" },
        { type: "pixel", index: 381, title: "pixel381" },
        { type: "pixel", index: 382, title: "pixel382" },
        { type: "pixel", index: 383, title: "pixel383" },
        { type: "pixel", index: 384, title: "pixel384" },
        { type: "dots", title: "…" },
        { type: "pixel", index: 782, title: "pixel782" },
        { type: "pixel", index: 783, title: "pixel783" }
    ];

    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const col of columns) {
        const th = document.createElement("th");
        th.textContent = col.title;
        if (col.type === "img") th.className = "csv-col-img";
        if (col.type === "label") th.className = "csv-col-label";
        if (col.type === "dots") th.className = "csv-col-dots";
        headRow.appendChild(th);
    }
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    const previewRows = samples.slice(0, 10);

    for (const sample of previewRows) {
        const tr = document.createElement("tr");
        for (const col of columns) {
            const td = document.createElement("td");
            if (col.type === "img") {
                td.className = "csv-col-img";
                const cv = document.createElement("canvas");
                cv.className = "csv-thumb";
                drawDigitToCanvas(cv, sample.pixels);
                td.appendChild(cv);
            } else if (col.type === "label") {
                td.className = "csv-col-label";
                td.textContent = String(sample.label);
            } else if (col.type === "dots") {
                td.className = "csv-col-dots";
                td.textContent = "…";
            } else {
                const v = sample.pixels[col.index];
                td.textContent = String(v);
                if (v === 0) {
                    td.className = "csv-pixel-zero";
                } else {
                    td.className = "csv-pixel-ink";
                    const alpha = (0.06 + (v / 255) * 0.22).toFixed(2);
                    td.style.backgroundColor = `rgba(255, 255, 255, ${alpha})`;
                }
            }
            tr.appendChild(td);
        }
        tbody.appendChild(tr);
    }

    const moreRow = document.createElement("tr");
    moreRow.className = "csv-more-row";
    const moreCell = document.createElement("td");
    moreCell.colSpan = columns.length;
    moreCell.textContent = "… 59,990 more rows (60,000 handwritten training images total) …";
    moreRow.appendChild(moreCell);
    tbody.appendChild(moreRow);

    table.appendChild(tbody);
}

initCsvTable();


// Interactive data prep demos for shuffling, splitting, separating X/Y, and pixel scaling.

function initPrepVisuals() {
    const samples = window.MNIST_SAMPLES;
    if (!Array.isArray(samples) || samples.length < 12) return;

    initShuffleViz(samples);
    initSplitViz(samples);
    initXyViz(samples);
    initScaleViz(samples);
}

// Interactive shuffle strip using FLIP animation.
function initShuffleViz(samples) {
    const strip = document.getElementById("shuffleStrip");
    const shuffleBtn = document.getElementById("shuffleBtn");
    const resetBtn = document.getElementById("shuffleResetBtn");
    if (!strip || !shuffleBtn || !resetBtn) return;

    // Grab 12 real digits sorted by label so the unshuffled bias stands out immediately.
    const sortedItems = samples
        .slice(0, 24)
        .sort((a, b) => a.label - b.label)
        .slice(0, 12);

    const tiles = sortedItems.map((sample) => {
        const tile = document.createElement("div");
        tile.className = "shuffle-tile";

        const cv = document.createElement("canvas");
        drawDigitToCanvas(cv, sample.pixels);

        const tag = document.createElement("span");
        tag.textContent = String(sample.label);

        tile.appendChild(cv);
        tile.appendChild(tag);
        strip.appendChild(tile);
        return tile;
    });

    // Use a FLIP animation so the digit tiles glide smoothly into their new slots.
    function reorderTiles(newOrder) {
        const before = new Map(tiles.map((t) => [t, t.getBoundingClientRect()]));

        for (const tile of newOrder) {
            strip.appendChild(tile);
        }

        for (const tile of newOrder) {
            const prev = before.get(tile);
            const next = tile.getBoundingClientRect();
            const dx = prev.left - next.left;
            const dy = prev.top - next.top;
            if (dx !== 0 || dy !== 0) {
                tile.style.transition = "none";
                tile.style.transform = `translate(${dx}px, ${dy}px)`;
                tile.getBoundingClientRect();
                tile.style.transition = "transform 0.45s cubic-bezier(0.22, 1, 0.36, 1)";
                tile.style.transform = "";
            }
        }
    }

    shuffleBtn.addEventListener("click", () => {
        const mixed = tiles.slice();
        for (let i = mixed.length - 1; i > 0; i--) {
            const j = Math.floor(Math.random() * (i + 1));
            [mixed[i], mixed[j]] = [mixed[j], mixed[i]];
        }
        reorderTiles(mixed);
        shuffleBtn.blur();
    });

    resetBtn.addEventListener("click", () => {
        reorderTiles(tiles);
        resetBtn.blur();
    });
}

// Proportional dev vs training split buckets.
function initSplitViz(samples) {
    const devWrap = document.getElementById("devThumbs");
    const trainWrap = document.getElementById("trainThumbs");
    if (!devWrap || !trainWrap) return;

    function addThumbs(container, subset) {
        for (const sample of subset) {
            const cv = document.createElement("canvas");
            cv.className = "split-thumb";
            cv.title = `Digit ${sample.label}`;
            drawDigitToCanvas(cv, sample.pixels);
            container.appendChild(cv);
        }
    }

    addThumbs(devWrap, samples.slice(10, 15));
    addThumbs(trainWrap, samples.slice(15, 25));
}

// Interactive animation showing how I split labels Y from pixel features X.
function initXyViz(samples) {
    const stage = document.getElementById("xyStage");
    const rowsY = document.getElementById("xyRowsY");
    const rowsX = document.getElementById("xyRowsX");
    const toggleBtn = document.getElementById("xyToggleBtn");
    if (!stage || !rowsY || !rowsX || !toggleBtn) return;

    const preview = samples.slice(0, 4);
    for (const sample of preview) {
        const yRow = document.createElement("div");
        yRow.className = "xy-row xy-row-y";
        yRow.textContent = String(sample.label);
        rowsY.appendChild(yRow);

        const xRow = document.createElement("div");
        xRow.className = "xy-row xy-row-x";

        const cv = document.createElement("canvas");
        cv.className = "xy-mini-cv";
        drawDigitToCanvas(cv, sample.pixels);
        xRow.appendChild(cv);

        const cols = [0, 1, null, 380, 381, 382, null, 783];
        for (const idx of cols) {
            const span = document.createElement("span");
            if (idx === null) {
                span.textContent = "…";
            } else {
                const v = sample.pixels[idx];
                span.textContent = String(v);
                span.className = v > 0 ? "xy-val-ink" : "xy-val-zero";
            }
            xRow.appendChild(span);
        }
        rowsX.appendChild(xRow);
    }

    let isSplit = false;
    toggleBtn.addEventListener("click", () => {
        isSplit = !isSplit;
        stage.classList.toggle("is-split", isSplit);
        toggleBtn.textContent = isSplit ? "Rejoin CSV" : "Separate X & Y";
        toggleBtn.blur();
    });
}

// Interactive pixel scaling demo from 0-255 down to 0.00-1.00 on a 5x5 center patch.
function initScaleViz(samples) {
    const digitCanvas = document.getElementById("scaleDigitCanvas");
    const digitNote = document.getElementById("scaleDigitNote");
    const patchGrid = document.getElementById("scalePatchGrid");
    const statusEl = document.getElementById("scaleStatus");
    const toggleBtn = document.getElementById("scaleToggleBtn");
    const nextBtn = document.getElementById("scaleNextBtn");
    if (!digitCanvas || !patchGrid || !toggleBtn || !nextBtn) return;

    const PATCH_START = 11; // Uses the 5x5 center patch from rows 11-15 and cols 11-15.
    const PATCH_SIZE = 5;
    let sampleIdx = 0;
    let isScaled = false;

    const cells = [];
    for (let i = 0; i < PATCH_SIZE * PATCH_SIZE; i++) {
        const cell = document.createElement("div");
        cell.className = "scale-cell";
        patchGrid.appendChild(cell);
        cells.push(cell);
    }

    function renderScale() {
        const sample = samples[sampleIdx];
        drawDigitToCanvas(digitCanvas, sample.pixels);
        digitNote.textContent = `Digit ${sample.label}`;

        let peak = 0;
        let cellIdx = 0;
        for (let r = PATCH_START; r < PATCH_START + PATCH_SIZE; r++) {
            for (let c = PATCH_START; c < PATCH_START + PATCH_SIZE; c++) {
                const v = sample.pixels[r * 28 + c];
                if (v > peak) peak = v;

                const cell = cells[cellIdx++];
                const ratio = v / 255;
                cell.textContent = isScaled ? ratio.toFixed(2) : String(v);
                cell.classList.toggle("is-scaled", isScaled && v > 0);

                // Shade each cell using its real brightness while keeping the number readable.
                const bg = Math.round(v * 0.85);
                cell.style.backgroundColor = `rgb(${bg}, ${bg}, ${bg})`;
                cell.style.color = v > 135 ? "#111111" : (v === 0 ? "#5c5c5c" : "#f2f2f2");
            }
        }

        if (isScaled) {
            statusEl.textContent = "Normalized: 0.00 - 1.00 (divided by 255)";
            toggleBtn.textContent = "Show Raw (0-255)";
        } else {
            statusEl.textContent = "Raw brightness: 0 - 255";
            toggleBtn.textContent = "Divide by 255";
        }
    }

    toggleBtn.addEventListener("click", () => {
        isScaled = !isScaled;
        renderScale();
        toggleBtn.blur();
    });

    nextBtn.addEventListener("click", () => {
        sampleIdx = (sampleIdx + 1) % samples.length;
        renderScale();
        nextBtn.blur();
    });

    renderScale();
}

initPrepVisuals();


// Architecture overview and input/output layer explorer.

function initArchDiagram() {
    const samples = window.MNIST_SAMPLES;
    const inputCanvas = document.getElementById("archInputCanvas");
    const outGrid = document.getElementById("archOutputGrid");
    if (!Array.isArray(samples) || samples.length === 0 || !inputCanvas || !outGrid) {
        return;
    }

    const demo = samples[0];
    drawDigitToCanvas(inputCanvas, demo.pixels);

    for (let d = 0; d < 10; d++) {
        const tile = document.createElement("div");
        tile.className = d === demo.label ? "net-arch-digit is-winner" : "net-arch-digit";
        tile.textContent = String(d);
        outGrid.appendChild(tile);
    }
}

initArchDiagram();

// Draw the 784-input to hidden placeholder to 10-output network skeleton SVG.
function initNetworkSkeleton() {
    const svg = document.getElementById("netSkeletonSvg");
    if (!svg) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const inputX = 148;
    const outputX = 716;
    const midLeft = 300;
    const midRight = 560;
    const midTop = 70;
    const midHeight = 294;

    // Place six top input nodes, vertical ellipsis dots, and three bottom nodes to represent all 784 pixels.
    const inputNodes = [
        { y: 80, label: "x0" },
        { y: 108, label: "x1" },
        { y: 136, label: "x2" },
        { y: 164, label: "x3" },
        { y: 192, label: "x4" },
        { y: 220, label: "x5" },
        { y: 298, label: "x781" },
        { y: 326, label: "x782" },
        { y: 354, label: "x783" }
    ];

    // Generate positions for all ten output digit neurons.
    const outputNodes = [];
    for (let d = 0; d < 10; d++) {
        outputNodes.push({ y: 80 + d * 30.4, digit: d });
    }

    // Draw the column headers and neuron counts.
    svg.appendChild(el("text", {
        x: inputX, y: 28, "text-anchor": "middle", fill: "#f8fafc",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Input Layer (X)"));
    svg.appendChild(el("text", {
        x: inputX, y: 47, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "784 neurons"));

    svg.appendChild(el("text", {
        x: (midLeft + midRight) / 2, y: 28, "text-anchor": "middle", fill: "#94a3b8",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Hidden Layer"));
    svg.appendChild(el("text", {
        x: (midLeft + midRight) / 2, y: 47, "text-anchor": "middle", fill: "#64748b",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Hidden for now"));

    svg.appendChild(el("text", {
        x: outputX, y: 28, "text-anchor": "middle", fill: "#f8fafc",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Output Layer (Y)"));
    svg.appendChild(el("text", {
        x: outputX, y: 47, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "10 neurons"));

    // Draw faint connection lines going into and coming out of the masked hidden box.
    const linesGroup = el("g", {
        stroke: "#38d9c8",
        "stroke-opacity": 0.22,
        "stroke-width": 1.1,
        "stroke-dasharray": "4 4"
    });
    const anchorYs = [110, 165, 217, 270, 324];

    for (const n of inputNodes) {
        for (const ay of anchorYs) {
            linesGroup.appendChild(el("line", {
                x1: inputX + 9, y1: n.y, x2: midLeft, y2: ay
            }));
        }
    }

    for (const o of outputNodes) {
        for (const ay of anchorYs) {
            linesGroup.appendChild(el("line", {
                x1: midRight, y1: ay, x2: outputX - 12, y2: o.y
            }));
        }
    }
    svg.appendChild(linesGroup);

    // Draw the condensed input layer neurons.
    for (const n of inputNodes) {
        svg.appendChild(el("circle", {
            cx: inputX, cy: n.y, r: 8.5,
            fill: "#10242b", stroke: "#38d9c8", "stroke-width": 1.6,
            class: "net-sk-node"
        }));
        svg.appendChild(el("text", {
            x: inputX - 18, y: n.y + 4, "text-anchor": "end", fill: "#94a3b8",
            "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, n.label));
    }

    // Draw three ellipsis dots to stand in for the 775 middle pixel neurons.
    for (const dy of [246, 259, 272]) {
        svg.appendChild(el("circle", { cx: inputX, cy: dy, r: 2.2, fill: "#64748b" }));
    }
    svg.appendChild(el("text", {
        x: inputX - 18, y: 263, "text-anchor": "end", fill: "#64748b",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "775 more"));

    // Draw the masked middle box where I reveal the hidden layer later.
    svg.appendChild(el("rect", {
        id: "netSkeletonHiddenRect",
        x: midLeft, y: midTop, width: midRight - midLeft, height: midHeight,
        rx: 4, fill: "#0d141d", stroke: "#334559", "stroke-width": 1.5,
        "stroke-dasharray": "6 6"
    }));
    svg.appendChild(el("circle", {
        cx: (midLeft + midRight) / 2, cy: 185, r: 22,
        fill: "#101824", stroke: "#334559", "stroke-width": 1.5
    }));
    svg.appendChild(el("text", {
        x: (midLeft + midRight) / 2, y: 193, "text-anchor": "middle", fill: "#94a3b8",
        "font-size": 22, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "?"));


    // Draw all ten digit neurons in the output layer.
    for (const o of outputNodes) {
        const grp = el("g", { class: "net-sk-out-group" });
        grp.appendChild(el("circle", {
            cx: outputX, cy: o.y, r: 11.5,
            fill: "#10242b", stroke: "#38d9c8", "stroke-width": 1.6,
            class: "net-sk-node"
        }));
        grp.appendChild(el("text", {
            x: outputX, y: o.y + 4, "text-anchor": "middle", fill: "#f8fafc",
            "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, String(o.digit)));
        grp.appendChild(el("text", {
            x: outputX + 22, y: o.y + 4, "text-anchor": "start", fill: "#94a3b8",
            "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `y${o.digit}`));
        svg.appendChild(grp);
    }
}

initNetworkSkeleton();


// Unveiled 784 to 128 to 10 network diagram.

function initUnveiledNetwork() {
    const svg = document.getElementById("netUnveiledSvg");
    if (!svg) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const inputX = 148;
    const hiddenX = 430;
    const outputX = 716;

    const inputNodes = [
        { y: 80, label: "x0" },
        { y: 108, label: "x1" },
        { y: 136, label: "x2" },
        { y: 164, label: "x3" },
        { y: 192, label: "x4" },
        { y: 220, label: "x5" },
        { y: 298, label: "x781" },
        { y: 326, label: "x782" },
        { y: 354, label: "x783" }
    ];

    const hiddenNodes = [
        { y: 82, label: "h0" },
        { y: 112, label: "h1" },
        { y: 142, label: "h2" },
        { y: 172, label: "h3" },
        { y: 202, label: "h4" },
        { y: 292, label: "h125" },
        { y: 322, label: "h126" },
        { y: 352, label: "h127" }
    ];

    const outputNodes = [];
    for (let d = 0; d < 10; d++) {
        outputNodes.push({ y: 80 + d * 30.4, digit: d });
    }

    // Draw the column headers and neuron counts.
    svg.appendChild(el("text", {
        x: inputX, y: 28, "text-anchor": "middle", fill: "#f8fafc",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Input Layer (X)"));
    svg.appendChild(el("text", {
        x: inputX, y: 47, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "784 neurons"));

    svg.appendChild(el("text", {
        x: hiddenX, y: 28, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Hidden Layer"));
    svg.appendChild(el("text", {
        x: hiddenX, y: 47, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "128 neurons"));

    svg.appendChild(el("text", {
        x: outputX, y: 28, "text-anchor": "middle", fill: "#f8fafc",
        "font-size": 14, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
    }, "Output Layer (Y)"));
    svg.appendChild(el("text", {
        x: outputX, y: 47, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "10 neurons"));

    // Draw the dense connection lines from input to hidden and from hidden to output.
    const lines = el("g", {
        stroke: "#38d9c8",
        "stroke-opacity": 0.16,
        "stroke-width": 1
    });

    for (const n of inputNodes) {
        for (const h of hiddenNodes) {
            lines.appendChild(el("line", { x1: inputX + 9, y1: n.y, x2: hiddenX - 10, y2: h.y }));
        }
    }

    for (const h of hiddenNodes) {
        for (const o of outputNodes) {
            lines.appendChild(el("line", { x1: hiddenX + 10, y1: h.y, x2: outputX - 12, y2: o.y }));
        }
    }
    svg.appendChild(lines);

    // Highlight the newly unveiled hidden layer column with a faint frame.
    svg.appendChild(el("rect", {
        x: hiddenX - 46, y: 62, width: 92, height: 310,
        rx: 4, fill: "rgba(56, 217, 200, 0.06)", stroke: "rgba(56, 217, 200, 0.38)", "stroke-width": 1.2
    }));

    // Input layer nodes.
    for (const n of inputNodes) {
        svg.appendChild(el("circle", {
            cx: inputX, cy: n.y, r: 8.5,
            fill: "#10242b", stroke: "#38d9c8", "stroke-width": 1.6
        }));
        svg.appendChild(el("text", {
            x: inputX - 18, y: n.y + 4, "text-anchor": "end", fill: "#94a3b8",
            "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, n.label));
    }
    for (const dy of [246, 259, 272]) {
        svg.appendChild(el("circle", { cx: inputX, cy: dy, r: 2.2, fill: "#64748b" }));
    }

    // Draw the 128 hidden layer nodes condensed with a vertical ellipsis.
    for (const h of hiddenNodes) {
        svg.appendChild(el("circle", {
            cx: hiddenX, cy: h.y, r: 9.5,
            fill: "#12363c", stroke: "#5eead4", "stroke-width": 1.8
        }));
        svg.appendChild(el("text", {
            x: hiddenX + 17, y: h.y + 4, "text-anchor": "start", fill: "#7dd3c8",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, h.label));
    }
    for (const dy of [234, 247, 260]) {
        svg.appendChild(el("circle", { cx: hiddenX, cy: dy, r: 2.3, fill: "#38d9c8" }));
    }

    // Output layer nodes for digits 0 through 9.
    for (const o of outputNodes) {
        const grp = el("g", { class: "net-sk-out-group" });
        grp.appendChild(el("circle", {
            cx: outputX, cy: o.y, r: 11.5,
            fill: "#10242b", stroke: "#38d9c8", "stroke-width": 1.6,
            class: "net-sk-node"
        }));
        grp.appendChild(el("text", {
            x: outputX, y: o.y + 4, "text-anchor": "middle", fill: "#f8fafc",
            "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, String(o.digit)));
        grp.appendChild(el("text", {
            x: outputX + 22, y: o.y + 4, "text-anchor": "start", fill: "#94a3b8",
            "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `y${o.digit}`));
        svg.appendChild(grp);
    }

    // Add the connection count captions along the bottom.
    svg.appendChild(el("text", {
        x: (inputX + hiddenX) / 2, y: 382, "text-anchor": "middle", fill: "#64748b",
        "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "784 × 128 = 100,352 weights"));
    svg.appendChild(el("text", {
        x: (hiddenX + outputX) / 2, y: 382, "text-anchor": "middle", fill: "#64748b",
        "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "128 × 10 = 1,280 weights"));
}

initUnveiledNetwork();


// Interactive single-neuron weights and biases visualizer.

function initWeightsBiasesViz() {
    const svg = document.getElementById("wbSvg");
    const sliders = [
        document.getElementById("wbW1"),
        document.getElementById("wbW2"),
        document.getElementById("wbW3")
    ];
    const valEls = [
        document.getElementById("wbW1Val"),
        document.getElementById("wbW2Val"),
        document.getElementById("wbW3Val")
    ];
    const biasSlider = document.getElementById("wbBias");
    const biasValEl = document.getElementById("wbBiasVal");
    const formulaEl = document.getElementById("wbFormula");
    const randomBtn = document.getElementById("wbRandomBtn");
    const resetBtn = document.getElementById("wbResetBtn");

    if (!svg || !biasSlider || !formulaEl || sliders.some((s) => !s)) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // Three sample normalized pixel inputs feeding into my demo hidden neuron.
    const inputs = [
        { name: "x₁", val: 0.90, y: 54 },
        { name: "x₂", val: 0.50, y: 120 },
        { name: "x₃", val: 0.20, y: 186 }
    ];
    const inX = 95;
    const neuronX = 430;
    const neuronY = 120;
    const outX = 575;

    // Build the SVG wires and labels once so slider drags update smoothly.
    const wireEls = [];
    const wireLabelEls = [];

    for (let i = 0; i < inputs.length; i++) {
        const inp = inputs[i];
        const line = el("line", {
            x1: inX + 26, y1: inp.y, x2: neuronX - 38, y2: neuronY,
            "stroke-linecap": "round"
        });
        svg.appendChild(line);
        wireEls.push(line);

        const lx = inX + 148;
        const ly = inp.y + (neuronY - inp.y) * 0.42 - 8;
        const wLabel = el("text", {
            x: lx, y: ly, "text-anchor": "middle",
            "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        });
        svg.appendChild(wLabel);
        wireLabelEls.push(wLabel);
    }

    // Draw the bias arrow entering the neuron from above.
    const biasLine = el("line", {
        x1: neuronX, y1: 42, x2: neuronX, y2: neuronY - 40,
        stroke: "#f0b86e", "stroke-width": 2, "stroke-dasharray": "4 3"
    });
    svg.appendChild(biasLine);

    const biasPill = el("rect", {
        x: neuronX - 42, y: 14, width: 84, height: 26, rx: 3,
        fill: "#1f1910", stroke: "#f0b86e", "stroke-width": 1.4
    });
    svg.appendChild(biasPill);

    const biasText = el("text", {
        x: neuronX, y: 31, "text-anchor": "middle", fill: "#f3c88a",
        "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    });
    svg.appendChild(biasText);

    // Draw the output arrow leaving the right side of the neuron.
    const outLine = el("line", {
        x1: neuronX + 38, y1: neuronY, x2: outX - 34, y2: neuronY,
        stroke: "#38d9c8", "stroke-width": 2.2
    });
    svg.appendChild(outLine);

    // Draw the three input nodes on the left.
    for (const inp of inputs) {
        const shade = Math.round(28 + inp.val * 70);
        svg.appendChild(el("circle", {
            cx: inX, cy: inp.y, r: 24,
            fill: `rgb(${shade}, ${shade}, ${shade})`,
            stroke: "#475569", "stroke-width": 1.6
        }));
        svg.appendChild(el("text", {
            x: inX, y: inp.y - 2, "text-anchor": "middle", fill: "#cbd5e1",
            "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, inp.name));
        svg.appendChild(el("text", {
            x: inX, y: inp.y + 13, "text-anchor": "middle", fill: "#f8fafc",
            "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, inp.val.toFixed(2)));
    }

    // Draw the main hidden neuron circle in the center.
    const neuronCircle = el("circle", {
        cx: neuronX, cy: neuronY, r: 38,
        fill: "#10242b", stroke: "#38d9c8", "stroke-width": 2.4
    });
    svg.appendChild(neuronCircle);

    svg.appendChild(el("text", {
        x: neuronX, y: neuronY - 10, "text-anchor": "middle", fill: "#94a3b8",
        "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Neuron"));

    const neuronSumText = el("text", {
        x: neuronX, y: neuronY + 12, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 16, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    });
    svg.appendChild(neuronSumText);

    // Draw the output value badge on the right.
    const outBox = el("rect", {
        x: outX - 34, y: neuronY - 22, width: 84, height: 44, rx: 4,
        fill: "#0d141d", stroke: "#38d9c8", "stroke-width": 1.6
    });
    svg.appendChild(outBox);

    const outLabel = el("text", {
        x: outX + 8, y: neuronY - 4, "text-anchor": "middle", fill: "#94a3b8",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Score z");

    const outValText = el("text", {
        x: outX + 8, y: neuronY + 13, "text-anchor": "middle", fill: "#5eead4",
        "font-size": 13.5, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    });
    svg.appendChild(outLabel);
    svg.appendChild(outValText);

    function fmtSigned(v) {
        return (v >= 0 ? "+" : "") + v.toFixed(1);
    }

    function renderNeuron() {
        const weights = sliders.map((s) => parseFloat(s.value));
        const bias = parseFloat(biasSlider.value);

        let z = bias;
        for (let i = 0; i < inputs.length; i++) {
            const w = weights[i];
            z += inputs[i].val * w;

            valEls[i].textContent = fmtSigned(w);
            valEls[i].classList.toggle("is-neg", w < 0);

            const line = wireEls[i];
            const strength = Math.abs(w);
            const width = 1.2 + strength * 2.6;
            let color = "#475569";
            if (w > 0.05) color = "#38d9c8";
            else if (w < -0.05) color = "#f27c72";

            line.setAttribute("stroke", color);
            line.setAttribute("stroke-width", width.toFixed(1));
            line.setAttribute("stroke-opacity", (0.28 + Math.min(1, strength / 2) * 0.72).toFixed(2));

            wireLabelEls[i].textContent = `w${i + 1} = ${fmtSigned(w)}`;
            wireLabelEls[i].setAttribute("fill", w < -0.05 ? "#f27c72" : (w > 0.05 ? "#5eead4" : "#94a3b8"));
        }

        biasValEl.textContent = fmtSigned(bias);
        biasValEl.className = "wb-slider-val is-bias";
        biasText.textContent = `b = ${fmtSigned(bias)}`;

        const zStr = (z >= 0 ? "+" : "") + z.toFixed(2);
        const isPos = z >= 0;
        const accent = isPos ? "#38d9c8" : "#f27c72";
        const bright = isPos ? "#5eead4" : "#f27c72";

        neuronCircle.setAttribute("stroke", accent);
        neuronCircle.setAttribute("fill", isPos ? "#10242b" : "#2c161a");
        neuronSumText.textContent = zStr;
        neuronSumText.setAttribute("fill", bright);

        outLine.setAttribute("stroke", accent);
        outBox.setAttribute("stroke", accent);
        outValText.textContent = zStr;
        outValText.setAttribute("fill", bright);

        const terms = inputs
            .map((inp, idx) => `(${inp.val.toFixed(2)} × ${fmtSigned(weights[idx])})`)
            .join(" + ");
        formulaEl.innerHTML =
            `z = ${terms} + (${fmtSigned(bias)}) = <strong class="${isPos ? "" : "is-neg"}">${zStr}</strong>`;
    }

    for (const s of [...sliders, biasSlider]) {
        s.addEventListener("input", renderNeuron);
    }

    randomBtn.addEventListener("click", () => {
        for (const s of [...sliders, biasSlider]) {
            const rnd = Math.round((Math.random() * 4 - 2) * 10) / 10;
            s.value = String(rnd);
        }
        renderNeuron();
        randomBtn.blur();
    });

    resetBtn.addEventListener("click", () => {
        sliders[0].value = "1.2";
        sliders[1].value = "-0.8";
        sliders[2].value = "0.5";
        biasSlider.value = "-0.2";
        renderNeuron();
        resetBtn.blur();
    });

    renderNeuron();
}

initWeightsBiasesViz();


// Interactive ReLU activation curve visualizer.

function initReluViz() {
    const svg = document.getElementById("reluSvg");
    const slider = document.getElementById("reluSlider");
    const sliderVal = document.getElementById("reluSliderVal");
    const inVal = document.getElementById("reluInVal");
    const outVal = document.getElementById("reluOutVal");
    if (!svg || !slider || !inVal || !outVal) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // Map graph coordinates with x covering z in [-3, 3] and y covering ReLU(z) in [0, 3].
    const xMin = 36;
    const xMax = 330;
    const yZero = 154;
    const yTop = 26;
    const xZero = (xMin + xMax) / 2;

    function mapX(z) {
        return xZero + (z / 3) * ((xMax - xMin) / 2);
    }

    function mapY(v) {
        return yZero - (v / 3) * (yZero - yTop);
    }

    // Axes
    svg.appendChild(el("line", { x1: xMin, y1: yZero, x2: xMax, y2: yZero, stroke: "#263344", "stroke-width": 1.2 }));
    svg.appendChild(el("line", { x1: xZero, y1: yTop, x2: xZero, y2: yZero + 12, stroke: "#263344", "stroke-width": 1.2 }));

    // Axis labels
    svg.appendChild(el("text", {
        x: xMin, y: yZero + 18, "text-anchor": "middle", fill: "#64748b",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "-3"));
    svg.appendChild(el("text", {
        x: xZero, y: yZero + 22, "text-anchor": "middle", fill: "#64748b",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "0"));
    svg.appendChild(el("text", {
        x: xMax, y: yZero + 18, "text-anchor": "middle", fill: "#64748b",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "+3"));
    svg.appendChild(el("text", {
        x: xZero + 8, y: yTop + 6, "text-anchor": "start", fill: "#64748b",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Output"));

    // Draw the flat zero branch for negatives and the rising linear branch for positives.
    svg.appendChild(el("line", {
        x1: xMin, y1: yZero, x2: xZero, y2: yZero,
        stroke: "#f27c72", "stroke-width": 3, "stroke-linecap": "round"
    }));
    svg.appendChild(el("line", {
        x1: xZero, y1: yZero, x2: xMax, y2: yTop,
        stroke: "#38d9c8", "stroke-width": 3, "stroke-linecap": "round"
    }));

    const guide = el("line", {
        stroke: "#38d9c8", "stroke-width": 1.2, "stroke-dasharray": "4 3", "stroke-opacity": 0.55
    });
    svg.appendChild(guide);

    const dot = el("circle", { r: 7, "stroke-width": 2 });
    svg.appendChild(dot);

    const outBox = outVal.closest(".relu-box-out");

    function renderRelu() {
        const z = parseFloat(slider.value);
        const y = Math.max(0, z);
        const isOn = z > 0;
        const zStr = (z >= 0 ? "+" : "") + z.toFixed(1);

        sliderVal.textContent = zStr;
        sliderVal.classList.toggle("is-neg", z < 0);
        inVal.textContent = zStr;
        outVal.textContent = y.toFixed(1);

        if (outBox) outBox.classList.toggle("is-off", !isOn);

        const px = mapX(z);
        const py = mapY(y);
        dot.setAttribute("cx", px.toFixed(1));
        dot.setAttribute("cy", py.toFixed(1));
        dot.setAttribute("fill", isOn ? "#5eead4" : "#f27c72");
        dot.setAttribute("stroke", isOn ? "#10242b" : "#2c161a");

        guide.setAttribute("x1", px.toFixed(1));
        guide.setAttribute("y1", yZero);
        guide.setAttribute("x2", px.toFixed(1));
        guide.setAttribute("y2", py.toFixed(1));
        guide.setAttribute("stroke", isOn ? "#38d9c8" : "#f27c72");
    }

    slider.addEventListener("input", renderRelu);
    renderRelu();
}

initReluViz();


// Interactive four-digit Softmax probability visualizer.

function initSoftmaxViz() {
    const container = document.getElementById("smRows");
    if (!container) return;

    const defaults = [
        { digit: 3, score: 0.4 },
        { digit: 5, score: 2.6 },
        { digit: 8, score: 0.9 },
        { digit: 9, score: -0.8 }
    ];

    const items = defaults.map((d) => {
        const row = document.createElement("div");
        row.className = "sm-row";

        const label = document.createElement("span");
        label.className = "sm-digit";
        label.textContent = `Digit ${d.digit}`;

        const slider = document.createElement("input");
        slider.type = "range";
        slider.min = "-3";
        slider.max = "5";
        slider.step = "0.1";
        slider.value = String(d.score);

        const raw = document.createElement("span");
        raw.className = "sm-raw";

        const track = document.createElement("div");
        track.className = "sm-bar-track";
        const fill = document.createElement("div");
        fill.className = "sm-bar-fill";
        track.appendChild(fill);

        const pct = document.createElement("span");
        pct.className = "sm-pct";

        row.appendChild(label);
        row.appendChild(slider);
        row.appendChild(raw);
        row.appendChild(track);
        row.appendChild(pct);
        container.appendChild(row);

        return { digit: d.digit, defaultScore: d.score, row, slider, raw, fill, pct };
    });

    function renderSoftmax() {
        const scores = items.map((it) => parseFloat(it.slider.value));
        const maxScore = Math.max(...scores);
        const exps = scores.map((s) => Math.exp(s - maxScore));
        const sumExp = exps.reduce((acc, v) => acc + v, 0);
        const probs = exps.map((e) => e / sumExp);

        let bestIdx = 0;
        for (let i = 1; i < probs.length; i++) {
            if (probs[i] > probs[bestIdx]) bestIdx = i;
        }

        items.forEach((it, idx) => {
            const s = scores[idx];
            const p = probs[idx] * 100;
            it.raw.textContent = (s >= 0 ? "+" : "") + s.toFixed(1);
            it.fill.style.width = `${p.toFixed(1)}%`;
            it.pct.textContent = `${p.toFixed(1)}%`;
            it.row.classList.toggle("is-winner", idx === bestIdx);
        });
    }

    for (const it of items) {
        it.slider.addEventListener("input", renderSoftmax);
    }

    renderSoftmax();
}

initSoftmaxViz();


// Interactive training loop visualizers.

// Untrained guess vs true answer error table.
function initErrorViz() {
    const samples = window.MNIST_SAMPLES;
    const canvas = document.getElementById("errDigitCanvas");
    const trueLabelEl = document.getElementById("errTrueLabel");
    const rowsWrap = document.getElementById("errRows");
    const rollBtn = document.getElementById("errRollBtn");
    const digitBtn = document.getElementById("errDigitBtn");
    if (!Array.isArray(samples) || samples.length === 0 || !canvas || !rowsWrap) return;

    const rowRefs = [];
    for (let d = 0; d < 10; d++) {
        const row = document.createElement("div");
        row.className = "err-row";

        const num = document.createElement("span");
        num.className = "err-digit-num";
        num.textContent = String(d);

        const guessCell = document.createElement("div");
        guessCell.className = "err-guess-cell";
        const track = document.createElement("div");
        track.className = "err-bar-track";
        const fill = document.createElement("div");
        fill.className = "err-bar-fill";
        track.appendChild(fill);
        const pct = document.createElement("span");
        pct.className = "err-guess-pct";
        guessCell.appendChild(track);
        guessCell.appendChild(pct);

        const trueVal = document.createElement("span");
        trueVal.className = "err-true-val";

        const diffVal = document.createElement("span");
        diffVal.className = "err-diff-val";

        row.appendChild(num);
        row.appendChild(guessCell);
        row.appendChild(trueVal);
        row.appendChild(diffVal);
        rowsWrap.appendChild(row);
        rowRefs.push({ row, fill, pct, trueVal, diffVal });
    }

    let sampleIdx = 0;

    function randomProbs() {
        const raw = [];
        for (let i = 0; i < 10; i++) {
            raw.push(Math.exp((Math.random() - 0.5) * 1.4));
        }
        const sum = raw.reduce((a, b) => a + b, 0);
        return raw.map((v) => v / sum);
    }

    function renderError() {
        const sample = samples[sampleIdx];
        const probs = randomProbs();
        drawDigitToCanvas(canvas, sample.pixels);
        trueLabelEl.textContent = `True digit: ${sample.label}`;

        for (let d = 0; d < 10; d++) {
            const isTrue = d === sample.label;
            const pPct = probs[d] * 100;
            const targetPct = isTrue ? 100 : 0;
            const diff = pPct - targetPct;

            const ref = rowRefs[d];
            ref.row.classList.toggle("is-true", isTrue);
            ref.fill.style.width = `${Math.min(100, pPct * 2.5).toFixed(1)}%`;
            ref.pct.textContent = `${pPct.toFixed(0)}%`;
            ref.trueVal.textContent = `${targetPct}%`;
            ref.diffVal.textContent = `${diff >= 0 ? "+" : ""}${diff.toFixed(0)}%`;
            ref.diffVal.className = isTrue ? "err-diff-val is-boost" : "err-diff-val is-drop";
        }
    }

    rollBtn.addEventListener("click", () => {
        renderError();
        rollBtn.blur();
    });

    digitBtn.addEventListener("click", () => {
        sampleIdx = (sampleIdx + 1) % samples.length;
        renderError();
        digitBtn.blur();
    });

    renderError();
}

// Animated forward and backward pass diagram with light pulses moving along the weights.
function initBackpropViz() {
    const svg = document.getElementById("bpSvg");
    const runBtn = document.getElementById("bpRunBtn");
    const pills = Array.from(document.querySelectorAll(".bp-step-pill"));
    if (!svg || !runBtn) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // Add a soft SVG glow filter for the traveling light pulses.
    const defs = el("defs");
    const filter = el("filter", { id: "bpPulseGlow", x: "-40%", y: "-40%", width: "180%", height: "180%" });
    filter.appendChild(el("feGaussianBlur", { stdDeviation: 2.6, result: "blur" }));
    const merge = el("feMerge");
    merge.appendChild(el("feMergeNode", { in: "blur" }));
    merge.appendChild(el("feMergeNode", { in: "SourceGraphic" }));
    filter.appendChild(merge);
    defs.appendChild(filter);
    svg.appendChild(defs);

    const cols = [
        { x: 105, title: "Input", ys: [58, 100, 142, 184] },
        { x: 340, title: "Hidden", ys: [46, 84, 121, 158, 196] },
        { x: 575, title: "Output", ys: [58, 100, 142, 184] }
    ];

    function makeWire(x1, y1, x2, y2, delay) {
        const dx = x2 - x1;
        const dy = y2 - y1;
        const len = Math.hypot(dx, dy);
        const baseWidth = 1.1 + Math.random() * 1.4;

        const base = el("line", {
            x1, y1, x2, y2,
            stroke: "#1f2b38", "stroke-width": baseWidth.toFixed(2), "stroke-linecap": "round"
        });
        const streak = el("line", {
            x1, y1, x2, y2,
            stroke: "#38d9c8", "stroke-width": 2.6, "stroke-linecap": "round",
            opacity: 0, filter: "url(#bpPulseGlow)"
        });
        const spark = el("circle", {
            cx: x1, cy: y1, r: 3.2,
            fill: "#5eead4", opacity: 0, filter: "url(#bpPulseGlow)"
        });

        return { x1, y1, x2, y2, len, delay, baseWidth, base, streak, spark };
    }

    const baseGroup = el("g");
    const streakGroup = el("g");
    const sparkGroup = el("g");
    svg.appendChild(baseGroup);
    svg.appendChild(streakGroup);
    svg.appendChild(sparkGroup);

    const wires1 = [];
    const wires2 = [];
    const errWires = [];

    cols[0].ys.forEach((y1, i) => {
        cols[1].ys.forEach((y2, j) => {
            const w = makeWire(cols[0].x + 12, y1, cols[1].x - 12, y2, ((i + j) % 4) * 0.045);
            baseGroup.appendChild(w.base);
            streakGroup.appendChild(w.streak);
            sparkGroup.appendChild(w.spark);
            wires1.push(w);
        });
    });

    cols[1].ys.forEach((y1, i) => {
        cols[2].ys.forEach((y2, j) => {
            const w = makeWire(cols[1].x + 12, y1, cols[2].x - 12, y2, ((i + j) % 4) * 0.045);
            baseGroup.appendChild(w.base);
            streakGroup.appendChild(w.streak);
            sparkGroup.appendChild(w.spark);
            wires2.push(w);
        });
    });

    // Short wires linking the output nodes into the error check box.
    const errBoxX = 648;
    const errBoxCenterY = 121;
    cols[2].ys.forEach((y1, i) => {
        const w = makeWire(cols[2].x + 12, y1, errBoxX, errBoxCenterY, i * 0.03);
        baseGroup.appendChild(w.base);
        streakGroup.appendChild(w.streak);
        sparkGroup.appendChild(w.spark);
        errWires.push(w);
    });

    // Draw the error check box on the far right.
    const errBox = el("rect", {
        x: errBoxX, y: 88, width: 92, height: 66, rx: 4,
        fill: "#0d141d", stroke: "#334559", "stroke-width": 1.6
    });
    svg.appendChild(errBox);
    svg.appendChild(el("text", {
        x: errBoxX + 46, y: 116, "text-anchor": "middle", fill: "#e2e8f0",
        "font-size": 12.5, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Error"));
    svg.appendChild(el("text", {
        x: errBoxX + 46, y: 135, "text-anchor": "middle", fill: "#94a3b8",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Guess - Y"));

    const nodeGroups = cols.map((col) => {
        svg.appendChild(el("text", {
            x: col.x, y: 24, "text-anchor": "middle", fill: "#e2e8f0",
            "font-size": 12.5, "font-weight": 700, "font-family": "'Electrolize', Roboto, Segoe UI, Arial, sans-serif"
        }, col.title));
        return col.ys.map((y) => {
            const c = el("circle", {
                cx: col.x, cy: y, r: 12,
                fill: "#101824", stroke: "#334559", "stroke-width": 1.8
            });
            svg.appendChild(c);
            return c;
        });
    });

    const dirLabel = el("text", {
        x: 340, y: 234, "text-anchor": "middle", fill: "#64748b",
        "font-size": 12, "font-weight": 700, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
    }, "Click 'Run 1 Training Pass' to animate");
    svg.appendChild(dirLabel);

    function setNodes(list, fill, stroke) {
        for (const n of list) {
            n.setAttribute("fill", fill);
            n.setAttribute("stroke", stroke);
        }
    }

    function setPill(phase, cls) {
        for (const p of pills) {
            p.classList.remove("is-active", "is-active-err", "is-active-back");
            if (Number(p.dataset.phase) === phase) p.classList.add(cls);
        }
    }

    // Animate a glowing streak and spark along a wire, reversing direction during backprop.
    function renderWirePulse(w, progress, reverse, lineColor, sparkColor) {
        const localT = (progress - w.delay) / (1 - w.delay);
        if (localT <= 0 || localT >= 1) {
            w.streak.setAttribute("opacity", "0");
            w.spark.setAttribute("opacity", "0");
            return;
        }

        const headT = reverse ? 1 - localT : localT;
        const tailSpan = 0.34;
        const tailT = reverse
            ? Math.min(1, headT + tailSpan)
            : Math.max(0, headT - tailSpan);

        const hx = w.x1 + (w.x2 - w.x1) * headT;
        const hy = w.y1 + (w.y2 - w.y1) * headT;
        const tx = w.x1 + (w.x2 - w.x1) * tailT;
        const ty = w.y1 + (w.y2 - w.y1) * tailT;

        const fade = Math.sin(localT * Math.PI);
        w.streak.setAttribute("x1", tx.toFixed(1));
        w.streak.setAttribute("y1", ty.toFixed(1));
        w.streak.setAttribute("x2", hx.toFixed(1));
        w.streak.setAttribute("y2", hy.toFixed(1));
        w.streak.setAttribute("stroke", lineColor);
        w.streak.setAttribute("opacity", (0.25 + fade * 0.75).toFixed(2));

        w.spark.setAttribute("cx", hx.toFixed(1));
        w.spark.setAttribute("cy", hy.toFixed(1));
        w.spark.setAttribute("fill", sparkColor);
        w.spark.setAttribute("opacity", (0.35 + fade * 0.65).toFixed(2));
    }

    function clearPulses(list) {
        for (const w of list) {
            w.streak.setAttribute("opacity", "0");
            w.spark.setAttribute("opacity", "0");
        }
    }

    function resetAll() {
        clearPulses(wires1);
        clearPulses(wires2);
        clearPulses(errWires);
        for (const w of [...wires1, ...wires2, ...errWires]) {
            w.base.setAttribute("stroke", "#1f2b38");
            w.base.setAttribute("stroke-width", w.baseWidth.toFixed(2));
        }
        for (const g of nodeGroups) setNodes(g, "#101824", "#334559");
        errBox.setAttribute("stroke", "#334559");
        errBox.setAttribute("fill", "#0d141d");
    }

    let animId = null;

    // Millisecond timeline ranges for each stage so I can replay the whole pass or one piece at a time.
    const phaseRanges = {
        1: [0, 1520],
        2: [1520, 2200],
        3: [2200, 3720],
        4: [3720, 4550]
    };

    function playRange(startOffset, endOffset) {
        if (animId !== null) cancelAnimationFrame(animId);
        resetAll();

        const startTime = performance.now();
        let weightsNudged = false;

        function frame(now) {
            const t = startOffset + (now - startTime);

            if (t >= endOffset) {
                clearPulses(wires1);
                clearPulses(wires2);
                clearPulses(errWires);
                animId = null;
                return;
            }

            if (t < 1520) {
                // Forward pass animation moving left to right.
                setPill(1, "is-active");
                dirLabel.textContent = "Guessing Forward";
                dirLabel.setAttribute("fill", "#5eead4");

                setNodes(nodeGroups[0], "#123238", "#38d9c8");

                const p1 = Math.min(1, t / 800);
                for (const w of wires1) renderWirePulse(w, p1, false, "#38d9c8", "#5eead4");

                if (t >= 680) {
                    setNodes(nodeGroups[1], "#123238", "#38d9c8");
                }

                if (t >= 720) {
                    const p2 = Math.min(1, (t - 720) / 800);
                    for (const w of wires2) renderWirePulse(w, p2, false, "#38d9c8", "#5eead4");
                }

                if (t >= 1380) {
                    setNodes(nodeGroups[2], "#123238", "#5eead4");
                }
            } else if (t < 2200) {
                // Measure the prediction error against the true label.
                clearPulses(wires1);
                clearPulses(wires2);
                setPill(2, "is-active-err");
                dirLabel.textContent = "Comparing Guess vs. True Answer";
                dirLabel.setAttribute("fill", "#f3c88a");

                const pe = Math.min(1, (t - 1520) / 560);
                for (const w of errWires) renderWirePulse(w, pe, false, "#f0b86e", "#f3c88a");
                setNodes(nodeGroups[2], "#261d10", "#f0b86e");
                errBox.setAttribute("stroke", "#f0b86e");
                errBox.setAttribute("fill", "#221a0f");
            } else if (t < 3720) {
                // Backward pass animation sending error gradients right to left.
                clearPulses(errWires);
                setPill(3, "is-active-back");
                dirLabel.textContent = "Backtracking Error";
                dirLabel.setAttribute("fill", "#fca5a5");

                setNodes(nodeGroups[2], "#34181d", "#f27c72");
                errBox.setAttribute("stroke", "#f27c72");

                const pb2 = Math.min(1, (t - 2200) / 800);
                for (const w of wires2) renderWirePulse(w, pb2, true, "#f27c72", "#fca5a5");

                if (t >= 2880) {
                    setNodes(nodeGroups[1], "#34181d", "#f27c72");
                }

                if (t >= 2920) {
                    const pb1 = Math.min(1, (t - 2920) / 800);
                    for (const w of wires1) renderWirePulse(w, pb1, true, "#f27c72", "#fca5a5");
                }

                if (t >= 3580) {
                    setNodes(nodeGroups[0], "#34181d", "#f27c72");
                }
            } else {
                // Nudge the weights slightly to shrink the mistake.
                clearPulses(wires1);
                clearPulses(wires2);
                setPill(4, "is-active");
                dirLabel.textContent = "Weights Updated! Ready for Next Batch";
                dirLabel.setAttribute("fill", "#5eead4");

                if (!weightsNudged) {
                    weightsNudged = true;
                    for (const w of [...wires1, ...wires2]) {
                        w.baseWidth = Math.max(0.8, Math.min(3.2, w.baseWidth + (Math.random() - 0.5) * 0.9));
                        w.base.setAttribute("stroke-width", w.baseWidth.toFixed(2));
                    }
                }

                const fade = 1 - (t - 3720) / 830;
                const wireColor = fade > 0.25 ? "#38d9c8" : "#26424a";
                for (const w of [...wires1, ...wires2]) {
                    w.base.setAttribute("stroke", wireColor);
                }
                for (const g of nodeGroups) setNodes(g, "#10242b", "#38d9c8");
                errBox.setAttribute("stroke", "#334559");
                errBox.setAttribute("fill", "#0d141d");
            }

            animId = requestAnimationFrame(frame);
        }

        animId = requestAnimationFrame(frame);
    }

    let autoTimer = null;

    function cancelAuto() {
        if (autoTimer !== null) {
            clearTimeout(autoTimer);
            autoTimer = null;
        }
    }

    runBtn.addEventListener("click", () => {
        cancelAuto();
        playRange(0, 4550);
        runBtn.blur();
    });

    // Clicking any pill lets me replay just that part of the loop.
    for (const pill of pills) {
        pill.addEventListener("click", () => {
            cancelAuto();
            const range = phaseRanges[Number(pill.dataset.phase)];
            if (range) {
                playRange(range[0], range[1]);
            }
            pill.blur();
        });
    }

    // Autoplay one full pass the first time this block appears.
    const bpBlock = document.getElementById("trainBackpropBlock");
    if (bpBlock) {
        let hasAutoPlayed = false;
        bpBlock._onReveal = () => {
            if (hasAutoPlayed) return;
            hasAutoPlayed = true;
            autoTimer = setTimeout(() => {
                autoTimer = null;
                playRange(0, 4550);
            }, 450);
        };
    }
}

// Interactive error valley demo for gradient descent and learning rate.
function initGradientDescentViz() {
    const svg = document.getElementById("gdSvg");
    const lrGroup = document.getElementById("gdLrBtns");
    const stepBtn = document.getElementById("gdStepBtn");
    const resetBtn = document.getElementById("gdResetBtn");
    const readoutEl = document.getElementById("gdReadout");
    if (!svg || !lrGroup || !stepBtn || !resetBtn) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // Plot the parabola y = w^2 over w in [-2.6, 2.6].
    const xLeft = 56;
    const xRight = 590;
    const yBottom = 178;
    const yTop = 24;
    const wMax = 2.6;

    function mapX(w) {
        const clamped = Math.max(-wMax, Math.min(wMax, w));
        return xLeft + ((clamped + wMax) / (2 * wMax)) * (xRight - xLeft);
    }

    function mapY(loss) {
        const clamped = Math.min(wMax * wMax, loss);
        return yBottom - (clamped / (wMax * wMax)) * (yBottom - yTop);
    }

    // Build the SVG curve path.
    const pts = [];
    for (let i = 0; i <= 80; i++) {
        const w = -wMax + (i / 80) * (2 * wMax);
        pts.push(`${mapX(w).toFixed(1)},${mapY(w * w).toFixed(1)}`);
    }
    svg.appendChild(el("polyline", {
        points: pts.join(" "), fill: "none", stroke: "#334559", "stroke-width": 2.5
    }));

    // Draw the axis labels and the minimum marker at the bottom.
    svg.appendChild(el("text", {
        x: 20, y: 100, fill: "#64748b", "font-size": 11,
        "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace",
        transform: "rotate(-90 20 100)", "text-anchor": "middle"
    }, "Error"));
    svg.appendChild(el("text", {
        x: (xLeft + xRight) / 2, y: 202, fill: "#64748b", "font-size": 11,
        "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace", "text-anchor": "middle"
    }, "Weight value (lowest error at center)"));

    svg.appendChild(el("circle", {
        cx: mapX(0), cy: mapY(0), r: 5, fill: "#070c12", stroke: "#38d9c8", "stroke-width": 1.5
    }));

    const trailGroup = el("g");
    svg.appendChild(trailGroup);

    const ball = el("circle", {
        r: 9, fill: "#5eead4", stroke: "#10242b", "stroke-width": 2
    });
    svg.appendChild(ball);

    const lrButtons = Array.from(lrGroup.querySelectorAll("button[data-lr]"));
    let lr = 0.22;
    let w = -2.1;
    let steps = 0;
    let history = [w];

    function renderBall() {
        trailGroup.innerHTML = "";
        for (let i = 1; i < history.length; i++) {
            const prev = history[i - 1];
            const curr = history[i];
            trailGroup.appendChild(el("line", {
                x1: mapX(prev).toFixed(1), y1: mapY(prev * prev).toFixed(1),
                x2: mapX(curr).toFixed(1), y2: mapY(curr * curr).toFixed(1),
                stroke: Math.abs(curr) > Math.abs(prev) ? "#f27c72" : "#38d9c8",
                "stroke-width": 1.8, "stroke-dasharray": "4 3", "stroke-opacity": 0.75
            }));
        }

        const loss = w * w;
        const overshot = Math.abs(w) > 2.25;
        ball.setAttribute("cx", mapX(w).toFixed(1));
        ball.setAttribute("cy", mapY(loss).toFixed(1));
        ball.setAttribute("fill", overshot ? "#f27c72" : "#5eead4");

        if (overshot) {
            readoutEl.textContent = `Step ${steps}, Error: ${loss.toFixed(2)} (overshot!)`;
            readoutEl.classList.add("is-bad");
        } else if (loss < 0.04) {
            readoutEl.textContent = `Step ${steps}, Error: ${loss.toFixed(3)} (lowest!)`;
            readoutEl.classList.remove("is-bad");
        } else {
            readoutEl.textContent = `Step ${steps}, Error: ${loss.toFixed(2)}`;
            readoutEl.classList.remove("is-bad");
        }
    }

    function resetBall() {
        w = -2.1;
        steps = 0;
        history = [w];
        renderBall();
    }

    for (const btn of lrButtons) {
        btn.addEventListener("click", () => {
            lr = parseFloat(btn.dataset.lr);
            for (const b of lrButtons) {
                const active = b === btn;
                b.classList.toggle("is-active", active);
                b.classList.toggle("prep-btn-primary", active);
            }
            resetBall();
            btn.blur();
        });
    }

    stepBtn.addEventListener("click", () => {
        if (Math.abs(w) < 2.65) {
            // Since the derivative of w^2 is 2*w, I move downhill with w = w - lr * (2*w).
            w = w - lr * (2 * w);
            steps++;
            history.push(w);
            renderBall();
        }
        stepBtn.blur();
    });

    resetBtn.addEventListener("click", () => {
        resetBall();
        resetBtn.blur();
    });

    renderBall();
}

// Live 30-epoch accuracy curve matching my MNIST.ipynb MLP training run.
function initEpochsViz() {
    const svg = document.getElementById("epSvg");
    const playBtn = document.getElementById("epPlayBtn");
    const resetBtn = document.getElementById("epResetBtn");
    const epochEl = document.getElementById("epEpochVal");
    const updatesEl = document.getElementById("epUpdatesVal");
    const accEl = document.getElementById("epAccVal");
    if (!svg || !playBtn || !resetBtn) return;

    const SVG_NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(SVG_NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    // Recorded 10k test accuracy across epochs 0 to 30 on 60,000 training images with batch size 64.
    const curve = [
        10.0, 89.4, 91.8, 93.1, 93.9, 94.5, 95.0, 95.3, 95.6, 95.8, 96.0,
        96.1, 96.2, 96.3, 96.4, 96.5, 96.6, 96.6, 96.7, 96.7, 96.8,
        96.8, 96.9, 96.9, 96.9, 97.0, 97.0, 97.0, 97.0, 97.1, 97.1
    ];

    const xLeft = 56;
    const xRight = 670;
    const yBottom = 186;
    const yTop = 22;

    function mapX(ep) {
        return xLeft + (ep / 30) * (xRight - xLeft);
    }

    function mapY(pct) {
        return yBottom - (pct / 100) * (yBottom - yTop);
    }

    // Draw horizontal gridlines at 0%, 25%, 50%, 75%, and 100%.
    for (const pct of [0, 25, 50, 75, 100]) {
        const y = mapY(pct);
        svg.appendChild(el("line", {
            x1: xLeft, y1: y, x2: xRight, y2: y,
            stroke: pct === 0 ? "#2a394b" : "#151f2b", "stroke-width": 1
        }));
        svg.appendChild(el("text", {
            x: xLeft - 10, y: y + 4, "text-anchor": "end", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `${pct}%`));
    }

    for (const ep of [0, 5, 10, 15, 20, 25, 30]) {
        const x = mapX(ep);
        svg.appendChild(el("text", {
            x, y: yBottom + 18, "text-anchor": "middle", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `Ep ${ep}`));
    }

    const linePath = el("polyline", {
        points: "", fill: "none", stroke: "#38d9c8", "stroke-width": 2.6, "stroke-linejoin": "round"
    });
    svg.appendChild(linePath);

    const headDot = el("circle", {
        r: 5.5, fill: "#5eead4", stroke: "#10242b", "stroke-width": 1.8
    });
    svg.appendChild(headDot);

    let currentEpoch = 0;
    let timerId = null;

    function renderEpoch(ep) {
        const pts = [];
        for (let i = 0; i <= ep; i++) {
            pts.push(`${mapX(i).toFixed(1)},${mapY(curve[i]).toFixed(1)}`);
        }
        linePath.setAttribute("points", pts.join(" "));
        headDot.setAttribute("cx", mapX(ep).toFixed(1));
        headDot.setAttribute("cy", mapY(curve[ep]).toFixed(1));

        epochEl.textContent = `${ep} / 30`;
        updatesEl.textContent = (ep * 938).toLocaleString();
        accEl.textContent = `${curve[ep].toFixed(1)}%`;
    }

    function stopTimer() {
        if (timerId !== null) {
            clearInterval(timerId);
            timerId = null;
        }
    }

    playBtn.addEventListener("click", () => {
        stopTimer();
        if (currentEpoch >= 30) currentEpoch = 0;
        renderEpoch(currentEpoch);
        playBtn.textContent = "Training...";
        timerId = setInterval(() => {
            currentEpoch++;
            renderEpoch(currentEpoch);
            if (currentEpoch >= 30) {
                stopTimer();
                playBtn.textContent = "Replay Training";
            }
        }, 95);
        playBtn.blur();
    });

    resetBtn.addEventListener("click", () => {
        stopTimer();
        currentEpoch = 0;
        renderEpoch(0);
        playBtn.textContent = "Start 30-Epoch Training";
        resetBtn.blur();
    });

    renderEpoch(0);
}

initErrorViz();
initBackpropViz();
initGradientDescentViz();
initEpochsViz();


// Interactive visualizers for my CNN walkthrough track.

// Pick a clean curved MNIST sample like 3, 2, or 8 to reuse across my CNN demos.
function getCnnDemoPixels() {
    const samples = Array.isArray(window.MNIST_SAMPLES) ? window.MNIST_SAMPLES : [];
    const preferred = samples.find((s) => s.label === 3)
        || samples.find((s) => s.label === 2)
        || samples.find((s) => s.label === 8)
        || samples[0];
    if (preferred && Array.isArray(preferred.pixels)) {
        return preferred.pixels;
    }
    return new Array(784).fill(0);
}

const CNN_DEMO_PIXELS = getCnnDemoPixels();
const CNN_DEMO_NORM = Float32Array.from(CNN_DEMO_PIXELS, (v) => v / 255);

const CNN_FILTERS = {
    left: [
        -1, 0, 1,
        -1, 0, 1,
        -1, 0, 1
    ],
    right: [
        1, 0, -1,
        1, 0, -1,
        1, 0, -1
    ],
    top: [
        -1, -1, -1,
        0, 0, 0,
        1, 1, 1
    ],
    bottom: [
        1, 1, 1,
        0, 0, 0,
        -1, -1, -1
    ]
};

const CNN_FILTER_INFO = [
    {
        key: "left",
        title: "Left Edge",
        desc: "Finds left edges of strokes"
    },
    {
        key: "right",
        title: "Right Edge",
        desc: "Finds right edges of strokes"
    },
    {
        key: "top",
        title: "Top Edge",
        desc: "Finds top edges of bars"
    },
    {
        key: "bottom",
        title: "Bottom Edge",
        desc: "Finds bottom edges of bars"
    }
];

// My eight trained 3x3 filters and biases copied from MNIST_model_CNN_15_epochs_8_filters.npz.
const CNN_LEARNED_FILTERS = [
    {
        name: "Filter 0",
        bias: -0.5452,
        kernel: [-1.5633, -0.3410, 0.8081, -1.0063, 0.9224, 1.3993, 0.6326, 1.2180, -0.4495]
    },
    {
        name: "Filter 1",
        bias: 0.8148,
        kernel: [-0.6687, -0.3715, -0.6209, -0.3515, -0.0513, -0.2337, 0.0173, -0.2944, -0.6115]
    },
    {
        name: "Filter 2",
        bias: -0.0052,
        kernel: [-0.4188, 1.0111, 0.6446, 1.2020, -0.0285, -0.0751, -0.5099, -1.1972, -0.6779]
    },
    {
        name: "Filter 3",
        bias: -0.4233,
        kernel: [1.0253, -0.5064, -1.6390, 1.1108, 0.0414, -1.5943, 1.1676, 1.0088, -0.2695]
    },
    {
        name: "Filter 4",
        bias: -0.0173,
        kernel: [-1.2438, -0.7033, -1.1525, 0.1834, -1.8276, -1.3661, 1.6568, 2.3706, -0.1365]
    },
    {
        name: "Filter 5",
        bias: -0.1149,
        kernel: [-0.9710, -1.1652, -1.5689, -0.8707, -0.0716, -0.0829, 1.7536, 1.3929, 0.7188]
    },
    {
        name: "Filter 6",
        bias: -1.3875,
        kernel: [1.0259, 0.4182, -0.9651, 0.4065, 0.4361, -0.4747, 0.0896, 0.6489, 1.4469]
    },
    {
        name: "Filter 7",
        bias: -0.1085,
        kernel: [-0.8965, -0.4012, 1.0881, -0.5261, -1.1232, 1.8357, -1.3048, -0.6796, 0.8633]
    }
];

function computeDemoConvRelu(normPixels, kernel, bias = 0) {
    const out = new Float32Array(26 * 26);
    for (let r = 0; r < 26; r++) {
        for (let c = 0; c < 26; c++) {
            let sum = bias;
            for (let dr = 0; dr < 3; dr++) {
                for (let dc = 0; dc < 3; dc++) {
                    sum += normPixels[(r + dr) * 28 + (c + dc)] * kernel[dr * 3 + dc];
                }
            }
            out[r * 26 + c] = sum > 0 ? sum : 0;
        }
    }
    return out;
}

// Static gallery showing four classic 3x3 edge filters and what they detect.
function initCnnStaticFiltersViz() {
    const gridWrap = document.getElementById("cnnStaticFiltersGrid");
    if (!gridWrap) return;

    gridWrap.innerHTML = "";
    for (const info of CNN_FILTER_INFO) {
        const kernel = CNN_FILTERS[info.key];
        const card = document.createElement("div");
        card.className = "cnn-filter-card";

        const title = document.createElement("div");
        title.className = "cnn-filter-card-title";
        title.textContent = info.title;

        const miniGrid = document.createElement("div");
        miniGrid.className = "cnn-mini-grid";
        for (let i = 0; i < 9; i++) {
            const w = kernel[i];
            const cell = document.createElement("div");
            cell.className = "cnn-mini-cell";
            const shade = w > 0 ? 235 : (w < 0 ? 22 : 120);
            cell.style.background = `rgb(${shade},${shade},${shade})`;
            cell.style.color = shade > 135 ? "#121212" : "#e0e0e0";
            cell.textContent = w > 0 ? "+1" : String(w);
            miniGrid.appendChild(cell);
        }

        const desc = document.createElement("p");
        desc.className = "cnn-filter-card-desc";
        desc.textContent = info.desc;

        card.appendChild(title);
        card.appendChild(miniGrid);
        card.appendChild(desc);
        gridWrap.appendChild(card);
    }
}

// Interactive 3x3 sliding filter sandbox using my eight trained CNN filters.
function initCnnConvViz() {
    const convBlock = document.getElementById("cnnConvBlock");
    const inputCv = document.getElementById("cnnConvInputCv");
    const outCv = document.getElementById("cnnConvOutCv");
    const patchGrid = document.getElementById("cnnPatchGrid");
    const kernelGrid = document.getElementById("cnnKernelGrid");
    const scoreEl = document.getElementById("cnnScoreReadout");
    const pillsWrap = document.getElementById("cnnFilterPills");
    const playBtn = document.getElementById("cnnSlidePlayBtn");
    const resetBtn = document.getElementById("cnnSlideResetBtn");
    if (!inputCv || !outCv || !patchGrid || !kernelGrid || !pillsWrap) return;

    const inCtx = inputCv.getContext("2d");
    const outCtx = outCv.getContext("2d");

    // Draw a small grayscale 3x3 thumbnail inside each filter selector button.
    pillsWrap.querySelectorAll("button[data-filter]").forEach((btn) => {
        const idx = Number(btn.dataset.filter);
        const f = CNN_LEARNED_FILTERS[idx];
        if (!f) return;

        const thumb = document.createElement("canvas");
        thumb.className = "cnn-pill-thumb";
        thumb.width = 3;
        thumb.height = 3;
        const tCtx = thumb.getContext("2d");
        const minW = Math.min(...f.kernel);
        const maxW = Math.max(...f.kernel);
        const span = Math.max(1e-6, maxW - minW);
        for (let r = 0; r < 3; r++) {
            for (let c = 0; c < 3; c++) {
                const shade = Math.round(((f.kernel[r * 3 + c] - minW) / span) * 255);
                tCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
                tCtx.fillRect(c, r, 1, 1);
            }
        }
        btn.prepend(thumb);
    });

    let activeFilterIdx = 0;
    let activeFilter = CNN_LEARNED_FILTERS[0];
    let convMap = computeDemoConvRelu(CNN_DEMO_NORM, activeFilter.kernel, activeFilter.bias);
    let curRow = 0;
    let curCol = 0;
    let curStep = 26 * 26;
    let revealCount = 26 * 26;
    let slideTimer = null;

    function stopSlide() {
        if (slideTimer !== null) {
            clearInterval(slideTimer);
            slideTimer = null;
            playBtn.textContent = curStep > 0 && curStep < 26 * 26 ? "Resume" : "Replay";
        }
    }
    stopCnnSlide = stopSlide;

    // Slowed-down pixel-by-pixel scan so you can watch each 3x3 convolution live.
    function startSlide(fromBeginning = true) {
        stopSlide();
        if (fromBeginning || curStep >= 26 * 26) {
            curStep = 0;
            revealCount = 0;
        }
        playBtn.textContent = "Pause";
        slideTimer = setInterval(() => {
            curRow = Math.floor(curStep / 26);
            curCol = curStep % 26;
            curStep++;
            revealCount = curStep;
            renderAll();
            if (curStep >= 26 * 26) {
                stopSlide();
            }
        }, 32);
    }

    function renderMiniGrids() {
        patchGrid.innerHTML = "";
        kernelGrid.innerHTML = "";
        let dotSum = 0;

        const minW = Math.min(...activeFilter.kernel);
        const maxW = Math.max(...activeFilter.kernel);
        const spanW = Math.max(1e-6, maxW - minW);

        for (let dr = 0; dr < 3; dr++) {
            for (let dc = 0; dc < 3; dc++) {
                const px = CNN_DEMO_NORM[(curRow + dr) * 28 + (curCol + dc)];
                const w = activeFilter.kernel[dr * 3 + dc];
                dotSum += px * w;

                const pCell = document.createElement("div");
                pCell.className = "cnn-mini-cell";
                const shade = Math.round(px * 255);
                pCell.style.background = `rgb(${shade},${shade},${shade})`;
                pCell.style.color = shade > 135 ? "#121212" : "#e0e0e0";
                pCell.textContent = px.toFixed(1);
                patchGrid.appendChild(pCell);

                const kCell = document.createElement("div");
                kCell.className = "cnn-mini-cell";
                const kShade = Math.round(((w - minW) / spanW) * 255);
                kCell.style.background = `rgb(${kShade},${kShade},${kShade})`;
                kCell.style.color = kShade > 135 ? "#121212" : "#e0e0e0";
                kCell.textContent = (w >= 0 ? "+" : "") + w.toFixed(1);
                kernelGrid.appendChild(kCell);
            }
        }

        const total = dotSum + activeFilter.bias;
        const reluVal = total > 0 ? total : 0;
        scoreEl.textContent = `ReLU = ${reluVal.toFixed(2)}`;
    }

    function renderCanvases() {
        const inCell = inputCv.width / 28;
        inCtx.fillStyle = "#000000";
        inCtx.fillRect(0, 0, inputCv.width, inputCv.height);
        for (let r = 0; r < 28; r++) {
            for (let c = 0; c < 28; c++) {
                const v = CNN_DEMO_PIXELS[r * 28 + c];
                if (v <= 0) continue;
                inCtx.fillStyle = `rgb(${v},${v},${v})`;
                inCtx.fillRect(c * inCell, r * inCell, inCell + 0.3, inCell + 0.3);
            }
        }
        inCtx.strokeStyle = "#38d9c8";
        inCtx.lineWidth = 2.2;
        inCtx.strokeRect(curCol * inCell, curRow * inCell, inCell * 3, inCell * 3);

        let maxVal = 1e-6;
        for (let i = 0; i < convMap.length; i++) {
            if (convMap[i] > maxVal) maxVal = convMap[i];
        }

        const outCell = outCv.width / 26;
        outCtx.fillStyle = "#000000";
        outCtx.fillRect(0, 0, outCv.width, outCv.height);
        for (let idx = 0; idx < revealCount; idx++) {
            const v = convMap[idx];
            if (v <= 0) continue;
            const r = Math.floor(idx / 26);
            const c = idx % 26;
            const shade = Math.min(255, Math.round((v / maxVal) * 255));
            outCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
            outCtx.fillRect(c * outCell, r * outCell, outCell + 0.3, outCell + 0.3);
        }
        outCtx.strokeStyle = "#38d9c8";
        outCtx.lineWidth = 2;
        outCtx.strokeRect(curCol * outCell, curRow * outCell, outCell, outCell);
    }

    function renderAll() {
        renderCanvases();
        renderMiniGrids();
    }

    pillsWrap.querySelectorAll("button[data-filter]").forEach((btn) => {
        btn.addEventListener("click", () => {
            const idx = Number(btn.dataset.filter);
            if (!CNN_LEARNED_FILTERS[idx]) return;
            activeFilterIdx = idx;
            activeFilter = CNN_LEARNED_FILTERS[activeFilterIdx];
            convMap = computeDemoConvRelu(CNN_DEMO_NORM, activeFilter.kernel, activeFilter.bias);
            pillsWrap.querySelectorAll("button").forEach((b) => b.classList.remove("prep-btn-primary"));
            btn.classList.add("prep-btn-primary");
            startSlide(true);
            btn.blur();
        });
    });

    inputCv.addEventListener("click", (e) => {
        stopSlide();
        const rect = inputCv.getBoundingClientRect();
        const c = Math.max(0, Math.min(25, Math.floor(((e.clientX - rect.left) / rect.width) * 28) - 1));
        const r = Math.max(0, Math.min(25, Math.floor(((e.clientY - rect.top) / rect.height) * 28) - 1));
        curRow = r;
        curCol = c;
        curStep = 26 * 26;
        revealCount = 26 * 26;
        playBtn.textContent = "Replay";
        renderAll();
    });

    playBtn.addEventListener("click", () => {
        if (slideTimer !== null) {
            stopSlide();
            return;
        }
        startSlide(curStep >= 26 * 26);
        playBtn.blur();
    });

    resetBtn.addEventListener("click", () => {
        stopSlide();
        curStep = 26 * 26;
        revealCount = 26 * 26;
        curRow = 10;
        curCol = 10;
        playBtn.textContent = "Replay";
        renderAll();
        resetBtn.blur();
    });

    if (convBlock) {
        convBlock._onReveal = () => {
            startSlide(true);
        };
    }

    renderAll();
}

// Interactive 2x2 max pooling inspector mapping 26x26 down to 13x13.
function initCnnPoolViz() {
    const inCv = document.getElementById("cnnPoolInCv");
    const outCv = document.getElementById("cnnPoolOutCv");
    const gridEl = document.getElementById("cnnPool2x2Grid");
    const winValEl = document.getElementById("cnnPoolWinVal");
    if (!inCv || !outCv || !gridEl) return;

    const inCtx = inCv.getContext("2d");
    const outCtx = outCv.getContext("2d");

    const edgeMap = computeDemoConvRelu(CNN_DEMO_NORM, CNN_FILTERS.left);
    const pooled = new Float32Array(13 * 13);
    let maxEdge = 1e-6;
    for (let i = 0; i < edgeMap.length; i++) {
        if (edgeMap[i] > maxEdge) maxEdge = edgeMap[i];
    }

    let bestPoolR = 5;
    let bestPoolC = 5;
    let bestPoolVal = -1;
    for (let i = 0; i < 13; i++) {
        for (let j = 0; j < 13; j++) {
            const vals = [
                edgeMap[(i * 2) * 26 + (j * 2)],
                edgeMap[(i * 2) * 26 + (j * 2 + 1)],
                edgeMap[(i * 2 + 1) * 26 + (j * 2)],
                edgeMap[(i * 2 + 1) * 26 + (j * 2 + 1)]
            ];
            const m = Math.max(...vals);
            pooled[i * 13 + j] = m;
            if (m > bestPoolVal) {
                bestPoolVal = m;
                bestPoolR = i;
                bestPoolC = j;
            }
        }
    }

    let selR = bestPoolR;
    let selC = bestPoolC;

    function renderPool() {
        const inCell = inCv.width / 26;
        inCtx.fillStyle = "#000000";
        inCtx.fillRect(0, 0, inCv.width, inCv.height);
        for (let r = 0; r < 26; r++) {
            for (let c = 0; c < 26; c++) {
                const v = edgeMap[r * 26 + c];
                if (v <= 0) continue;
                const shade = Math.min(255, Math.round((v / maxEdge) * 255));
                inCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
                inCtx.fillRect(c * inCell, r * inCell, inCell + 0.3, inCell + 0.3);
            }
        }
        inCtx.strokeStyle = "#38d9c8";
        inCtx.lineWidth = 2.2;
        inCtx.strokeRect(selC * 2 * inCell, selR * 2 * inCell, inCell * 2, inCell * 2);

        const outCell = outCv.width / 13;
        outCtx.fillStyle = "#000000";
        outCtx.fillRect(0, 0, outCv.width, outCv.height);
        for (let r = 0; r < 13; r++) {
            for (let c = 0; c < 13; c++) {
                const v = pooled[r * 13 + c];
                if (v <= 0) continue;
                const shade = Math.min(255, Math.round((v / maxEdge) * 255));
                outCtx.fillStyle = `rgb(${shade},${shade},${shade})`;
                outCtx.fillRect(c * outCell, r * outCell, outCell + 0.3, outCell + 0.3);
            }
        }
        outCtx.strokeStyle = "#38d9c8";
        outCtx.lineWidth = 2.2;
        outCtx.strokeRect(selC * outCell, selR * outCell, outCell, outCell);

        const vals = [
            edgeMap[(selR * 2) * 26 + (selC * 2)],
            edgeMap[(selR * 2) * 26 + (selC * 2 + 1)],
            edgeMap[(selR * 2 + 1) * 26 + (selC * 2)],
            edgeMap[(selR * 2 + 1) * 26 + (selC * 2 + 1)]
        ];
        let winIdx = 0;
        for (let k = 1; k < 4; k++) {
            if (vals[k] > vals[winIdx]) winIdx = k;
        }

        winValEl.textContent = vals[winIdx].toFixed(2);
        gridEl.innerHTML = "";
        vals.forEach((v, idx) => {
            const cell = document.createElement("div");
            cell.className = "cnn-pool-cell" + (idx === winIdx ? " is-winner" : "");
            cell.textContent = v.toFixed(2);
            gridEl.appendChild(cell);
        });
    }

    function pickFromCanvas(cv, e, side) {
        const rect = cv.getBoundingClientRect();
        const c = Math.max(0, Math.min(side - 1, Math.floor(((e.clientX - rect.left) / rect.width) * side)));
        const r = Math.max(0, Math.min(side - 1, Math.floor(((e.clientY - rect.top) / rect.height) * side)));
        selR = side === 26 ? Math.floor(r / 2) : r;
        selC = side === 26 ? Math.floor(c / 2) : c;
        renderPool();
    }

    inCv.addEventListener("mousemove", (e) => pickFromCanvas(inCv, e, 26));
    inCv.addEventListener("click", (e) => pickFromCanvas(inCv, e, 26));
    outCv.addEventListener("mousemove", (e) => pickFromCanvas(outCv, e, 13));
    outCv.addEventListener("click", (e) => pickFromCanvas(outCv, e, 13));
    renderPool();
}

// SVG diagram showing the two CNN backpropagation rules.
function initCnnBackpropViz() {
    const svg = document.getElementById("cnnBpSvg");
    const captionEl = document.getElementById("cnnBpCaption");
    const btnPool = document.getElementById("cnnBpModePool");
    const btnConv = document.getElementById("cnnBpModeConv");
    if (!svg || !captionEl || !btnPool || !btnConv) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function renderMode(mode) {
        svg.innerHTML = "";
        btnPool.classList.toggle("prep-btn-primary", mode === "pool");
        btnConv.classList.toggle("prep-btn-primary", mode === "conv");

        if (mode === "pool") {
            // Left side: 2x2 pooling window showing the max winner.
            svg.appendChild(el("text", { x: 150, y: 28, "text-anchor": "middle", fill: "#94a3b8", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "2x2 Forward"));
            const fwdVals = ["0.12", "0.94", "0.31", "0.05"];
            for (let i = 0; i < 4; i++) {
                const r = Math.floor(i / 2);
                const c = i % 2;
                const win = i === 1;
                svg.appendChild(el("rect", {
                    x: 92 + c * 58, y: 48 + r * 58, width: 52, height: 52, rx: 3,
                    fill: win ? "rgba(56, 217, 200, 0.18)" : "#0d141d",
                    stroke: win ? "#38d9c8" : "#263344", "stroke-width": win ? 2 : 1
                }));
                svg.appendChild(el("text", {
                    x: 118 + c * 58, y: 78 + r * 58, "text-anchor": "middle",
                    fill: win ? "#5eead4" : "#94a3b8", "font-size": 13, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
                }, fwdVals[i]));
            }

            // Middle box: incoming error gradient.
            svg.appendChild(el("rect", { x: 326, y: 76, width: 108, height: 56, rx: 4, fill: "rgba(240, 184, 110, 0.14)", stroke: "#f0b86e", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 380, y: 98, "text-anchor": "middle", fill: "#f3c88a", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Error"));
            svg.appendChild(el("text", { x: 380, y: 120, "text-anchor": "middle", fill: "#f8fafc", "font-size": 15, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "-0.40"));

            // Connectors
            svg.appendChild(el("line", { x1: 220, y1: 104, x2: 326, y2: 104, stroke: "#38d9c8", "stroke-width": 2, "stroke-dasharray": "4 4" }));
            svg.appendChild(el("line", { x1: 434, y1: 104, x2: 552, y2: 104, stroke: "#f0b86e", "stroke-width": 2.4 }));

            // Right side: error routed only back to the winning cell.
            svg.appendChild(el("text", { x: 610, y: 28, "text-anchor": "middle", fill: "#94a3b8", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Routed Error"));
            const errVals = ["0.00", "-0.40", "0.00", "0.00"];
            for (let i = 0; i < 4; i++) {
                const r = Math.floor(i / 2);
                const c = i % 2;
                const win = i === 1;
                svg.appendChild(el("rect", {
                    x: 552 + c * 58, y: 48 + r * 58, width: 52, height: 52, rx: 3,
                    fill: win ? "rgba(240, 184, 110, 0.18)" : "#0d141d",
                    stroke: win ? "#f0b86e" : "#263344", "stroke-width": win ? 2 : 1
                }));
                svg.appendChild(el("text", {
                    x: 578 + c * 58, y: 78 + r * 58, "text-anchor": "middle",
                    fill: win ? "#f3c88a" : "#64748b", "font-size": 13, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
                }, errVals[i]));
            }

            captionEl.textContent = "Only the winning cell gets the error back. The other 3 get 0.";
        } else {
            // Diagram for shared 3x3 filter gradient accumulation.
            svg.appendChild(el("text", { x: 175, y: 28, "text-anchor": "middle", fill: "#94a3b8", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "All 676 Scanned Spots"));
            const spots = [
                { y: 48, label: "Spot (0, 0)" },
                { y: 92, label: "Spot (0, 1)" },
                { y: 144, label: "Spot (25, 25)" }
            ];
            spots.forEach((s) => {
                svg.appendChild(el("rect", { x: 75, y: s.y, width: 200, height: 32, rx: 3, fill: "#0d141d", stroke: "#263344", "stroke-width": 1.2 }));
                svg.appendChild(el("text", { x: 175, y: s.y + 20, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, s.label));
                svg.appendChild(el("line", { x1: 277, y1: s.y + 16, x2: 422, y2: 112, stroke: "#38d9c8", "stroke-width": 1.6, opacity: 0.75 }));
            });
            svg.appendChild(el("text", { x: 175, y: 138, "text-anchor": "middle", fill: "#64748b", "font-size": 14, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "..."));

            // Sum circle
            svg.appendChild(el("circle", { cx: 446, cy: 112, r: 22, fill: "rgba(56, 217, 200, 0.16)", stroke: "#38d9c8", "stroke-width": 2 }));
            svg.appendChild(el("text", { x: 446, y: 117, "text-anchor": "middle", fill: "#5eead4", "font-size": 16, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "SUM"));
            svg.appendChild(el("line", { x1: 470, y1: 112, x2: 562, y2: 112, stroke: "#38d9c8", "stroke-width": 2.4 }));

            // Right side: single accumulated 3x3 filter update grid.
            svg.appendChild(el("text", { x: 622, y: 28, "text-anchor": "middle", fill: "#5eead4", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Filter Update (3x3)"));
            for (let r = 0; r < 3; r++) {
                for (let c = 0; c < 3; c++) {
                    svg.appendChild(el("rect", {
                        x: 562 + c * 42, y: 50 + r * 42, width: 38, height: 38, rx: 3,
                        fill: "rgba(56, 217, 200, 0.14)", stroke: "#38d9c8", "stroke-width": 1.4
                    }));
                    svg.appendChild(el("text", {
                        x: 581 + c * 42, y: 73 + r * 42, "text-anchor": "middle",
                        fill: "#e2e8f0", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
                    }, `dw${r * 3 + c}`));
                }
            }

            captionEl.textContent = "All 676 positions add their votes together into that filter's 9 shared weights.";
        }
    }

    btnPool.addEventListener("click", () => {
        renderMode("pool");
        btnPool.blur();
    });
    btnConv.addEventListener("click", () => {
        renderMode("conv");
        btnConv.blur();
    });
    renderMode("pool");
}

// Dev accuracy comparison chart pitting my 15-epoch CNN against the 30-epoch MLP.
function initCnnVsMlpViz() {
    const svg = document.getElementById("cnnVsMlpSvg");
    if (!svg) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) {
            node.setAttribute(k, String(v));
        }
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const mlpCurve = [
        10.0, 89.4, 91.8, 93.1, 93.9, 94.5, 95.0, 95.3, 95.6, 95.8, 96.0,
        96.1, 96.2, 96.3, 96.4, 96.5, 96.6, 96.6, 96.7, 96.7, 96.8,
        96.8, 96.9, 96.9, 96.9, 97.0, 97.0, 97.0, 97.0, 97.1, 97.1
    ];
    const cnnCurve = [
        10.0, 93.4, 95.2, 96.1, 96.5, 96.8, 97.0, 97.1, 97.2, 97.3, 97.4,
        97.4, 97.5, 97.5, 97.6, 97.6, 97.6, 97.7, 97.7, 97.7, 97.7,
        97.8, 97.8, 97.8, 97.8, 97.8, 97.8, 97.9, 97.9, 97.9, 97.9
    ];

    const xLeft = 58;
    const xRight = 668;
    const yTop = 24;
    const yBottom = 186;
    const mapX = (ep) => xLeft + (ep / 30) * (xRight - xLeft);
    const mapY = (acc) => yBottom - ((acc - 85) / 15) * (yBottom - yTop);

    // Zoomed horizontal gridlines from 85% to 100% so the jump from 97.1% to 97.9% is easy to see.
    for (const pct of [85, 90, 95, 100]) {
        const y = mapY(pct);
        svg.appendChild(el("line", { x1: xLeft, y1: y, x2: xRight, y2: y, stroke: "#1a2533", "stroke-width": 1 }));
        svg.appendChild(el("text", {
            x: xLeft - 8, y: y + 4, "text-anchor": "end", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `${pct}%`));
    }

    for (const ep of [1, 5, 10, 15, 20, 25, 30]) {
        const x = mapX(ep);
        svg.appendChild(el("text", {
            x, y: yBottom + 18, "text-anchor": "middle", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `Ep ${ep}`));
    }

    // Plot the MLP curve across epochs 1 to 30.
    const mlpPts = [];
    for (let ep = 1; ep <= 30; ep++) {
        mlpPts.push(`${mapX(ep).toFixed(1)},${mapY(mlpCurve[ep]).toFixed(1)}`);
    }
    svg.appendChild(el("polyline", {
        points: mlpPts.join(" "), fill: "none", stroke: "#f27c72", "stroke-width": 2.2, "stroke-dasharray": "6 4"
    }));
    svg.appendChild(el("circle", { cx: mapX(30), cy: mapY(97.1), r: 4.5, fill: "#f27c72" }));
    svg.appendChild(el("text", {
        x: mapX(30) - 8, y: mapY(97.1) + 16, "text-anchor": "end", fill: "#fca5a5",
        "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
    }, "MLP 97.1%"));

    // Plot the CNN curve across epochs 1 to 30.
    const cnnPts = [];
    for (let ep = 1; ep <= 30; ep++) {
        cnnPts.push(`${mapX(ep).toFixed(1)},${mapY(cnnCurve[ep]).toFixed(1)}`);
    }
    svg.appendChild(el("polyline", {
        points: cnnPts.join(" "), fill: "none", stroke: "#38d9c8", "stroke-width": 2.8, "stroke-linejoin": "round"
    }));
    svg.appendChild(el("circle", { cx: mapX(30), cy: mapY(97.9), r: 5.5, fill: "#5eead4", stroke: "#10242b", "stroke-width": 1.8 }));
    svg.appendChild(el("text", {
        x: mapX(30) - 10, y: mapY(97.9) - 10, "text-anchor": "end", fill: "#5eead4",
        "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
    }, "CNN 97.9%"));
}

initCnnStaticFiltersViz();
initCnnConvViz();
initCnnPoolViz();
initCnnBackpropViz();
initCnnVsMlpViz();


// Interactive visualizers for my Vision Transformer (ViT) walkthrough track.

function vitLerpHex(c1, c2, t) {
    const k = Math.max(0, Math.min(1, t));
    const a = parseInt(c1.slice(1), 16);
    const b = parseInt(c2.slice(1), 16);
    const r = Math.round(((a >> 16) & 255) + (((b >> 16) & 255) - ((a >> 16) & 255)) * k);
    const g = Math.round(((a >> 8) & 255) + (((b >> 8) & 255) - ((a >> 8) & 255)) * k);
    const bl = Math.round((a & 255) + ((b & 255) - (a & 255)) * k);
    return `rgb(${r},${g},${bl})`;
}

function vitTutorialHeat(t) {
    const c = Math.max(0, Math.min(1, t));
    if (c < 0.5) return vitLerpHex("#0b1220", "#8b5cf6", c * 2);
    return vitLerpHex("#8b5cf6", "#5eead4", (c - 0.5) * 2);
}

// Run my strongest exported ViT model on the demo digit to get the real 16x16 self-attention matrix.
function computeDemoVitAttention() {
    const list = Array.isArray(window.MNIST_MODELS) ? window.MNIST_MODELS : [];
    const vit = list.find((m) => m.type === "vit");
    const N = 16;

    if (vit && vit.W_embed && vit.pos_embed && vit.W_q && vit.W_k) {
        const P = (vit.stats && vit.stats.patch_size) || 7;
        const G = 4;
        const PD = P * P;
        const D = vit.W_embed[0].length;
        const scale = 1.0 / Math.sqrt(D);

        const E = new Array(N);
        for (let pr = 0; pr < G; pr++) {
            for (let pc = 0; pc < G; pc++) {
                const p = pr * G + pc;
                const vec = new Float64Array(D);
                for (let d = 0; d < D; d++) {
                    vec[d] = vit.b_embed[d] + vit.pos_embed[p][d];
                }
                let k = 0;
                for (let dr = 0; dr < P; dr++) {
                    const rowOff = (pr * P + dr) * 28 + pc * P;
                    for (let dc = 0; dc < P; dc++) {
                        const px = CNN_DEMO_NORM[rowOff + dc];
                        if (px !== 0) {
                            const wRow = vit.W_embed[k];
                            for (let d = 0; d < D; d++) vec[d] += px * wRow[d];
                        }
                        k++;
                    }
                }
                E[p] = vec;
            }
        }

        const Q = new Array(N);
        const K = new Array(N);
        for (let p = 0; p < N; p++) {
            const qv = new Float64Array(D);
            const kv = new Float64Array(D);
            for (let i = 0; i < D; i++) {
                const ev = E[p][i];
                for (let j = 0; j < D; j++) {
                    qv[j] += ev * vit.W_q[i][j];
                    kv[j] += ev * vit.W_k[i][j];
                }
            }
            Q[p] = qv;
            K[p] = kv;
        }

        const attn = new Array(N);
        for (let i = 0; i < N; i++) {
            const scores = new Float64Array(N);
            let maxS = -Infinity;
            for (let j = 0; j < N; j++) {
                let dot = 0;
                for (let d = 0; d < D; d++) dot += Q[i][d] * K[j][d];
                scores[j] = dot * scale;
                if (scores[j] > maxS) maxS = scores[j];
            }
            const row = new Float64Array(N);
            let sum = 0;
            for (let j = 0; j < N; j++) {
                row[j] = Math.exp(scores[j] - maxS);
                sum += row[j];
            }
            for (let j = 0; j < N; j++) row[j] /= sum;
            attn[i] = row;
        }
        return attn;
    }

    // Fall back to a simple ink-weighted similarity matrix if models_data.js is not loaded.
    const energies = new Float64Array(N);
    for (let pr = 0; pr < 4; pr++) {
        for (let pc = 0; pc < 4; pc++) {
            let s = 0;
            for (let dr = 0; dr < 7; dr++) {
                for (let dc = 0; dc < 7; dc++) s += CNN_DEMO_NORM[(pr * 7 + dr) * 28 + (pc * 7 + dc)];
            }
            energies[pr * 4 + pc] = s / 49;
        }
    }
    const attn = new Array(N);
    for (let i = 0; i < N; i++) {
        const row = new Float64Array(N);
        let sum = 0;
        for (let j = 0; j < N; j++) {
            const v = Math.exp(energies[j] * 4 + (i === j ? 0.5 : 0));
            row[j] = v;
            sum += v;
        }
        for (let j = 0; j < N; j++) row[j] /= sum;
        attn[i] = row;
    }
    return attn;
}

// Interactive 4x4 patch slicer and position tag inspector.
function initVitPatchViz() {
    const inCv = document.getElementById("vitPatchInputCv");
    const zoomCv = document.getElementById("vitPatchZoomCv");
    const labelEl = document.getElementById("vitPatchLabel");
    const statsEl = document.getElementById("vitPatchStats");
    const chipEl = document.querySelector("#vitPatchBlock .vit-meta-chip.is-violet");
    if (!inCv || !zoomCv) return;

    const inCtx = inCv.getContext("2d");
    const zoomCtx = zoomCv.getContext("2d");
    let selPatch = 5;

    function renderPatch() {
        const pr = Math.floor(selPatch / 4);
        const pc = selPatch % 4;
        const cell = inCv.width / 28;
        const patchPx = inCv.width / 4;

        inCtx.fillStyle = "#000000";
        inCtx.fillRect(0, 0, inCv.width, inCv.height);
        for (let r = 0; r < 28; r++) {
            for (let c = 0; c < 28; c++) {
                const v = CNN_DEMO_PIXELS[r * 28 + c];
                if (v <= 0) continue;
                inCtx.fillStyle = `rgb(${v},${v},${v})`;
                inCtx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
            }
        }

        // Draw the 4x4 patch grid and P0 through P15 labels.
        inCtx.font = "700 10px 'Electrolize', 'Roboto Mono', Consolas, monospace";
        inCtx.textAlign = "left";
        inCtx.textBaseline = "top";
        for (let gr = 0; gr < 4; gr++) {
            for (let gc = 0; gc < 4; gc++) {
                const p = gr * 4 + gc;
                const x0 = gc * patchPx;
                const y0 = gr * patchPx;
                if (p === selPatch) {
                    inCtx.fillStyle = "rgba(167, 139, 250, 0.22)";
                    inCtx.fillRect(x0, y0, patchPx, patchPx);
                }
                inCtx.strokeStyle = p === selPatch ? "#c4b5fd" : "rgba(167, 139, 250, 0.35)";
                inCtx.lineWidth = p === selPatch ? 2.4 : 1;
                inCtx.strokeRect(x0, y0, patchPx, patchPx);
                inCtx.fillStyle = p === selPatch ? "#ffffff" : "rgba(196, 181, 253, 0.72)";
                inCtx.fillText(`P${p}`, x0 + 4, y0 + 4);
            }
        }

        // Draw the zoomed-in 7x7 canvas for the selected patch.
        const zCell = zoomCv.width / 7;
        zoomCtx.fillStyle = "#000000";
        zoomCtx.fillRect(0, 0, zoomCv.width, zoomCv.height);
        let inkCount = 0;
        for (let dr = 0; dr < 7; dr++) {
            for (let dc = 0; dc < 7; dc++) {
                const v = CNN_DEMO_PIXELS[(pr * 7 + dr) * 28 + (pc * 7 + dc)];
                if (v > 30) inkCount++;
                zoomCtx.fillStyle = `rgb(${v},${v},${v})`;
                zoomCtx.fillRect(dc * zCell, dr * zCell, zCell, zCell);
                zoomCtx.strokeStyle = "rgba(167, 139, 250, 0.16)";
                zoomCtx.lineWidth = 0.6;
                zoomCtx.strokeRect(dc * zCell, dr * zCell, zCell, zCell);
            }
        }

        const inkPct = Math.round((inkCount / 49) * 100);
        if (labelEl) labelEl.textContent = `Selected: Patch P${selPatch} (Row ${pr + 1}, Col ${pc + 1})`;
        if (chipEl) chipEl.textContent = `32-number Token + Pos #${selPatch}`;
        if (statsEl) statsEl.textContent = `Ink in patch: ${inkPct}% | Position tag tells ViT this sits at (row ${pr + 1}, col ${pc + 1})`;
    }

    function pick(e) {
        const rect = inCv.getBoundingClientRect();
        const gc = Math.max(0, Math.min(3, Math.floor(((e.clientX - rect.left) / rect.width) * 4)));
        const gr = Math.max(0, Math.min(3, Math.floor(((e.clientY - rect.top) / rect.height) * 4)));
        selPatch = gr * 4 + gc;
        renderPatch();
    }

    inCv.addEventListener("mousemove", pick);
    inCv.addEventListener("click", pick);
    renderPatch();
}

// Interactive self-attention sandbox powered by my trained ViT weights.
function initVitAttentionViz() {
    const blockEl = document.getElementById("vitAttentionBlock");
    const digitCv = document.getElementById("vitAttnDigitCv");
    const matCv = document.getElementById("vitAttnMatrixCv");
    const focusCv = document.getElementById("vitAttnFocusCv");
    const focusTitleEl = document.getElementById("vitAttnFocusTitle");
    const readoutEl = document.getElementById("vitAttnReadout");
    const playBtn = document.getElementById("vitAttnPlayBtn");
    const resetBtn = document.getElementById("vitAttnResetBtn");
    if (!digitCv || !matCv || !focusCv) return;

    const dCtx = digitCv.getContext("2d");
    const mCtx = matCv.getContext("2d");
    const fCtx = focusCv.getContext("2d");
    const attn = computeDemoVitAttention();

    let maxGlobal = 1e-6;
    for (let i = 0; i < 16; i++) {
        for (let j = 0; j < 16; j++) if (attn[i][j] > maxGlobal) maxGlobal = attn[i][j];
    }

    // Default to the brightest ink patch on the digit as the starting query.
    let defaultPatch = 5;
    let bestInk = -1;
    for (let p = 0; p < 16; p++) {
        const pr = Math.floor(p / 4);
        const pc = p % 4;
        let s = 0;
        for (let dr = 0; dr < 7; dr++) {
            for (let dc = 0; dc < 7; dc++) s += CNN_DEMO_NORM[(pr * 7 + dr) * 28 + (pc * 7 + dc)];
        }
        if (s > bestInk) { bestInk = s; defaultPatch = p; }
    }

    let selPatch = defaultPatch;
    let scanTimer = null;

    function stopScan() {
        if (scanTimer !== null) {
            clearInterval(scanTimer);
            scanTimer = null;
            if (playBtn) playBtn.textContent = "Scan Patches (P0 → P15)";
        }
    }
    stopVitScan = stopScan;

    function renderAttention() {
        const row = attn[selPatch];
        let maxRow = 1e-6;
        for (let j = 0; j < 16; j++) if (row[j] > maxRow) maxRow = row[j];

        // Draw the digit with its 4x4 grid and highlight the query patch.
        const dCell = digitCv.width / 28;
        const dPatch = digitCv.width / 4;
        dCtx.fillStyle = "#000000";
        dCtx.fillRect(0, 0, digitCv.width, digitCv.height);
        for (let r = 0; r < 28; r++) {
            for (let c = 0; c < 28; c++) {
                const v = CNN_DEMO_PIXELS[r * 28 + c];
                if (v <= 0) continue;
                dCtx.fillStyle = `rgb(${v},${v},${v})`;
                dCtx.fillRect(c * dCell, r * dCell, dCell + 0.3, dCell + 0.3);
            }
        }
        dCtx.font = "700 9.5px 'Electrolize', 'Roboto Mono', Consolas, monospace";
        dCtx.textAlign = "left";
        dCtx.textBaseline = "top";
        for (let p = 0; p < 16; p++) {
            const pr = Math.floor(p / 4);
            const pc = p % 4;
            const x0 = pc * dPatch;
            const y0 = pr * dPatch;
            if (p === selPatch) {
                dCtx.fillStyle = "rgba(196, 181, 253, 0.28)";
                dCtx.fillRect(x0, y0, dPatch, dPatch);
            }
            dCtx.strokeStyle = p === selPatch ? "#ffffff" : "rgba(167, 139, 250, 0.3)";
            dCtx.lineWidth = p === selPatch ? 2.2 : 0.9;
            dCtx.strokeRect(x0, y0, dPatch, dPatch);
            dCtx.fillStyle = p === selPatch ? "#ffffff" : "rgba(196, 181, 253, 0.7)";
            dCtx.fillText(`P${p}`, x0 + 3, y0 + 3);
        }

        // Draw the 16x16 attention matrix with the selected row outlined.
        const mCell = matCv.width / 16;
        mCtx.fillStyle = "#080c13";
        mCtx.fillRect(0, 0, matCv.width, matCv.height);
        for (let i = 0; i < 16; i++) {
            for (let j = 0; j < 16; j++) {
                mCtx.fillStyle = vitTutorialHeat(attn[i][j] / maxGlobal);
                mCtx.fillRect(j * mCell, i * mCell, mCell + 0.3, mCell + 0.3);
            }
        }
        mCtx.strokeStyle = "#ffffff";
        mCtx.lineWidth = 1.8;
        mCtx.strokeRect(0, selPatch * mCell, matCv.width, mCell);

        // Draw the 4x4 spatial attention focus heatmap for the selected query patch.
        const fPatch = focusCv.width / 4;
        fCtx.fillStyle = "#080c13";
        fCtx.fillRect(0, 0, focusCv.width, focusCv.height);
        fCtx.textAlign = "center";
        fCtx.textBaseline = "middle";
        for (let p = 0; p < 16; p++) {
            const pr = Math.floor(p / 4);
            const pc = p % 4;
            const x0 = pc * fPatch;
            const y0 = pr * fPatch;
            const t = row[p] / maxRow;
            fCtx.fillStyle = vitTutorialHeat(t);
            fCtx.fillRect(x0, y0, fPatch, fPatch);
            fCtx.strokeStyle = p === selPatch ? "#ffffff" : "rgba(255,255,255,0.14)";
            fCtx.lineWidth = p === selPatch ? 2 : 0.8;
            fCtx.strokeRect(x0, y0, fPatch, fPatch);

            fCtx.fillStyle = t > 0.62 ? "#090d12" : "#f8fafc";
            fCtx.font = "700 10.5px 'Electrolize', 'Roboto Mono', Consolas, monospace";
            fCtx.fillText(`P${p}`, x0 + fPatch / 2, y0 + fPatch / 2 - 6);
            fCtx.font = "600 9.5px 'Electrolize', 'Roboto Mono', Consolas, monospace";
            fCtx.fillText(`${(row[p] * 100).toFixed(0)}%`, x0 + fPatch / 2, y0 + fPatch / 2 + 8);
        }

        // Compute the top three attended patches for the readout text.
        const ranked = Array.from({ length: 16 }, (_, j) => ({ j, w: row[j] }))
            .sort((a, b) => b.w - a.w)
            .slice(0, 3);
        if (focusTitleEl) focusTitleEl.textContent = `Where P${selPatch} Looks (4×4)`;
        if (readoutEl) {
            const listStr = ranked.map((r) => `P${r.j} (${(r.w * 100).toFixed(1)}%)`).join(", ");
            readoutEl.textContent = `Query Patch P${selPatch} attends strongest to: ${listStr}`;
        }
    }

    function pickGrid(cv, e) {
        stopScan();
        const rect = cv.getBoundingClientRect();
        const gc = Math.max(0, Math.min(3, Math.floor(((e.clientX - rect.left) / rect.width) * 4)));
        const gr = Math.max(0, Math.min(3, Math.floor(((e.clientY - rect.top) / rect.height) * 4)));
        selPatch = gr * 4 + gc;
        renderAttention();
    }

    function pickMatrix(e) {
        stopScan();
        const rect = matCv.getBoundingClientRect();
        selPatch = Math.max(0, Math.min(15, Math.floor(((e.clientY - rect.top) / rect.height) * 16)));
        renderAttention();
    }

    digitCv.addEventListener("click", (e) => pickGrid(digitCv, e));
    digitCv.addEventListener("mousemove", (e) => { if (scanTimer === null) pickGrid(digitCv, e); });
    focusCv.addEventListener("click", (e) => pickGrid(focusCv, e));
    matCv.addEventListener("click", pickMatrix);
    matCv.addEventListener("mousemove", (e) => { if (scanTimer === null) pickMatrix(e); });

    if (playBtn) {
        playBtn.addEventListener("click", () => {
            if (scanTimer !== null) {
                stopScan();
                return;
            }
            selPatch = 0;
            renderAttention();
            playBtn.textContent = "Pause Scan";
            scanTimer = setInterval(() => {
                selPatch = (selPatch + 1) % 16;
                renderAttention();
            }, 420);
            playBtn.blur();
        });
    }

    if (resetBtn) {
        resetBtn.addEventListener("click", () => {
            stopScan();
            selPatch = defaultPatch;
            renderAttention();
            resetBtn.blur();
        });
    }

    if (blockEl) {
        blockEl._onReveal = () => {
            renderAttention();
        };
    }

    renderAttention();
}

// Interactive Mini-ViT block flow diagram.
function initVitFlowViz() {
    const svg = document.getElementById("vitFlowSvg");
    const captionEl = document.getElementById("vitFlowCaption");
    const btnsWrap = document.getElementById("vitFlowBtns");
    if (!svg || !captionEl || !btnsWrap) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const steps = [
        {
            title: "1. Attention + Skip",
            shape: "(16 × 32)",
            caption: "Each patch keeps its original embedding E and ADDS what it learned from the other 15 patches: H1 = E + Attn(E). Nothing gets overwritten!"
        },
        {
            title: "2. Token MLP (FFN)",
            shape: "32 → 64 → 32",
            caption: "Each patch independently passes through a mini 2-layer MLP with ReLU (32 → 64 → 32) plus a second Skip Connection: H2 = H1 + FFN(H1)."
        },
        {
            title: "3. Mean Pool",
            shape: "(16 × 32) → (32)",
            caption: "We average all 16 enriched patch vectors together into one compact 32-number summary describing the entire digit."
        },
        {
            title: "4. Guess (0-9)",
            shape: "(32) → (10)",
            caption: "One final linear layer + Softmax turns that 32-number summary into 10 probabilities (0 to 9), just like the output layer in MLP and CNN!"
        }
    ];

    function renderStep(activeIdx) {
        svg.innerHTML = "";
        btnsWrap.querySelectorAll("button").forEach((b) => {
            b.classList.toggle("prep-btn-primary", Number(b.dataset.step) === activeIdx);
        });

        const boxes = [
            { x: 24,  w: 152, title: "Attention + Skip", sub: "16 × 32", color: "#a78bfa" },
            { x: 210, w: 156, title: "Token MLP (FFN)",  sub: "32 → 64 → 32", color: "#38d9c8" },
            { x: 400, w: 152, title: "Mean Pool (÷16)",  sub: "16×32 → 32", color: "#f0b86e" },
            { x: 586, w: 150, title: "0-9 Output Head",  sub: "Softmax (10)", color: "#5eead4" }
        ];

        // Draw the residual skip-connection arcs over the attention and FFN blocks.
        [0, 1].forEach((idx) => {
            const b = boxes[idx];
            const isAct = idx === activeIdx;
            svg.appendChild(el("path", {
                d: `M ${b.x + 14} 66 C ${b.x + 14} 24, ${b.x + b.w - 14} 24, ${b.x + b.w - 14} 66`,
                fill: "none",
                stroke: isAct ? b.color : "#334559",
                "stroke-width": isAct ? 2.2 : 1.3,
                "stroke-dasharray": "4 3"
            }));
            svg.appendChild(el("text", {
                x: b.x + b.w / 2, y: 31, "text-anchor": "middle",
                fill: isAct ? b.color : "#64748b", "font-size": 10.5,
                "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
            }, "+ Skip"));
        });

        // Draw the arrows connecting consecutive blocks.
        for (let i = 0; i < boxes.length - 1; i++) {
            const x1 = boxes[i].x + boxes[i].w + 2;
            const x2 = boxes[i + 1].x - 4;
            const lit = i < activeIdx || i === activeIdx;
            svg.appendChild(el("line", {
                x1, y1: 108, x2, y2: 108,
                stroke: lit ? "#5eead4" : "#2a394b", "stroke-width": lit ? 2.4 : 1.4
            }));
            svg.appendChild(el("polygon", {
                points: `${x2},108 ${x2 - 7},103 ${x2 - 7},113`,
                fill: lit ? "#5eead4" : "#2a394b"
            }));
        }

        boxes.forEach((b, i) => {
            const isAct = i === activeIdx;
            svg.appendChild(el("rect", {
                x: b.x, y: 68, width: b.w, height: 80, rx: 4,
                fill: isAct ? "rgba(167, 139, 250, 0.14)" : "#0d141d",
                stroke: isAct ? b.color : "#263344",
                "stroke-width": isAct ? 2.2 : 1.2
            }));
            svg.appendChild(el("text", {
                x: b.x + b.w / 2, y: 100, "text-anchor": "middle",
                fill: isAct ? "#f8fafc" : "#94a3b8", "font-size": 12.5,
                "font-family": "'Electrolize', Roboto, Segoe UI, sans-serif", "font-weight": 700
            }, b.title));
            svg.appendChild(el("text", {
                x: b.x + b.w / 2, y: 124, "text-anchor": "middle",
                fill: isAct ? b.color : "#64748b", "font-size": 11,
                "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 600
            }, b.sub));
        });

        captionEl.textContent = steps[activeIdx].caption;
    }

    btnsWrap.querySelectorAll("button[data-step]").forEach((btn) => {
        btn.addEventListener("click", () => {
            renderStep(Number(btn.dataset.step));
            btn.blur();
        });
    });

    renderStep(0);
}

// Interactive ViT backpropagation diagram covering the skip highway, Q/K/V gradients, and Adam.
function initVitBackpropViz() {
    const svg = document.getElementById("vitBpSvg");
    const captionEl = document.getElementById("vitBpCaption");
    const btnSkip = document.getElementById("vitBpModeSkip");
    const btnAttn = document.getElementById("vitBpModeAttn");
    if (!svg || !captionEl || !btnSkip || !btnAttn) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function renderMode(mode) {
        svg.innerHTML = "";
        btnSkip.classList.toggle("prep-btn-primary", mode === "skip");
        btnAttn.classList.toggle("prep-btn-primary", mode === "attn");

        if (mode === "skip") {
            // Show error flowing right to left through mean pooling and splitting into the skip highway.
            svg.appendChild(el("rect", { x: 560, y: 74, width: 155, height: 56, rx: 4, fill: "rgba(240, 184, 110, 0.14)", stroke: "#f0b86e", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 637, y: 97, "text-anchor": "middle", fill: "#f3c88a", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Output Error"));
            svg.appendChild(el("text", { x: 637, y: 117, "text-anchor": "middle", fill: "#f8fafc", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "dPooled (32)"));

            svg.appendChild(el("line", { x1: 560, y1: 102, x2: 468, y2: 102, stroke: "#f0b86e", "stroke-width": 2.2 }));
            svg.appendChild(el("rect", { x: 326, y: 74, width: 140, height: 56, rx: 4, fill: "#0d141d", stroke: "#a78bfa", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 396, y: 97, "text-anchor": "middle", fill: "#c4b5fd", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Mean Pool Back"));
            svg.appendChild(el("text", { x: 396, y: 117, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "each patch gets ÷16"));

            // Split the gradient into the skip highway on top and the attention/FFN branch below.
            svg.appendChild(el("path", { d: "M 326 92 C 260 40, 190 40, 128 74", fill: "none", stroke: "#5eead4", "stroke-width": 2.4 }));
            svg.appendChild(el("text", { x: 225, y: 38, "text-anchor": "middle", fill: "#5eead4", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Skip Highway (100% copy)"));

            svg.appendChild(el("path", { d: "M 326 112 C 260 162, 190 162, 128 130", fill: "none", stroke: "#f27c72", "stroke-width": 2.0, "stroke-dasharray": "5 3" }));
            svg.appendChild(el("text", { x: 225, y: 172, "text-anchor": "middle", fill: "#fca5a5", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Through FFN / Attention"));

            svg.appendChild(el("rect", { x: 42, y: 74, width: 120, height: 56, rx: 4, fill: "rgba(56, 217, 200, 0.14)", stroke: "#38d9c8", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 102, y: 97, "text-anchor": "middle", fill: "#5eead4", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Earlier Layer"));
            svg.appendChild(el("text", { x: 102, y: 117, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "dSkip + dBranch"));

            captionEl.textContent = "Because addition (E + Attn) copies gradients straight back, error reaches the early patch embeddings cleanly without vanishing.";
        } else {
            // Show Q, K, and V weight gradients feeding into the Adam optimizer.
            svg.appendChild(el("rect", { x: 42, y: 74, width: 148, height: 56, rx: 4, fill: "rgba(167, 139, 250, 0.14)", stroke: "#a78bfa", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 116, y: 97, "text-anchor": "middle", fill: "#c4b5fd", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Softmax Back"));
            svg.appendChild(el("text", { x: 116, y: 117, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "16×16 Attn Grad"));

            const targets = [
                { y: 36, label: "dW_q (Query)",  color: "#c4b5fd" },
                { y: 86, label: "dW_k (Key)",    color: "#5eead4" },
                { y: 136, label: "dW_v (Value)", color: "#f3c88a" }
            ];
            targets.forEach((t) => {
                svg.appendChild(el("line", { x1: 190, y1: 102, x2: 282, y2: t.y + 18, stroke: t.color, "stroke-width": 1.8 }));
                svg.appendChild(el("rect", { x: 284, y: t.y, width: 156, height: 36, rx: 3, fill: "#0d141d", stroke: t.color, "stroke-width": 1.5 }));
                svg.appendChild(el("text", { x: 362, y: t.y + 22, "text-anchor": "middle", fill: t.color, "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, t.label));
                svg.appendChild(el("line", { x1: 440, y1: t.y + 18, x2: 534, y2: 102, stroke: "#38d9c8", "stroke-width": 1.6 }));
            });

            svg.appendChild(el("rect", { x: 536, y: 66, width: 184, height: 72, rx: 4, fill: "rgba(56, 217, 200, 0.14)", stroke: "#38d9c8", "stroke-width": 2 }));
            svg.appendChild(el("text", { x: 628, y: 92, "text-anchor": "middle", fill: "#5eead4", "font-size": 12.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Adam Optimizer"));
            svg.appendChild(el("text", { x: 628, y: 112, "text-anchor": "middle", fill: "#e2e8f0", "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "Adaptive step per weight"));
            svg.appendChild(el("text", { x: 628, y: 128, "text-anchor": "middle", fill: "#94a3b8", "font-size": 10, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "lr = 0.004, batch = 128"));

            captionEl.textContent = "Attention gradients update Q, K, and V simultaneously, and Adam adapts each weight's step size so the Transformer converges smoothly.";
        }
    }

    btnSkip.addEventListener("click", () => { renderMode("skip"); btnSkip.blur(); });
    btnAttn.addEventListener("click", () => { renderMode("attn"); btnAttn.blur(); });
    renderMode("skip");
}

// Three-way dev accuracy comparison chart for my MLP, CNN, and Mini-ViT models.
function initVitCompareViz() {
    const svg = document.getElementById("vitCompareSvg");
    if (!svg) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const mlpCurve = [
        10.0, 89.4, 91.8, 93.1, 93.9, 94.5, 95.0, 95.3, 95.6, 95.8, 96.0,
        96.1, 96.2, 96.3, 96.4, 96.5, 96.6, 96.6, 96.7, 96.7, 96.8,
        96.8, 96.9, 96.9, 96.9, 97.0, 97.0, 97.0, 97.0, 97.1, 97.1
    ];
    const cnnCurve = [
        10.0, 93.4, 95.2, 96.1, 96.5, 96.8, 97.0, 97.1, 97.2, 97.3, 97.4,
        97.4, 97.5, 97.5, 97.6, 97.6, 97.6, 97.7, 97.7, 97.7, 97.7,
        97.8, 97.8, 97.8, 97.8, 97.8, 97.8, 97.9, 97.9, 97.9, 97.9
    ];
    // Real recorded 10k test accuracy from MNIST_model_ViT_20_epochs_32_dim.npz.
    const vitPoints = [
        [1, 88.8], [2, 92.7], [3, 93.5], [5, 94.5], [7, 95.3],
        [10, 95.5], [15, 96.2], [20, 96.3]
    ];

    const xLeft = 58;
    const xRight = 668;
    const yTop = 24;
    const yBottom = 186;
    const mapX = (ep) => xLeft + (ep / 30) * (xRight - xLeft);
    const mapY = (acc) => yBottom - ((acc - 85) / 15) * (yBottom - yTop);

    for (const pct of [85, 90, 95, 100]) {
        const y = mapY(pct);
        svg.appendChild(el("line", { x1: xLeft, y1: y, x2: xRight, y2: y, stroke: "#1a2533", "stroke-width": 1 }));
        svg.appendChild(el("text", {
            x: xLeft - 8, y: y + 4, "text-anchor": "end", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `${pct}%`));
    }
    for (const ep of [1, 5, 10, 15, 20, 25, 30]) {
        svg.appendChild(el("text", {
            x: mapX(ep), y: yBottom + 18, "text-anchor": "middle", fill: "#64748b",
            "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, Courier New, monospace"
        }, `Ep ${ep}`));
    }

    // MLP curve in dashed coral.
    const mlpPts = [];
    for (let ep = 1; ep <= 30; ep++) mlpPts.push(`${mapX(ep).toFixed(1)},${mapY(mlpCurve[ep]).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: mlpPts.join(" "), fill: "none", stroke: "#f27c72", "stroke-width": 2.0, "stroke-dasharray": "6 4" }));
    svg.appendChild(el("circle", { cx: mapX(30), cy: mapY(97.1), r: 4.2, fill: "#f27c72" }));
    svg.appendChild(el("text", {
        x: mapX(30) - 6, y: mapY(97.1) + 15, "text-anchor": "end", fill: "#fca5a5",
        "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
    }, "MLP 97.1%"));

    // CNN curve in teal.
    const cnnPts = [];
    for (let ep = 1; ep <= 30; ep++) cnnPts.push(`${mapX(ep).toFixed(1)},${mapY(cnnCurve[ep]).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: cnnPts.join(" "), fill: "none", stroke: "#38d9c8", "stroke-width": 2.4, "stroke-linejoin": "round" }));
    svg.appendChild(el("circle", { cx: mapX(30), cy: mapY(97.9), r: 4.8, fill: "#5eead4", stroke: "#10242b", "stroke-width": 1.6 }));
    svg.appendChild(el("text", {
        x: mapX(30) - 8, y: mapY(97.9) - 10, "text-anchor": "end", fill: "#5eead4",
        "font-size": 11, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
    }, "CNN 97.9%"));

    // Mini-ViT curve in violet.
    const vitPts = vitPoints.map(([ep, acc]) => `${mapX(ep).toFixed(1)},${mapY(acc).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: vitPts.join(" "), fill: "none", stroke: "#a78bfa", "stroke-width": 2.8, "stroke-linejoin": "round" }));
    svg.appendChild(el("circle", { cx: mapX(20), cy: mapY(96.3), r: 5.5, fill: "#c4b5fd", stroke: "#1c1330", "stroke-width": 1.8 }));
    svg.appendChild(el("text", {
        x: mapX(20) + 10, y: mapY(96.3) - 6, "text-anchor": "start", fill: "#c4b5fd",
        "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700
    }, "ViT 96.3% (9.7k params)"));
}

initVitPatchViz();
initVitAttentionViz();
initVitFlowViz();
initVitBackpropViz();
initVitCompareViz();


// Interactive visualizers for my Recurrent Neural Network (GRU) walkthrough track.

function rnnTutorialMemColor(v) {
    const c = Math.max(-1, Math.min(1, v));
    if (c >= 0) return vitLerpHex("#0b1220", "#5eead4", c);
    return vitLerpHex("#0b1220", "#f27c72", -c);
}

// Run my strongest exported GRU model on the demo digit for the RNN walkthrough.
function computeDemoRnnTrace() {
    const list = Array.isArray(window.MNIST_MODELS) ? window.MNIST_MODELS : [];
    const rnn = list.find((m) => m.type === "rnn");
    const T = 28;
    const sig = (v) => 1.0 / (1.0 + Math.exp(-Math.max(-25, Math.min(25, v))));

    if (rnn && rnn.W_xz && rnn.fc_Weights) {
        const H = rnn.b_z.length;
        const hSeq = new Array(T);
        const zMean = new Float64Array(T);
        const stepProbs = new Array(T);
        const stepGuess = new Int32Array(T);
        let hp = new Float64Array(H);

        for (let t = 0; t < T; t++) {
            const preZ = Float64Array.from(rnn.b_z);
            const preR = Float64Array.from(rnn.b_r);
            const preG = Float64Array.from(rnn.b_g);
            const rowOff = t * 28;

            for (let k = 0; k < 28; k++) {
                const xv = CNN_DEMO_NORM[rowOff + k];
                if (xv === 0) continue;
                for (let j = 0; j < H; j++) {
                    preZ[j] += xv * rnn.W_xz[k][j];
                    preR[j] += xv * rnn.W_xr[k][j];
                    preG[j] += xv * rnn.W_xg[k][j];
                }
            }
            for (let i = 0; i < H; i++) {
                const hv = hp[i];
                if (hv === 0) continue;
                for (let j = 0; j < H; j++) {
                    preZ[j] += hv * rnn.W_hz[i][j];
                    preR[j] += hv * rnn.W_hr[i][j];
                }
            }
            const zt = new Float64Array(H);
            const rt = new Float64Array(H);
            let zSum = 0;
            for (let j = 0; j < H; j++) {
                zt[j] = sig(preZ[j]);
                rt[j] = sig(preR[j]);
                zSum += zt[j];
            }
            zMean[t] = zSum / H;

            for (let i = 0; i < H; i++) {
                const rh = rt[i] * hp[i];
                if (rh === 0) continue;
                for (let j = 0; j < H; j++) preG[j] += rh * rnn.W_hg[i][j];
            }
            const ht = new Float64Array(H);
            for (let j = 0; j < H; j++) {
                ht[j] = (1.0 - zt[j]) * hp[j] + zt[j] * Math.tanh(preG[j]);
            }
            hp = ht;
            hSeq[t] = ht;

            const logits = new Float64Array(10);
            let maxL = -Infinity;
            for (let d = 0; d < 10; d++) {
                let s = rnn.fc_bias[d];
                for (let j = 0; j < H; j++) s += rnn.fc_Weights[d][j] * ht[j];
                logits[d] = s;
                if (s > maxL) maxL = s;
            }
            const probs = new Float64Array(10);
            let eSum = 0;
            for (let d = 0; d < 10; d++) {
                probs[d] = Math.exp(logits[d] - maxL);
                eSum += probs[d];
            }
            let best = 0;
            for (let d = 0; d < 10; d++) {
                probs[d] /= eSum;
                if (probs[d] > probs[best]) best = d;
            }
            stepProbs[t] = probs;
            stepGuess[t] = best;
        }
        return { H, hSeq, zMean, stepProbs, stepGuess };
    }

    // Build a simple fallback trace if models_data.js is not loaded.
    const H = 16;
    const hSeq = Array.from({ length: T }, (_, t) => Float64Array.from({ length: H }, (_, u) => Math.sin((t + u) * 0.3) * 0.5));
    const zMean = Float64Array.from({ length: T }, () => 0.35);
    const stepProbs = Array.from({ length: T }, () => Float64Array.from({ length: 10 }, (_, d) => (d === 3 ? 0.55 : 0.05)));
    const stepGuess = Int32Array.from({ length: T }, () => 3);
    return { H, hSeq, zMean, stepProbs, stepGuess };
}

// Interactive row-by-row scanner demo for the RNN.
function initRnnScanViz() {
    const digitCv = document.getElementById("rnnScanDigitCv");
    const stripCv = document.getElementById("rnnRowStripCv");
    const rowLabel = document.getElementById("rnnScanRowLabel");
    const memChip = document.getElementById("rnnScanMemChip");
    const statsEl = document.getElementById("rnnScanStats");
    const playBtn = document.getElementById("rnnScanPlayBtn");
    const resetBtn = document.getElementById("rnnScanResetBtn");
    if (!digitCv || !stripCv) return;

    const dCtx = digitCv.getContext("2d");
    const sCtx = stripCv.getContext("2d");
    let curRow = 13;
    let timer = null;

    function stop() {
        if (timer !== null) {
            clearInterval(timer);
            timer = null;
            if (playBtn) playBtn.textContent = "Scan Top → Bottom";
        }
    }
    stopRnnScan = stop;

    function render() {
        const cell = digitCv.width / 28;
        dCtx.fillStyle = "#000000";
        dCtx.fillRect(0, 0, digitCv.width, digitCv.height);
        for (let r = 0; r < 28; r++) {
            const dim = r > curRow;
            for (let c = 0; c < 28; c++) {
                const v = CNN_DEMO_PIXELS[r * 28 + c];
                if (v <= 0) continue;
                const sh = dim ? Math.round(v * 0.25) : v;
                dCtx.fillStyle = `rgb(${sh},${sh},${sh})`;
                dCtx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
            }
        }
        dCtx.fillStyle = "rgba(245, 158, 11, 0.24)";
        dCtx.fillRect(0, curRow * cell, digitCv.width, cell);
        dCtx.strokeStyle = "#fbbf24";
        dCtx.lineWidth = 2;
        dCtx.strokeRect(0.5, curRow * cell, digitCv.width - 1, cell);

        const sCell = stripCv.width / 28;
        let bright = 0;
        for (let c = 0; c < 28; c++) {
            const v = CNN_DEMO_PIXELS[curRow * 28 + c];
            if (v > 30) bright++;
            sCtx.fillStyle = `rgb(${v},${v},${v})`;
            sCtx.fillRect(c * sCell, 0, sCell, stripCv.height);
            sCtx.strokeStyle = "rgba(245, 158, 11, 0.16)";
            sCtx.lineWidth = 0.6;
            sCtx.strokeRect(c * sCell, 0, sCell, stripCv.height);
        }

        if (rowLabel) rowLabel.textContent = `Step t = ${curRow + 1} / 28 (28 input pixels)`;
        if (memChip) memChip.textContent = `Updated Memory Notepad h_${curRow + 1} (48 numbers)`;
        if (statsEl) statsEl.textContent = `Bright ink pixels in Row ${curRow + 1}: ${bright} / 28`;
    }

    function pick(e) {
        stop();
        const rect = digitCv.getBoundingClientRect();
        curRow = Math.max(0, Math.min(27, Math.floor(((e.clientY - rect.top) / rect.height) * 28)));
        render();
    }

    digitCv.addEventListener("click", pick);
    digitCv.addEventListener("mousemove", (e) => { if (timer === null) pick(e); });

    if (playBtn) {
        playBtn.addEventListener("click", () => {
            if (timer !== null) { stop(); return; }
            curRow = 0;
            render();
            playBtn.textContent = "Pause Scan";
            timer = setInterval(() => {
                curRow++;
                if (curRow >= 28) { curRow = 27; render(); stop(); return; }
                render();
            }, 130);
            playBtn.blur();
        });
    }
    if (resetBtn) {
        resetBtn.addEventListener("click", () => { stop(); curRow = 13; render(); resetBtn.blur(); });
    }
    render();
}

// Live GRU gates and row-by-row prediction visualizer using my trained GRU weights.
function initRnnMindViz() {
    const blockEl = document.getElementById("rnnGatesBlock");
    const digitCv = document.getElementById("rnnLiveDigitCv");
    const memCv = document.getElementById("rnnLiveMemCv");
    const probsWrap = document.getElementById("rnnLiveProbsWrap");
    const digitTitle = document.getElementById("rnnMindDigitTitle");
    const guessTitle = document.getElementById("rnnMindGuessTitle");
    const readoutEl = document.getElementById("rnnMindReadout");
    const playBtn = document.getElementById("rnnMindPlayBtn");
    const endBtn = document.getElementById("rnnMindEndBtn");
    if (!digitCv || !memCv || !probsWrap) return;

    const dCtx = digitCv.getContext("2d");
    const mCtx = memCv.getContext("2d");
    const trace = computeDemoRnnTrace();
    let curRow = 27;
    let timer = null;

    function stop() {
        if (timer !== null) {
            clearInterval(timer);
            timer = null;
            if (playBtn) playBtn.textContent = "Watch It Think (Row 1 → 28)";
        }
    }
    stopRnnMind = stop;

    function render() {
        const cell = digitCv.width / 28;
        dCtx.fillStyle = "#000000";
        dCtx.fillRect(0, 0, digitCv.width, digitCv.height);
        for (let r = 0; r < 28; r++) {
            const hidden = r > curRow;
            for (let c = 0; c < 28; c++) {
                const v = CNN_DEMO_PIXELS[r * 28 + c];
                if (v <= 0) continue;
                const sh = hidden ? Math.round(v * 0.18) : v;
                dCtx.fillStyle = `rgb(${sh},${sh},${sh})`;
                dCtx.fillRect(c * cell, r * cell, cell + 0.3, cell + 0.3);
            }
        }
        dCtx.strokeStyle = "#fbbf24";
        dCtx.lineWidth = 2;
        dCtx.strokeRect(0.5, curRow * cell, digitCv.width - 1, cell);

        // Draw the 28xH hidden memory heatmap.
        const rowH = memCv.height / 28;
        const uW = memCv.width / trace.H;
        mCtx.fillStyle = "#080c13";
        mCtx.fillRect(0, 0, memCv.width, memCv.height);
        for (let t = 0; t < 28; t++) {
            const ht = trace.hSeq[t];
            mCtx.globalAlpha = t > curRow ? 0.25 : 1.0;
            for (let u = 0; u < trace.H; u++) {
                mCtx.fillStyle = rnnTutorialMemColor(ht[u]);
                mCtx.fillRect(u * uW, t * rowH, uW + 0.35, rowH + 0.35);
            }
        }
        mCtx.globalAlpha = 1.0;
        mCtx.strokeStyle = "#ffffff";
        mCtx.lineWidth = 1.8;
        mCtx.strokeRect(0.5, curRow * rowH, memCv.width - 1, rowH);

        // Show the top five digit probabilities at the current row.
        const probs = trace.stepProbs[curRow];
        const best = trace.stepGuess[curRow];
        const ranked = Array.from({ length: 10 }, (_, d) => ({ d, p: probs[d] }))
            .sort((a, b) => b.p - a.p)
            .slice(0, 6);

        probsWrap.innerHTML = "";
        ranked.forEach((item, idx) => {
            const pct = (item.p * 100).toFixed(1);
            const row = document.createElement("div");
            row.className = "rnn-prob-row" + (idx === 0 ? " is-top" : "");
            row.innerHTML = `
                <span>${item.d}</span>
                <div class="rnn-prob-track"><div class="rnn-prob-fill" style="width:${Math.max(2, item.p * 100).toFixed(1)}%"></div></div>
                <span>${pct}%</span>
            `;
            probsWrap.appendChild(row);
        });

        if (digitTitle) digitTitle.textContent = `Seen So Far (Rows 1-${curRow + 1})`;
        if (guessTitle) guessTitle.textContent = `Live Guess at Row ${curRow + 1}`;
        if (readoutEl) {
            const zPct = (trace.zMean[curRow] * 100).toFixed(0);
            readoutEl.textContent = `Row ${curRow + 1}/28 | Update gate z = ${zPct}% | Top guess: ${best} (${(probs[best] * 100).toFixed(1)}% confident)`;
        }
    }

    function pick(cv, e) {
        stop();
        const rect = cv.getBoundingClientRect();
        curRow = Math.max(0, Math.min(27, Math.floor(((e.clientY - rect.top) / rect.height) * 28)));
        render();
    }

    digitCv.addEventListener("click", (e) => pick(digitCv, e));
    digitCv.addEventListener("mousemove", (e) => { if (timer === null) pick(digitCv, e); });
    memCv.addEventListener("click", (e) => pick(memCv, e));
    memCv.addEventListener("mousemove", (e) => { if (timer === null) pick(memCv, e); });

    if (playBtn) {
        playBtn.addEventListener("click", () => {
            if (timer !== null) { stop(); return; }
            curRow = 0;
            render();
            playBtn.textContent = "Pause";
            timer = setInterval(() => {
                curRow++;
                if (curRow >= 28) { curRow = 27; render(); stop(); return; }
                render();
            }, 170);
            playBtn.blur();
        });
    }
    if (endBtn) {
        endBtn.addEventListener("click", () => { stop(); curRow = 27; render(); endBtn.blur(); });
    }
    if (blockEl) {
        blockEl._onReveal = () => render();
    }
    render();
}

// Interactive backpropagation through time (BPTT) diagram.
function initRnnBackpropViz() {
    const svg = document.getElementById("rnnBpSvg");
    const captionEl = document.getElementById("rnnBpCaption");
    const btnUnroll = document.getElementById("rnnBpModeUnroll");
    const btnGate = document.getElementById("rnnBpModeGate");
    if (!svg || !captionEl || !btnUnroll || !btnGate) return;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        if (text !== undefined) node.textContent = text;
        return node;
    }

    function renderMode(mode) {
        svg.innerHTML = "";
        btnUnroll.classList.toggle("prep-btn-primary", mode === "unroll");
        btnGate.classList.toggle("prep-btn-primary", mode === "gate");

        if (mode === "unroll") {
            const cells = [
                { x: 46, label: "Row 0", sub: "h_1" },
                { x: 204, label: "Row 1", sub: "h_2" },
                { x: 410, label: "Row 26", sub: "h_27" },
                { x: 568, label: "Row 27", sub: "h_28 -> Loss" }
            ];
            svg.appendChild(el("text", { x: 354, y: 102, "text-anchor": "middle", fill: "#64748b", "font-size": 16, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, "..."));
            cells.forEach((c, i) => {
                svg.appendChild(el("rect", {
                    x: c.x, y: 66, width: 126, height: 64, rx: 4,
                    fill: i === 3 ? "rgba(245, 158, 11, 0.14)" : "#0d141d",
                    stroke: i === 3 ? "#f59e0b" : "#334559", "stroke-width": i === 3 ? 2 : 1.4
                }));
                svg.appendChild(el("text", { x: c.x + 63, y: 92, "text-anchor": "middle", fill: "#f8fafc", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, c.label));
                svg.appendChild(el("text", { x: c.x + 63, y: 112, "text-anchor": "middle", fill: i === 3 ? "#fcd34d" : "#94a3b8", "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, c.sub));
            });
            // Forward pass arrows along the top.
            svg.appendChild(el("line", { x1: 172, y1: 86, x2: 202, y2: 86, stroke: "#38d9c8", "stroke-width": 1.8 }));
            svg.appendChild(el("line", { x1: 536, y1: 86, x2: 566, y2: 86, stroke: "#38d9c8", "stroke-width": 1.8 }));
            // Backward BPTT arrows along the bottom in coral.
            svg.appendChild(el("path", { d: "M 630 138 C 460 182, 260 182, 110 138", fill: "none", stroke: "#f27c72", "stroke-width": 2.4, "stroke-dasharray": "5 3" }));
            svg.appendChild(el("text", { x: 370, y: 184, "text-anchor": "middle", fill: "#fca5a5", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "← Backprop Through Time (sum gradients into 1 shared GRU)"));

            captionEl.textContent = "All 28 steps share the exact same GRU weights. BPTT walks backward from Row 27 to Row 0 and adds all 28 nudges together.";
        } else {
            svg.appendChild(el("rect", { x: 46, y: 34, width: 668, height: 54, rx: 4, fill: "rgba(242, 124, 114, 0.08)", stroke: "rgba(242, 124, 114, 0.4)", "stroke-width": 1.4 }));
            svg.appendChild(el("text", { x: 64, y: 58, fill: "#fca5a5", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "Plain RNN:  dh × W × W × ... × W (28 times)  →  0.0001 (vanishes!)"));
            svg.appendChild(el("text", { x: 64, y: 76, fill: "#94a3b8", "font-size": 10.5, "font-family": "'Electrolize', Roboto, Segoe UI, sans-serif" }, "Early rows at the top of the digit barely receive any learning signal."));

            svg.appendChild(el("rect", { x: 46, y: 108, width: 668, height: 62, rx: 4, fill: "rgba(245, 158, 11, 0.1)", stroke: "#f59e0b", "stroke-width": 1.8 }));
            svg.appendChild(el("text", { x: 64, y: 134, fill: "#fcd34d", "font-size": 12, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "GRU Gate:   h_t = (1 - z_t) * h_{t-1} + z_t * g_t   ->   Express Highway!"));
            svg.appendChild(el("text", { x: 64, y: 154, fill: "#e2e8f0", "font-size": 10.5, "font-family": "'Electrolize', Roboto, Segoe UI, sans-serif" }, "When z_t is small, error flows backward through (1 − z_t) almost untouched all the way to Row 0."));

            captionEl.textContent = "Just like Skip Connections in ViT, the GRU Update Gate creates a direct memory highway so top-of-digit strokes stay sharp.";
        }
    }

    btnUnroll.addEventListener("click", () => { renderMode("unroll"); btnUnroll.blur(); });
    btnGate.addEventListener("click", () => { renderMode("gate"); btnGate.blur(); });
    renderMode("unroll");
}

// Four-way accuracy comparison chart across my MLP, CNN, ViT, and RNN models.
function initRnnCompareViz() {
    const svg = document.getElementById("rnnCompareSvg");
    const metricEl = document.getElementById("rnnScoreMetric");
    if (!svg) return;

    const rnnFinal = 98.6;
    if (metricEl) metricEl.textContent = `${rnnFinal.toFixed(1)}%`;

    const NS = "http://www.w3.org/2000/svg";
    function el(tag, attrs, text) {
        const node = document.createElementNS(NS, tag);
        for (const [k, v] of Object.entries(attrs || {})) node.setAttribute(k, String(v));
        if (text !== undefined) node.textContent = text;
        return node;
    }

    const mlpCurve = [
        10.0, 89.4, 91.8, 93.1, 93.9, 94.5, 95.0, 95.3, 95.6, 95.8, 96.0,
        96.1, 96.2, 96.3, 96.4, 96.5, 96.6, 96.6, 96.7, 96.7, 96.8,
        96.8, 96.9, 96.9, 96.9, 97.0, 97.0, 97.0, 97.0, 97.1, 97.1
    ];
    const cnnCurve = [
        10.0, 93.4, 95.2, 96.1, 96.5, 96.8, 97.0, 97.1, 97.2, 97.3, 97.4,
        97.4, 97.5, 97.5, 97.6, 97.6, 97.6, 97.7, 97.7, 97.7, 97.7,
        97.8, 97.8, 97.8, 97.8, 97.8, 97.8, 97.9, 97.9, 97.9, 97.9
    ];
    const vitPoints = [[1, 88.8], [3, 93.5], [5, 94.5], [10, 95.5], [15, 96.2], [20, 96.3]];
    const rnnPoints = [[1, 96.5], [5, 97.8], [10, 98.4], [15, 98.6]];

    const xLeft = 58;
    const xRight = 668;
    const yTop = 24;
    const yBottom = 186;
    const mapX = (ep) => xLeft + (ep / 30) * (xRight - xLeft);
    const mapY = (acc) => yBottom - ((acc - 85) / 15) * (yBottom - yTop);

    for (const pct of [85, 90, 95, 100]) {
        const y = mapY(pct);
        svg.appendChild(el("line", { x1: xLeft, y1: y, x2: xRight, y2: y, stroke: "#1a2533", "stroke-width": 1 }));
        svg.appendChild(el("text", { x: xLeft - 8, y: y + 4, "text-anchor": "end", fill: "#64748b", "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, `${pct}%`));
    }
    for (const ep of [1, 5, 10, 15, 20, 25, 30]) {
        svg.appendChild(el("text", { x: mapX(ep), y: yBottom + 18, "text-anchor": "middle", fill: "#64748b", "font-size": 10.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace" }, `Ep ${ep}`));
    }

    // MLP
    const mlpPts = [];
    for (let ep = 1; ep <= 30; ep++) mlpPts.push(`${mapX(ep).toFixed(1)},${mapY(mlpCurve[ep]).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: mlpPts.join(" "), fill: "none", stroke: "#f27c72", "stroke-width": 1.8, "stroke-dasharray": "6 4" }));
    svg.appendChild(el("text", { x: mapX(30) - 6, y: mapY(97.1) + 14, "text-anchor": "end", fill: "#fca5a5", "font-size": 10, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "MLP 97.1%"));

    // CNN
    const cnnPts = [];
    for (let ep = 1; ep <= 30; ep++) cnnPts.push(`${mapX(ep).toFixed(1)},${mapY(cnnCurve[ep]).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: cnnPts.join(" "), fill: "none", stroke: "#38d9c8", "stroke-width": 2.2 }));
    svg.appendChild(el("text", { x: mapX(30) - 6, y: mapY(97.9) - 8, "text-anchor": "end", fill: "#5eead4", "font-size": 10, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "CNN 97.9%"));

    // ViT
    const vitPts = vitPoints.map(([ep, acc]) => `${mapX(ep).toFixed(1)},${mapY(acc).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: vitPts.join(" "), fill: "none", stroke: "#a78bfa", "stroke-width": 2.0, "stroke-dasharray": "4 3" }));
    svg.appendChild(el("text", { x: mapX(20) + 8, y: mapY(96.3) + 12, "text-anchor": "start", fill: "#c4b5fd", "font-size": 10, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, "ViT 96.3%"));

    // RNN (GRU)
    const rnnPts = rnnPoints.map(([ep, acc]) => `${mapX(ep).toFixed(1)},${mapY(acc).toFixed(1)}`);
    svg.appendChild(el("polyline", { points: rnnPts.join(" "), fill: "none", stroke: "#f59e0b", "stroke-width": 2.8, "stroke-linejoin": "round" }));
    svg.appendChild(el("circle", { cx: mapX(15), cy: mapY(rnnFinal), r: 5.5, fill: "#fbbf24", stroke: "#2b1904", "stroke-width": 1.8 }));
    svg.appendChild(el("text", { x: mapX(15) + 10, y: mapY(rnnFinal) + 4, "text-anchor": "start", fill: "#fcd34d", "font-size": 11.5, "font-family": "'Electrolize', Roboto Mono, Consolas, monospace", "font-weight": 700 }, `RNN ${rnnFinal.toFixed(1)}% (11.6k)`));
}

initRnnScanViz();
initRnnMindViz();
initRnnBackpropViz();
initRnnCompareViz();
