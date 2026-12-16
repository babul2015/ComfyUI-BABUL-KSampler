import { app } from "../../scripts/app.js";

const MASK_TARGET_NODE_IDS = new Set([
    "BabulKSamplerMask",
    "BabulKSamplerAdvanced",
    "BabulWhiteBalance",
    "BabulShadowClarity",
]);

const BYPASS_NODE_IDS = new Set([
    "BabulWhiteBalance",
    "BabulShadowClarity",
]);

let bypassTickerId = null;

function hasAnyKnownId(node, idSet) {
    return idSet.has(node?.comfyClass) || idSet.has(node?.type);
}

function hasMaskLink(node) {
    if (!node?.inputs) return false;
    const maskInput = node.inputs.find((inp) => inp.name === "mask");
    return Boolean(maskInput && maskInput.link != null);
}

function syncInvertMaskVisibility(node) {
    if (!node?.graph || !hasAnyKnownId(node, MASK_TARGET_NODE_IDS) || !node.widgets) return;

    const invertWidget = node.widgets.find((w) => w.name === "invert_mask");
    if (!invertWidget || invertWidget.type === "converted-widget") return;

    const show = hasMaskLink(node);
    invertWidget.options = invertWidget.options || {};

    if (!("origComputeSize" in invertWidget.options)) {
        invertWidget.options.origComputeSize = invertWidget.computeSize;
    }

    const wasHidden = Boolean(invertWidget.hidden);
    if (show) {
        invertWidget.hidden = false;
        invertWidget.options.hidden = false;
        if (invertWidget.options.origComputeSize) {
            invertWidget.computeSize = invertWidget.options.origComputeSize;
        } else {
            delete invertWidget.computeSize;
        }
    } else {
        invertWidget.hidden = true;
        invertWidget.options.hidden = true;
        invertWidget.computeSize = () => [0, -4];
    }

    if (wasHidden !== Boolean(invertWidget.hidden)) {
        const currentWidth = node.size ? node.size[0] : 300;
        const computed = node.computeSize ? node.computeSize() : null;
        if (computed && node.setSize) {
            node.setSize([Math.max(currentWidth, computed[0]), computed[1]]);
        }
        app.graph?.setDirtyCanvas(true, true);
    }
}

function anyActiveBypassNode() {
    const nodes = app.graph?._nodes;
    if (!Array.isArray(nodes)) return false;
    for (const n of nodes) {
        if (!hasAnyKnownId(n, BYPASS_NODE_IDS) || !n.widgets) continue;
        const w = n.widgets.find((item) => item.name === "bypass");
        if (w && Boolean(w.value)) return true;
    }
    return false;
}

function ensureBypassTicker() {
    if (!anyActiveBypassNode()) {
        if (bypassTickerId !== null) {
            clearInterval(bypassTickerId);
            bypassTickerId = null;
        }
        return;
    }
    if (bypassTickerId !== null) return;
    bypassTickerId = setInterval(() => {
        if (!anyActiveBypassNode()) {
            clearInterval(bypassTickerId);
            bypassTickerId = null;
            return;
        }
        app.graph?.setDirtyCanvas(true, false);
    }, 70);
}

function drawRoundedRectPath(ctx, x, y, w, h, r) {
    const radius = Math.min(r, w * 0.5, h * 0.5);
    ctx.beginPath();
    if (typeof ctx.roundRect === "function") {
        ctx.roundRect(x, y, w, h, radius);
        return;
    }
    ctx.moveTo(x + radius, y);
    ctx.lineTo(x + w - radius, y);
    ctx.quadraticCurveTo(x + w, y, x + w, y + radius);
    ctx.lineTo(x + w, y + h - radius);
    ctx.quadraticCurveTo(x + w, y + h, x + w - radius, y + h);
    ctx.lineTo(x + radius, y + h);
    ctx.quadraticCurveTo(x, y + h, x, y + h - radius);
    ctx.lineTo(x, y + radius);
    ctx.quadraticCurveTo(x, y, x + radius, y);
    ctx.closePath();
}

function attachBypassButtonLed(node) {
    if (!hasAnyKnownId(node, BYPASS_NODE_IDS) || !node.widgets) return;
    const bypassWidget = node.widgets.find((w) => w.name === "bypass");
    if (!bypassWidget || bypassWidget.type === "converted-widget" || bypassWidget.__babulLedBound) {
        return;
    }
    bypassWidget.__babulLedBound = true;

    const origCallback = bypassWidget.callback;
    bypassWidget.callback = function (...args) {
        const res = origCallback?.apply(this, args);
        ensureBypassTicker();
        app.graph?.setDirtyCanvas(true, false);
        return res;
    };

    bypassWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
        const margin = 15;
        const btnX = margin;
        const btnW = Math.max(80, widgetWidth - margin * 2);
        const btnH = Math.max(18, widgetHeight - 2);
        const btnY = y + 1;
        const isBypassed = Boolean(this.value);

        ctx.save();

        drawRoundedRectPath(ctx, btnX, btnY, btnW, btnH, btnH * 0.45);
        if (isBypassed) {
            ctx.fillStyle = "#332c14";
            ctx.fill();
            ctx.lineWidth = 1.2;
            ctx.strokeStyle = "rgba(255, 224, 96, 0.78)";
            ctx.stroke();
        } else {
            ctx.fillStyle = "#222428";
            ctx.fill();
            ctx.lineWidth = 1.0;
            ctx.strokeStyle = "#3c414a";
            ctx.stroke();
        }

        const ledX = btnX + 14;
        const ledY = btnY + btnH * 0.5;
        const ledR = 4.4;

        if (isBypassed) {
            const pulse = 0.5 + 0.5 * Math.sin(performance.now() * 0.0075);

            const haloR = ledR * (2.2 + 0.8 * pulse);
            const halo = ctx.createRadialGradient(ledX, ledY, 0.5, ledX, ledY, haloR);
            halo.addColorStop(0, `rgba(255, 251, 224, ${0.72 * (0.45 + 0.55 * pulse)})`);
            halo.addColorStop(0.55, `rgba(255, 214, 54, ${0.42 * (0.35 + 0.65 * pulse)})`);
            halo.addColorStop(1, "rgba(255, 200, 20, 0)");
            ctx.beginPath();
            ctx.arc(ledX, ledY, haloR, 0, Math.PI * 2);
            ctx.fillStyle = halo;
            ctx.fill();

            const g = Math.round(218 + 37 * pulse);
            const b = Math.round(70 + 172 * pulse);
            ctx.beginPath();
            ctx.arc(ledX, ledY, ledR, 0, Math.PI * 2);
            ctx.fillStyle = `rgb(255, ${g}, ${b})`;
            ctx.fill();

            ctx.beginPath();
            ctx.arc(ledX - 1.1, ledY - 1.1, ledR * 0.42, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(255, 255, 255, ${0.45 + 0.55 * pulse})`;
            ctx.fill();
        } else {
            ctx.beginPath();
            ctx.arc(ledX, ledY, ledR * 0.85, 0, Math.PI * 2);
            ctx.fillStyle = "#4b515c";
            ctx.fill();
        }

        ctx.font = "600 11px Arial, sans-serif";
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillStyle = isBypassed ? "#fff5c2" : "#9aa3b2";
        ctx.fillText(isBypassed ? "BYPASS  ON" : "BYPASS  OFF", btnX + btnW * 0.5 + 6, ledY + 0.5);

        ctx.restore();
    };
}

app.registerExtension({
    name: "BABUL.KSampler.MaskUI",
    nodeCreated(node) {
        if (!hasAnyKnownId(node, MASK_TARGET_NODE_IDS) || node.__babulMaskUiBound) return;
        node.__babulMaskUiBound = true;

        const scheduleSync = () => {
            requestAnimationFrame(() => {
                syncInvertMaskVisibility(node);
                attachBypassButtonLed(node);
                ensureBypassTicker();
            });
        };

        const origOnConnectionsChange = node.onConnectionsChange;
        node.onConnectionsChange = function (...args) {
            const res = origOnConnectionsChange?.apply(this, args);
            scheduleSync();
            return res;
        };

        const origOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const res = origOnConfigure?.apply(this, args);
            scheduleSync();
            return res;
        };

        for (const comboName of ["babul_math", "custom_solver", "initial_noise"]) {
            const comboWidget = node.widgets?.find((w) => w.name === comboName);
            if (comboWidget) {
                const origCb = comboWidget.callback;
                comboWidget.callback = function (...args) {
                    const res = origCb?.apply(this, args);
                    scheduleSync();
                    return res;
                };
            }
        }

        scheduleSync();
    },
});
