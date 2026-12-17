import { app } from "../../scripts/app.js";

const MASK_TARGET_NODE_IDS = new Set([
    "BabulKSamplerMask",
    "BabulKSamplerAdvanced",
    "BabulDIMasterGrade",
    "BabulShadowClarity",
	"BabulLightingMastering",
]);

const BYPASS_NODE_IDS = new Set([
    "BabulDIMasterGrade",
    "BabulShadowClarity",
	"BabulLightingMastering",
]);

const DI_GRADE_NODE_IDS = new Set([
    "BabulDIMasterGrade",
]);

const SHADOW_RECOVERY_NODE_IDS = new Set([
    "BabulShadowClarity",
]);

const COMBO_WIDGET_NAMES = ["babul_math", "custom_solver", "initial_noise"];
const HIDE_COMPUTE_SIZE = () => [0, -4];
const NOOP_DRAW = () => {};
const HIDDEN_WIDGET_TYPE = "babulHidden";

const BYPASS_PULSE_SPEED = 0.0075;
const DI_PULSE_SPEED = 0.0035;
const SHADOW_RECOVERY_PULSE_SPEED = 0.0030;

let ledTickerId = null;

function hasAnyKnownId(node, idSet) {
    return idSet.has(node?.comfyClass) || idSet.has(node?.type);
}

function hasMaskLink(node) {
    if (!Array.isArray(node?.inputs)) return false;
    const maskInput = node.inputs.find((inp) => inp.name === "mask");
    return Boolean(maskInput && maskInput.link != null);
}

function getGraphNodes() {
    const nodes = app.graph?._nodes ?? app.graph?.nodes;
    return Array.isArray(nodes) ? nodes : [];
}

function isConvertedWidget(widget) {
    return Boolean(widget && String(widget.type || "").startsWith("converted-widget"));
}

function isActiveCustomWidget(widget) {
    return Boolean(
        widget &&
        !isConvertedWidget(widget) &&
        !widget.hidden &&
        !widget.options?.hidden
    );
}

function isNodeBypassed(node) {
    if (!Array.isArray(node?.widgets)) return false;
    const bypassWidget = node.widgets.find((w) => w.name === "bypass");
    return Boolean(bypassWidget && !isConvertedWidget(bypassWidget) && bypassWidget.value);
}

function setWidgetVisible(node, widget, show) {
    if (!widget || isConvertedWidget(widget)) return false;

    widget.options = widget.options || {};
    const wasHidden = Boolean(widget.hidden) || widget.type === HIDDEN_WIDGET_TYPE;

    if (!widget.__babulVisInit) {
        widget.__babulVisInit = true;
        widget.options.origType = widget.type;
        widget.options.origComputeSize = Object.prototype.hasOwnProperty.call(widget, "computeSize")
            ? widget.computeSize
            : undefined;
        widget.options.origDraw = Object.prototype.hasOwnProperty.call(widget, "draw")
            ? widget.draw
            : undefined;
    }

    if (show) {
        if (widget.options.origType !== undefined) {
            widget.type = widget.options.origType;
        }
        if (widget.options.origComputeSize !== undefined) {
            widget.computeSize = widget.options.origComputeSize;
        } else {
            delete widget.computeSize;
        }
        if (widget.options.origDraw !== undefined) {
            widget.draw = widget.options.origDraw;
        } else {
            delete widget.draw;
        }
        widget.hidden = false;
        widget.options.hidden = false;
        if (widget.element?.style) widget.element.style.display = "";
        if (widget.inputEl?.style) widget.inputEl.style.display = "";
    } else {
        widget.type = HIDDEN_WIDGET_TYPE;
        widget.hidden = true;
        widget.options.hidden = true;
        widget.computeSize = HIDE_COMPUTE_SIZE;
        widget.draw = NOOP_DRAW;
        if (widget.element?.style) widget.element.style.display = "none";
        if (widget.inputEl?.style) widget.inputEl.style.display = "none";
    }

    return wasHidden !== Boolean(widget.hidden);
}

function syncWidgetVisibilities(node) {
    if (!node || !hasAnyKnownId(node, MASK_TARGET_NODE_IDS)) return;
    if (!Array.isArray(node.widgets)) {
        console.warn(`[BABUL] Node ${node.comfyClass || node.type} has no widgets array; UI sync skipped.`);
        return;
    }

    let changed = false;

    const invertWidget = node.widgets.find((w) => w.name === "invert_mask");
    if (invertWidget) {
        changed = setWidgetVisible(node, invertWidget, hasMaskLink(node)) || changed;
    }

    if (hasAnyKnownId(node, SHADOW_RECOVERY_NODE_IDS)) {
        const srToggleWidget = node.widgets.find((w) => w.name === "shadow_recovery_enabled");
        const srValueWidget = node.widgets.find((w) => w.name === "shadow_recovery");
        if (srValueWidget) {
            const srEnabled =
                !srToggleWidget || isConvertedWidget(srToggleWidget)
                    ? true
                    : Boolean(srToggleWidget.value);
            changed = setWidgetVisible(node, srValueWidget, srEnabled) || changed;
        }
    }

    if (changed) {
        const currentWidth = node.size ? node.size[0] : 300;
        const computed = node.computeSize ? node.computeSize() : null;
        if (computed && node.setSize) {
            node.setSize([Math.max(currentWidth, computed[0]), computed[1]]);
        }
        app.graph?.setDirtyCanvas(true, true);
    }
}

function anyActiveLedTickerNode() {
    for (const n of getGraphNodes()) {
        if (!Array.isArray(n.widgets)) continue;
        const bypassed = hasAnyKnownId(n, BYPASS_NODE_IDS) && isNodeBypassed(n);
        if (bypassed) {
            const bypassWidget = n.widgets.find((item) => item.name === "bypass");
            if (isActiveCustomWidget(bypassWidget)) {
                return true;
            }
            continue;
        }
        if (hasAnyKnownId(n, DI_GRADE_NODE_IDS)) {
            const diWidget = n.widgets.find((item) => item.name === "di_master_grade");
            if (isActiveCustomWidget(diWidget) && Boolean(diWidget.value)) {
                return true;
            }
        }
        if (hasAnyKnownId(n, SHADOW_RECOVERY_NODE_IDS)) {
            const srWidget = n.widgets.find((item) => item.name === "shadow_recovery_enabled");
            if (isActiveCustomWidget(srWidget) && Boolean(srWidget.value)) {
                return true;
            }
        }
    }
    return false;
}

function ensureLedTicker() {
    if (!anyActiveLedTickerNode()) {
        if (ledTickerId !== null) {
            clearInterval(ledTickerId);
            ledTickerId = null;
        }
        return;
    }
    if (ledTickerId !== null) return;
    ledTickerId = setInterval(() => {
        if (!anyActiveLedTickerNode()) {
            clearInterval(ledTickerId);
            ledTickerId = null;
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

function drawLedPill(ctx, widgetWidth, y, widgetHeight, animated, pulseSpeed, theme) {
    const margin = 15;
    const btnX = margin;
    const btnW = Math.max(80, widgetWidth - margin * 2);
    const btnH = Math.max(18, widgetHeight - 2);
    const btnY = y + 1;

    const ledX = btnX + 14;
    const ledY = btnY + btnH * 0.5;
    const ledR = 4.4;
    const pulse = animated ? 0.5 + 0.5 * Math.sin(performance.now() * pulseSpeed) : 0.0;

    ctx.save();
    drawRoundedRectPath(ctx, btnX, btnY, btnW, btnH, btnH * 0.45);
    ctx.fillStyle = theme.bg;
    ctx.fill();
    ctx.lineWidth = animated ? 1.2 : 1.0;
    ctx.strokeStyle = animated
        ? `rgba(${theme.borderRgb}, ${(0.45 + 0.35 * pulse).toFixed(3)})`
        : `rgba(${theme.borderRgb}, 0.55)`;
    ctx.stroke();

    if (animated) {
        const haloR = ledR * (2.2 + 0.8 * pulse);
        const halo = ctx.createRadialGradient(ledX, ledY, 0.5, ledX, ledY, haloR);
        halo.addColorStop(0, `rgba(${theme.haloInnerRgb}, ${0.76 * (0.20 + 0.80 * pulse)})`);
        halo.addColorStop(0.55, `rgba(${theme.haloMidRgb}, ${0.48 * (0.15 + 0.85 * pulse)})`);
        halo.addColorStop(1, theme.haloOuterRgba);
        ctx.beginPath();
        ctx.arc(ledX, ledY, haloR, 0, Math.PI * 2);
        ctx.fillStyle = halo;
        ctx.fill();

        const r = Math.round(theme.ledBase[0] + theme.ledSpan[0] * pulse);
        const g = Math.round(theme.ledBase[1] + theme.ledSpan[1] * pulse);
        const b = Math.round(theme.ledBase[2] + theme.ledSpan[2] * pulse);
        ctx.beginPath();
        ctx.arc(ledX, ledY, ledR, 0, Math.PI * 2);
        ctx.fillStyle = `rgb(${r}, ${g}, ${b})`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(ledX - 1.1, ledY - 1.1, ledR * 0.42, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(255, 255, 255, ${0.22 + 0.68 * pulse})`;
        ctx.fill();
    } else {
        const staticRgb = theme.staticLedRgb || theme.ledBase;
        ctx.beginPath();
        ctx.arc(ledX, ledY, ledR * 0.92, 0, Math.PI * 2);
        ctx.fillStyle = `rgb(${staticRgb[0]}, ${staticRgb[1]}, ${staticRgb[2]})`;
        ctx.fill();

        ctx.beginPath();
        ctx.arc(ledX - 1.0, ledY - 1.0, ledR * 0.35, 0, Math.PI * 2);
        ctx.fillStyle = "rgba(255, 255, 255, 0.30)";
        ctx.fill();
    }

    ctx.font = "600 11px Arial, sans-serif";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillStyle = theme.textColor;
    const textCenterX = btnX + 24 + (btnW - 28) * 0.5;
    const maxTextWidth = Math.max(40, btnW - 34);
    ctx.fillText(theme.label, textCenterX, ledY + 0.5, maxTextWidth);

    ctx.restore();
}

const RED_OFF_THEME_BASE = {
    bg: "#2d1618",
    borderRgb: "215, 72, 72",
    ledBase: [205, 48, 48],
    staticLedRgb: [205, 48, 48],
    textColor: "#f0c2c2",
};

function attachBypassButtonLed(node) {
    if (!hasAnyKnownId(node, BYPASS_NODE_IDS) || !Array.isArray(node.widgets)) return;
    const bypassWidget = node.widgets.find((w) => w.name === "bypass");
    if (!bypassWidget || isConvertedWidget(bypassWidget) || bypassWidget.__babulLedBound) {
        return;
    }
    bypassWidget.__babulLedBound = true;

    const origCallback = bypassWidget.callback;
    bypassWidget.callback = function (...args) {
        try {
            return origCallback?.apply(this, args);
        } finally {
            ensureLedTicker();
            app.graph?.setDirtyCanvas(true, false);
        }
    };

    bypassWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
        if (this.hidden || this.options?.hidden || isConvertedWidget(this)) return;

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
            const pulse = 0.5 + 0.5 * Math.sin(performance.now() * BYPASS_PULSE_SPEED);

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
        const textCenterX = btnX + 24 + (btnW - 28) * 0.5;
        const maxTextWidth = Math.max(40, btnW - 34);
        ctx.fillText(
            isBypassed ? "BYPASS  ON" : "BYPASS  OFF",
            textCenterX,
            ledY + 0.5,
            maxTextWidth
        );

        ctx.restore();
    };
}

function attachDiMasterGradeButtonLed(node) {
    if (!hasAnyKnownId(node, DI_GRADE_NODE_IDS) || !Array.isArray(node.widgets)) return;
    const diWidget = node.widgets.find((w) => w.name === "di_master_grade");
    if (!diWidget || isConvertedWidget(diWidget) || diWidget.__babulDiLedBound) {
        return;
    }
    diWidget.__babulDiLedBound = true;

    const origCallback = diWidget.callback;
    diWidget.callback = function (...args) {
        try {
            return origCallback?.apply(this, args);
        } finally {
            ensureLedTicker();
            app.graph?.setDirtyCanvas(true, false);
        }
    };

    diWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
        if (this.hidden || this.options?.hidden || isConvertedWidget(this)) return;

        const isEnabled = Boolean(this.value);
        const animated = isEnabled && !isNodeBypassed(targetNode);
        const theme = isEnabled
            ? {
                bg: "#153020",
                borderRgb: "82, 224, 136",
                haloInnerRgb: "215, 255, 228",
                haloMidRgb: "56, 214, 116",
                haloOuterRgba: "rgba(40, 190, 95, 0)",
                ledBase: [28, 128, 66],
                ledSpan: [76, 120, 92],
                staticLedRgb: [64, 192, 112],
                textColor: "#d4ffe4",
                label: "DI MASTER GRADE  ON",
            }
            : {
                ...RED_OFF_THEME_BASE,
                label: "DI MASTER GRADE  OFF",
            };

        drawLedPill(ctx, widgetWidth, y, widgetHeight, animated, DI_PULSE_SPEED, theme);
    };
}

function attachShadowRecoveryButtonLed(node) {
    if (!hasAnyKnownId(node, SHADOW_RECOVERY_NODE_IDS) || !Array.isArray(node.widgets)) return;
    const srWidget = node.widgets.find((w) => w.name === "shadow_recovery_enabled");
    if (!srWidget || isConvertedWidget(srWidget) || srWidget.__babulSrLedBound) {
        return;
    }
    srWidget.__babulSrLedBound = true;

    const origCallback = srWidget.callback;
    srWidget.callback = function (...args) {
        try {
            return origCallback?.apply(this, args);
        } finally {
            syncWidgetVisibilities(node);
            ensureLedTicker();
            app.graph?.setDirtyCanvas(true, false);
        }
    };

    srWidget.draw = function (ctx, targetNode, widgetWidth, y, widgetHeight) {
        if (this.hidden || this.options?.hidden || isConvertedWidget(this)) return;

        const isEnabled = Boolean(this.value);
        const animated = isEnabled && !isNodeBypassed(targetNode);
        const theme = isEnabled
            ? {
                bg: "#132438",
                borderRgb: "86, 178, 255",
                haloInnerRgb: "224, 244, 255",
                haloMidRgb: "64, 165, 255",
                haloOuterRgba: "rgba(40, 130, 255, 0)",
                ledBase: [28, 96, 175],
                ledSpan: [92, 128, 80],
                staticLedRgb: [68, 160, 235],
                textColor: "#d6eeff",
                label: "SHADOW RECOVERY  ON",
            }
            : {
                ...RED_OFF_THEME_BASE,
                label: "SHADOW RECOVERY  OFF",
            };

        drawLedPill(ctx, widgetWidth, y, widgetHeight, animated, SHADOW_RECOVERY_PULSE_SPEED, theme);
    };
}

app.registerExtension({
    name: "BABUL.KSampler.MaskUI",
    nodeCreated(node) {
        if (!hasAnyKnownId(node, MASK_TARGET_NODE_IDS) || node.__babulMaskUiBound) return;
        node.__babulMaskUiBound = true;

        const applyUi = () => {
            attachBypassButtonLed(node);
            attachDiMasterGradeButtonLed(node);
            attachShadowRecoveryButtonLed(node);
            syncWidgetVisibilities(node);
            ensureLedTicker();
        };

        const scheduleSync = () => {
            if (node.__babulSyncQueued) return;
            node.__babulSyncQueued = true;
            requestAnimationFrame(() => {
                node.__babulSyncQueued = false;
                applyUi();
            });
        };

        const origOnAdded = node.onAdded;
        node.onAdded = function (...args) {
            const res = origOnAdded?.apply(this, args);
            applyUi();
            scheduleSync();
            return res;
        };

        const origOnConnectionsChange = node.onConnectionsChange;
        node.onConnectionsChange = function (type, ...rest) {
            const res = origOnConnectionsChange?.call(this, type, ...rest);
            const inputType = globalThis.LiteGraph?.INPUT ?? 1;
            if (type === undefined || type === inputType) {
                scheduleSync();
            }
            return res;
        };

        const origOnConfigure = node.onConfigure;
        node.onConfigure = function (...args) {
            const res = origOnConfigure?.apply(this, args);
            applyUi();
            scheduleSync();
            return res;
        };

        const origOnRemoved = node.onRemoved;
        node.onRemoved = function (...args) {
            try {
                return origOnRemoved?.apply(this, args);
            } finally {
                ensureLedTicker();
            }
        };

        // V3 DynamicCombo mutates node.widgets and recomputes node size when mode changes;
        // re-syncing ensures conditional widgets stay collapsed when inactive.
        for (const comboName of COMBO_WIDGET_NAMES) {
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

        applyUi();
        scheduleSync();
    },
});
