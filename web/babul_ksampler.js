import { app } from "../../scripts/app.js";

const TARGET_NODE_IDS = new Set([
    "BabulKSamplerMask",
    "BabulWhiteBalance",
    "BabulShadowClarity",
]);

function isTargetNode(node) {
    return TARGET_NODE_IDS.has(node?.comfyClass) || TARGET_NODE_IDS.has(node?.type);
}

function hasMaskLink(node) {
    if (!node?.inputs) return false;
    const maskInput = node.inputs.find((inp) => inp.name === "mask");
    return Boolean(maskInput && maskInput.link != null);
}

function syncInvertMaskVisibility(node) {
    if (!node?.graph || !isTargetNode(node) || !node.widgets) return;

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

app.registerExtension({
    name: "BABUL.KSampler.MaskUI",
    nodeCreated(node) {
        if (!isTargetNode(node)) return;

        const scheduleSync = () => requestAnimationFrame(() => syncInvertMaskVisibility(node));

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

        for (const comboName of ["babul_math", "custom_solver"]) {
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
