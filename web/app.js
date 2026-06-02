// Crop Presets configurations with typical biophysical signatures and South African locations
const CROP_PRESETS = {
    maize: {
        ndvi: 0.7200,
        evi: 0.5500,
        savi: 0.4800,
        region: "Free State Plains",
        location: "Free State Plains (Maize/Soybeans) - Grain belt dryland pivots.",
        pinId: "map-pin-freestate"
    },
    wheat: {
        ndvi: 0.6800,
        evi: 0.4800,
        savi: 0.4500,
        region: "Vaalharts Irrigation Scheme",
        location: "Vaalharts Irrigation Scheme (Northern Cape) - Pivot irrigation.",
        pinId: "map-pin-vaalharts"
    },
    soybeans: {
        ndvi: 0.6500,
        evi: 0.5200,
        savi: 0.4300,
        region: "Free State Plains",
        location: "Free State Plains (Maize/Soybeans) - Summer crop rotation.",
        pinId: "map-pin-freestate"
    },
    vineyards: {
        ndvi: 0.4500,
        evi: 0.3200,
        savi: 0.3600,
        region: "Stellenbosch Valley",
        location: "Stellenbosch Valley (Western Cape) - Drip lines, significant soil back-scatter.",
        pinId: "map-pin-stellenbosch"
    },
    citrus: {
        ndvi: 0.5800,
        evi: 0.4200,
        savi: 0.4200,
        region: "Mpumalanga Valleys",
        location: "Mpumalanga Valleys (Citrus) - Permanent orchards, complex tree structure.",
        pinId: "map-pin-mpumalanga"
    }
};

document.addEventListener("DOMContentLoaded", () => {
    // UI Elements
    const sliderNdvi = document.getElementById("input-ndvi");
    const sliderEvi = document.getElementById("input-evi");
    const sliderSavi = document.getElementById("input-savi");
    
    const valNdvi = document.getElementById("val-ndvi");
    const valEvi = document.getElementById("val-evi");
    const valSavi = document.getElementById("val-savi");
    
    const ndwiPredictionEl = document.getElementById("ndwi-prediction");
    const stressBadge = document.getElementById("stress-badge");
    const analysisCard = document.getElementById("analysis-card");
    const analysisTitle = document.getElementById("analysis-title");
    const analysisText = document.getElementById("analysis-text");
    
    const gaugeNeedle = document.getElementById("gauge-needle");
    const gaugeFill = document.getElementById("gauge-fill");
    const regionDescription = document.getElementById("region-description");
    
    const presetButtons = document.querySelectorAll(".btn-preset");
    const mapPins = document.querySelectorAll(".map-pin");
    
    // Core Functions
    function updateUIValues() {
        valNdvi.textContent = parseFloat(sliderNdvi.value).toFixed(4);
        valEvi.textContent = parseFloat(sliderEvi.value).toFixed(4);
        valSavi.textContent = parseFloat(sliderSavi.value).toFixed(4);
    }
    
    function classifyWaterStress(ndwi) {
        let status = "";
        let colorClass = "";
        let desc = "";
        
        if (ndwi >= 0.35) {
            status = "Hydrated Canopy";
            colorClass = "hydrated";
            desc = "Optimal water security. Excellent leaf liquid water content. Transpirational cooling is fully active, stomata are open, and photosynthesis is running at peak capacity.";
        } else if (ndwi >= 0.15) {
            status = "Sufficient Moisture";
            colorClass = "sufficient";
            desc = "Stable canopy water content. Crops are in good biophysical health. Minor transpirational regulation is active but soil water levels are safe.";
        } else if (ndwi >= -0.05) {
            status = "Mild Water Stress";
            colorClass = "mild";
            desc = "Early water deficit detected. Stomatal pores are beginning to contract to prevent cellular moisture loss. Active monitoring or light irrigation is recommended.";
        } else if (ndwi >= -0.20) {
            status = "Moderate Water Stress";
            colorClass = "moderate";
            desc = "Active moisture stress. Significant stomatal closure, reduced cellular turgor, and early chlorosis (yellowing) risks. Immediate irrigation required to prevent yield loss.";
        } else {
            status = "Severe Water Stress";
            colorClass = "severe";
            desc = "Severe dehydration. Near-complete stomatal shutdown, leaf cell shrinkage in the spongy mesophyll, leading to extreme yellowing, leaf fall, and severe yield risk.";
        }
        
        return { status, colorClass, desc };
    }
    
    function runPrediction() {
        const ndvi = parseFloat(sliderNdvi.value);
        const evi = parseFloat(sliderEvi.value);
        const savi = parseFloat(sliderSavi.value);
        
        // 1. Calculate prediction using our client-side GBR model
        let ndwi = 0;
        try {
            ndwi = predictNDWI(ndvi, evi, savi);
        } catch (e) {
            // Fallback equation in case model ensemble fails to load
            ndwi = ndvi * 0.5 + evi * 0.3 + savi * 0.1 - 0.2;
            console.error("Ensemble model not found, using baseline fallback predictor.", e);
        }
        
        // Update display text
        ndwiPredictionEl.textContent = ndwi.toFixed(4);
        
        // 2. Animate Circular Gauge needle and fill
        // Map NDWI typical range [-0.3, 0.5] to gauge rotation [-90deg, 90deg]
        const minNdwi = -0.3;
        const maxNdwi = 0.5;
        let percentage = (ndwi - minNdwi) / (maxNdwi - minNdwi);
        percentage = Math.max(0, Math.min(1, percentage)); // clip between [0, 1]
        
        // Gauge needle rotation
        const angle = percentage * 180 - 90;
        gaugeNeedle.style.transform = `rotate(${angle}deg)`;
        
        // Semicircle stroke fill
        const circumference = 125.6; // 3.14159 * radius 40
        const strokeDashoffset = circumference * (1 - percentage);
        gaugeFill.style.strokeDashoffset = strokeDashoffset;
        
        // 3. Classify and style output badge
        const stressEval = classifyWaterStress(ndwi);
        stressBadge.textContent = stressEval.status;
        
        // Update stress badge colors dynamically
        stressBadge.className = "water-stress-badge"; // Reset classes
        
        // Custom HSL/Color variables dynamically injected
        if (stressEval.colorClass === "hydrated" || stressEval.colorClass === "sufficient") {
            stressBadge.style.background = "var(--color-green)";
            stressBadge.style.color = "#000000";
            stressBadge.style.boxShadow = "0 0 10px rgba(16, 185, 129, 0.3)";
            analysisCard.style.borderColor = "var(--color-green)";
            analysisCard.style.background = "rgba(16, 185, 129, 0.05)";
        } else if (stressEval.colorClass === "mild") {
            stressBadge.style.background = "var(--color-purple)";
            stressBadge.style.color = "#FFFFFF";
            stressBadge.style.boxShadow = "0 0 10px rgba(139, 92, 246, 0.3)";
            analysisCard.style.borderColor = "var(--color-purple)";
            analysisCard.style.background = "rgba(139, 92, 246, 0.05)";
        } else if (stressEval.colorClass === "moderate") {
            stressBadge.style.background = "#FF8A5B";
            stressBadge.style.color = "#000000";
            stressBadge.style.boxShadow = "0 0 10px rgba(255, 138, 91, 0.3)";
            analysisCard.style.borderColor = "#FF8A5B";
            analysisCard.style.background = "rgba(255, 138, 91, 0.05)";
        } else { // severe
            stressBadge.style.background = "var(--color-coral)";
            stressBadge.style.color = "#FFFFFF";
            stressBadge.style.boxShadow = "0 0 10px rgba(255, 111, 89, 0.3)";
            analysisCard.style.borderColor = "var(--color-coral)";
            analysisCard.style.background = "rgba(255, 111, 89, 0.05)";
        }
        
        analysisTitle.textContent = stressEval.status;
        analysisText.textContent = stressEval.desc;
    }
    
    function applyCropPreset(cropKey) {
        const config = CROP_PRESETS[cropKey];
        if (!config) return;
        
        // Update active preset button
        presetButtons.forEach(btn => {
            btn.classList.toggle("active", btn.getAttribute("data-crop") === cropKey);
        });
        
        // Animate slider values update
        sliderNdvi.value = config.ndvi;
        sliderEvi.value = config.evi;
        sliderSavi.value = config.savi;
        
        updateUIValues();
        runPrediction();
        
        // Highlight corresponding map pin
        mapPins.forEach(pin => {
            pin.classList.toggle("active", pin.id === config.pinId);
        });
        
        regionDescription.textContent = config.location;
    }
    
    // Sliders Event Listeners
    [sliderNdvi, sliderEvi, sliderSavi].forEach(slider => {
        slider.addEventListener("input", () => {
            updateUIValues();
            runPrediction();
            
            // De-activate all preset buttons if sliders are custom modified
            presetButtons.forEach(btn => btn.classList.remove("active"));
        });
    });
    
    // Preset Buttons Event Listeners
    presetButtons.forEach(btn => {
        btn.addEventListener("click", () => {
            const crop = btn.getAttribute("data-crop");
            applyCropPreset(crop);
        });
    });
    
    // Map Pins Event Listeners
    mapPins.forEach(pin => {
        pin.addEventListener("click", () => {
            const targetRegion = pin.getAttribute("data-region");
            // Find a crop matching this pin
            for (const [cropKey, config] of Object.entries(CROP_PRESETS)) {
                if (config.pinId === pin.id) {
                    applyCropPreset(cropKey);
                    break;
                }
            }
        });
    });
    
    // Initialize Dashboard
    applyCropPreset("maize");
});
