document.addEventListener('DOMContentLoaded', () => {
    const FIELDS = ['sepal_length', 'sepal_width', 'petal_length', 'petal_width'];
    const DEFAULTS = { sepal_length: 5.9, sepal_width: 2.8, petal_length: 4.5, petal_width: 1.4 };

    const predictBtn = document.getElementById('predict-btn');
    const resetBtn = document.getElementById('reset-btn');
    const presetChips = document.querySelectorAll('.chip');

    const placeholderState = document.getElementById('placeholder-state');
    const activeResultState = document.getElementById('active-result-state');
    const emojiBadge = document.getElementById('emoji-badge');
    const speciesTag = document.getElementById('species-tag');
    const predictedLabel = document.getElementById('predicted-label');
    const speciesDesc = document.getElementById('species-desc');
    const confidenceVal = document.getElementById('confidence-val');
    const confidenceBarFill = document.getElementById('confidence-bar-fill');
    const breakdownList = document.getElementById('breakdown-list');

    const historyTbody = document.getElementById('history-tbody');
    const clearHistoryBtn = document.getElementById('clear-history-btn');

    let historyLog = [];

    // Sync each range slider with its paired numeric input
    FIELDS.forEach((field) => {
        const rangeInput = document.getElementById(field);
        const numInput = document.getElementById(`${field}_num`);

        rangeInput.addEventListener('input', () => {
            numInput.value = rangeInput.value;
        });

        numInput.addEventListener('input', () => {
            const val = parseFloat(numInput.value);
            if (!Number.isNaN(val)) {
                rangeInput.value = val;
            }
        });
    });

    function setFeatureValues(values) {
        FIELDS.forEach((field) => {
            document.getElementById(field).value = values[field];
            document.getElementById(`${field}_num`).value = values[field];
        });
    }

    function getFeatureValues() {
        const payload = {};
        FIELDS.forEach((field) => {
            payload[field] = parseFloat(document.getElementById(`${field}_num`).value);
        });
        return payload;
    }

    resetBtn.addEventListener('click', () => {
        setFeatureValues(DEFAULTS);
    });

    presetChips.forEach((chip) => {
        chip.addEventListener('click', () => {
            setFeatureValues({
                sepal_length: chip.getAttribute('data-sl'),
                sepal_width: chip.getAttribute('data-sw'),
                petal_length: chip.getAttribute('data-pl'),
                petal_width: chip.getAttribute('data-pw'),
            });
            classifySample();
        });
    });

    predictBtn.addEventListener('click', classifySample);

    async function classifySample() {
        const payload = getFeatureValues();
        predictBtn.disabled = true;
        predictBtn.querySelector('.btn-text-content').textContent = 'Classifying...';

        try {
            const response = await fetch('/predict', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });
            const data = await response.json();

            if (!response.ok) {
                alert(data.error || 'Classification failed.');
                return;
            }

            renderResults(data);
            addToHistory(data);
        } catch (err) {
            alert('Network error connecting to the Flask server.');
            console.error(err);
        } finally {
            predictBtn.disabled = false;
            predictBtn.querySelector('.btn-text-content').textContent = 'Classify Species';
        }
    }

    function renderResults(data) {
        placeholderState.classList.add('hidden');
        activeResultState.classList.remove('hidden');

        const meta = data.meta || {};
        const color = meta.color || '#10b981';

        emojiBadge.textContent = meta.emoji || '🌺';
        emojiBadge.style.borderColor = color;
        emojiBadge.style.boxShadow = `0 0 25px ${color}40`;

        speciesTag.textContent = meta.label || data.predicted_species;
        speciesTag.style.backgroundColor = `${color}25`;
        speciesTag.style.color = color;

        predictedLabel.textContent = data.predicted_species;
        predictedLabel.style.color = color;

        speciesDesc.textContent = meta.description || 'Predicted Iris species.';

        const confidence = data.confidence.toFixed(1);
        confidenceVal.textContent = `${confidence}%`;
        confidenceBarFill.style.width = `${confidence}%`;
        confidenceBarFill.style.background = `linear-gradient(90deg, ${color}, ${color}dd)`;

        renderBreakdown(data.breakdown);
    }

    function renderBreakdown(breakdown) {
        breakdownList.innerHTML = '';
        if (!breakdown || breakdown.length === 0) {
            breakdownList.innerHTML = '<div class="breakdown-placeholder">No breakdown available</div>';
            return;
        }

        breakdown.forEach((item) => {
            const percentage = item.percentage.toFixed(1);
            const itemMeta = item.meta || {};
            const itemColor = itemMeta.color || '#6b7280';
            const itemEmoji = itemMeta.emoji || '▪️';

            const div = document.createElement('div');
            div.className = 'breakdown-item';
            div.innerHTML = `
                <div class="breakdown-item-header">
                    <span class="breakdown-item-label">
                        <span>${itemEmoji}</span>
                        <strong>Iris ${item.species}</strong>
                    </span>
                    <span style="color: ${itemColor}; font-weight: 600;">${percentage}%</span>
                </div>
                <div class="breakdown-bar-track">
                    <div class="breakdown-bar-fill" style="width: ${percentage}%; background-color: ${itemColor};"></div>
                </div>
            `;
            breakdownList.appendChild(div);
        });
    }

    function addToHistory(data) {
        const timestamp = new Date().toLocaleTimeString([], {
            hour: '2-digit',
            minute: '2-digit',
            second: '2-digit',
        });
        const meta = data.meta || {};
        const inp = data.inputs;
        const summary = `${inp.sepal_length.toFixed(1)} / ${inp.sepal_width.toFixed(1)} / ${inp.petal_length.toFixed(1)} / ${inp.petal_width.toFixed(1)} cm`;

        historyLog.unshift({
            summary,
            species: data.predicted_species,
            confidence: data.confidence.toFixed(1),
            emoji: meta.emoji || '🌺',
            color: meta.color || '#10b981',
            time: timestamp,
        });

        renderHistoryTable();
    }

    function renderHistoryTable() {
        if (historyLog.length === 0) {
            historyTbody.innerHTML = `
                <tr class="empty-row">
                    <td colspan="4">No predictions yet. Classify a flower sample above!</td>
                </tr>
            `;
            return;
        }

        historyTbody.innerHTML = '';
        historyLog.slice(0, 10).forEach((item) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `
                <td>${item.summary}</td>
                <td>
                    <span class="badge-pill" style="background: ${item.color}20; color: ${item.color}; border: 1px solid ${item.color}40;">
                        <span>${item.emoji}</span>
                        <span>Iris ${item.species}</span>
                    </span>
                </td>
                <td><strong>${item.confidence}%</strong></td>
                <td style="color: var(--text-muted);">${item.time}</td>
            `;
            historyTbody.appendChild(tr);
        });
    }

    clearHistoryBtn.addEventListener('click', () => {
        historyLog = [];
        renderHistoryTable();
    });

    // Classify initial default sample on page load
    classifySample();
});

