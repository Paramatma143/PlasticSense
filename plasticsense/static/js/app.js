/**
 * PlasticSense — Stable Dashboard & Single-Item Waste Intake Logic
 * 
 * Eliminates all background re-render flickering, enforces a Single Source
 * of Truth from recorded transactions, and updates charts/history deterministically.
 */

document.addEventListener('DOMContentLoaded', () => {
    // --- Application State ---
    const state = {
        charts: {
            polymer: null,
            category: null,
            trend: null,
        },
        cachedData: null,
        isProcessing: false,
        modalStage: 'detection', // 'detection' | 'processing' | 'result'
        detectionPollTimer: null,
        // frame_id of the latest live-detection poll; sent with the intake
        // request so the backend processes exactly the frame the user saw.
        lastDetectionFrameId: null,
    };

    // DOM Elements - Metrics
    const elWeightToday = document.getElementById('val-today-weight');
    const elItemsToday = document.getElementById('val-today-items');
    const elRewardToday = document.getElementById('val-today-reward');
    const elMechToday = document.getElementById('val-today-mech');
    const elMechPct = document.getElementById('val-mech-pct');
    const elChemToday = document.getElementById('val-today-chem');
    const elChemPct = document.getElementById('val-chem-pct');

    // DOM Elements - Status
    const elBadgeCamera = document.getElementById('badge-camera');
    const elDetailCamera = document.getElementById('detail-camera');
    const elBadgeModel = document.getElementById('badge-model');
    const elDetailModel = document.getElementById('detail-model');
    const elBadgeLoadcell = document.getElementById('badge-loadcell');
    const elDetailLoadcell = document.getElementById('detail-loadcell');
    const elBadgeEsp32 = document.getElementById('badge-esp32');
    const elDetailEsp32 = document.getElementById('detail-esp32');

    // DOM Elements - Table & Controls
    const elHistoryBody = document.getElementById('history-table-body');
    const elLiveClock = document.getElementById('live-clock');
    const btnRefreshDashboard = document.getElementById('btn-refresh-dashboard');
    const btnRefreshHistory = document.getElementById('btn-refresh-history');
    const btnSeedDemo = document.getElementById('btn-seed-demo');
    const btnClearData = document.getElementById('btn-clear-data');

    // DOM Elements - Intake Modal
    const elIntakeModal = document.getElementById('intake-modal');
    const btnOpenIntakeModal = document.getElementById('btn-open-intake-modal');
    const btnCloseModal = document.getElementById('btn-close-modal');
    const stageDetection = document.getElementById('stage-detection');
    const stageProcessing = document.getElementById('stage-processing');
    const stageResult = document.getElementById('stage-result');

    // DOM Elements - Live Detection Panel in Modal
    const elLiveStatusPill = document.getElementById('live-status-pill');
    const elLiveStatusText = document.getElementById('live-status-text');
    const elLivePolymerBadge = document.getElementById('live-polymer-badge');
    const elLivePolymerName = document.getElementById('live-polymer-name');
    const elLiveConfidenceVal = document.getElementById('live-confidence-val');
    const elLiveWeightVal = document.getElementById('live-weight-val');
    const elConfidenceBarFill = document.getElementById('confidence-bar-fill');
    const btnProcessItem = document.getElementById('btn-process-item');
    const elProcessActionHint = document.getElementById('process-action-hint');
    const elSampleSelect = document.getElementById('sample-select');

    // DOM Elements - Result Screen
    const elResPolymerName = document.getElementById('res-polymer-name');
    const elResConfidence = document.getElementById('res-confidence');
    const elResWeight = document.getElementById('res-weight');
    const elResCategoryBadge = document.getElementById('res-category-badge');
    const elResBin = document.getElementById('res-bin');
    const elResReward = document.getElementById('res-reward');
    const elResTxId = document.getElementById('res-tx-id');
    const elResSnapshotImg = document.getElementById('res-snapshot-img');
    const elResSnapshotPlaceholder = document.getElementById('res-snapshot-placeholder');
    const btnNextItem = document.getElementById('btn-next-item');
    const btnDoneIntake = document.getElementById('btn-done-intake');

    // --- Live Clock ---
    function updateClock() {
        const now = new Date();
        elLiveClock.textContent = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
    }
    setInterval(updateClock, 1000);
    updateClock();

    // --- API Data Fetching (Executed only on events, never on continuous idle loop) ---
    async function fetchDashboardData() {
        try {
            const res = await fetch('/api/dashboard');
            if (!res.ok) throw new Error(`HTTP error ${res.status}`);
            const data = await res.json();
            state.cachedData = data;
            renderDashboard(data);
        } catch (err) {
            console.error('Failed to fetch dashboard data:', err);
        }
    }

    // --- Dashboard Rendering ---
    function renderDashboard(data) {
        // 1. Render Metric Summary Cards
        if (data.summary) {
            const s = data.summary;
            elWeightToday.innerHTML = `${s.total_weight_kg.toFixed(2)} <span class="metric-unit">kg</span>`;
            elItemsToday.textContent = `${s.total_items} item${s.total_items === 1 ? '' : 's'} processed today`;
            elRewardToday.textContent = s.total_reward_formatted || `₹${s.total_reward.toFixed(2)}`;
            elMechToday.innerHTML = `${s.mechanical_weight_kg.toFixed(2)} <span class="metric-unit">kg</span>`;
            elMechPct.textContent = `${s.mechanical_percentage}% of total (PET, HDPE, PP)`;
            elChemToday.innerHTML = `${s.chemical_weight_kg.toFixed(2)} <span class="metric-unit">kg</span>`;
            elChemPct.textContent = `${s.chemical_percentage}% of total (PVC, LDPE, PS)`;
        }

        // 2. Render Hardware Status Cards
        if (data.status) {
            const st = data.status;
            // Camera
            elBadgeCamera.className = `badge ${st.camera.connected ? 'badge-success' : 'badge-danger'}`;
            elBadgeCamera.textContent = st.camera.status;
            elDetailCamera.textContent = st.camera.details;

            // Model
            elBadgeModel.className = `badge ${st.yolo11s.ready ? 'badge-success' : 'badge-danger'}`;
            elBadgeModel.textContent = st.yolo11s.status;
            elDetailModel.textContent = st.yolo11s.details;

            // Load Cell (Strictly Not Connected / Mock)
            elBadgeLoadcell.className = `badge ${st.load_cell.connected ? 'badge-success' : 'badge-warning'}`;
            elBadgeLoadcell.textContent = st.load_cell.status;
            elDetailLoadcell.textContent = `${st.load_cell.details} (${st.load_cell.mode || 'Mock Active'})`;

            // ESP32 (Strictly Not Connected / Virtual)
            elBadgeEsp32.className = `badge ${st.esp32.connected ? 'badge-success' : 'badge-warning'}`;
            elBadgeEsp32.textContent = st.esp32.status;
            elDetailEsp32.textContent = `${st.esp32.details}`;
        }

        // 3. Render 3 Meaningful Charts
        if (data.charts) {
            renderPolymerChart(data.charts.polymer_distribution);
            renderCategoryChart(data.charts.category_distribution);
            renderTrendChart(data.charts.seven_day_trend);
        }

        // 4. Render Recent Processing History Table
        if (data.history) {
            renderHistoryTable(data.history);
        }
    }

    // --- Chart 1: Polymer Distribution ---
    function renderPolymerChart(distData) {
        if (!distData || typeof Chart === 'undefined') return;
        const ctx = document.getElementById('chart-polymer-dist').getContext('2d');

        const totalItems = distData.total_items || 0;
        const counts = totalItems > 0 ? distData.counts : [0, 0, 0, 0, 0, 0];

        const chartConfig = {
            type: 'doughnut',
            data: {
                labels: distData.labels,
                datasets: [{
                    data: counts,
                    backgroundColor: distData.colors,
                    borderColor: '#111827',
                    borderWidth: 2,
                    hoverOffset: 4,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false, // Disabled to eliminate redraw flickering
                cutout: '68%',
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        enabled: totalItems > 0,
                        callbacks: {
                            label: (ctx) => {
                                const idx = ctx.dataIndex;
                                const count = distData.counts[idx];
                                const weight = distData.weights_kg[idx];
                                return ` ${ctx.label}: ${count} items (${weight.toFixed(2)} kg)`;
                            }
                        }
                    }
                }
            }
        };

        if (state.charts.polymer) {
            state.charts.polymer.data.datasets[0].data = counts;
            state.charts.polymer.update('none'); // Update without animation
        } else {
            state.charts.polymer = new Chart(ctx, chartConfig);
        }

        // Update Legend items
        const legendContainer = document.getElementById('polymer-legend-container');
        legendContainer.innerHTML = '';
        distData.labels.forEach((label, idx) => {
            const count = distData.counts[idx];
            const weight = distData.weights_kg[idx];
            const item = document.createElement('div');
            item.className = 'legend-item';
            item.innerHTML = `
                <span class="legend-dot" style="background-color: ${distData.colors[idx]}"></span>
                <span><strong>${label}</strong>: ${count} (${weight.toFixed(1)}kg)</span>
            `;
            legendContainer.appendChild(item);
        });
    }

    // --- Chart 2: Mechanical vs Chemical Processing ---
    function renderCategoryChart(catData) {
        if (!catData || typeof Chart === 'undefined') return;
        const ctx = document.getElementById('chart-category-dist').getContext('2d');

        const totalKg = (catData.mechanical_kg + catData.chemical_kg) || 0;
        const weights = totalKg > 0 ? catData.weights_kg : [0, 0];

        const chartConfig = {
            type: 'doughnut',
            data: {
                labels: catData.labels,
                datasets: [{
                    data: weights,
                    backgroundColor: catData.colors,
                    borderColor: '#111827',
                    borderWidth: 2,
                    hoverOffset: 4,
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false, // Disabled to eliminate redraw flickering
                cutout: '68%',
                plugins: {
                    legend: { display: false },
                    tooltip: {
                        enabled: totalKg > 0,
                        callbacks: {
                            label: (ctx) => ` ${ctx.label}: ${ctx.raw.toFixed(2)} kg`
                        }
                    }
                }
            }
        };

        if (state.charts.category) {
            state.charts.category.data.datasets[0].data = weights;
            state.charts.category.update('none');
        } else {
            state.charts.category = new Chart(ctx, chartConfig);
        }

        const footer = document.getElementById('category-metrics-footer');
        const mechPct = totalKg > 0 ? ((catData.mechanical_kg / totalKg) * 100).toFixed(1) : '0.0';
        const chemPct = totalKg > 0 ? ((catData.chemical_kg / totalKg) * 100).toFixed(1) : '0.0';
        footer.innerHTML = `
            <span><strong style="color: #10B981">● Mechanical:</strong> ${catData.mechanical_kg.toFixed(2)} kg (${mechPct}%)</span>
            <span><strong style="color: #8B5CF6">● Chemical:</strong> ${catData.chemical_kg.toFixed(2)} kg (${chemPct}%)</span>
        `;
    }

    // --- Chart 3: Seven-Day Plastic Collection Trend ---
    function renderTrendChart(trendData) {
        if (!trendData || typeof Chart === 'undefined') return;
        const ctx = document.getElementById('chart-sevenday-trend').getContext('2d');

        const chartConfig = {
            type: 'line',
            data: {
                labels: trendData.labels,
                datasets: [
                    {
                        label: 'Total Collected (kg)',
                        data: trendData.total_weights_kg,
                        borderColor: '#10B981',
                        backgroundColor: 'rgba(16, 185, 129, 0.12)',
                        fill: true,
                        tension: 0.3,
                        borderWidth: 2.5,
                        pointBackgroundColor: '#10B981',
                        pointRadius: 3,
                    },
                    {
                        label: 'Mechanical (kg)',
                        data: trendData.mechanical_weights_kg,
                        borderColor: '#06B6D4',
                        backgroundColor: 'transparent',
                        borderDash: [4, 4],
                        borderWidth: 1.8,
                        pointRadius: 2.5,
                        tension: 0.3,
                    },
                    {
                        label: 'Chemical (kg)',
                        data: trendData.chemical_weights_kg,
                        borderColor: '#8B5CF6',
                        backgroundColor: 'transparent',
                        borderDash: [3, 3],
                        borderWidth: 1.8,
                        pointRadius: 2.5,
                        tension: 0.3,
                    }
                ]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                animation: false, // Disabled to eliminate redraw flickering
                interaction: { intersect: false, mode: 'index' },
                scales: {
                    y: {
                        beginAtZero: true,
                        grid: { color: '#1F2937' },
                        ticks: {
                            color: '#9CA3AF',
                            callback: (v) => `${v} kg`
                        }
                    },
                    x: {
                        grid: { color: '#1F2937' },
                        ticks: { color: '#9CA3AF' }
                    }
                },
                plugins: {
                    legend: {
                        position: 'top',
                        labels: { color: '#D1D5DB', boxWidth: 12, font: { size: 11 } }
                    }
                }
            }
        };

        if (state.charts.trend) {
            state.charts.trend.data.labels = trendData.labels;
            state.charts.trend.data.datasets[0].data = trendData.total_weights_kg;
            state.charts.trend.data.datasets[1].data = trendData.mechanical_weights_kg;
            state.charts.trend.data.datasets[2].data = trendData.chemical_weights_kg;
            state.charts.trend.update('none');
        } else {
            state.charts.trend = new Chart(ctx, chartConfig);
        }
    }

    // --- Render History Table ---
    function renderHistoryTable(items) {
        if (!items || items.length === 0) {
            elHistoryBody.innerHTML = `<tr><td colspan="7" class="text-center text-muted" style="padding: 24px;">No completed transactions recorded yet. Click "INPUT PLASTIC WASTE" to process your first item.</td></tr>`;
            return;
        }

        let html = '';
        items.forEach(item => {
            const timeDisplay = item.time_str || (item.datetime_str ? item.datetime_str.split(' ')[1] : '--');
            html += `
                <tr>
                    <td class="font-mono text-muted" title="${item.datetime_str || ''}">${timeDisplay}</td>
                    <td>
                        <span class="polymer-badge-tag" style="background-color: ${item.polymer_color}">
                            ${item.polymer_code}
                        </span>
                        <span style="font-size: 0.8rem; margin-left: 6px; color: #9CA3AF;">${item.polymer_name || ''}</span>
                    </td>
                    <td class="font-mono">${item.confidence_pct || '--'}</td>
                    <td class="font-mono"><strong>${item.weight_display || item.weight_grams + ' g'}</strong></td>
                    <td>
                        <span class="badge ${item.category_badge_class}">${item.category}</span>
                    </td>
                    <td class="font-mono highlight-green"><strong>${item.reward_formatted}</strong></td>
                    <td>
                        <span class="badge badge-success">COMPLETED</span>
                    </td>
                </tr>
            `;
        });
        elHistoryBody.innerHTML = html;
    }

    // --- Lightweight Live Optical Detection Polling (Active ONLY when modal is in detection stage) ---
    function startDetectionPolling() {
        stopDetectionPolling();
        state.detectionPollTimer = setInterval(async () => {
            if (elIntakeModal.classList.contains('hidden') || state.modalStage !== 'detection') {
                stopDetectionPolling();
                return;
            }
            try {
                const res = await fetch('/api/live-detection');
                if (!res.ok) return;
                const decision = await res.json();
                updateModalDetection(decision);
            } catch (e) {
                // Ignore transient network errors
            }
        }, 300);
    }

    function stopDetectionPolling() {
        if (state.detectionPollTimer) {
            clearInterval(state.detectionPollTimer);
            state.detectionPollTimer = null;
        }
    }

    function updateModalDetection(decision) {
        state.lastDetectionFrameId =
            (decision && typeof decision.frame_id === 'number') ? decision.frame_id : null;
        renderLiveWeight(decision && decision.weight);
        const isValid = decision && decision.is_valid && decision.primary_material;
        const cameraState = decision && decision.camera_state;

        if (cameraState === 'CAMERA_UNAVAILABLE') {
            elLiveStatusPill.className = 'live-status-pill';
            elLiveStatusText.textContent = 'CAMERA UNAVAILABLE';
            elLivePolymerBadge.textContent = '--';
            elLivePolymerBadge.style.borderColor = '#374151';
            elLivePolymerName.textContent = 'Live camera capture failed';
            elLiveConfidenceVal.textContent = '0.0%';
            elConfidenceBarFill.style.width = '0%';
            elConfidenceBarFill.style.backgroundColor = '#EF4444';
            btnProcessItem.disabled = true;
            elProcessActionHint.textContent = 'Check the USB webcam, then retry. No demo image is shown.';
            elProcessActionHint.style.color = '#F87171';
            return;
        }

        if (isValid) {
            const code = decision.primary_material;
            const confPct = (decision.primary_confidence * 100).toFixed(1);

            elLiveStatusPill.className = 'live-status-pill valid';
            elLiveStatusText.textContent = `VALID: ${code}`;
            elLivePolymerBadge.textContent = code;
            elLivePolymerBadge.style.borderColor = '#10B981';
            elLivePolymerName.textContent = getPolymerFullName(code);

            elLiveConfidenceVal.textContent = `${confPct}%`;
            elConfidenceBarFill.style.width = `${Math.min(100, decision.primary_confidence * 100)}%`;
            elConfidenceBarFill.style.backgroundColor = '#10B981';

            btnProcessItem.disabled = false;
            elProcessActionHint.textContent = `Valid ${code} detected. Click above to complete transaction.`;
            elProcessActionHint.style.color = '#34D399';
        } else {
            elLiveStatusPill.className = 'live-status-pill';
            elLiveStatusText.textContent = 'INVALID / UNKNOWN';
            elLivePolymerBadge.textContent = '--';
            elLivePolymerBadge.style.borderColor = '#374151';
            elLivePolymerName.textContent = 'No recognized polymer above threshold';

            elLiveConfidenceVal.textContent = '0.0%';
            elConfidenceBarFill.style.width = '0%';
            elConfidenceBarFill.style.backgroundColor = '#EF4444';

            btnProcessItem.disabled = true;
            elProcessActionHint.textContent = 'Position recognized plastic (PET, HDPE, PVC, LDPE, PP, PS) in view.';
            elProcessActionHint.style.color = '#9CA3AF';
        }
    }

    function getPolymerFullName(code) {
        const map = {
            'PET': 'Polyethylene Terephthalate',
            'HDPE': 'High-Density Polyethylene',
            'PVC': 'Polyvinyl Chloride',
            'LDPE': 'Low-Density Polyethylene',
            'PP': 'Polypropylene',
            'PS': 'Polystyrene',
        };
        return map[code] || 'Plastic Polymer';
    }

    // Live weight readout: real fresh measurement, explicit demo label, or
    // "Sensor unavailable". Never renders a mock/stale value as live data.
    function renderLiveWeight(weight) {
        if (!elLiveWeightVal) return;
        if (weight && weight.is_mock) {
            elLiveWeightVal.textContent = 'Demo weight';
            elLiveWeightVal.className = 'prop-value text-muted';
        } else if (weight && weight.available &&
                   typeof weight.weight_grams === 'number' && isFinite(weight.weight_grams)) {
            elLiveWeightVal.textContent = `Weight: ${weight.weight_grams.toFixed(1)} g`;
            elLiveWeightVal.className = 'prop-value highlight-green';
        } else {
            elLiveWeightVal.textContent = 'Sensor unavailable';
            elLiveWeightVal.className = 'prop-value text-muted';
        }
    }

    // --- Modal Workflow Stage Transitions ---
    function setModalStage(stage) {
        state.modalStage = stage;
        stageDetection.classList.add('hidden');
        stageProcessing.classList.add('hidden');
        stageResult.classList.add('hidden');

        if (stage === 'detection') {
            stageDetection.classList.remove('hidden');
            document.getElementById('modal-heading').textContent = 'Input Plastic Waste';
            startDetectionPolling();
        } else if (stage === 'processing') {
            stopDetectionPolling();
            stageProcessing.classList.remove('hidden');
            document.getElementById('modal-heading').textContent = 'Processing Transaction...';
        } else if (stage === 'result') {
            stopDetectionPolling();
            stageResult.classList.remove('hidden');
            document.getElementById('modal-heading').textContent = 'Processing Complete';
        }
    }

    // --- Process Item Execution ---
    async function executeItemProcessing() {
        if (state.isProcessing) return;
        state.isProcessing = true;
        btnProcessItem.disabled = true;
        setModalStage('processing');

        // Step animation sequence
        const step1 = document.getElementById('step-1');
        const step2 = document.getElementById('step-2');
        const step3 = document.getElementById('step-3');

        step1.className = 'step-item active';
        step2.className = 'step-item';
        step3.className = 'step-item';

        try {
            // Step 1 animation
            await new Promise(r => setTimeout(r, 400));
            step1.className = 'step-item done';
            step2.className = 'step-item active';

            // Step 2 animation
            await new Promise(r => setTimeout(r, 400));
            step2.className = 'step-item done';
            step3.className = 'step-item active';

            // Make real API call to process & save ONE persistent record.
            // frame_id pins the intake to the exact detection frame the user
            // confirmed in the live panel (backend validates freshness).
            const res = await fetch('/api/intake/process', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ frame_id: state.lastDetectionFrameId }),
            });

            let result = null;
            try {
                result = await res.json();
            } catch (parseErr) {
                console.error('Intake response was not valid JSON:', parseErr);
            }

            // Step 3 animation
            await new Promise(r => setTimeout(r, 300));
            step3.className = 'step-item done';
            console.log('INTAKE RESPONSE:', res.status, result);

            if (!res.ok) {
                const detail = (result && (result.detail || result.status_message))
                    || `HTTP ${res.status}`;
                console.error('Intake request failed:', res.status, detail, result);
                alert(`Intake failed: ${detail}`);
                setModalStage('detection');
                return;
            }

            if (result && result.success) {
                // Populate Result Screen
                elResPolymerName.textContent = `${result.polymer_code} (${result.polymer_name})`;
                elResConfidence.textContent = result.confidence_formatted;
                // Mock/demo weights are labeled so they can never read as hardware data.
                elResWeight.textContent = result.is_mock_weight
                    ? `${result.weight_formatted} (demo)`
                    : result.weight_formatted;

                elResCategoryBadge.textContent = `${result.category} Recycling`;
                elResCategoryBadge.className = `badge ${result.category === 'Mechanical' ? 'badge-mechanical' : 'badge-chemical'}`;

                elResBin.textContent = result.bin_id;
                elResReward.textContent = result.reward_formatted;
                elResTxId.textContent = result.transaction_id || '--';

                if (result.snapshot_base64) {
                    elResSnapshotImg.src = `data:image/jpeg;base64,${result.snapshot_base64}`;
                    elResSnapshotImg.classList.remove('hidden');
                    elResSnapshotPlaceholder.classList.add('hidden');
                } else {
                    elResSnapshotImg.classList.add('hidden');
                    elResSnapshotPlaceholder.classList.remove('hidden');
                }

                setModalStage('result');
                // Dashboard is read-only over the transaction ledger, so this
                // reflects the one newly saved record without creating another.
                fetchDashboardData();
            } else {
                const message = (result && result.status_message)
                    || 'Could not validate plastic item';
                console.warn('Intake Notice:', result);
                alert(`Intake Notice: ${message}`);
                setModalStage('detection');
            }
        } catch (err) {
            console.error('Error executing intake processing:', err);
            alert(`Failed to complete intake transaction: ${err.message || err}`);
            setModalStage('detection');
        } finally {
            state.isProcessing = false;
        }
    }

    // --- Populate Sample Test Images ---
    async function loadSampleImages() {
        try {
            const res = await fetch('/api/sample-images');
            if (!res.ok) return;
            const data = await res.json();
            if (data.images && data.images.length > 0) {
                elSampleSelect.innerHTML = '<option value="live">Live Video Camera (Source 0)</option>';
                data.images.forEach((img, idx) => {
                    const opt = document.createElement('option');
                    opt.value = img.name;
                    opt.textContent = `Sample ${idx + 1}: ${img.name.substring(0, 22)}...`;
                    elSampleSelect.appendChild(opt);
                });
            }
        } catch (err) {
            console.debug('Sample images load note:', err);
        }
    }

    // --- Event Listeners ---
    btnOpenIntakeModal.addEventListener('click', () => {
        elIntakeModal.classList.remove('hidden');
        setModalStage('detection');
    });

    btnCloseModal.addEventListener('click', () => {
        stopDetectionPolling();
        elIntakeModal.classList.add('hidden');
        fetchDashboardData();
    });

    btnProcessItem.addEventListener('click', executeItemProcessing);

    btnNextItem.addEventListener('click', () => {
        // Prepare for next single item
        setModalStage('detection');
    });

    btnDoneIntake.addEventListener('click', () => {
        stopDetectionPolling();
        elIntakeModal.classList.add('hidden');
        // Immediately refresh dashboard totals, charts, and history table with new record
        fetchDashboardData();
    });

    btnRefreshDashboard.addEventListener('click', () => {
        btnRefreshDashboard.style.transform = 'rotate(180deg)';
        setTimeout(() => btnRefreshDashboard.style.transform = 'none', 300);
        fetchDashboardData();
    });

    btnRefreshHistory.addEventListener('click', fetchDashboardData);

    // Data Management Buttons
    btnSeedDemo.addEventListener('click', async () => {
        if (confirm('Load baseline demonstration dataset?')) {
            await fetch('/api/storage/seed-demo', { method: 'POST' });
            fetchDashboardData();
        }
    });

    btnClearData.addEventListener('click', async () => {
        if (confirm('Clear all transaction records and reset dashboard to 0?')) {
            await fetch('/api/storage/clear', { method: 'POST' });
            fetchDashboardData();
        }
    });

    elSampleSelect.addEventListener('change', async (e) => {
        const val = e.target.value;
        if (val === 'live') {
            await fetch('/api/intake/toggle-camera?use_sample=false', { method: 'POST' });
        } else {
            await fetch('/api/intake/select-sample', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ image_name: val }),
            });
        }
    });

    // Close on escape key
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !elIntakeModal.classList.contains('hidden')) {
            stopDetectionPolling();
            elIntakeModal.classList.add('hidden');
            fetchDashboardData();
        }
    });

    // --- Initial Boot (Runs exactly once on page load) ---
    loadSampleImages();
    fetchDashboardData();
});


document.addEventListener("click", async function(event) {
    const btn = event.target.closest("#tare-scale-btn");
    if (!btn || btn.disabled) return;

    if (!confirm("Remove all items from the platform before taring. Continue?")) return;

    btn.disabled = true;
    btn.textContent = "Taring...";

    try {
        const response = await fetch("/api/weight/tare", {
            method: "POST"
        });

        const data = await response.json();

        if (!response.ok || data.status !== "tared") {
            throw new Error(data.detail || "Tare failed");
        }

        alert("Tare successful! Scale re-zeroed.");
    } catch (error) {
        alert("Tare error: " + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = "TARE / ZERO";
    }
});
