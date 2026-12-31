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
            const res = await demoFetch('/api/dashboard');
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
                        <span class="badge badge-success">SIMULATED</span>
                    </td>
                </tr>
            `;
        });
        elHistoryBody.innerHTML = html;
    }

    // Browser demo: render original UI from the camera module and local ledger.
    const weightInput = document.getElementById('demo-weight');
    const elCustomerPoints = document.getElementById('res-customer-points');
    let lastDecision = null;
    let statusSignature = '';
    const validWeight = () => Number.isFinite(Number(weightInput.value)) && Number(weightInput.value) >= 1 && Number(weightInput.value) <= 5000;
    function updateModalDetection(decision) {
        lastDecision = decision;
        const info = window.demoVision?.status() || {camera:false,model:'idle'};
        const signature = JSON.stringify(info);
        if (signature !== statusSignature) { statusSignature = signature; fetchDashboardData(); }
        if (state.modalStage !== 'detection' || elIntakeModal.classList.contains('hidden')) return;
        const valid = decision && decision.is_valid && decision.primary_material && !!window.demoVision?.current();
        elLiveWeightVal.textContent = validWeight() ? Number(weightInput.value).toFixed(1)+' g (demo)' : 'Enter weight';
        elLiveWeightVal.className = 'prop-value text-muted';
        const statuses = {
            CAMERA_UNAVAILABLE:['CAMERA UNAVAILABLE','Allow camera access, select another camera, or upload an image.'],
            CAMERA_IDLE:['CAMERA IDLE','Start the webcam or upload an image.'],
            MODEL_LOADING:['MODEL LOADING','Preparing YOLO11s ONNX in the browser.'],
            MODEL_UNAVAILABLE:['MODEL UNAVAILABLE','Check the model and runtime download; retry or upload another image.'],
            MULTIPLE:['MULTIPLE CANDIDATES','Isolate one item before continuing.'],
            NO_DETECTION:['INVALID / UNKNOWN','No supported polymer above threshold.']
        };
        elLiveStatusPill.className = valid ? 'live-status-pill valid' : 'live-status-pill';
        elLiveStatusText.textContent = valid ? 'VALID: '+decision.primary_material : (statuses[decision?.camera_state]||statuses.CAMERA_IDLE)[0];
        elLivePolymerBadge.textContent = valid ? decision.primary_material : '--';
        elLivePolymerBadge.style.borderColor = valid ? '#10B981' : '#374151';
        elLivePolymerName.textContent = valid
            ? DemoStore.classes.find(c=>c.code===decision.primary_material).name
            : (statuses[decision?.camera_state]||statuses.CAMERA_IDLE)[1];
        elLiveConfidenceVal.textContent = valid ? (decision.primary_confidence*100).toFixed(1)+'%' : '0.0%';
        elConfidenceBarFill.style.width = valid ? (decision.primary_confidence*100)+'%' : '0%';
        elConfidenceBarFill.style.backgroundColor = valid ? '#10B981' : '#EF4444';
        btnProcessItem.disabled = state.isProcessing || !valid || !validWeight();
        elProcessActionHint.textContent = valid
            ? (validWeight()?'AI candidate identified. Confirm to simulate this deposit.':'Enter a demo weight of 1–5000 g.')
            : 'A single supported polymer candidate is required.';
        elProcessActionHint.style.color = valid ? '#34D399' : '#9CA3AF';
    }

    window.addEventListener('plasticsense-vision', e=>updateModalDetection(e.detail));
    weightInput.addEventListener('input',()=>updateModalDetection(lastDecision));
    document.getElementById('tare-scale-btn').addEventListener('click',()=>{
        weightInput.value='0';updateModalDetection(lastDecision);
    });
    function setModalStage(stage) {
        state.modalStage=stage;
        [stageDetection,stageProcessing,stageResult].forEach(el=>el.classList.add('hidden'));
        if(stage==='detection'){
            stageDetection.classList.remove('hidden');
            document.getElementById('modal-heading').textContent='Input Plastic Waste';
            btnProcessItem.disabled=true;
            updateModalDetection(null);
        } else if(stage==='processing'){
            stageProcessing.classList.remove('hidden');
            document.getElementById('modal-heading').textContent='Processing Demo Transaction…';
        } else {
            stageResult.classList.remove('hidden');
            document.getElementById('modal-heading').textContent='Processing Complete';
        }
    }
    async function executeItemProcessing(){
        if(state.isProcessing || !validWeight()) return;
        const grams=Number(weightInput.value);
        const detection=window.demoVision?.take();
        if(!detection){alert('The detection is no longer current. Scan one item again.');return;}
        state.isProcessing=true;btnProcessItem.disabled=true;
        setModalStage('processing');
        btnCloseModal.disabled=true;
        const steps=['step-1','step-2','step-3'].map(id=>document.getElementById(id));
        steps.forEach((el,i)=>el.className='step-item'+(i===0?' active':''));
        try{
            for(let i=0;i<steps.length;i++){
                await new Promise(r=>setTimeout(r,220));
                steps[i].className='step-item done';
                if(steps[i+1])steps[i+1].className='step-item active';
            }
            const result=DemoStore.record(detection,grams);
            elResPolymerName.textContent=result.polymer_code+' ('+result.polymer_name+')';
            elResConfidence.textContent=result.confidence_formatted;
            elResWeight.textContent=result.weight_formatted+' (demo)';
            elResCategoryBadge.textContent=result.category+' Recycling';
            elResCategoryBadge.className='badge '+(result.category==='Mechanical'?'badge-mechanical':'badge-chemical');
            elResBin.textContent=result.bin_id+' (virtual)';
            elResReward.textContent=result.reward_formatted+' (demo)';
            elCustomerPoints.textContent=result.customer_points.toFixed(2)+(result.credited?' credited':' potential · QR not linked');
            elResTxId.textContent=result.transaction_id;
            document.getElementById('result-status-text').textContent=result.credited
                ? 'Simulated deposit recorded and demo customer points credited.'
                : 'Simulated deposit recorded. Link a customer QR session before the next item to credit the wallet.';
            if(result.snapshot_base64){
                elResSnapshotImg.src='data:image/jpeg;base64,'+result.snapshot_base64;
                elResSnapshotImg.classList.remove('hidden');elResSnapshotPlaceholder.classList.add('hidden');
            }else{elResSnapshotImg.classList.add('hidden');elResSnapshotPlaceholder.classList.remove('hidden');}
            setModalStage('result');fetchDashboardData();
        }catch(e){
            alert('Demo intake failed: '+e.message);setModalStage('detection');
        }finally{
            state.isProcessing=false;btnCloseModal.disabled=false;
        }
    }
    function openIntake(){
        if(state.isProcessing)return;
        elIntakeModal.classList.remove('hidden');setModalStage('detection');window.demoVision?.startCamera();
    }
    function closeIntake(){
        if(state.isProcessing)return;
        elIntakeModal.classList.add('hidden');window.demoVision?.close();fetchDashboardData();
    }
    btnOpenIntakeModal.addEventListener('click',openIntake);
    btnCloseModal.addEventListener('click',closeIntake);
    btnProcessItem.addEventListener('click',executeItemProcessing);
    btnNextItem.addEventListener('click',()=>{setModalStage('detection');window.demoVision?.startCamera();});
    btnDoneIntake.addEventListener('click',closeIntake);
    btnRefreshDashboard.addEventListener('click',()=>{
        btnRefreshDashboard.style.transform='rotate(180deg)';
        setTimeout(()=>btnRefreshDashboard.style.transform='none',300);fetchDashboardData();
    });
    btnRefreshHistory.addEventListener('click',fetchDashboardData);
    btnSeedDemo.addEventListener('click',async()=>{
        if(confirm('Load synthetic demonstration records? These do not award customer points.')){
            await demoFetch('/api/storage/seed-demo',{method:'POST'});fetchDashboardData();
        }
    });
    btnClearData.addEventListener('click',async()=>{
        if(confirm('Clear all browser-local demo transactions, sessions and vouchers? The real project database will not be touched.')){
            await demoFetch('/api/storage/clear',{method:'POST'});fetchDashboardData();
        }
    });
    document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!elIntakeModal.classList.contains('hidden'))closeIntake();});
    window.addEventListener('storage',fetchDashboardData);
    fetchDashboardData();
});
