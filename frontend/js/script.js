/**
 * Predictive Maintenance Dashboard - Main Script
 * Features: CSV upload, RUL prediction, alerts, model info
 */


const API_BASE_URL = 'http://localhost:5000';

let selectedFile = null;
let uploadedData = [];

// Application state
const appState = {
    csvData: null,
    csvResults: [],
    serverOnline: false,
    isProcessing: false
};

// Required columns for CSV validation
const REQUIRED_COLUMNS = ['engine_id', 'cycle'];

// ========== INITIALIZATION ==========

document.addEventListener('DOMContentLoaded', function () {
    console.log('🚀 Initializing Dashboard...');

    // Initialize tabs
    initializeTabs();

    // Check server health
    checkServerHealth();

    // Setup file upload
    setupFileUpload();

    // Load model info
    loadModelInfo();

    // Refresh health check every 10 seconds
    setInterval(checkServerHealth, 10000);

    // Load system stats
    loadSystemStats();

    // Load alert config
    loadAlertConfig();

    console.log('✅ Dashboard initialized');
});


// ========== TAB NAVIGATION ==========

function initializeTabs() {
    const tabButtons = document.querySelectorAll('.tab-button');
    const tabContents = document.querySelectorAll('.tab-content');

    tabButtons.forEach(button => {
        button.addEventListener('click', function () {
            const tabName = this.getAttribute('data-tab');

            // Remove active class from all
            tabButtons.forEach(btn => btn.classList.remove('active'));
            tabContents.forEach(content => content.classList.remove('active'));

            // Add active class to current
            this.classList.add('active');
            document.getElementById(tabName).classList.add('active');

            // Tab-specific actions
            if (tabName === 'alerts') loadAlertHistory();
            if (tabName === 'settings') loadAlertConfig();
        });
    });
}

function switchTab(tabName, event) {
    // Hide all tabs
    document.querySelectorAll('.tab-content').forEach(tab => {
        tab.classList.remove('active');
    });

    // Deactivate all buttons
    document.querySelectorAll('.tab-button').forEach(btn => {
        btn.classList.remove('active');
    });

    // Show selected tab
    const tabContent = document.getElementById(tabName);
    if (tabContent) {
        tabContent.classList.add('active');
    }

    // Activate button
    if (event && event.target) {
        event.target.classList.add('active');
    }

    console.log(`📑 Switched to tab: ${tabName}`);
}

// ========== SERVER HEALTH CHECK ==========

async function checkServerHealth() {
    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 3000);

        const response = await fetch(`${API_BASE_URL}/health`, {
            method: 'GET',
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        if (response.ok) {
            appState.serverOnline = true;
            updateServerStatus(true, 'Online');
            console.log('✅ Server is online');
        } else {
            appState.serverOnline = false;
            updateServerStatus(false, 'Error');
            console.log('❌ Server returned error');
        }
    } catch (error) {
        appState.serverOnline = false;
        updateServerStatus(false, 'Offline');
        console.log('❌ Server is offline');
    }
}

// ========== FILE UPLOAD SETUP ==========

function setupFileUpload() {
    const uploadArea = document.getElementById('uploadArea');
    const csvFile = document.getElementById('csvFile');

    // File input change
    if (csvFile) {
        csvFile.addEventListener('change', handleCSVSelect);
    }

    if (uploadArea) {
        // Click to trigger file input
        uploadArea.addEventListener('click', () => {
            if (csvFile) csvFile.click();
        });

        // Drag over
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        // Drag leave
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        // Drop
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect(files[0]);
            }
        });
    }

    console.log('📁 File upload handlers initialized');
}

// ==================== SERVER STATUS CHECK ====================
async function checkServerStatus() {
    try {
        const controller = new AbortController();
        const timeoutId = setTimeout(() => controller.abort(), 3000);

        const response = await fetch(`${API_BASE_URL}/health`, {
            method: 'GET',
            signal: controller.signal
        });
        clearTimeout(timeoutId);

        if (response.ok) {
            appState.serverOnline = true;
            updateServerStatus(true, 'Online');
        } else {
            appState.serverOnline = false;
            updateServerStatus(false, 'Error');
        }
    } catch (error) {
        appState.serverOnline = false;
        updateServerStatus(false, 'Offline');
    }
}

function updateServerStatus(isOnline, text) {
    const statusDot = document.getElementById('server-status');
    const statusText = document.getElementById('server-text');

    if (!statusDot || !statusText) return;

    if (isOnline) {
        statusDot.className = 'status-dot status-ok';
        statusText.textContent = '✅ ' + text;
    } else {
        statusDot.className = 'status-dot status-error';
        statusText.textContent = '❌ ' + text;
    }
}

// ==================== CSV UPLOAD HANDLERS ====================
function setupCSVHandlers() {
    const uploadArea = document.getElementById('uploadArea');
    const csvFile = document.getElementById('csvFile');

    // File input change
    if (csvFile) {
        csvFile.addEventListener('change', handleCSVSelect);
    }

    if (uploadArea) {
        // Drag over
        uploadArea.addEventListener('dragover', (e) => {
            e.preventDefault();
            uploadArea.classList.add('dragover');
        });

        // Drag leave
        uploadArea.addEventListener('dragleave', () => {
            uploadArea.classList.remove('dragover');
        });

        // Drop
        uploadArea.addEventListener('drop', (e) => {
            e.preventDefault();
            uploadArea.classList.remove('dragover');
            const files = e.dataTransfer.files;
            if (files.length > 0) {
                handleFileSelect(files[0]);
            }
        });
    }
}

function handleCSVSelect(event) {
    const file = event.target.files[0];
    if (file) {
        handleFileSelect(file);
    }
}

function handleFileSelect(file) {
    // Validate file type
    if (!file.name.toLowerCase().endsWith('.csv')) {
        showError('Please select a CSV file (.csv)');
        return;
    }

    // Read file
    const reader = new FileReader();
    reader.onload = (e) => {
        try {
            const csvText = e.target.result;
            appState.csvData = csvText;

            // Parse to count rows
            const rows = csvText.trim().split('\n');
            const dataRows = rows.length - 1; // Subtract header

            // Update UI
            const fileNameEl = document.getElementById('fileName');
            const fileSizeEl = document.getElementById('fileSize');
            const fileRowsEl = document.getElementById('fileRows');
            const uploadAreaEl = document.getElementById('uploadArea');
            const fileInfoEl = document.getElementById('fileInfo');

            if (fileNameEl) fileNameEl.textContent = file.name;
            if (fileSizeEl) fileSizeEl.textContent = `Size: ${(file.size / 1024).toFixed(2)} KB`;
            if (fileRowsEl) fileRowsEl.textContent = `Rows: ${dataRows}`;
            if (uploadAreaEl) uploadAreaEl.classList.add('hidden');
            if (fileInfoEl) fileInfoEl.classList.remove('hidden');

            console.log(`✅ CSV loaded: ${file.name} (${dataRows} rows)`);
        } catch (error) {
            showError('Error reading file: ' + error.message);
        }
    };
    reader.onerror = () => {
        showError('Error reading file');
    };
    reader.readAsText(file);
}

// ==================== CSV PROCESSING ====================
async function processCSV() {
    if (!appState.csvData) {
        showError('No CSV file selected');
        return;
    }

    if (!appState.serverOnline) {
        showError('Server is offline. Please start the backend.');
        return;
    }

    if (appState.isProcessing) {
        showError('Processing already in progress');
        return;
    }

    try {
        appState.isProcessing = true;
        console.log('🔵 STEP 1: Starting processCSV');

        // Parse CSV
        const rows = parseCSV(appState.csvData);

        // Validate columns
        if (rows.length === 0) {
            showError('CSV file is empty');
            appState.isProcessing = false;
            return;
        }

        const firstRow = rows[0];
        const headers = Object.keys(firstRow);
        const missingColumns = REQUIRED_COLUMNS.filter(col => !headers.includes(col));

        if (missingColumns.length > 0) {
            showError(`Missing columns: ${missingColumns.join(', ')}`);
            appState.isProcessing = false;
            return;
        }

        // Reset results
        appState.csvResults = [];
        const tbodyEl = document.getElementById('csv-tbody');
        if (tbodyEl) tbodyEl.innerHTML = '';

        const resultsEl = document.getElementById('csv-results');
        if (resultsEl) resultsEl.classList.remove('hidden');

        // Show progress bar
        const progressEl = document.getElementById('uploadProgress');
        if (progressEl) progressEl.classList.remove('hidden');

        // Process each row
        let successful = 0;
        let failed = 0;

        for (let i = 0; i < rows.length; i++) {
            const row = rows[i];
            try {
                // Update progress
                updateProgress(i + 1, rows.length);

                // Make prediction
                const result = await makePrediction(row);
                result.rowIndex = i + 1;
                appState.csvResults.push(result);

                // Display result
                displayResultRow(result);
                successful++;
                console.log(`✅ Row ${i + 1}: Engine ${result.engine_id} → RUL ${result.predicted_rul.toFixed(1)}`);
            } catch (error) {
                failed++;
                const errorResult = {
                    rowIndex: i + 1,
                    engine_id: row.engine_id || '?',
                    cycle: row.cycle || '?',
                    predicted_rul: '-',
                    status: 'ERROR',
                    error: error.message
                };
                appState.csvResults.push(errorResult);
                displayResultRow(errorResult);
                console.error(`❌ Row ${i + 1}: ${error.message}`);
            }

            // Small delay between requests
            await delay(100);
        }

        // Update summary
        const totalEl = document.getElementById('csv-total');
        const successEl = document.getElementById('csv-success');
        const failedEl = document.getElementById('csv-failed');

        if (totalEl) totalEl.textContent = rows.length;
        if (successEl) successEl.textContent = successful;
        if (failedEl) failedEl.textContent = failed;

        // Hide progress bar
        if (progressEl) progressEl.classList.add('hidden');

        console.log(`\n✅ Processing complete: ${successful}/${rows.length} successful`);
        appState.isProcessing = false;

        // Refresh system stats after processing
        loadSystemStats();
    } catch (error) {
        showError('Error processing CSV: ' + error.message);
        appState.isProcessing = false;
    }
}

// ==================== CSV PARSING ====================
function parseCSV(csvText) {
    const lines = csvText.trim().split('\n');
    if (lines.length < 2) {
        return [];
    }

    // Parse header
    const headers = lines[0].split(',').map(h => h.trim().toLowerCase());

    // Parse data rows
    const rows = [];
    for (let i = 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue; // Skip empty lines

        const values = line.split(',').map(v => v.trim());
        const row = {};

        headers.forEach((header, index) => {
            let value = values[index];

            // Convert to appropriate type
            if (header === 'engine_id' || header === 'cycle') {
                value = parseInt(value) || 0;
            } else {
                value = parseFloat(value) || 0;
            }

            row[header] = value;
        });

        rows.push(row);
    }

    return rows;
}

// ==================== PREDICTIONS ====================
async function makePrediction(sensorData) {
    // Build features object with the 15 sensors + 2 settings that api_simple.py expects
    // Required sensors: 2, 3, 4, 6, 7, 8, 9, 11, 12, 13, 14, 15, 17, 20, 21
    const features = {
        sensor2: sensorData.sensor2 || sensorData.s2 || 0,
        sensor3: sensorData.sensor3 || sensorData.s3 || 0,
        sensor4: sensorData.sensor4 || sensorData.s4 || 0,
        sensor6: sensorData.sensor6 || sensorData.s6 || 0,
        sensor7: sensorData.sensor7 || sensorData.s7 || 0,
        sensor8: sensorData.sensor8 || sensorData.s8 || 0,
        sensor9: sensorData.sensor9 || sensorData.s9 || 0,
        sensor11: sensorData.sensor11 || sensorData.s11 || 0,
        sensor12: sensorData.sensor12 || sensorData.s12 || 0,
        sensor13: sensorData.sensor13 || sensorData.s13 || 0,
        sensor14: sensorData.sensor14 || sensorData.s14 || 0,
        sensor15: sensorData.sensor15 || sensorData.s15 || 0,
        sensor17: sensorData.sensor17 || sensorData.s17 || 0,
        sensor20: sensorData.sensor20 || sensorData.s20 || 0,
        sensor21: sensorData.sensor21 || sensorData.s21 || 0,
        setting1: sensorData.setting1 || 0,
        setting2: sensorData.setting2 || 0
    };

    // Payload with features as required by API
    const payload = {
        engine_id: sensorData.engine_id || sensorData.unit_number || 0,
        cycle: sensorData.cycle || 0,
        features: features
    };

    console.log('🔄 Sending prediction request to API...');

    try {
        const response = await fetch(`${API_BASE_URL}/api/predict/rul`, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Accept': 'application/json'
            },
            body: JSON.stringify(payload)
        });

        if (!response.ok) {
            const error = await response.text();
            console.error('API error response:', error);
            throw new Error(`API error: ${response.status} - ${error}`);
        }

        const result = await response.json();
        console.log('✅ Prediction received:', result);

        // Normalize the response field name (rul_prediction vs predicted_rul)
        if (result.rul_prediction !== undefined && result.predicted_rul === undefined) {
            result.predicted_rul = result.rul_prediction;
        }

        return result;
    } catch (error) {
        console.error('❌ Prediction error:', error);
        return {
            error: error.message || 'Connection failed',
            engine_id: payload.engine_id,
            cycle: payload.cycle,
            status: 'ERROR'
        };
    }
}

// ==================== RESULTS DISPLAY ====================
function displayResultRow(result) {
    const tbody = document.getElementById('csv-tbody');
    if (!tbody) return;

    const tr = document.createElement('tr');
    const status = result.status || 'UNKNOWN';
    const statusClass = status.toLowerCase().replace(/\s+/g, '-');
    const rulValue = result.predicted_rul === '-' ? '-' : result.predicted_rul.toFixed(1);
    const errorText = result.error ? `${result.error}` : '';

    tr.innerHTML = `
        <td>${result.rowIndex}</td>
        <td>${result.engine_id}</td>
        <td>${result.cycle}</td>
        <td><strong>${rulValue}</strong></td>
        <td><span class="status-badge status-${statusClass}">${status}</span></td>
        <td>${errorText}</td>
    `;

    tbody.appendChild(tr);
}

function updateProgress(current, total) {
    const progressFill = document.getElementById('progressFill');
    const progressCounter = document.getElementById('progressCounter');
    const progressText = document.getElementById('progressText');

    const percentage = Math.round((current / total) * 100);

    if (progressFill) {
        progressFill.style.width = percentage + '%';
    }
    if (progressText) {
        progressText.textContent = percentage + '%';
    }
    if (progressCounter) {
        progressCounter.textContent = `${current}/${total}`;
    }
}

function delay(ms) {
    return new Promise(resolve => setTimeout(resolve, ms));
}

// ==================== MODEL INFO ====================
async function loadModelInfo() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/info`);
        if (response.ok) {
            const info = await response.json();
            displayModelInfo(info);
        } else {
            document.getElementById('model-info-content').innerHTML = 'Failed to load model information';
        }
    } catch (error) {
        console.error('Error loading model info:', error);
        const infoEl = document.getElementById('model-info-content');
        if (infoEl) {
            infoEl.innerHTML = 'Failed to load model information';
        }
    }
}

function displayModelInfo(info) {
    const content = document.getElementById('model-info-content');
    if (!content) return;

    content.innerHTML = `
        <p><strong>Name:</strong> ${info.name || 'Predictive Maintenance API'}</p>
        <p><strong>Version:</strong> ${info.version || 'N/A'}</p>
        <p><strong>Model:</strong> ${info.models?.rul_model || 'Random Forest Regressor'}</p>
        <p><strong>Features Required:</strong> ${info.features_required || 17} (15 sensors + 2 settings)</p>
        <p><strong>Output Range:</strong> RUL in cycles (0-500)</p>
        <p><strong>Required Sensors:</strong> s2, s3, s4, s6, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21</p>
        <p><strong>Required Settings:</strong> setting1, setting2</p>
    `;
}

// ==================== UTILITIES ====================
function showError(message) {
    console.error('❌ Error:', message);
    alert(message);
}

function resetUpload() {
    // Reset state
    appState.csvData = null;
    appState.csvResults = [];

    // Reset file input
    const csvFile = document.getElementById('csvFile');
    if (csvFile) csvFile.value = '';

    // Show upload area, hide file info
    const uploadArea = document.getElementById('uploadArea');
    const fileInfo = document.getElementById('fileInfo');
    const resultsEl = document.getElementById('csv-results');
    const progressEl = document.getElementById('uploadProgress');

    if (uploadArea) uploadArea.classList.remove('hidden');
    if (fileInfo) fileInfo.classList.add('hidden');
    if (resultsEl) resultsEl.classList.add('hidden');
    if (progressEl) progressEl.classList.add('hidden');

    // Clear results table
    const tbody = document.getElementById('csv-tbody');
    if (tbody) tbody.innerHTML = '';

    console.log('🔄 Upload reset');
}

function exportResults() {
    if (appState.csvResults.length === 0) {
        showError('No results to export');
        return;
    }

    const csv = [
        ['Row', 'Engine ID', 'Cycle', 'Predicted RUL', 'Status', 'Error'].join(','),
        ...appState.csvResults.map(r =>
            [r.rowIndex, r.engine_id, r.cycle, r.predicted_rul, r.status || 'OK', r.error || ''].join(',')
        )
    ].join('\n');

    const blob = new Blob([csv], { type: 'text/csv' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `rul_predictions_${new Date().toISOString().split('T')[0]}.csv`;
    a.click();
    URL.revokeObjectURL(url);
}

// Alias for HTML compatibility
function downloadResults() {
    exportResults();
}

// ==================== SYSTEM STATS ====================
async function loadSystemStats() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/system/stats`);
        if (response.ok) {
            const stats = await response.json();
            document.getElementById('stat-total-engines').textContent = stats.total_engines || 0;
            document.getElementById('stat-healthy').textContent = stats.counts?.HEALTHY || 0;
            document.getElementById('stat-warning').textContent = stats.counts?.WARNING || 0;
            document.getElementById('stat-critical').textContent = stats.counts?.CRITICAL || 0;
        }
    } catch (error) {
        console.error('Error loading system stats:', error);
    }
}

// ==================== ALERT HISTORY ====================
async function loadAlertHistory() {
    const tbody = document.getElementById('alerts-tbody');
    if (!tbody) return;

    try {
        const response = await fetch(`${API_BASE_URL}/api/alerts/history`);
        if (response.ok) {
            const history = await response.json();

            if (history.length === 0) {
                tbody.innerHTML = '<tr><td colspan="4" style="text-align:center;">No alerts found</td></tr>';
                return;
            }

            tbody.innerHTML = history.map(alert => `
                <tr>
                    <td>${new Date(alert.timestamp).toLocaleString()}</td>
                    <td>${alert.engine_id}</td>
                    <td><span class="status-badge critical">${alert.rul.toFixed(1)}</span></td>
                    <td>${alert.sent_to || 'N/A'}</td>
                </tr>
            `).join('');
        }
    } catch (error) {
        console.error('Error loading alert history:', error);
        tbody.innerHTML = '<tr><td colspan="4" style="text-align:center; color:red;">Error loading history</td></tr>';
    }
}

// ==================== ALERT CONFIG ====================
async function loadAlertConfig() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/config/alerts`);
        if (response.ok) {
            const config = await response.json();

            // Fill form
            document.getElementById('email-enabled').checked = config.enabled;
            document.getElementById('smtp-server').value = config.smtp_server || '';
            document.getElementById('smtp-port').value = config.smtp_port || 587;
            document.getElementById('sender-email').value = config.sender_email || '';
            document.getElementById('recipient-email').value = config.recipient_email || '';
            // We don't fill password for security
        }
    } catch (error) {
        console.error('Error loading alert config:', error);
    }
}

async function saveAlertConfig() {
    const config = {
        enabled: document.getElementById('email-enabled').checked,
        smtp_server: document.getElementById('smtp-server').value,
        smtp_port: parseInt(document.getElementById('smtp-port').value),
        sender_email: document.getElementById('sender-email').value,
        sender_password: document.getElementById('sender-password').value,
        recipient_email: document.getElementById('recipient-email').value
    };

    try {
        const response = await fetch(`${API_BASE_URL}/api/config/alerts`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config)
        });

        if (response.ok) {
            showSuccess('Configuration saved successfully');
        } else {
            const err = await response.json();
            showError(err.error || 'Failed to save configuration');
        }
    } catch (error) {
        showError('Error saving configuration: ' + error.message);
    }
}

async function testEmail() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/test/email`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' }
        });

        const result = await response.json();
        if (response.ok) {
            alert('✅ ' + result.message);
        } else {
            alert('❌ ' + (result.error || 'Failed to send test email'));
        }
    } catch (error) {
        alert('❌ Error: ' + error.message);
    }
}

// Modal Helpers (Since they are used in HTML but maybe not fully implemented in script)
function showSuccess(message) {
    const modal = document.getElementById('successModal');
    const msg = document.getElementById('successMessage');
    if (modal && msg) {
        msg.textContent = message;
        modal.classList.remove('hidden');
    } else {
        alert('✅ ' + message);
    }
}

function closeSuccessModal() {
    document.getElementById('successModal').classList.add('hidden');
}

function closeErrorModal() {
    document.getElementById('errorModal').classList.add('hidden');
}