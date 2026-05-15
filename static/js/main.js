document.addEventListener('DOMContentLoaded', () => {
    const socket = new WebSocket(`ws://${window.location.host}/ws/analysis/`);
    
    const videoFeed = document.getElementById('video-feed');
    const toggleBtn = document.getElementById('toggle-detection');
    const statusText = document.getElementById('mobile-status-text');
    const statusDot = document.getElementById('status-dot');
    
    const predictedShot = document.getElementById('predicted-shot');
    const confidenceFill = document.getElementById('confidence-fill');
    const confPct = document.getElementById('conf-pct');
    const fpsCounter = document.getElementById('fps-counter');
    const logList = document.getElementById('log-list');

    let isDetecting = false;

    function addLog(msg, type = 'INFO') {
        const entry = document.createElement('div');
        entry.className = 'log-line';
        const now = new Date().toLocaleTimeString([], { hour12: false });
        entry.innerHTML = `<span class="log-timestamp">[${type} ${now}]</span> ${msg}`;
        logList.prepend(entry);
        
        // Keep logs manageable
        if (logList.children.length > 50) {
            logList.removeChild(logList.lastChild);
        }
    }

    socket.onopen = () => addLog('Neural link established.', 'INIT');
    socket.onclose = () => addLog('Neural link severed.', 'CRIT');

    socket.onmessage = (e) => {
        const data = JSON.parse(e.data);
        console.log('WS Message:', data); // Internal debug
        
        if (data.type === 'mobile_status') {

            if (data.connected) {
                statusText.innerText = 'MOBILE: ONLINE';
                statusText.style.color = '#22c55e';
                statusDot.classList.add('online');
                addLog('Mobile client connected.', 'SYNC');
            } else {
                statusText.innerText = 'MOBILE: OFFLINE';
                statusText.style.color = '#ef4444';
                statusDot.classList.remove('online');
                addLog('Mobile client disconnected.', 'WARN');
            }
        } else if (data.type === 'prediction_update') {
            predictedShot.innerText = data.shot;
            
            if (data.detected) {
                predictedShot.style.color = '#22c55e'; 
                const confidence = (data.confidence).toFixed(1);
                confPct.innerText = `${confidence}%`;
                confidenceFill.style.width = `${confidence}%`;
                confidenceFill.style.background = 'linear-gradient(90deg, #00d2ff, #22c55e)';
            } else {
                predictedShot.style.color = '#ef4444'; 
                confPct.innerText = `0.0%`;
                confidenceFill.style.width = '0%';
            }
        } else if (data.type === 'end_signal') {
            // Signal from mobile to end everything
            isDetecting = false;
            toggleBtn.innerText = 'Initialize Detection';
            toggleBtn.classList.remove('active');
            addLog('Analysis terminated by remote node.', 'SYNC');
            
            // Call API to ensure backend state is synced
            fetch('/api/toggle_detection/', { method: 'POST', body: JSON.stringify({force_off: true}) });
        } else if (data.type === 'fps_update') {

            fpsCounter.innerText = `FPS: ${data.fps}`;
        }
    };

    toggleBtn.addEventListener('click', async () => {
        const resp = await fetch('/api/toggle_detection', { method: 'POST' });
        const data = await resp.json();
        isDetecting = data.is_detecting;
        
        if (isDetecting) {
            toggleBtn.innerText = 'Terminate Engine';
            toggleBtn.classList.add('active');
            addLog('Detection engine active.', 'CORE');
        } else {
            toggleBtn.innerText = 'Initialize Detection';
            toggleBtn.classList.remove('active');
            addLog('Detection engine standby.', 'CORE');
        }
    });

    document.getElementById('end-session').addEventListener('click', () => {
        isDetecting = false;
        toggleBtn.innerText = 'Initialize Detection';
        toggleBtn.classList.remove('active');
        addLog('Global session terminated.', 'INIT');
        fetch('/api/toggle_detection', { method: 'POST', body: JSON.stringify({force_off: true}) });
        // Optionally send a message to mobile to stop if we had a 2-way group
    });

});

