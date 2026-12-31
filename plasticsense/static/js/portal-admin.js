/**
 * PlasticSense — Customer Rewards machine QR.
 *
 * Creates/reuses a short-lived machine session, renders its QR locally (no
 * internet access at demo time) and shows a countdown. The QR only carries a
 * session code; customer identity and points never leave the server.
 */
document.addEventListener('DOMContentLoaded', () => {
    const qrContainer = document.getElementById('machine-qr');
    const codeEl = document.getElementById('machine-session-code');
    const statusEl = document.getElementById('machine-session-status');
    const timerEl = document.getElementById('machine-session-timer');
    const expiresEl = document.getElementById('machine-session-expires');
    const portalLink = document.getElementById('machine-portal-link');
    const btnCopyLink = document.getElementById('btn-copy-portal-link');
    const btnNewQr = document.getElementById('btn-new-machine-qr');
    const urlEl = document.getElementById('incentive-url');

    if (!qrContainer || !codeEl || !statusEl || !timerEl) return;

    let expiresAt = 0;
    let timerId = null;
    let linked = false;
    let portalUrl = '';

    function renderQr(url) {
        if (typeof qrcode !== 'function') {
            qrContainer.innerHTML = '';
            const link = document.createElement('a');
            link.href = url;
            link.textContent = 'Open portal link';
            link.style.fontSize = '12px';
            link.style.textAlign = 'center';
            link.style.wordBreak = 'break-all';
            qrContainer.appendChild(link);
            return;
        }
        const qr = qrcode(0, 'M');
        qr.addData(url);
        qr.make();
        qrContainer.innerHTML = qr.createSvgTag({ cellSize: 4, margin: 1, scalable: true });
        const svg = qrContainer.querySelector('svg');
        if (svg) {
            svg.setAttribute('width', '100%');
            svg.setAttribute('height', '100%');
            svg.setAttribute('role', 'img');
            svg.setAttribute('aria-label', 'Customer rewards machine QR code');
        }
    }

    function updateTimer() {
        if (!expiresAt) return;
        const seconds = Math.max(0, Math.floor(expiresAt - (Date.now() / 1000)));
        timerEl.textContent =
            String(Math.floor(seconds / 60)).padStart(2, '0') + ':' +
            String(seconds % 60).padStart(2, '0');
        if (expiresEl) {
            expiresEl.textContent = new Date(expiresAt * 1000)
                .toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
        }
        if (seconds <= 0) {
            statusEl.textContent = 'Expired';
            statusEl.className = 'badge badge-warning';
            if (timerId) {
                clearInterval(timerId);
                timerId = null;
            }
        }
    }

    function setStatus(session) {
        linked = session.status === 'claimed';
        if (session.status === 'claimed') {
            const who = session.customer_name ? session.customer_name : 'a customer';
            statusEl.textContent = 'Linked: ' + who;
            statusEl.className = 'badge badge-success';
        } else if (session.status === 'active') {
            statusEl.textContent = 'Waiting for customer';
            statusEl.className = 'badge badge-info';
        } else if (session.status === 'completed') {
            statusEl.textContent = 'Deposit credited';
            statusEl.className = 'badge badge-success';
        } else {
            statusEl.textContent = session.status || 'Unknown';
            statusEl.className = 'badge badge-warning';
        }
    }

    async function loadSession(forceNew) {
        btnNewQr.disabled = true;
        linked = false;
        statusEl.textContent = 'Loading';
        try {
            const response = await fetch(
                '/api/machine/session' + (forceNew ? '?new=true' : ''),
                { method: 'POST' }
            );
            if (!response.ok) throw new Error('HTTP ' + response.status);
            const session = await response.json();
            // The server rewrites loopback dashboard hosts to the laptop's LAN
            // address in claim_url; a phone cannot open localhost/127.0.0.1.
            const url = session.claim_url || (window.location.origin + session.claim_path);
            portalUrl = url;
            codeEl.textContent = session.code;
            setStatus(session);
            renderQr(url);
            if (portalLink) {
                portalLink.href = url;
                portalLink.classList.remove('disabled');
            }
            if (urlEl) urlEl.textContent = url;
            if (btnCopyLink) btnCopyLink.disabled = false;
            expiresAt = Number(session.expires_at) || 0;
            if (timerId) clearInterval(timerId);
            timerId = setInterval(updateTimer, 1000);
            updateTimer();
        } catch (err) {
            statusEl.textContent = 'QR unavailable';
            statusEl.className = 'badge badge-warning';
            qrContainer.innerHTML = '<span class="qr-placeholder">Start the server to load a QR</span>';
            portalUrl = '';
            if (portalLink) {
                portalLink.href = '#';
                portalLink.classList.add('disabled');
            }
            if (btnCopyLink) btnCopyLink.disabled = true;
            console.error('Machine QR session failed:', err);
        } finally {
            btnNewQr.disabled = linked;
            btnNewQr.title = linked
                ? 'Wait for the linked customer deposit before creating a new QR'
                : '';
        }
    }

    if (btnCopyLink) {
        btnCopyLink.addEventListener('click', async () => {
            if (!portalUrl) return;
            const label = btnCopyLink.textContent;
            try {
                await navigator.clipboard.writeText(portalUrl);
                btnCopyLink.textContent = 'Copied!';
                btnCopyLink.classList.add('btn-copy-feedback');
            } catch (err) {
                // Clipboard API needs a secure context; fall back to a prompt.
                window.prompt('Copy the portal link:', portalUrl);
            }
            setTimeout(() => {
                btnCopyLink.textContent = label;
                btnCopyLink.classList.remove('btn-copy-feedback');
            }, 1500);
        });
    }

    btnNewQr.addEventListener('click', () => loadSession(true));
    loadSession(false);
});
