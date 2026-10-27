/**
 * LucidPaper Research Suite Frontend Logic
 * Supports:
 * 0. Landing Page / Suite Overview (Telemetry, Pillars, Guided Workflow, Instant Demos)
 * 1. Journal Discovery (Recommendation, Tier classification, Ambition modes)
 * 2. ICML Paper Evaluator (Multi-axis scorecard, canvas radar chart, critique, checklist, history, markdown export)
 * 3. Hybrid Keyword Cloud (YAKE + TF-IDF + Sentence-Transformers, interactive chips, metrics table)
 * 4. Offline Database & Smart Periodic Sync Management
 * 5. UX Enhancements (Live word counters, keyboard shortcuts Cmd+Enter, toast notifications, copy-to-clipboard)
 */

// ============================================
// STATE
// ============================================
const state = {
    domains: [],
    isReady: false,
    dbStatus: null,
    currentEvalReport: null,
    activeTab: 'tab-overview',
};

// ============================================
// DOM ELEMENTS
// ============================================
const elements = {
    // Overlay & Toasts
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingText: document.getElementById('loadingText'),
    toastContainer: document.getElementById('toastContainer'),

    // Top Status Bar
    dbStatusBadge: document.getElementById('dbStatusBadge'),
    dbStatusText: document.getElementById('dbStatusText'),
    openSettingsBtn: document.getElementById('openSettingsBtn'),

    // Tabs
    navTabs: document.querySelectorAll('.nav-tab'),
    tabPanes: document.querySelectorAll('.tab-pane'),

    // Tab 1: Recommender
    recommendForm: document.getElementById('recommendForm'),
    submitBtn: document.getElementById('submitBtn'),
    paperTitle: document.getElementById('paperTitle'),
    paperAbstract: document.getElementById('paperAbstract'),
    resultsSection: document.getElementById('resultsSection'),
    resultsCount: document.getElementById('resultsCount'),
    warningsContainer: document.getElementById('warningsContainer'),
    topicsContainer: document.getElementById('topicsContainer'),
    journalResults: document.getElementById('journalResults'),
    domainsFilter: document.getElementById('domainsFilter'),
    numResults: document.getElementById('numResults'),
    tierMin: document.getElementById('tierMin'),
    loadSample1Btn: document.getElementById('loadSample1Btn'),

    // Tab 2: Evaluator
    evalForm: document.getElementById('evalForm'),
    evalTitle: document.getElementById('evalTitle'),
    evalAbstract: document.getElementById('evalAbstract'),
    evalFullText: document.getElementById('evalFullText'),
    evalSubmitBtn: document.getElementById('evalSubmitBtn'),
    evalReportSection: document.getElementById('evalReportSection'),
    evalDecisionBanner: document.getElementById('evalDecisionBanner'),
    evalDecisionBadge: document.getElementById('evalDecisionBadge'),
    evalDecisionTitle: document.getElementById('evalDecisionTitle'),
    evalConfidenceText: document.getElementById('evalConfidenceText'),
    evalOverallScore: document.getElementById('evalOverallScore'),
    evalWordStats: document.getElementById('evalWordStats'),
    dimBarsContainer: document.getElementById('dimBarsContainer'),
    radarChartCanvas: document.getElementById('radarChart'),
    evalStrengthsList: document.getElementById('evalStrengthsList'),
    evalWeaknessesList: document.getElementById('evalWeaknessesList'),
    evalChecklistContainer: document.getElementById('evalChecklistContainer'),
    exportMarkdownBtn: document.getElementById('exportMarkdownBtn'),
    copyMarkdownBtn: document.getElementById('copyMarkdownBtn'),
    toggleHistoryBtn: document.getElementById('toggleHistoryBtn'),
    historyCount: document.getElementById('historyCount'),
    evalHistoryDrawer: document.getElementById('evalHistoryDrawer'),
    closeHistoryBtn: document.getElementById('closeHistoryBtn'),
    evalHistoryList: document.getElementById('evalHistoryList'),
    loadSample2Btn: document.getElementById('loadSample2Btn'),

    // Tab 3: Word Cloud
    wordcloudForm: document.getElementById('wordcloudForm'),
    cloudTitle: document.getElementById('cloudTitle'),
    cloudAbstract: document.getElementById('cloudAbstract'),
    cloudTopK: document.getElementById('cloudTopK'),
    cloudSubmitBtn: document.getElementById('cloudSubmitBtn'),
    wordcloudResults: document.getElementById('wordcloudResults'),
    wordCloudBox: document.getElementById('wordCloudBox'),
    keywordsTableBody: document.getElementById('keywordsTableBody'),
    copyKeywordsBtn: document.getElementById('copyKeywordsBtn'),

    // Tab 4: Federated Proofreader
    proofreadText: document.getElementById('proofreadText'),
    proofreadTextCounter: document.getElementById('proofreadTextCounter'),
    proofreadSampleBtn: document.getElementById('proofreadSampleBtn'),
    analyzeManuscriptBtn: document.getElementById('analyzeManuscriptBtn'),
    pdfFileInput: document.getElementById('pdfFileInput'),
    analyzePdfBtn: document.getElementById('analyzePdfBtn'),
    proofreadStatusBadge: document.getElementById('proofreadStatusBadge'),
    proofreadModelStatusText: document.getElementById('proofreadModelStatusText'),
    proofreadSummaryBox: document.getElementById('proofreadSummaryBox'),
    pdfDocMetadataBox: document.getElementById('pdfDocMetadataBox'),
    pdfDocTitle: document.getElementById('pdfDocTitle'),
    pdfDocDetails: document.getElementById('pdfDocDetails'),
    pdfDocWarnings: document.getElementById('pdfDocWarnings'),
    proofreadFilterSelect: document.getElementById('proofreadFilterSelect'),
    proofreadResultsContainer: document.getElementById('proofreadResultsContainer'),

    // Modal
    settingsModal: document.getElementById('settingsModal'),
    closeSettingsModalBtn: document.getElementById('closeSettingsModalBtn'),
    cancelSettingsBtn: document.getElementById('cancelSettingsBtn'),
    saveSettingsBtn: document.getElementById('saveSettingsBtn'),
    manualSyncBtn: document.getElementById('manualSyncBtn'),
    modalJournalCount: document.getElementById('modalJournalCount'),
    modalLastSync: document.getElementById('modalLastSync'),
    modalNextSync: document.getElementById('modalNextSync'),
    syncIntervalSelect: document.getElementById('syncIntervalSelect'),
    autoSyncCheck: document.getElementById('autoSyncCheck'),
};

// ============================================
// SAMPLE BENCHMARK PRESETS
// ============================================
const SAMPLES = {
    sample1: {
        title: "Integrated Journal Identification and Hardware-Accelerated Proofreading Suite",
        abstract: "Selecting an appropriate academic journal and ensuring high-quality manuscript writing are critical yet time-consuming steps in the research publication process. This project presents an integrated system that leverages Natural Language Processing (NLP) techniques to automate journal discovery and manuscript proofreading. The proposed approach analyzes a researcher's abstract to identify suitable journals by interfacing with the OpenAlex database, enabling efficient and data-driven journal recommendations. To enhance keyword extraction and topic representation, the system combines YAKE, TF-IDF, and Sentence-Transformer embeddings. A key innovation is the incorporation of a decentralized, privacy-preserving neural proofreading module that performs grammar correction, stylistic refinement, and contextual error detection without transferring sensitive manuscript data to central cloud servers."
    },
    sample2: {
        title: "Multi-Scale Attention U-Net for Automated Segmentation of Brain Lesions in High-Resolution MRI Scans",
        abstract: "Accurate delineation of brain lesions from multi-modal magnetic resonance imaging (MRI) is essential for neurological diagnosis, surgical planning, and treatment monitoring. However, manual annotation is labor-intensive and prone to inter-observer variability. In this work, we propose a multi-scale attention-gated 3D U-Net architecture designed to capture both fine morphological details and global context across disparate lesion volumes. The model integrates channel-spatial attention gates that suppress irrelevant background regions while emphasizing salient pathological tissue. Evaluated on the BraTS multi-institutional clinical benchmark, our network achieves an average Dice similarity coefficient of 0.892 for whole tumor segmentation and 0.841 for active tumor cores, significantly outperforming standard volumetric convolutional baselines with reduced computational overhead. Code and trained models are open-source and publicly available."
    },
    sample3: {
        title: "Lightweight Cryptographic Protocols and Deep Autoencoder Intrusion Detection for Industrial IoT Networks",
        abstract: "Industrial Internet of Things (IIoT) infrastructures increasingly face sophisticated distributed denial-of-service (DDoS) attacks and packet injection vulnerabilities. Traditional cryptographic primitives and signature-based intrusion detection systems incur excessive latency and computational overhead when deployed on resource-constrained embedded edge nodes. This paper introduces an integrated defensive framework coupling lightweight elliptic curve authenticated key exchange with a semi-supervised deep autoencoder for real-time traffic anomaly detection. By implementing bitwise polynomial operations and hardware-aware compression, our key exchange protocol achieves a 42% reduction in memory footprint compared to standard RSA-2048 implementations. On the TON_IoT testbed, the autoencoder detects abnormal sensor telemetry with a 98.7% F1-score while maintaining sub-millisecond per-packet inference latency."
    },
    sample4: {
        title: "Perovskite Solar Cells Enhanced by Two-Dimensional MXene Interlayers for High Power Conversion Efficiency and Moisture Stability",
        abstract: "Metal halide perovskite solar cells (PSCs) have demonstrated remarkable strides in power conversion efficiency (PCE), yet commercial viability remains hampered by charge-recombination losses at the interface and rapid moisture-induced degradation. Here, we demonstrate the incorporation of two-dimensional titanium carbide MXene (Ti3C2Tx) flakes as an energy-level aligning interlayer between the perovskite absorber and the hole transport layer. The high metallic conductivity and functionalized surface terminations of the MXene nanosheets passivate undercoordinated lead defects, suppress non-radiative recombination, and accelerate hole extraction kinetics. The engineered PSC device achieves a champion PCE of 23.4% with an open-circuit voltage of 1.18 V. Furthermore, unencapsulated devices retain 88% of their initial efficiency after 1200 hours of continuous operational stress under 85% relative humidity."
    }
};

// ============================================
// UI UTILITIES & TOAST SYSTEM
// ============================================
function showLoading(message = 'Processing...') {
    if (elements.loadingText) elements.loadingText.textContent = message;
    if (elements.loadingOverlay) elements.loadingOverlay.classList.remove('hidden');
}

function hideLoading() {
    if (elements.loadingOverlay) elements.loadingOverlay.classList.add('hidden');
}

function showToast(message, type = 'info', duration = 3500) {
    const container = document.getElementById('toastContainer');
    if (!container) return;

    const toast = document.createElement('div');
    toast.className = `toast toast--${type}`;
    toast.innerHTML = `
        <span>${message}</span>
        <button type="button" class="toast__close" aria-label="Close">&times;</button>
    `;

    toast.querySelector('.toast__close').addEventListener('click', () => {
        toast.remove();
    });

    container.appendChild(toast);

    setTimeout(() => {
        if (toast.parentElement) {
            toast.style.opacity = '0';
            toast.style.transform = 'translateY(12px) scale(0.96)';
            toast.style.transition = 'all 200ms ease';
            setTimeout(() => toast.remove(), 200);
        }
    }, duration);
}

async function safeFetchJson(res, defaultErrorMsg = 'Request failed') {
    const contentType = res.headers.get('content-type') || '';
    if (contentType.includes('application/json')) {
        let json = null;
        try {
            json = await res.json();
        } catch (_) {
            json = null;
        }
        if (json) {
            if (!res.ok) {
                throw new Error(json.error || json.message || `${defaultErrorMsg} (HTTP ${res.status})`);
            }
            return json;
        }
    }
    const text = await res.text().catch(() => '');
    if (!res.ok) {
        throw new Error(`${defaultErrorMsg} (HTTP ${res.status}: ${res.statusText || 'Server error'})`);
    }
    try {
        return JSON.parse(text);
    } catch (_) {
        throw new Error(`Unexpected non-JSON response from server (HTTP ${res.status})`);
    }
}

// ============================================
// LIVE WORD & CHARACTER COUNTERS
// ============================================
function countWords(str) {
    if (!str || !str.trim()) return 0;
    return str.trim().split(/\s+/).length;
}

function updateTextareaCounters() {
    const configs = [
        { input: elements.paperAbstract, counter: document.getElementById('paperAbstractCounter') },
        { input: elements.evalAbstract, counter: document.getElementById('evalAbstractCounter') },
        { input: elements.evalFullText, counter: document.getElementById('evalFullTextCounter') },
        { input: elements.cloudAbstract, counter: document.getElementById('cloudAbstractCounter') },
        { input: elements.proofreadText, counter: elements.proofreadTextCounter },
    ];

    configs.forEach(({ input, counter }) => {
        if (!input || !counter) return;
        const text = input.value || '';
        const words = countWords(text);
        const chars = text.length;
        counter.textContent = `${words} words | ${chars} characters`;
    });
}

function setupCounterListeners() {
    [elements.paperAbstract, elements.evalAbstract, elements.evalFullText, elements.cloudAbstract].forEach(el => {
        if (el) {
            el.addEventListener('input', updateTextareaCounters);
        }
    });
    updateTextareaCounters();
}

// ============================================
// TAB NAVIGATION & ROUTING
// ============================================
function switchTab(targetId, shouldScroll = true) {
    state.activeTab = targetId;

    elements.navTabs.forEach(t => {
        if (t.dataset.tab === targetId) {
            t.classList.add('nav-tab--active');
        } else {
            t.classList.remove('nav-tab--active');
        }
    });

    elements.tabPanes.forEach(p => {
        if (p.id === targetId) {
            p.classList.add('tab-pane--active');
        } else {
            p.classList.remove('tab-pane--active');
        }
    });

    if (shouldScroll) {
        window.scrollTo({ top: 0, behavior: 'smooth' });
    }
}

function syncInputsAcrossTabs(targetId) {
    const currentTitle = elements.paperTitle.value || elements.evalTitle.value || elements.cloudTitle.value;
    const currentAbstract = elements.paperAbstract.value || elements.evalAbstract.value || elements.cloudAbstract.value;

    if (targetId === 'tab-evaluator' && !elements.evalTitle.value && currentTitle) {
        elements.evalTitle.value = currentTitle;
        elements.evalAbstract.value = currentAbstract;
        updateTextareaCounters();
    } else if (targetId === 'tab-wordcloud' && !elements.cloudTitle.value && currentTitle) {
        elements.cloudTitle.value = currentTitle;
        elements.cloudAbstract.value = currentAbstract;
        updateTextareaCounters();
    } else if (targetId === 'tab-recommender' && !elements.paperTitle.value && currentTitle) {
        elements.paperTitle.value = currentTitle;
        elements.paperAbstract.value = currentAbstract;
        updateTextareaCounters();
    }
}

function setupTabs() {
    elements.navTabs.forEach(tab => {
        tab.addEventListener('click', () => {
            const targetId = tab.dataset.tab;
            switchTab(targetId, false);
            syncInputsAcrossTabs(targetId);
        });
    });

    // Delegated click listener for all data-switch-tab buttons
    document.addEventListener('click', (e) => {
        const switchBtn = e.target.closest('[data-switch-tab]');
        if (switchBtn) {
            const targetTab = switchBtn.getAttribute('data-switch-tab');
            switchTab(targetTab, true);
            syncInputsAcrossTabs(targetTab);
        }

        // Delegated click listener for benchmark cards
        const benchBtn = e.target.closest('[data-load-benchmark]');
        if (benchBtn) {
            const benchId = benchBtn.getAttribute('data-load-benchmark');
            const targetTab = benchBtn.getAttribute('data-target-tab') || 'tab-recommender';
            loadBenchmark(benchId, targetTab);
        }

        // Delegated copy button on journal cards
        const copyJournalBtn = e.target.closest('.copy-journal-btn');
        if (copyJournalBtn) {
            const title = decodeURIComponent(copyJournalBtn.getAttribute('data-title') || '');
            const issn = decodeURIComponent(copyJournalBtn.getAttribute('data-issn') || '');
            const publisher = decodeURIComponent(copyJournalBtn.getAttribute('data-publisher') || '');
            const textToCopy = `${title}\nPublisher: ${publisher}\nISSN: ${issn}`;

            navigator.clipboard.writeText(textToCopy).then(() => {
                showToast(`Copied journal info to clipboard: ${title.slice(0, 30)}...`, 'success');
            }).catch(() => {
                showToast('Failed to copy to clipboard', 'error');
            });
        }
    });
}

function loadBenchmark(benchId, targetTab) {
    const key = benchId.replace('-', '');
    const sample = SAMPLES[key] || SAMPLES['sample1'];

    if (targetTab === 'tab-recommender') {
        elements.paperTitle.value = sample.title;
        elements.paperAbstract.value = sample.abstract;
        updateTextareaCounters();
        switchTab('tab-recommender', true);
        showToast(`Loaded benchmark into Journal Discovery`, 'info');
    } else if (targetTab === 'tab-evaluator') {
        elements.evalTitle.value = sample.title;
        elements.evalAbstract.value = sample.abstract;
        updateTextareaCounters();
        switchTab('tab-evaluator', true);
        showToast(`Loaded benchmark into ICML Reviewer`, 'info');
    } else if (targetTab === 'tab-wordcloud') {
        elements.cloudTitle.value = sample.title;
        elements.cloudAbstract.value = sample.abstract;
        updateTextareaCounters();
        switchTab('tab-wordcloud', true);
        showToast(`Loaded benchmark into Keyword Cloud`, 'info');
    }
}

// ============================================
// KEYBOARD SHORTCUTS (Cmd/Ctrl + Enter)
// ============================================
function setupKeyboardShortcuts() {
    document.addEventListener('keydown', (e) => {
        if ((e.metaKey || e.ctrlKey) && e.key === 'Enter') {
            const activeEl = document.activeElement;
            if (activeEl && (activeEl.id === 'paperAbstract' || activeEl.id === 'paperTitle')) {
                e.preventDefault();
                elements.submitBtn.click();
            } else if (activeEl && (activeEl.id === 'evalAbstract' || activeEl.id === 'evalTitle' || activeEl.id === 'evalFullText')) {
                e.preventDefault();
                elements.evalSubmitBtn.click();
            } else if (activeEl && (activeEl.id === 'cloudAbstract' || activeEl.id === 'cloudTitle' || activeEl.id === 'cloudTopK')) {
                e.preventDefault();
                elements.cloudSubmitBtn.click();
            }
        }
    });
}

// ============================================
// DATABASE STATUS & SETTINGS MODAL
// ============================================
async function updateDatabaseStatus() {
    try {
        const response = await fetch('/api/database/status');
        const data = await response.json();
        state.dbStatus = data;

        // Render status bar badge
        if (data.is_valid && data.journal_count > 0) {
            const daysAgo = data.days_since_sync !== null ? `${data.days_since_sync}d ago` : 'recently';
            const nextSync = typeof data.days_until_sync === 'number' ? `Next check in ${data.days_until_sync}d` : data.days_until_sync;
            elements.dbStatusBadge.innerHTML = `
                <span class="status-dot status-dot--active"></span>
                <span>Offline Database Ready (${data.journal_count.toLocaleString()} journals cached | Synced: ${daysAgo} | ${nextSync})</span>
            `;
        } else if (data.syncing) {
            elements.dbStatusBadge.innerHTML = `
                <span class="status-dot status-dot--warning"></span>
                <span>Synchronizing OpenAlex Database...</span>
            `;
        } else {
            elements.dbStatusBadge.innerHTML = `
                <span class="status-dot status-dot--warning"></span>
                <span>Database Needs Initial Sync</span>
            `;
        }

        // Modal fields
        if (elements.modalJournalCount) elements.modalJournalCount.textContent = data.journal_count ? data.journal_count.toLocaleString() : '0';
        if (elements.modalLastSync) elements.modalLastSync.textContent = data.last_synced_at ? new Date(data.last_synced_at).toLocaleString() : 'Never';
        if (elements.modalNextSync) {
            elements.modalNextSync.textContent = typeof data.days_until_sync === 'number'
                ? `In ~${data.days_until_sync} days`
                : (data.days_until_sync || 'Never');
        }
    } catch (err) {
        console.error('Failed to update DB status:', err);
    }
}

function setupSettingsModal() {
    elements.openSettingsBtn.addEventListener('click', async () => {
        elements.settingsModal.classList.remove('hidden');
        try {
            const res = await fetch('/api/database/settings');
            const data = await res.json();
            elements.syncIntervalSelect.value = data.sync_interval_days;
            elements.autoSyncCheck.checked = data.auto_sync_enabled;
        } catch (e) {
            console.error('Error fetching settings:', e);
        }
    });

    elements.closeSettingsModalBtn.addEventListener('click', () => {
        elements.settingsModal.classList.add('hidden');
    });

    elements.cancelSettingsBtn.addEventListener('click', () => {
        elements.settingsModal.classList.add('hidden');
    });

    elements.saveSettingsBtn.addEventListener('click', async () => {
        const interval = parseInt(elements.syncIntervalSelect.value, 10);
        const autoSync = elements.autoSyncCheck.checked;

        try {
            const res = await fetch('/api/database/settings', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    sync_interval_days: interval,
                    auto_sync_enabled: autoSync,
                }),
            });
            if (res.ok) {
                elements.settingsModal.classList.add('hidden');
                updateDatabaseStatus();
                showToast('Database settings saved successfully!', 'success');
            } else {
                showToast('Failed to save settings', 'error');
            }
        } catch (e) {
            showToast('Error saving settings: ' + e.message, 'error');
        }
    });

    elements.manualSyncBtn.addEventListener('click', async () => {
        if (!confirm('This will fetch the latest journals from OpenAlex and re-index the FAISS vector space. Continue?')) {
            return;
        }
        elements.manualSyncBtn.disabled = true;
        elements.manualSyncBtn.textContent = 'Sync in Progress...';
        showToast('OpenAlex sync initiated in background...', 'info');

        try {
            const res = await fetch('/api/database/sync', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ force: true }),
            });
            const data = await res.json();
            showToast(data.message || 'Sync initiated!', 'success');
            setTimeout(updateDatabaseStatus, 2000);
        } catch (e) {
            showToast('Sync trigger failed: ' + e.message, 'error');
        } finally {
            elements.manualSyncBtn.disabled = false;
            elements.manualSyncBtn.textContent = 'Sync With OpenAlex Now (Re-Index Database)';
        }
    });
}

// ============================================
// TAB 1: RECOMMENDER LOGIC
// ============================================
function populateDomains(domains) {
    if (!elements.domainsFilter) return;
    const current = elements.domainsFilter.value;
    elements.domainsFilter.innerHTML = '<option value="">All Domains</option>';
    domains.forEach(d => {
        const opt = document.createElement('option');
        opt.value = d;
        opt.textContent = d;
        elements.domainsFilter.appendChild(opt);
    });
    elements.domainsFilter.value = current;
}

function getSelectedFilters() {
    const ambitionInput = document.querySelector('input[name="ambition"]:checked');
    const ambition = ambitionInput ? ambitionInput.value : 'balanced';

    const domain = elements.domainsFilter.value;
    const tierMin = elements.tierMin.value;
    const nResults = parseInt(elements.numResults.value, 10) || 5;

    const pubTypeBoxes = document.querySelectorAll('#pubTypeFilters input[type="checkbox"]:checked');
    const pubTypes = Array.from(pubTypeBoxes).map(b => b.value);

    return {
        ambition_mode: ambition,
        domain: domain || undefined,
        tier_min: tierMin || undefined,
        publication_types: pubTypes.length > 0 ? pubTypes : undefined,
        n_results: nResults,
    };
}

function renderWarnings(warnings) {
    if (!warnings || warnings.length === 0) {
        elements.warningsContainer.classList.add('hidden');
        elements.warningsContainer.innerHTML = '';
        return;
    }
    elements.warningsContainer.innerHTML = warnings.map(w => `
        <div class="warning-item">
            <span>${w}</span>
        </div>
    `).join('');
    elements.warningsContainer.classList.remove('hidden');
}

function renderTopics(topics) {
    if (!topics || topics.length === 0) {
        elements.topicsContainer.innerHTML = '';
        return;
    }
    elements.topicsContainer.innerHTML = topics.map(t => `
        <span class="topic-tag">${t}</span>
    `).join('');
}

function renderJournalCard(journal, index) {
    const fitClass = journal.strategic_fit ? `fit-badge--${journal.strategic_fit.toLowerCase()}` : 'fit-badge--target';
    const fitBadgeHtml = journal.strategic_fit
        ? `<span class="fit-badge ${fitClass}" title="Strategic fit category: ${journal.strategic_fit}">${journal.strategic_fit}</span>`
        : '';

    const tierClass = journal.tier ? `tier-badge--${journal.tier.toLowerCase()}` : '';
    const tierBadgeHtml = journal.tier
        ? `<span class="tier-badge ${tierClass}">${journal.tier}</span>`
        : '';

    const indexingHtml = (journal.indexing && journal.indexing.length > 0)
        ? journal.indexing.map(idx => `<span class="pub-type-badge">${idx}</span>`).join(' ')
        : '<span class="pub-type-badge">General</span>';

    const domainsHtml = (journal.domains && journal.domains.length > 0)
        ? journal.domains.slice(0, 3).map(d => `<span class="domain-tag">${d}</span>`).join('')
        : '';

    const typeBadgeHtml = journal.publication_type && journal.publication_type !== 'Journal'
        ? `<span class="pub-type-badge">${journal.publication_type}</span>`
        : '';

    const simScore = typeof journal.similarity_score === 'number'
        ? (journal.similarity_score * 100).toFixed(1)
        : ((journal.score || 0) * 100).toFixed(1);

    const weightedScore = typeof journal.weighted_score === 'number'
        ? (journal.weighted_score * 100).toFixed(1)
        : null;

    return `
        <article class="journal-card" style="animation-delay: ${index * 80}ms">
            <div class="journal-card__header">
                <div>
                    <h3 class="journal-card__title">
                        ${journal.title}
                        ${journal.abbr ? `<span class="journal-card__abbr">(${journal.abbr})</span>` : ''}
                    </h3>
                    <p class="text-muted" style="font-size: 0.85rem; margin-top: 2px;">${journal.publisher || 'N/A'}</p>
                </div>
                <div class="journal-card__score">
                    <span class="score-badge">${simScore}% match</span>
                    ${weightedScore ? `<span class="score-label">Weighted: ${weightedScore}%</span>` : ''}
                </div>
            </div>

            <div class="journal-card__badges">
                ${fitBadgeHtml}
                ${tierBadgeHtml}
                ${typeBadgeHtml}
            </div>

            <div class="journal-card__meta">
                <div class="meta-item">
                    <span class="meta-item__label">ISSN</span>
                    <span class="meta-item__value">${journal.issn || 'N/A'}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-item__label">Tier Rating</span>
                    <span class="meta-item__value ${journal.tier === 'Q1' ? 'meta-item__value--success' : ''}">${journal.tier_label || journal.tier || 'Standard'}</span>
                </div>
            </div>

            <div class="mt-xs mb-sm">
                <small class="text-muted" style="font-size: 0.72rem; text-transform: uppercase; font-weight: 700; letter-spacing: 0.04em;">Indexing Databases:</small>
                <div class="mt-xs">${indexingHtml}</div>
            </div>

            <div class="journal-card__domains">${domainsHtml}</div>

            <div class="journal-card__footer">
                <a href="${journal.url || '#'}" target="_blank" rel="noopener noreferrer" style="font-size: 0.85rem; font-weight: 600;">
                    Official Venue / OpenAlex Page →
                </a>
                <button type="button" class="btn btn--subtle btn--sm copy-journal-btn" 
                    data-title="${encodeURIComponent(journal.title)}"
                    data-publisher="${encodeURIComponent(journal.publisher || '')}"
                    data-issn="${encodeURIComponent(journal.issn || '')}">
                    Copy Citation
                </button>
            </div>
        </article>
    `;
}

function setupRecommender() {
    elements.loadSample1Btn.addEventListener('click', () => {
        elements.paperTitle.value = SAMPLES.sample1.title;
        elements.paperAbstract.value = SAMPLES.sample1.abstract;
        updateTextareaCounters();
        showToast('Loaded sample manuscript: Integrated Journal Identification', 'info');
    });

    elements.recommendForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const title = elements.paperTitle.value.trim();
        const abstract = elements.paperAbstract.value.trim();
        if (!title || !abstract) return;

        showLoading('Matching journals against local vector index...');
        elements.submitBtn.disabled = true;

        try {
            const filters = getSelectedFilters();
            const payload = { title, abstract, ...filters };

            const res = await fetch('/api/recommend', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload),
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.error || 'Recommendation request failed');
            }

            const data = await res.json();
            renderWarnings(data.warnings || []);
            renderTopics(data.topics || []);

            elements.resultsCount.textContent = `Found ${data.total_found || 0} venues`;
            if (data.recommendations && data.recommendations.length > 0) {
                elements.journalResults.innerHTML = data.recommendations.map((j, idx) => renderJournalCard(j, idx)).join('');
            } else {
                elements.journalResults.innerHTML = `
                    <div class="empty-state">
                        <p>No matching journals found for the specified filters.</p>
                        <p class="text-muted mt-sm">Try broadening your tier or domain constraints.</p>
                    </div>
                `;
            }

            elements.resultsSection.classList.remove('hidden');
            elements.resultsSection.scrollIntoView({ behavior: 'smooth' });
            showToast(`Found ${data.total_found || 0} matching venues!`, 'success');
        } catch (err) {
            showToast('Recommendation failed: ' + err.message, 'error');
        } finally {
            elements.submitBtn.disabled = false;
            hideLoading();
        }
    });
}

// ============================================
// TAB 2: ICML EVALUATOR LOGIC
// ============================================
function drawRadarChart(radarData) {
    const canvas = elements.radarChartCanvas;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const centerX = width / 2;
    const centerY = height / 2;
    const radius = Math.min(centerX, centerY) - 40;
    const totalAxes = radarData.length;
    const angleStep = (Math.PI * 2) / totalAxes;

    ctx.clearRect(0, 0, width, height);

    // 1. Draw concentric background polygon rings
    const levels = 5;
    ctx.strokeStyle = 'rgba(41, 58, 79, 0.15)';
    ctx.lineWidth = 1;
    for (let l = 1; l <= levels; l++) {
        const r = (radius / levels) * l;
        ctx.beginPath();
        for (let i = 0; i < totalAxes; i++) {
            const angle = i * angleStep - Math.PI / 2;
            const x = centerX + r * Math.cos(angle);
            const y = centerY + r * Math.sin(angle);
            if (i === 0) ctx.moveTo(x, y);
            else ctx.lineTo(x, y);
        }
        ctx.closePath();
        ctx.stroke();
    }

    // 2. Draw axis spokes and labels
    ctx.fillStyle = 'rgba(41, 58, 79, 0.75)';
    ctx.font = '600 11px Inter, sans-serif';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';

    for (let i = 0; i < totalAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const x = centerX + radius * Math.cos(angle);
        const y = centerY + radius * Math.sin(angle);

        ctx.beginPath();
        ctx.moveTo(centerX, centerY);
        ctx.lineTo(x, y);
        ctx.strokeStyle = 'rgba(41, 58, 79, 0.12)';
        ctx.stroke();

        // Label offset
        const labelX = centerX + (radius + 20) * Math.cos(angle);
        const labelY = centerY + (radius + 20) * Math.sin(angle);
        ctx.fillText(radarData[i].axis, labelX, labelY);
    }

    // 3. Draw radar data polygon
    ctx.beginPath();
    for (let i = 0; i < totalAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const normalized = Math.max(0, Math.min(1, radarData[i].score / radarData[i].full_mark));
        const r = radius * normalized;
        const x = centerX + r * Math.cos(angle);
        const y = centerY + r * Math.sin(angle);
        if (i === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(244, 162, 97, 0.45)';
    ctx.fill();
    ctx.strokeStyle = '#f4a261';
    ctx.lineWidth = 2.5;
    ctx.stroke();

    // 4. Draw data point nodes
    for (let i = 0; i < totalAxes; i++) {
        const angle = i * angleStep - Math.PI / 2;
        const normalized = Math.max(0, Math.min(1, radarData[i].score / radarData[i].full_mark));
        const r = radius * normalized;
        const x = centerX + r * Math.cos(angle);
        const y = centerY + r * Math.sin(angle);

        ctx.beginPath();
        ctx.arc(x, y, 4, 0, Math.PI * 2);
        ctx.fillStyle = '#293a4f';
        ctx.fill();
        ctx.strokeStyle = '#ffffff';
        ctx.lineWidth = 1.5;
        ctx.stroke();
    }
}

function renderEvaluationReport(report) {
    state.currentEvalReport = report;

    // 1. Decision Banner
    elements.evalDecisionTitle.textContent = report.decision;
    elements.evalDecisionBadge.textContent = report.decision.split(' ')[0];
    elements.evalDecisionBadge.className = `decision-badge decision-badge--${report.decision_badge}`;
    elements.evalDecisionBanner.className = `decision-banner decision-banner--${report.decision_badge}`;

    elements.evalOverallScore.textContent = report.overall_score.toFixed(1);
    elements.evalConfidenceText.textContent = `Reviewer Confidence: ${report.confidence} / 5 (${report.confidence >= 4 ? 'High' : 'Moderate'})`;

    const m = report.metrics;
    elements.evalWordStats.textContent = `Word Count: ${m.word_count} words | Avg Sentence: ${m.avg_sentence_len} words | Tone: ${m.academic_readability}`;

    // 2. Dimension Bars
    const dims = report.dimensions;
    const dimKeys = Object.keys(dims);
    elements.dimBarsContainer.innerHTML = dimKeys.map(k => {
        const item = dims[k];
        const fillClass = item.score >= 7.0 ? 'dim-bar-fill--high' : (item.score >= 5.5 ? 'dim-bar-fill--med' : 'dim-bar-fill--low');
        const pct = (item.score / 10) * 100;
        return `
            <div class="dim-bar-item">
                <div class="dim-bar-header">
                    <span>${item.label}</span>
                    <span>${item.score.toFixed(1)} / 10</span>
                </div>
                <div class="dim-bar-track">
                    <div class="dim-bar-fill ${fillClass}" style="width: ${pct}%"></div>
                </div>
                <small class="text-muted" style="font-size: 0.75rem;">${item.feedback}</small>
            </div>
        `;
    }).join('');

    // 3. Radar Chart
    if (report.radar_data) {
        drawRadarChart(report.radar_data);
    }

    // 4. Strengths & Weaknesses
    elements.evalStrengthsList.innerHTML = (report.strengths || []).map(s => `<li>${s}</li>`).join('');
    elements.evalWeaknessesList.innerHTML = (report.weaknesses || []).map(w => `<li>${w}</li>`).join('');

    // 5. ICML Checklist
    elements.evalChecklistContainer.innerHTML = (report.checklist || []).map(c => `
        <div class="checklist-row checklist-row--${c.status}">
            <div>
                <strong>${c.item}</strong>
                <p class="text-muted" style="font-size: 0.8rem; margin-top: 2px;">${c.detail}</p>
            </div>
            <span class="status-pill status-pill--${c.status}">${c.status.toUpperCase()}</span>
        </div>
    `).join('');

    elements.evalReportSection.classList.remove('hidden');
    elements.evalReportSection.scrollIntoView({ behavior: 'smooth' });
}

async function loadEvaluationHistory() {
    try {
        const res = await fetch('/api/evaluations/history?limit=10');
        const data = await res.json();
        elements.historyCount.textContent = data.total || 0;

        if (data.history && data.history.length > 0) {
            elements.evalHistoryList.innerHTML = data.history.map(item => `
                <div class="history-item" data-id="${item.id}">
                    <div>
                        <strong>${item.title}</strong>
                        <div class="history-meta text-muted" style="font-size: 0.75rem;">
                            Score: ${item.overall_score}/10 | ${item.decision} | ${new Date(item.created_at).toLocaleDateString()}
                        </div>
                    </div>
                    <span class="status-pill status-pill--${item.decision.toLowerCase().includes('accept') ? 'pass' : 'warning'}">
                        ${item.overall_score}
                    </span>
                </div>
            `).join('');

            // Click listener on history items
            elements.evalHistoryList.querySelectorAll('.history-item').forEach(el => {
                el.addEventListener('click', () => {
                    const id = parseInt(el.dataset.id, 10);
                    const found = data.history.find(h => h.id === id);
                    if (found) {
                        renderEvaluationReport(found);
                    }
                });
            });
        } else {
            elements.evalHistoryList.innerHTML = '<p class="text-muted" style="padding: 0.5rem;">No evaluations recorded yet.</p>';
        }
    } catch (e) {
        console.error('Failed to load history:', e);
    }
}

function exportReviewMarkdown() {
    const r = state.currentEvalReport;
    if (!r) {
        showToast('No evaluation report available to export', 'warning');
        return;
    }

    const md = [
        `# ICML Review Report: ${r.title}`,
        ``,
        `**Overall Decision:** ${r.decision} (${r.overall_score} / 10)`,
        `**Reviewer Confidence:** ${r.confidence} / 5`,
        `**Word Count:** ${r.metrics.word_count} words | ${r.metrics.academic_readability}`,
        ``,
        `---`,
        `## 1. Multi-Axis Dimension Scores`,
        ...Object.values(r.dimensions).map(d => `- **${d.label}:** ${d.score}/10 — ${d.feedback}`),
        ``,
        `---`,
        `## 2. Identified Strengths`,
        ...r.strengths.map(s => `- ${s}`),
        ``,
        `---`,
        `## 3. Critical Weaknesses & Suggestions`,
        ...r.weaknesses.map(w => `- ${w}`),
        ``,
        `---`,
        `## 4. ICML Pre-Submission Checklist`,
        ...r.checklist.map(c => `- [${c.status === 'pass' ? 'x' : ' '}] **${c.item}** (${c.status.toUpperCase()}): ${c.detail}`),
    ].join('\n');

    const blob = new Blob([md], { type: 'text/markdown;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `ICML_Review_${r.title.slice(0, 25).replace(/\s+/g, '_')}.md`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    showToast('Exported review report as Markdown (.md)', 'success');
}

function setupEvaluator() {
    elements.loadSample2Btn.addEventListener('click', () => {
        elements.evalTitle.value = SAMPLES.sample2.title;
        elements.evalAbstract.value = SAMPLES.sample2.abstract;
        updateTextareaCounters();
        showToast('Loaded BraTS U-Net benchmark into form', 'info');
    });

    elements.toggleHistoryBtn.addEventListener('click', () => {
        elements.evalHistoryDrawer.classList.toggle('hidden');
    });

    elements.closeHistoryBtn.addEventListener('click', () => {
        elements.evalHistoryDrawer.classList.add('hidden');
    });

    elements.exportMarkdownBtn.addEventListener('click', exportReviewMarkdown);

    if (elements.copyMarkdownBtn) {
        elements.copyMarkdownBtn.addEventListener('click', () => {
            const r = state.currentEvalReport;
            if (!r) {
                showToast('No evaluation report available to copy', 'warning');
                return;
            }
            const md = [
                `# ICML Review Report: ${r.title}`,
                ``,
                `**Overall Decision:** ${r.decision} (${r.overall_score} / 10)`,
                `**Reviewer Confidence:** ${r.confidence} / 5`,
                `**Word Count:** ${r.metrics.word_count} words | ${r.metrics.academic_readability}`,
                ``,
                `---`,
                `## 1. Multi-Axis Dimension Scores`,
                ...Object.values(r.dimensions).map(d => `- **${d.label}:** ${d.score}/10 — ${d.feedback}`),
                ``,
                `---`,
                `## 2. Identified Strengths`,
                ...r.strengths.map(s => `- ${s}`),
                ``,
                `---`,
                `## 3. Critical Weaknesses & Suggestions`,
                ...r.weaknesses.map(w => `- ${w}`),
            ].join('\n');

            navigator.clipboard.writeText(md).then(() => {
                showToast('Review report copied to clipboard!', 'success');
            }).catch(() => {
                showToast('Failed to copy to clipboard', 'error');
            });
        });
    }

    elements.evalForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const title = elements.evalTitle.value.trim();
        const abstract = elements.evalAbstract.value.trim();
        const fullText = elements.evalFullText.value.trim();

        if (!title && !abstract) return;

        showLoading('Evaluating manuscript against ICML dimensions...');
        elements.evalSubmitBtn.disabled = true;

        try {
            const res = await fetch('/api/rate-paper', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title, abstract, full_text: fullText }),
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.error || 'Evaluation failed');
            }

            const data = await res.json();
            renderEvaluationReport(data);
            loadEvaluationHistory();
            showToast(`Evaluation completed! Score: ${data.overall_score}/10 (${data.decision})`, 'success');
        } catch (err) {
            showToast('Evaluation failed: ' + err.message, 'error');
        } finally {
            elements.evalSubmitBtn.disabled = false;
            hideLoading();
        }
    });
}

// ============================================
// TAB 3: HYBRID KEYWORD CLOUD LOGIC
// ============================================
function renderWordCloud(keywords) {
    if (!keywords || keywords.length === 0) {
        elements.wordCloudBox.innerHTML = '<p class="text-muted">No keywords extracted.</p>';
        elements.keywordsTableBody.innerHTML = '';
        return;
    }

    // 1. Render tags in visual cloud
    elements.wordCloudBox.innerHTML = keywords.map(kw => {
        const catClass = kw.category.toLowerCase().includes('method') ? 'cloud-tag--method'
            : (kw.category.toLowerCase().includes('empirical') || kw.category.toLowerCase().includes('metric') ? 'cloud-tag--metric'
            : (kw.category.toLowerCase().includes('domain') || kw.category.toLowerCase().includes('app') ? 'cloud-tag--domain' : 'cloud-tag--general'));

        return `
            <span class="cloud-tag ${catClass}" style="font-size: ${kw.size}px;" title="Weight: ${kw.weight} | Category: ${kw.category}">
                ${kw.text}
            </span>
        `;
    }).join('');

    // 2. Render details table
    elements.keywordsTableBody.innerHTML = keywords.map((kw, i) => `
        <tr>
            <td><strong>#${i + 1}</strong></td>
            <td><strong>${kw.text}</strong></td>
            <td><span class="legend-chip legend-chip--${kw.category.toLowerCase().includes('method') ? 'method' : (kw.category.toLowerCase().includes('metric') ? 'metric' : 'domain')}">${kw.category}</span></td>
            <td><strong>${(kw.weight * 100).toFixed(1)}%</strong></td>
            <td>${(kw.yake_score * 100).toFixed(1)}%</td>
            <td>${(kw.tfidf_score * 100).toFixed(1)}%</td>
            <td>${kw.semantic_score !== null ? `${(kw.semantic_score * 100).toFixed(1)}%` : 'N/A'}</td>
        </tr>
    `).join('');

    elements.wordcloudResults.classList.remove('hidden');
    elements.wordcloudResults.scrollIntoView({ behavior: 'smooth' });
}

function setupWordCloud() {
    if (elements.copyKeywordsBtn) {
        elements.copyKeywordsBtn.addEventListener('click', () => {
            const rows = document.querySelectorAll('#keywordsTableBody tr');
            if (!rows.length) {
                showToast('No keywords available to copy', 'warning');
                return;
            }
            let csv = 'Rank,Keyphrase,Category,Composite Weight,YAKE Score,TF-IDF Score,Semantic Sim\n';
            rows.forEach(r => {
                const cols = Array.from(r.querySelectorAll('td')).map(c => `"${c.textContent.trim()}"`);
                csv += cols.join(',') + '\n';
            });
            navigator.clipboard.writeText(csv).then(() => {
                showToast('Keywords CSV copied to clipboard!', 'success');
            }).catch(() => {
                showToast('Failed to copy keywords', 'error');
            });
        });
    }

    elements.wordcloudForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const title = elements.cloudTitle.value.trim();
        const abstract = elements.cloudAbstract.value.trim();
        const topK = parseInt(elements.cloudTopK.value, 10) || 30;

        if (!title && !abstract) return;

        showLoading('Extracting hybrid YAKE + TF-IDF + Embedding keywords...');
        elements.cloudSubmitBtn.disabled = true;

        try {
            const res = await fetch('/api/keywords/wordcloud', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ title, abstract, top_k: topK }),
            });

            if (!res.ok) {
                const err = await res.json();
                throw new Error(err.error || 'Keyword extraction failed');
            }

            const data = await res.json();
            renderWordCloud(data.keywords || []);
            showToast(`Extracted ${(data.keywords || []).length} keywords!`, 'success');
        } catch (err) {
            showToast('Failed to generate word cloud: ' + err.message, 'error');
        } finally {
            elements.cloudSubmitBtn.disabled = false;
            hideLoading();
        }
    });
}

// ============================================
// TAB 4: FEDERATED PROOFREADING SUITE
// ============================================

let currentProofreadData = null;

function setupProofreader() {
    if (elements.proofreadSampleBtn && elements.proofreadText) {
        elements.proofreadSampleBtn.addEventListener('click', () => {
            elements.proofreadText.value = SAMPLES.sample1.abstract;
            updateTextareaCounters();
            showToast('Loaded sample abstract into Proofreader.', 'info');
        });
    }

    if (elements.analyzeManuscriptBtn) {
        elements.analyzeManuscriptBtn.addEventListener('click', async () => {
            const text = elements.proofreadText ? elements.proofreadText.value.trim() : '';
            if (!text) {
                showToast('Please enter manuscript text or abstract to proofread.', 'warning');
                return;
            }

            showLoading('Analyzing text via federated DistilBERT model...');
            elements.analyzeManuscriptBtn.disabled = true;

            try {
                const res = await fetch('/api/proofread', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ text }),
                });

                const data = await safeFetchJson(res, 'Proofreading analysis failed');
                currentProofreadData = { mode: 'text', data };
                renderProofreadResults(data.results, data.summary);
                if (elements.pdfDocMetadataBox) elements.pdfDocMetadataBox.classList.add('hidden');
                showToast(`Analysis complete: ${data.summary.total_sentences} sentences processed.`, 'success');
            } catch (err) {
                showToast('Proofreading error: ' + err.message, 'error');
            } finally {
                elements.analyzeManuscriptBtn.disabled = false;
                hideLoading();
            }
        });
    }

    if (elements.analyzePdfBtn) {
        elements.analyzePdfBtn.addEventListener('click', async () => {
            const file = elements.pdfFileInput && elements.pdfFileInput.files ? elements.pdfFileInput.files[0] : null;
            if (!file) {
                showToast('Please select a PDF manuscript file to upload.', 'warning');
                return;
            }

            const formData = new FormData();
            formData.append('file', file);

            showLoading('Ingesting PDF sections & computing linguistic diagnostics...');
            elements.analyzePdfBtn.disabled = true;

            try {
                const res = await fetch('/api/proofread/pdf', {
                    method: 'POST',
                    body: formData,
                });

                const data = await safeFetchJson(res, 'PDF proofreading failed');
                currentProofreadData = { mode: 'pdf', data };
                renderPdfProofreadResults(data);
                showToast(`PDF audit complete: ${data.summary.sections} sections, ${data.summary.total_sentences} sentences.`, 'success');
            } catch (err) {
                showToast('PDF error: ' + err.message, 'error');
            } finally {
                elements.analyzePdfBtn.disabled = false;
                hideLoading();
            }
        });
    }

    if (elements.proofreadFilterSelect) {
        elements.proofreadFilterSelect.addEventListener('change', () => {
            if (!currentProofreadData) return;
            if (currentProofreadData.mode === 'text') {
                renderProofreadResults(currentProofreadData.data.results, currentProofreadData.data.summary);
            } else if (currentProofreadData.mode === 'pdf') {
                renderPdfProofreadResults(currentProofreadData.data);
            }
        });
    }

    // Check proofreading model health
    checkProofreadModelStatus();
}

async function checkProofreadModelStatus() {
    try {
        const res = await fetch('/api/proofread/status');
        if (!res.ok) return;
        const data = await res.json();
        if (elements.proofreadStatusBadge && elements.proofreadModelStatusText) {
            const dot = elements.proofreadStatusBadge.querySelector('.status-dot');
            if (data.model_loaded) {
                dot.className = 'status-dot status-dot--active';
                elements.proofreadModelStatusText.textContent = `Model Ready (${data.device})`;
            } else {
                dot.className = 'status-dot status-dot--warning';
                elements.proofreadModelStatusText.textContent = 'Heuristic Fallback Mode';
            }
        }
    } catch (e) {
        console.warn('Proofread model status check failed:', e);
    }
}

function renderProofreadSummary(summary) {
    if (!elements.proofreadSummaryBox) return;
    elements.proofreadSummaryBox.innerHTML = `
        <strong>Total Sentences:</strong> ${summary.total_sentences || 0} &nbsp;|&nbsp;
        <strong style="color: #e74c3c;">Flagged Issues:</strong> ${summary.flagged_sentences || 0} &nbsp;|&nbsp;
        <strong style="color: #27ae60;">Acceptable:</strong> ${(summary.total_sentences || 0) - (summary.flagged_sentences || 0)} &nbsp;|&nbsp;
        <strong>Model Status:</strong> ${summary.model_available ? '<span style="color:#27ae60;">Federated DistilBERT</span>' : '<span style="color:#f39c12;">Heuristic Fallback</span>'}
    `;
}

function createProofreadItemElement(item) {
    const elItem = document.createElement('div');
    elItem.className = `proofread-item ${item.verdict || 'unchecked'}`;

    // Sentence text with token saliency heatmap
    const elSentence = document.createElement('div');
    elSentence.className = 'proofread-sentence';

    if (item.attributions && item.attributions.length > 0 && item.verdict === 'error') {
        elSentence.append('"');
        item.attributions.forEach((attr, idx) => {
            const span = document.createElement('span');
            span.className = 'heatmap-word';
            span.textContent = attr.word;
            if (attr.importance > 0.12) {
                const alpha = Math.min(0.85, Math.max(0.18, attr.importance * 0.65));
                span.style.backgroundColor = `rgba(231, 76, 60, ${alpha})`;
                span.style.borderRadius = '3px';
                span.style.padding = '1px 4px';
                span.title = `Error Saliency: ${(attr.importance * 100).toFixed(0)}%`;
            }
            elSentence.appendChild(span);
            if (idx < item.attributions.length - 1) {
                elSentence.appendChild(document.createTextNode(' '));
            }
        });
        elSentence.append('"');
    } else {
        elSentence.textContent = `"${item.sentence}"`;
    }
    elItem.appendChild(elSentence);

    // Metadata Bar
    const elMeta = document.createElement('div');
    elMeta.className = 'proofread-meta';

    const badge = document.createElement('span');
    badge.className = `proofread-badge ${item.verdict || ''}`;
    badge.textContent = (item.verdict || 'UNCHECKED').toUpperCase();
    elMeta.appendChild(badge);

    if (item.confidence !== null && item.confidence !== undefined) {
        const confSpan = document.createElement('span');
        confSpan.textContent = `Confidence: ${(item.confidence * 100).toFixed(1)}%`;
        elMeta.appendChild(confSpan);
    }

    if (item.page) {
        const pageSpan = document.createElement('span');
        pageSpan.textContent = `Page ${item.page}`;
        elMeta.appendChild(pageSpan);
    }

    if (item.note) {
        const noteSpan = document.createElement('span');
        noteSpan.style.fontStyle = 'italic';
        noteSpan.textContent = item.note;
        elMeta.appendChild(noteSpan);
    }
    elItem.appendChild(elMeta);

    // Linguistic Diagnostic Reasoning Card
    if (item.reasoning && item.verdict === 'error') {
        const card = document.createElement('div');
        card.className = 'reasoning-card';

        const header = document.createElement('div');
        header.className = 'reasoning-header';

        const pill = document.createElement('span');
        pill.className = 'diagnostic-pill';
        pill.textContent = item.reasoning.category || 'DIAGNOSTIC';
        header.appendChild(pill);

        const title = document.createElement('span');
        title.className = 'reasoning-title';
        title.textContent = 'Diagnostic Reasoning';
        header.appendChild(title);
        card.appendChild(header);

        const exp = document.createElement('p');
        exp.className = 'reasoning-explanation';
        exp.textContent = item.reasoning.explanation || '';
        card.appendChild(exp);

        if (item.reasoning.suggestions && item.reasoning.suggestions.length > 0) {
            const sugRow = document.createElement('div');
            sugRow.className = 'suggestions-row';
            const sugLabel = document.createElement('span');
            sugLabel.className = 'sug-label';
            sugLabel.textContent = 'Suggested Revision: ';
            sugRow.appendChild(sugLabel);

            item.reasoning.suggestions.forEach(sug => {
                const chip = document.createElement('span');
                chip.className = 'suggestion-chip';
                chip.textContent = sug;
                sugRow.appendChild(chip);
            });
            card.appendChild(sugRow);
        }

        // On-demand Deep SHAP Attribution
        const shapRow = document.createElement('div');
        shapRow.className = 'shap-row';
        const shapBtn = document.createElement('button');
        shapBtn.className = 'btn-shap';
        shapBtn.textContent = 'Deep SHAP Attribution';
        const shapOutput = document.createElement('div');
        shapOutput.className = 'shap-output hidden';

        shapBtn.addEventListener('click', async () => {
            shapBtn.disabled = true;
            shapBtn.textContent = 'Computing Shapley values...';
            try {
                const resp = await fetch('/api/proofread/explain-shap', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ sentence: item.sentence })
                });
                const data = await safeFetchJson(resp, 'SHAP explanation failed');
                shapOutput.classList.remove('hidden');
                shapOutput.innerHTML = '';
                if (data.available && data.tokens) {
                    const table = document.createElement('table');
                    table.className = 'shap-table';
                    table.innerHTML = '<thead><tr><th style="text-align:left;padding:4px 8px;">Token</th><th style="text-align:right;padding:4px 8px;">Shapley Value</th></tr></thead>';
                    const tbody = document.createElement('tbody');
                    data.tokens.forEach((tok, i) => {
                        const val = data.shap_values[i];
                        const tr = document.createElement('tr');
                        const tokTd = document.createElement('td');
                        tokTd.className = 'code-font';
                        tokTd.textContent = tok;
                        const valTd = document.createElement('td');
                        valTd.className = val > 0 ? 'shap-positive' : 'shap-negative';
                        valTd.textContent = (val > 0 ? '+' : '') + val.toFixed(4);
                        tr.appendChild(tokTd);
                        tr.appendChild(valTd);
                        tbody.appendChild(tr);
                    });
                    table.appendChild(tbody);
                    shapOutput.appendChild(table);
                } else {
                    shapOutput.innerHTML = `<p class="text-muted">${data.error || 'SHAP unavailable.'}</p>`;
                }
            } catch (e) {
                shapOutput.classList.remove('hidden');
                shapOutput.textContent = 'Error computing SHAP values.';
            } finally {
                shapBtn.textContent = 'Deep SHAP Attribution';
                shapBtn.disabled = false;
            }
        });

        shapRow.appendChild(shapBtn);
        shapRow.appendChild(shapOutput);
        card.appendChild(shapRow);

        elItem.appendChild(card);
    }

    return elItem;
}

function filterSentenceList(results, filterVal) {
    if (filterVal === 'errors') {
        return results.filter(r => r.verdict === 'error');
    }
    if (filterVal === 'acceptable') {
        return results.filter(r => r.verdict === 'acceptable');
    }
    return results;
}

function renderProofreadResults(results, summary) {
    renderProofreadSummary(summary);
    if (!elements.proofreadResultsContainer) return;
    elements.proofreadResultsContainer.innerHTML = '';

    const filterVal = elements.proofreadFilterSelect ? elements.proofreadFilterSelect.value : 'all';
    const filtered = filterSentenceList(results, filterVal);

    if (filtered.length === 0) {
        elements.proofreadResultsContainer.innerHTML = `
            <div class="empty-state">
                <p>No sentences match the current filter selection (${filterVal}).</p>
            </div>
        `;
        return;
    }

    filtered.forEach(item => {
        elements.proofreadResultsContainer.appendChild(createProofreadItemElement(item));
    });
}

function renderPdfProofreadResults(data) {
    renderProofreadSummary(data.summary);

    if (elements.pdfDocMetadataBox) {
        elements.pdfDocMetadataBox.classList.remove('hidden');
        if (elements.pdfDocTitle) elements.pdfDocTitle.textContent = `Document Title: ${data.document.title || data.document.filename || 'Untitled'}`;
        if (elements.pdfDocDetails) elements.pdfDocDetails.textContent = `Pages: ${data.document.page_count} | Sections: ${data.summary.sections}`;
        if (elements.pdfDocWarnings) {
            elements.pdfDocWarnings.innerHTML = '';
            (data.document.warnings || []).forEach(w => {
                const li = document.createElement('li');
                li.textContent = w;
                elements.pdfDocWarnings.appendChild(li);
            });
        }
    }

    if (!elements.proofreadResultsContainer) return;
    elements.proofreadResultsContainer.innerHTML = '';

    const filterVal = elements.proofreadFilterSelect ? elements.proofreadFilterSelect.value : 'all';

    (data.sections || []).forEach(section => {
        const filtered = filterSentenceList(section.results, filterVal);
        if (filtered.length === 0 && filterVal !== 'all') return;

        const secBlock = document.createElement('div');
        secBlock.className = 'section-block';

        const headRow = document.createElement('div');
        headRow.className = 'section-heading-row';

        const heading = document.createElement(section.level > 1 ? 'h4' : 'h3');
        heading.style.margin = '0';
        heading.textContent = section.heading;
        const pageSpan = document.createElement('span');
        pageSpan.style.fontSize = '0.8rem';
        pageSpan.style.color = 'var(--text-muted)';
        pageSpan.style.marginLeft = '8px';
        pageSpan.textContent = `(Page ${section.page})`;
        heading.appendChild(pageSpan);
        headRow.appendChild(heading);

        if (!section.proofread) {
            const skippedTag = document.createElement('span');
            skippedTag.className = 'badge-tag';
            skippedTag.textContent = 'Non-Proofread Section';
            headRow.appendChild(skippedTag);
        }
        secBlock.appendChild(headRow);

        if (filtered.length === 0) {
            const emptySec = document.createElement('p');
            emptySec.className = 'text-muted';
            emptySec.style.fontSize = '0.85rem';
            emptySec.textContent = 'No flagged sentences in this section.';
            secBlock.appendChild(emptySec);
        } else {
            filtered.forEach(item => {
                secBlock.appendChild(createProofreadItemElement(item));
            });
        }

        elements.proofreadResultsContainer.appendChild(secBlock);
    });
}

// ============================================
// INITIALIZATION
// ============================================
async function initApp() {
    setupTabs();
    setupCounterListeners();
    setupKeyboardShortcuts();
    setupSettingsModal();
    setupRecommender();
    setupEvaluator();
    setupWordCloud();
    setupProofreader();

    // Check system status
    try {
        const res = await fetch('/api/status');
        const data = await res.json();
        if (data.domains) {
            state.domains = data.domains;
            populateDomains(data.domains);
        }
    } catch (e) {
        console.warn('Initial status fetch error:', e);
    }

    updateDatabaseStatus();
    loadEvaluationHistory();

    // Periodic status refresh every 15s
    setInterval(updateDatabaseStatus, 15000);
}

document.addEventListener('DOMContentLoaded', initApp);
