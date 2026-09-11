/**
 * Journal Recommender Frontend Logic
 * Handles API communication and DOM updates
 */

// ============================================
// STATE
// ============================================
const state = {
    domains: [],
    isReady: false,
};

// ============================================
// DOM ELEMENTS
// ============================================
const elements = {
    loadingOverlay: document.getElementById('loadingOverlay'),
    loadingText: document.getElementById('loadingText'),
    recommendForm: document.getElementById('recommendForm'),
    submitBtn: document.getElementById('submitBtn'),
    paperTitle: document.getElementById('paperTitle'),
    paperAbstract: document.getElementById('paperAbstract'),
    resultsSection: document.getElementById('resultsSection'),
    resultsCount: document.getElementById('resultsCount'),
    topicsContainer: document.getElementById('topicsContainer'),
    journalResults: document.getElementById('journalResults'),
    domainsFilter: document.getElementById('domainsFilter'),
    numResults: document.getElementById('numResults'),
    tierMin: document.getElementById('tierMin'),
};

// ============================================
// API FUNCTIONS
// ============================================

async function checkStatus() {
    try {
        const response = await fetch('/api/status');
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Status check failed:', error);
        return { init_complete: false, init_error: error.message };
    }
}

async function getRecommendations(payload) {
    const response = await fetch('/api/recommend', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });

    if (!response.ok) {
        const error = await response.json();
        throw new Error(error.error || 'Request failed');
    }

    return response.json();
}

// ============================================
// UI FUNCTIONS
// ============================================

function showLoading(message = 'Processing...') {
    elements.loadingText.textContent = message;
    elements.loadingOverlay.classList.remove('hidden');
}

function hideLoading() {
    elements.loadingOverlay.classList.add('hidden');
}

function populateDomains(domains) {
    if (!domains || domains.length === 0) {
        elements.domainsFilter.innerHTML = '<p class="text-muted" style="font-size: 0.8rem;">No domains available</p>';
        return;
    }

    // Show first 10 domains to avoid overwhelming UI
    const displayDomains = domains.slice(0, 10);
    elements.domainsFilter.innerHTML = displayDomains.map(domain => `
        <label class="checkbox-label">
            <input type="checkbox" name="domain" value="${domain}"> ${domain}
        </label>
    `).join('');
}

function getSelectedFilters() {
    const indexingCheckboxes = document.querySelectorAll('input[name="indexing"]:checked');
    const domainCheckboxes = document.querySelectorAll('input[name="domain"]:checked');
    const ambitionRadio = document.querySelector('input[name="ambition"]:checked');

    return {
        indexing: Array.from(indexingCheckboxes).map(cb => cb.value),
        domains: Array.from(domainCheckboxes).map(cb => cb.value),
        top_k: parseInt(elements.numResults.value) || 5,
        tier_min: parseFloat(elements.tierMin?.value) || 0,
        ambition: ambitionRadio?.value || 'balanced',
    };
}

function renderTopics(topics) {
    if (!topics || topics.length === 0) {
        elements.topicsContainer.innerHTML = '';
        return;
    }

    elements.topicsContainer.innerHTML = `
        <span style="font-size: 0.8rem; color: var(--text-muted); margin-right: 0.5rem;">Key Topics:</span>
        ${topics.map(t => `<span class="topic-tag">${t}</span>`).join('')}
    `;
}

function renderJournalCard(journal, index) {
    const domainsHtml = journal.domains && journal.domains.length > 0
        ? journal.domains.slice(0, 3).map(d => `<span class="domain-tag">${d}</span>`).join('')
        : '<span class="domain-tag">General</span>';

    // Tier badge class
    const tierClass = journal.tier?.includes('Q1') || journal.tier?.includes('A*') ? 'tier-badge--q1'
        : journal.tier?.includes('Q2') || journal.tier?.includes('A/') ? 'tier-badge--q2'
            : journal.tier?.includes('Q3') ? 'tier-badge--q3'
                : 'tier-badge--q4';

    // Strategic fit badge class
    const fitClass = journal.strategic_fit === 'Reach' ? 'fit-badge--reach'
        : journal.strategic_fit === 'Safety' ? 'fit-badge--safety'
            : 'fit-badge--target';

    return `
        <article class="journal-card">
            <div class="journal-card__badges">
                <span class="tier-badge ${tierClass}">${journal.tier || 'Unknown'}</span>
                <span class="fit-badge ${fitClass}">${journal.strategic_fit || 'Target'}</span>
                <span class="pub-type-badge">${journal.publication_type || 'Journal'}</span>
            </div>
            <div class="journal-card__header">
                <div>
                    <h3 class="journal-card__title">
                        ${index + 1}. ${journal.title}
                        ${journal.abbr ? `<span class="journal-card__abbr">(${journal.abbr})</span>` : ''}
                    </h3>
                </div>
                <div class="journal-card__score">
                    <span class="score-badge">${(journal.weighted_score * 100).toFixed(1)}%</span>
                    <span class="score-label">Match Score</span>
                </div>
            </div>
            
            <div class="journal-card__meta">
                <div class="meta-item">
                    <span class="meta-item__label">Publisher</span>
                    <span class="meta-item__value">${journal.publisher}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-item__label">ISSN</span>
                    <span class="meta-item__value">${journal.issn}</span>
                </div>
                <div class="meta-item">
                    <span class="meta-item__label">Tier Score</span>
                    <span class="meta-item__value meta-item__value--success">${(journal.tier_score * 100).toFixed(0)}%</span>
                </div>
                <div class="meta-item">
                    <span class="meta-item__label">Tier</span>
                    <span class="meta-item__value">${journal.tier_label || 'Unknown'}</span>
                </div>
            </div>
            
            <div class="meta-item">
                <span class="meta-item__label">Indexed In</span>
                <span class="meta-item__value">${journal.indexing?.join(', ') || 'N/A'}</span>
            </div>
            
            <div class="journal-card__domains">
                ${domainsHtml}
            </div>
            
            <div class="journal-card__footer">
                <span class="score-breakdown">
                    Similarity: <strong>${(journal.similarity_score * 100).toFixed(1)}%</strong> &nbsp;|&nbsp;
                    Tier: <strong>${(journal.tier_score * 100).toFixed(0)}%</strong>
                </span>
                <a href="${journal.url}" target="_blank" rel="noopener">View Journal →</a>
            </div>
        </article>
    `;
}

function renderResults(data) {
    elements.resultsSection.classList.remove('hidden');

    // Topics
    renderTopics(data.topics);

    // Count with ambition mode
    elements.resultsCount.textContent = `${data.total_found} journal(s) found • ${data.ambition_mode || 'balanced'} mode`;

    // Warnings
    let warningsHtml = '';
    if (data.warnings && data.warnings.length > 0) {
        warningsHtml = `<div class="warnings-container">
            ${data.warnings.map(w => `<div class="warning-item">${w}</div>`).join('')}
        </div>`;
    }

    // Journal cards
    if (!data.recommendations || data.recommendations.length === 0) {
        elements.journalResults.innerHTML = `
            ${warningsHtml}
            <div class="empty-state">
                <div class="empty-state__icon">📚</div>
                <p>No journals match your criteria. Try broadening your filters.</p>
            </div>
        `;
        return;
    }

    elements.journalResults.innerHTML = warningsHtml + data.recommendations
        .map((j, i) => renderJournalCard(j, i))
        .join('');
}

function showError(message) {
    elements.resultsSection.classList.remove('hidden');
    elements.topicsContainer.innerHTML = '';
    elements.resultsCount.textContent = '';
    elements.journalResults.innerHTML = `
        <div class="status-message status-message--error">${message}</div>
    `;
}

// ============================================
// EVENT HANDLERS
// ============================================

async function handleFormSubmit(event) {
    event.preventDefault();

    if (!state.isReady) {
        showError('System is still initializing. Please wait...');
        return;
    }

    const title = elements.paperTitle.value.trim();
    const abstract = elements.paperAbstract.value.trim();

    if (!title || !abstract) {
        showError('Please provide both a title and abstract.');
        return;
    }

    const filters = getSelectedFilters();

    elements.submitBtn.disabled = true;
    showLoading('Finding best journals...');

    try {
        const data = await getRecommendations({
            title,
            abstract,
            ...filters,
        });

        renderResults(data);
    } catch (error) {
        showError(`Error: ${error.message}`);
    } finally {
        hideLoading();
        elements.submitBtn.disabled = false;
    }
}

// ============================================
// INITIALIZATION
// ============================================

async function pollStatus() {
    showLoading('Initializing AI models...');

    const maxAttempts = 60; // ~2 minutes
    let attempts = 0;

    while (attempts < maxAttempts) {
        const status = await checkStatus();

        if (status.init_error) {
            elements.loadingText.textContent = `Error: ${status.init_error}`;
            return;
        }

        if (status.init_complete) {
            state.isReady = true;
            state.domains = status.domains || [];
            populateDomains(state.domains);
            hideLoading();
            console.log(`Loaded ${status.journal_count} journals`);
            return;
        }

        elements.loadingText.textContent = `Initializing... (${status.journal_count || 0} journals loaded)`;

        await new Promise(resolve => setTimeout(resolve, 2000));
        attempts++;
    }

    elements.loadingText.textContent = 'Initialization timed out. Please refresh.';
}

// Start
document.addEventListener('DOMContentLoaded', () => {
    elements.recommendForm.addEventListener('submit', handleFormSubmit);
    pollStatus();
});
