/**
 * LucidPaper Proofreading Engine & High-Performance UI Controller
 * Provides:
 * - Time-sliced non-blocking card rendering loop (scheduler.yield() with 50ms deadline)
 * - Shimmer skeleton loaders for instantaneous visual feedback
 * - Rich 4-Tier Linguistic Diagnostic Drawer (Syntactic, Latin/Greek, Reviewer Impact, Tenses)
 * - Context-grounded replacement cards with inline & side-by-side split visual diffs
 * - One-click clipboard copy & in-place manuscript replacement with highlight glow
 * - Dynamic PDF Section Table of Contents with jump navigation
 * - Typography toggle (Modern Sans vs. Publication Serif)
 * - Markdown & Clean Manuscript Export
 */

(function () {
    'use strict';

    // Benchmark sample manuscripts for 1-click evaluation
    const SAMPLES = {
        benchmark: "Selecting an appropriate academic journal and ensuring high-quality manuscript writing are critical yet time-consuming steps in the research publication process. The criteria was evaluated across six clinical benchmark datasets [1]. Prior works basically did a lot of experiments without considering cross-institutional privacy. In this paper, we propose a decentralized federated architecture. The experimental data shows a significant improvement over baseline models (Smith et al., 2020)."
    };

    // DOM Elements
    const elements = {
        manuscriptText: document.getElementById('manuscriptText'),
        textCounter: document.getElementById('manuscriptCounter'),
        sampleBtn: document.getElementById('sampleBtn'),
        analyzeBtn: document.getElementById('analyzeBtn'),
        pdfFile: document.getElementById('pdfFile'),
        analyzePdfBtn: document.getElementById('analyzePdfBtn'),
        pdfDropzone: document.getElementById('pdfDropzone'),
        pdfFileInfo: document.getElementById('pdfFileInfo'),
        summaryDiv: document.getElementById('summary'),
        warningsList: document.getElementById('warnings'),
        resultsList: document.getElementById('resultsList'),
        filterSelect: document.getElementById('filterSelect'),
        fontToggleBtn: document.getElementById('fontToggleBtn'),
        exportMdBtn: document.getElementById('exportMdBtn'),
        exportCleanBtn: document.getElementById('exportCleanBtn'),
        sectionToc: document.getElementById('sectionToc'),
        modelStatusBadge: document.getElementById('modelStatusBadge'),
        modelStatusText: document.getElementById('modelStatusText'),
    };

    let currentSessionData = null; // Holds latest proofread or PDF data
    let isSerifMode = false;

    // Helper: Safe DOM creation with text content
    function el(tag, className, text) {
        const node = document.createElement(tag);
        if (className) node.className = className;
        if (text !== undefined && text !== null) node.textContent = text;
        return node;
    }

    // Telemetry Counter (Words & Chars)
    function updateCounter() {
        if (!elements.manuscriptText || !elements.textCounter) return;
        const text = elements.manuscriptText.value || '';
        const words = text.trim() ? text.trim().split(/\s+/).length : 0;
        const chars = text.length;
        elements.textCounter.textContent = `${words} words | ${chars} characters`;
    }

    // Skeleton Loaders
    function renderSkeletons(container, count = 3) {
        container.replaceChildren();
        for (let i = 0; i < count; i++) {
            const card = el('div', 'skeleton-card');
            card.appendChild(el('div', 'skeleton-shimmer skeleton-badge'));
            card.appendChild(el('div', 'skeleton-shimmer skeleton-line'));
            card.appendChild(el('div', 'skeleton-shimmer skeleton-line skeleton-line--short'));
            card.appendChild(el('div', 'skeleton-shimmer skeleton-box'));
            container.appendChild(card);
        }
    }

    // Academic Radar Scanner & Multi-Stage Loading Animation for PDF Ingestion
    function createPdfLoadingAnimation(container, file) {
        if (!container) return { finish: () => {}, error: () => {} };

        container.replaceChildren();

        const card = el('div', 'pdf-loading-card');

        // 1. Radar Scanning Paper Stage
        const stage = el('div', 'pdf-scanner-stage');
        stage.appendChild(el('div', 'scanner-pulse-ring'));
        stage.appendChild(el('div', 'scanner-beam'));
        stage.appendChild(el('div', 'scanner-line scanner-line--title'));
        stage.appendChild(el('div', 'scanner-line scanner-line--med'));
        stage.appendChild(el('div', 'scanner-line scanner-line--accent'));
        stage.appendChild(el('div', 'scanner-line scanner-line--short'));
        stage.appendChild(el('div', 'scanner-line scanner-line--med'));
        stage.appendChild(el('div', 'scanner-line'));
        stage.appendChild(el('div', 'scanner-line scanner-line--accent'));
        stage.appendChild(el('div', 'scanner-line scanner-line--short'));
        card.appendChild(stage);

        // 2. Title & Subtitle
        const fileName = file ? file.name : 'Manuscript.pdf';
        const sizeMb = file ? (file.size / (1024 * 1024)).toFixed(2) : '0.00';
        const title = el('div', 'pdf-loading-title', `Auditing Manuscript: ${fileName}`);
        const subtitle = el('div', 'pdf-loading-subtitle', `Size: ${sizeMb} MB • On-Device Academic Structure & Linguistic Audit`);
        card.appendChild(title);
        card.appendChild(subtitle);

        // 3. Progress Bar Track
        const track = el('div', 'pdf-progress-track');
        const fill = el('div', 'pdf-progress-fill');
        track.appendChild(fill);
        card.appendChild(track);

        // 4. Stepped Pipeline Stages
        const stagesList = el('div', 'pdf-stages-list');
        const stagesData = [
            { id: 'extract', label: '1. Structure & Sections', icon: '📄' },
            { id: 'shield', label: '2. Citation Shielding', icon: '🛡️' },
            { id: 'audit', label: '3. DistilBERT Grammar Audit', icon: '⚡' },
            { id: 'rewrite', label: '4. Contextual Rewriting', icon: '🌿' },
        ];

        const stageNodes = stagesData.map((s, idx) => {
            const item = el('div', `pdf-stage-item ${idx === 0 ? 'pdf-stage-item--active' : ''}`);
            const iconSpan = el('span', 'stage-icon', s.icon);
            const textSpan = el('span', 'stage-label', s.label);
            const statusSpan = el('span', 'stage-status');
            if (idx === 0) {
                statusSpan.className = 'pdf-stage-spinner';
            }
            item.appendChild(iconSpan);
            item.appendChild(textSpan);
            item.appendChild(statusSpan);
            stagesList.appendChild(item);
            return { ...s, node: item, statusSpan };
        });
        card.appendChild(stagesList);

        // 5. Telemetry Footer (Timer & Badge)
        const footer = el('div', 'pdf-loading-footer');
        const timerPill = el('span', 'pdf-timer-pill', '⏱️ 0.0s elapsed');
        const privacyBadge = el('span', 'badge-tag', '🔒 Air-Gapped • Zero Cloud Leakage');
        const accelBadge = el('span', 'badge-tag', '⚡ Neural Hardware Accelerated');
        footer.appendChild(timerPill);
        footer.appendChild(privacyBadge);
        footer.appendChild(accelBadge);
        card.appendChild(footer);

        container.appendChild(card);

        // Timer & Progress Animation State
        const startTime = performance.now();
        let currentPct = 12;
        fill.style.width = '12%';

        function setStageActive(st) {
            st.node.className = 'pdf-stage-item pdf-stage-item--active';
            st.statusSpan.className = 'pdf-stage-spinner';
            st.statusSpan.textContent = '';
        }

        function setStageDone(st) {
            st.node.className = 'pdf-stage-item pdf-stage-item--done';
            st.statusSpan.className = 'stage-status';
            st.statusSpan.textContent = '✓';
        }

        const interval = setInterval(() => {
            const elapsed = (performance.now() - startTime) / 1000;
            timerPill.textContent = `⏱️ ${elapsed.toFixed(1)}s elapsed`;

            // Advance progress smoothly toward ~94%
            if (currentPct < 93) {
                const increment = Math.max(0.35, (94 - currentPct) * 0.04);
                currentPct += increment;
                fill.style.width = `${currentPct.toFixed(1)}%`;
            }

            // Stepped stage transitions based on elapsed time
            if (elapsed > 1.2 && stageNodes[0].node.classList.contains('pdf-stage-item--active')) {
                setStageDone(stageNodes[0]);
                setStageActive(stageNodes[1]);
            }
            if (elapsed > 2.8 && stageNodes[1].node.classList.contains('pdf-stage-item--active')) {
                setStageDone(stageNodes[1]);
                setStageActive(stageNodes[2]);
            }
            if (elapsed > 5.0 && stageNodes[2].node.classList.contains('pdf-stage-item--active')) {
                setStageDone(stageNodes[2]);
                setStageActive(stageNodes[3]);
            }
        }, 100);

        return {
            finish: () => {
                clearInterval(interval);
                fill.style.width = '100%';
                stageNodes.forEach(st => setStageDone(st));
                const elapsed = ((performance.now() - startTime) / 1000).toFixed(1);
                timerPill.textContent = `✓ Completed in ${elapsed}s`;
            },
            error: (msg) => {
                clearInterval(interval);
                fill.style.background = '#e76f51';
                fill.style.width = '100%';
                stageNodes.forEach(st => {
                    st.statusSpan.className = '';
                    st.statusSpan.textContent = '—';
                });
                title.textContent = 'PDF Audit Failed';
                subtitle.textContent = msg || 'An error occurred during extraction.';
            }
        };
    }

    // High-Performance Time-Sliced Rendering Loop
    async function renderCardsProgressively(container, items, renderCardFn) {
        let deadline = performance.now() + 50; // 50ms budget
        const fragment = document.createDocumentFragment();

        for (let i = 0; i < items.length; i++) {
            const card = renderCardFn(items[i], i);
            if (card) fragment.appendChild(card);

            if (performance.now() >= deadline) {
                container.appendChild(fragment);
                fragment.replaceChildren();
                if ('scheduler' in window && 'yield' in window.scheduler) {
                    await scheduler.yield();
                } else {
                    await new Promise(resolve => setTimeout(resolve, 0));
                }
                deadline = performance.now() + 50;
            }
        }

        if (fragment.childNodes.length > 0) {
            container.appendChild(fragment);
        }
    }

    // Interactive Word Diff Renderer (Inline Flow)
    function renderInlineDiff(diffArray) {
        const row = el('div', 'diff-container');
        const label = el('span', 'diff-label', 'Visual Diff: ');
        row.appendChild(label);

        diffArray.forEach(chunk => {
            if (chunk.type === 'equal') {
                const span = el('span', 'diff-equal', chunk.text + ' ');
                row.appendChild(span);
            } else if (chunk.type === 'replace') {
                const delSpan = el('span', 'diff-del', chunk.removed);
                delSpan.title = 'Replaced non-standard academic formulation';
                const insSpan = el('span', 'diff-ins', chunk.added);
                insSpan.title = 'Context-grounded replacement';
                row.appendChild(delSpan);
                row.appendChild(document.createTextNode(' '));
                row.appendChild(insSpan);
                row.appendChild(document.createTextNode(' '));
            } else if (chunk.type === 'delete') {
                const delSpan = el('span', 'diff-del', chunk.removed);
                delSpan.title = 'Redundant or informal token removed';
                row.appendChild(delSpan);
                row.appendChild(document.createTextNode(' '));
            } else if (chunk.type === 'insert') {
                const insSpan = el('span', 'diff-ins', chunk.added);
                insSpan.title = 'Clarifying academic connector or inflection inserted';
                row.appendChild(insSpan);
                row.appendChild(document.createTextNode(' '));
            }
        });

        return row;
    }

    // Side-by-Side Split Diff Renderer
    function renderSplitDiff(original, replacement) {
        const splitBox = el('div', 'diff-split-container');

        const beforeCol = el('div', 'diff-split-col diff-split-col--before');
        beforeCol.appendChild(el('span', 'diff-split-label', 'Original Manuscript Phrasing'));
        beforeCol.appendChild(el('div', null, `"${original}"`));

        const afterCol = el('div', 'diff-split-col diff-split-col--after');
        afterCol.appendChild(el('span', 'diff-split-label', 'Context-Grounded Replacement'));
        afterCol.appendChild(el('div', null, `"${replacement}"`));

        splitBox.appendChild(beforeCol);
        splitBox.appendChild(afterCol);
        return splitBox;
    }

    // In-Place Replacement in Manuscript Editor
    function applyInPlaceReplacement(originalText, replacementText) {
        if (!elements.manuscriptText) return;
        const currentText = elements.manuscriptText.value;
        if (!currentText.includes(originalText)) {
            alert('Could not find original sentence in the editor (it may have already been edited).');
            return;
        }

        const updated = currentText.replace(originalText, replacementText);
        elements.manuscriptText.value = updated;
        updateCounter();

        // Highlight flash on textarea
        elements.manuscriptText.classList.remove('in-place-flash');
        void elements.manuscriptText.offsetWidth; // Force reflow
        elements.manuscriptText.classList.add('in-place-flash');

        // Smooth scroll to top of editor
        elements.manuscriptText.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }

    // Multi-Tiered Linguistic Diagnostic Drawer Renderer
    function renderDiagnosticDrawer(reasoning, item) {
        const details = el('details', 'diag-drawer');
        const summary = el('summary', 'diag-summary');

        const sumLeft = el('div', 'diag-summary-left');
        sumLeft.appendChild(el('span', 'diag-icon', '⚖️'));
        sumLeft.appendChild(el('span', null, `Linguistic Diagnostic Dissection • ${reasoning.category || 'Academic Concord'}`));
        summary.appendChild(sumLeft);

        const sumRight = el('div', 'diag-summary-right');
        sumRight.appendChild(el('span', 'diag-chevron', '▼'));
        summary.appendChild(sumRight);
        details.appendChild(summary);

        const content = el('div', 'diag-content');

        // Overview Explanation
        if (reasoning.explanation) {
            const exp = el('p', 'reasoning-explanation', reasoning.explanation);
            content.appendChild(exp);
        }

        // Suggestions row
        if (reasoning.suggestions && reasoning.suggestions.length > 0) {
            const sugRow = el('div', 'suggestions-row');
            sugRow.appendChild(el('span', 'sug-label', 'Suggested Phrasing: '));
            reasoning.suggestions.forEach(sug => {
                sugRow.appendChild(el('span', 'suggestion-chip', sug));
            });
            content.appendChild(sugRow);
        }

        // Tier 1: Syntactic Discord
        if (reasoning.syntactic_breakdown) {
            const sb = reasoning.syntactic_breakdown;
            const tier1 = el('div', 'diag-tier diag-tier-syntax');
            const titleRow = el('div', 'diag-tier-title');
            titleRow.appendChild(el('span', null, '1. Syntactic Clause Structure'));
            titleRow.appendChild(el('span', 'badge-tag', sb.clause_type || 'Main Clause'));
            tier1.appendChild(titleRow);

            if (sb.structural_rule) {
                tier1.appendChild(el('div', null, sb.structural_rule));
            }

            const grid = el('div', 'syntax-grid');
            if (sb.subject_phrase) {
                grid.appendChild(el('span', 'syntax-label', 'Subject:'));
                grid.appendChild(el('span', 'syntax-val', sb.subject_phrase));
            }
            if (sb.predicate_verb) {
                grid.appendChild(el('span', 'syntax-label', 'Predicate:'));
                grid.appendChild(el('span', 'syntax-val', sb.predicate_verb));
            }
            if (sb.problematic_form) {
                grid.appendChild(el('span', 'syntax-label', 'Observed:'));
                grid.appendChild(el('span', 'syntax-val', sb.problematic_form));
            }
            if (sb.standard_form) {
                grid.appendChild(el('span', 'syntax-label', 'Standard:'));
                grid.appendChild(el('span', 'syntax-val', sb.standard_form));
            }
            tier1.appendChild(grid);
            content.appendChild(tier1);
        }

        // Tier 2: Classical Latin & Greek Rule
        if (reasoning.latin_greek_rule) {
            const lgr = reasoning.latin_greek_rule;
            const tier2 = el('div', 'diag-tier diag-tier-classical');
            const titleRow = el('div', 'diag-tier-title');
            titleRow.appendChild(el('span', null, '2. Classical Etymology & Latin/Greek Concord'));
            titleRow.appendChild(el('span', 'badge-tag', 'Archival Standard'));
            tier2.appendChild(titleRow);

            if (lgr.etymological_origin) {
                const origin = el('div', 'classical-rule-text');
                origin.innerHTML = `<strong>Root Origin:</strong> ${lgr.etymological_origin}`;
                tier2.appendChild(origin);
            }
            if (lgr.rule_principle) {
                const principle = el('div', 'classical-rule-text mt-xs');
                principle.textContent = lgr.rule_principle;
                tier2.appendChild(principle);
            }
            if (lgr.academic_mandate) {
                const mandate = el('div', 'classical-mandate');
                mandate.innerHTML = `<span>🏛️ <strong>Editorial Mandate:</strong> ${lgr.academic_mandate}</span>`;
                tier2.appendChild(mandate);
            }
            content.appendChild(tier2);
        }

        // Tier 3: Reviewer & Editorial Perception Impact
        if (reasoning.reviewer_impact) {
            const ri = reasoning.reviewer_impact;
            const tier3 = el('div', 'diag-tier diag-tier-reviewer');
            const titleRow = el('div', 'diag-tier-title');
            titleRow.appendChild(el('span', null, '3. Peer Reviewer & Editorial Perception'));

            const sevClass = ri.severity === 'HIGH' ? 'severity-pill--high' :
                             ri.severity === 'MEDIUM' ? 'severity-pill--med' : 'severity-pill--low';
            titleRow.appendChild(el('span', `severity-pill ${sevClass}`, `Severity: ${ri.severity || 'STANDARD'}`));
            tier3.appendChild(titleRow);

            if (ri.desk_reject_risk) {
                const risk = el('div', 'mt-xs', '⚠️ High correlation with desk-reject annotations or adverse reviewer scoring.');
                risk.style.fontWeight = '700';
                tier3.appendChild(risk);
            }
            if (ri.editorial_perception) {
                const desc = el('div', 'mt-xs', ri.editorial_perception);
                tier3.appendChild(desc);
            }
            content.appendChild(tier3);
        }

        // Tier 4: Contextual Tense & Aspect Options
        if (reasoning.tense_alternatives && reasoning.tense_alternatives.length > 0) {
            const tier4 = el('div', 'diag-tier diag-tier-tense');
            const titleRow = el('div', 'diag-tier-title');
            titleRow.appendChild(el('span', null, '4. Discourse Section Tense Choices'));
            titleRow.appendChild(el('span', 'badge-tag', 'Section Contextualized'));
            tier4.appendChild(titleRow);

            const tenseList = el('div', 'tense-list');
            reasoning.tense_alternatives.forEach(t => {
                const opt = el('div', 'tense-option');
                opt.appendChild(el('span', 'tense-label', t.label + ':'));
                opt.appendChild(el('span', 'tense-form', `"${t.form}"`));
                if (t.context) {
                    opt.appendChild(el('span', 'tense-context', t.context));
                }
                tenseList.appendChild(opt);
            });
            tier4.appendChild(tenseList);
            content.appendChild(tier4);
        }

        // Tier 5: On-Demand Deep SHAP Attribution
        const shapRow = el('div', 'shap-row');
        const shapBtn = el('button', 'btn-shap', 'Inspect Deep SHAP Shapley Attributions');
        const shapOutput = el('div', 'shap-output hidden');

        shapBtn.addEventListener('click', async () => {
            shapBtn.disabled = true;
            shapBtn.textContent = 'Computing Shapley values...';
            try {
                const resp = await fetch('/api/proofread/explain-shap', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ sentence: item.sentence })
                });
                const data = await resp.json();
                shapOutput.classList.remove('hidden');
                shapOutput.replaceChildren();

                if (data.available && data.tokens) {
                    const table = el('table', 'shap-table');
                    const thead = el('thead');
                    thead.innerHTML = '<tr><th style="text-align:left;padding:4px 8px;">Token</th><th style="text-align:right;padding:4px 8px;">Shapley Value (Error Attribution)</th></tr>';
                    table.appendChild(thead);

                    const tbody = el('tbody');
                    data.tokens.forEach((tok, i) => {
                        const val = data.shap_values[i];
                        const tr = el('tr');
                        tr.appendChild(el('td', 'code-font', tok));
                        const valTd = el('td', val > 0 ? 'shap-positive' : 'shap-negative', (val > 0 ? '+' : '') + val.toFixed(4));
                        tr.appendChild(valTd);
                        tbody.appendChild(tr);
                    });
                    table.appendChild(tbody);
                    shapOutput.appendChild(table);
                } else {
                    shapOutput.appendChild(el('p', 'hint', data.error || 'SHAP explainer unavailable.'));
                }
            } catch (e) {
                shapOutput.classList.remove('hidden');
                shapOutput.textContent = 'Error computing SHAP values: ' + e.message;
            } finally {
                shapBtn.textContent = 'Inspect Deep SHAP Shapley Attributions';
                shapBtn.disabled = false;
            }
        });

        shapRow.appendChild(shapBtn);
        shapRow.appendChild(shapOutput);
        content.appendChild(shapRow);

        details.appendChild(content);
        return details;
    }

    // Creates Complete Rich Proofread Item Card
    function createProofreadItem(item, idx) {
        const li = el('div', `proofread-item ${item.verdict || 'unchecked'}`);
        li.dataset.index = idx;

        // Header with Page marker and Verdict Badge
        const meta = el('div', 'proofread-meta');
        meta.appendChild(el('span', `proofread-badge ${item.verdict}`, (item.verdict || 'UNCHECKED').toUpperCase()));

        if (item.confidence !== null && item.confidence !== undefined) {
            meta.appendChild(el('span', 'confidence', `Confidence: ${(item.confidence * 100).toFixed(1)}%`));
        }
        if (item.page) {
            meta.appendChild(el('span', 'page-marker-badge', `Page ${item.page}`));
        }
        if (item.note) {
            meta.appendChild(el('span', 'note', item.note));
        }
        li.appendChild(meta);

        // Sentence text with token saliency heatmap
        const sentenceDiv = el('div', `proofread-sentence ${isSerifMode ? 'manuscript-serif' : ''}`);
        if (item.attributions && item.attributions.length > 0 && item.verdict === 'error') {
            sentenceDiv.append('"');
            item.attributions.forEach((attr, wordIdx) => {
                const span = el('span', 'heatmap-word', attr.word);
                if (attr.importance > 0.12) {
                    const alpha = Math.min(0.85, Math.max(0.18, attr.importance * 0.65));
                    span.style.backgroundColor = `rgba(231, 76, 60, ${alpha})`;
                    span.style.borderRadius = '3px';
                    span.style.padding = '1px 4px';
                    span.title = `Error Attribution: ${(attr.importance * 100).toFixed(0)}%`;
                }
                sentenceDiv.appendChild(span);
                if (wordIdx < item.attributions.length - 1) {
                    sentenceDiv.appendChild(document.createTextNode(' '));
                }
            });
            sentenceDiv.append('"');
        } else {
            sentenceDiv.textContent = `"${item.sentence}"`;
        }
        li.appendChild(sentenceDiv);

        // Rich Multi-Tiered Linguistic Diagnostic Drawer
        if (item.reasoning && item.verdict === 'error') {
            li.appendChild(renderDiagnosticDrawer(item.reasoning, item));
        }

        // Context-Grounded Recommended Sentence Card
        if (item.recommendation && item.verdict === 'error') {
            const recCard = el('div', 'recommendation-card');
            const recHeader = el('div', 'recommendation-header');

            const badgeGroup = el('div', 'rec-header-left');
            badgeGroup.appendChild(el('span', 'recommendation-badge', 'Context-Grounded Replacement'));
            if (item.recommendation.grounding_chip) {
                const chip = el('span', 'grounding-chip', `🌿 ${item.recommendation.grounding_chip}`);
                chip.title = 'Grounding context derived from manuscript title, section, and neighbor sentences';
                badgeGroup.appendChild(chip);
            }
            recHeader.appendChild(badgeGroup);

            // Diff View Toggle Button
            const toggleDiffBtn = el('button', 'btn-diff-toggle', 'Switch to Split Diff');
            recHeader.appendChild(toggleDiffBtn);
            recCard.appendChild(recHeader);

            // Replacement Sentence
            const recSentence = el('div', `recommendation-sentence ${isSerifMode ? 'manuscript-serif' : ''}`);
            recSentence.appendChild(el('span', 'rec-quote', `"${item.recommendation.replacement}"`));
            recCard.appendChild(recSentence);

            // Word Diff Container (Inline vs Split state)
            let isSplitDiff = false;
            let diffContainer = null;

            function updateDiffView() {
                if (diffContainer) diffContainer.remove();
                if (isSplitDiff) {
                    diffContainer = renderSplitDiff(item.sentence, item.recommendation.replacement);
                    toggleDiffBtn.textContent = 'Switch to Inline Diff';
                } else {
                    diffContainer = renderInlineDiff(item.recommendation.diff || []);
                    toggleDiffBtn.textContent = 'Switch to Split Diff';
                }
                recSentence.after(diffContainer);
            }

            if (item.recommendation.diff && item.recommendation.diff.length > 0) {
                updateDiffView();
                toggleDiffBtn.addEventListener('click', () => {
                    isSplitDiff = !isSplitDiff;
                    updateDiffView();
                });
            } else {
                toggleDiffBtn.style.display = 'none';
            }

            // Action Toolbar
            const actRow = el('div', 'rec-actions');

            // 1. Copy Replacement
            const copyBtn = el('button', 'btn-rec-action', 'Copy Replacement');
            copyBtn.addEventListener('click', async () => {
                try {
                    await navigator.clipboard.writeText(item.recommendation.replacement);
                    copyBtn.textContent = '✓ Copied to Clipboard!';
                    setTimeout(() => { copyBtn.textContent = 'Copy Replacement'; }, 2000);
                } catch (e) {
                    copyBtn.textContent = '✓ Ready to select';
                }
            });
            actRow.appendChild(copyBtn);

            // 2. Apply In-Place in manuscript text
            const applyBtn = el('button', 'btn-rec-action', 'Apply In-Place');
            applyBtn.title = 'Replaces the sentence directly inside the manuscript textarea';
            applyBtn.addEventListener('click', () => {
                applyInPlaceReplacement(item.sentence, item.recommendation.replacement);
                applyBtn.textContent = '✓ Applied!';
                setTimeout(() => { applyBtn.textContent = 'Apply In-Place'; }, 2000);
            });
            actRow.appendChild(applyBtn);

            // 3. Verification Badge
            if (item.recommendation.is_acceptable) {
                const statusTag = el('span', 'rec-status-tag tag-verified', '✓ Formally Verified (DistilBERT Acceptable)');
                actRow.appendChild(statusTag);
            }

            recCard.appendChild(actRow);
            li.appendChild(recCard);
        }

        return li;
    }

    // Filter Sentences
    function filterResults(results, filterVal) {
        if (!results) return [];
        if (filterVal === 'errors') {
            return results.filter(r => r.verdict === 'error');
        }
        if (filterVal === 'acceptable') {
            return results.filter(r => r.verdict === 'acceptable');
        }
        return results;
    }

    // Summary Plaque Renderer
    function renderSummaryPlaque(summary) {
        if (!elements.summaryDiv) return;
        elements.summaryDiv.replaceChildren();

        const total = summary.total_sentences || 0;
        const flagged = summary.flagged_sentences || 0;
        const acceptable = total - flagged;

        const p = el('div', 'summary-content');
        p.innerHTML = `
            <strong>Total Sentences:</strong> ${total} &nbsp;|&nbsp;
            <strong style="color: #e74c3c;">Flagged Issues:</strong> ${flagged} &nbsp;|&nbsp;
            <strong style="color: #27ae60;">Acceptable:</strong> ${acceptable} &nbsp;|&nbsp;
            <strong>Model:</strong> ${summary.model_available ? '<span style="color:#27ae60;">Federated DistilBERT</span>' : '<span style="color:#f39c12;">Heuristic Fallback</span>'}
        `;
        elements.summaryDiv.appendChild(p);
    }

    // Render Text Results
    async function renderTextAudit(data) {
        currentSessionData = { type: 'text', data };
        renderSummaryPlaque(data.summary);
        if (elements.sectionToc) elements.sectionToc.replaceChildren();

        const filterVal = elements.filterSelect ? elements.filterSelect.value : 'errors';
        const filtered = filterResults(data.results, filterVal);

        elements.resultsList.replaceChildren();
        if (filtered.length === 0) {
            elements.resultsList.appendChild(el('div', 'empty-state', `No sentences match current filter (${filterVal}).`));
            return;
        }

        await renderCardsProgressively(elements.resultsList, filtered, (item, idx) => createProofreadItem(item, idx));
    }

    // Render PDF Results with Section TOC
    async function renderPdfAudit(data) {
        currentSessionData = { type: 'pdf', data };
        renderSummaryPlaque(data.summary);

        if (elements.warningsList) {
            elements.warningsList.replaceChildren();
            (data.document.warnings || []).forEach(w => {
                elements.warningsList.appendChild(el('li', null, w));
            });
        }

        // Build Table of Contents Bar
        if (elements.sectionToc) {
            elements.sectionToc.replaceChildren();
            (data.sections || []).forEach((sec, idx) => {
                const errorCount = sec.results.filter(r => r.verdict === 'error').length;
                const pill = el('a', 'toc-pill');
                pill.href = `#sec-${idx}`;
                pill.appendChild(el('span', null, `${sec.heading} (p.${sec.page})`));
                if (errorCount > 0) {
                    pill.appendChild(el('span', 'toc-error-badge', `${errorCount} flags`));
                } else if (sec.proofread) {
                    pill.appendChild(el('span', 'toc-ok-badge', '✓ clean'));
                }
                pill.addEventListener('click', (e) => {
                    e.preventDefault();
                    const target = document.getElementById(`sec-${idx}`);
                    if (target) target.scrollIntoView({ behavior: 'smooth', block: 'start' });
                });
                elements.sectionToc.appendChild(pill);
            });
        }

        // Render Section Blocks
        elements.resultsList.replaceChildren();
        const filterVal = elements.filterSelect ? elements.filterSelect.value : 'errors';

        for (let sIdx = 0; sIdx < (data.sections || []).length; sIdx++) {
            const section = data.sections[sIdx];
            const filtered = filterResults(section.results, filterVal);
            if (filtered.length === 0 && filterVal !== 'all') continue;

            const secBlock = el('div', 'section-block');
            secBlock.id = `sec-${sIdx}`;

            const headRow = el('div', 'section-heading-row');
            const heading = el(section.level > 1 ? 'h4' : 'h3', 'section-heading', section.heading);
            heading.appendChild(el('span', 'page-marker-badge', `Page ${section.page}`));
            headRow.appendChild(heading);

            if (!section.proofread) {
                headRow.appendChild(el('span', 'badge-tag', 'Excluded Section (References/Front-Matter)'));
            }
            secBlock.appendChild(headRow);

            const cardContainer = el('div', 'section-cards');
            await renderCardsProgressively(cardContainer, filtered, (item, i) => createProofreadItem(item, i));
            secBlock.appendChild(cardContainer);
            elements.resultsList.appendChild(secBlock);
        }
    }

    // Export Handlers
    function exportMarkdownDiff() {
        if (!currentSessionData) {
            alert('No audit session to export yet. Please analyze text or a PDF first.');
            return;
        }
        let md = `# LucidPaper Proofreading Audit Report\n\n`;
        md += `*Generated: ${new Date().toISOString()}*\n\n`;

        const items = currentSessionData.type === 'text' ?
            currentSessionData.data.results :
            currentSessionData.data.sections.flatMap(s => s.results);

        items.filter(r => r.verdict === 'error').forEach((item, i) => {
            md += `### Issue ${i + 1}: ${item.reasoning ? item.reasoning.category : 'Linguistic Anomaly'}\n\n`;
            md += `- **Original:** "${item.sentence}"\n`;
            if (item.recommendation) {
                md += `- **Replacement:** "${item.recommendation.replacement}"\n`;
            }
            if (item.reasoning && item.reasoning.explanation) {
                md += `- **Diagnostic Reason:** ${item.reasoning.explanation}\n`;
            }
            md += `\n---\n\n`;
        });

        const blob = new Blob([md], { type: 'text/markdown' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `LucidPaper-Audit-Report-${Date.now()}.md`;
        a.click();
    }

    function exportCleanManuscript() {
        if (!currentSessionData) {
            alert('No audit session to export yet.');
            return;
        }
        const items = currentSessionData.type === 'text' ?
            currentSessionData.data.results :
            currentSessionData.data.sections.flatMap(s => s.results);

        const cleanText = items.map(item => {
            if (item.verdict === 'error' && item.recommendation) {
                return item.recommendation.replacement;
            }
            return item.sentence;
        }).join(' ');

        const blob = new Blob([cleanText], { type: 'text/plain' });
        const a = document.createElement('a');
        a.href = URL.createObjectURL(blob);
        a.download = `LucidPaper-Corrected-Manuscript-${Date.now()}.txt`;
        a.click();
    }

    // Event Listeners Initialization
    function init() {
        // Sample loader
        if (elements.sampleBtn && elements.manuscriptText) {
            elements.sampleBtn.addEventListener('click', () => {
                elements.manuscriptText.value = SAMPLES.benchmark;
                updateCounter();
            });
        }

        // Live Counter
        if (elements.manuscriptText) {
            elements.manuscriptText.addEventListener('input', updateCounter);
            updateCounter();
        }

        // Font Switcher (Sans vs Serif)
        if (elements.fontToggleBtn) {
            elements.fontToggleBtn.addEventListener('click', () => {
                isSerifMode = !isSerifMode;
                elements.fontToggleBtn.textContent = isSerifMode ? 'Font: Publication Serif' : 'Font: Modern Sans';
                document.querySelectorAll('.proofread-sentence, .recommendation-sentence').forEach(node => {
                    if (isSerifMode) node.classList.add('manuscript-serif');
                    else node.classList.remove('manuscript-serif');
                });
            });
        }

        // Export Buttons
        if (elements.exportMdBtn) elements.exportMdBtn.addEventListener('click', exportMarkdownDiff);
        if (elements.exportCleanBtn) elements.exportCleanBtn.addEventListener('click', exportCleanManuscript);

        // Filter Switcher
        if (elements.filterSelect) {
            elements.filterSelect.addEventListener('change', () => {
                if (!currentSessionData) return;
                if (currentSessionData.type === 'text') renderTextAudit(currentSessionData.data);
                else renderPdfAudit(currentSessionData.data);
            });
        }

        // Analyze Manuscript Text
        if (elements.analyzeBtn && elements.manuscriptText) {
            elements.analyzeBtn.addEventListener('click', async () => {
                const text = elements.manuscriptText.value.trim();
                if (!text) {
                    alert('Please enter or paste manuscript text to audit.');
                    return;
                }

                elements.analyzeBtn.disabled = true;
                elements.analyzeBtn.textContent = 'Auditing via DistilBERT...';
                if (elements.summaryDiv) elements.summaryDiv.textContent = 'Auditing sentences with gradient saliency and paper grounding...';
                renderSkeletons(elements.resultsList, 3);

                try {
                    const resp = await fetch('/api/proofread', {
                        method: 'POST',
                        headers: { 'Content-Type': 'application/json' },
                        body: JSON.stringify({ text })
                    });
                    const data = await resp.json();
                    if (!resp.ok) {
                        elements.summaryDiv.textContent = data.error || 'Proofreading request failed.';
                        elements.resultsList.replaceChildren();
                        return;
                    }
                    await renderTextAudit(data);
                } catch (err) {
                    if (elements.summaryDiv) elements.summaryDiv.textContent = 'Error connecting to backend: ' + err.message;
                    elements.resultsList.replaceChildren();
                } finally {
                    elements.analyzeBtn.disabled = false;
                    elements.analyzeBtn.textContent = 'Analyze Manuscript Text';
                }
            });
        }

        // Drag & Drop for PDF Dropzone
        if (elements.pdfDropzone && elements.pdfFile) {
            ['dragenter', 'dragover'].forEach(evt => {
                elements.pdfDropzone.addEventListener(evt, (e) => {
                    e.preventDefault();
                    elements.pdfDropzone.classList.add('drag-over');
                });
            });
            ['dragleave', 'drop'].forEach(evt => {
                elements.pdfDropzone.addEventListener(evt, (e) => {
                    e.preventDefault();
                    elements.pdfDropzone.classList.remove('drag-over');
                });
            });
            elements.pdfDropzone.addEventListener('drop', (e) => {
                const files = e.dataTransfer.files;
                if (files.length > 0 && files[0].name.toLowerCase().endsWith('.pdf')) {
                    elements.pdfFile.files = files;
                    showFileInfo(files[0]);
                }
            });
            elements.pdfFile.addEventListener('change', () => {
                if (elements.pdfFile.files.length > 0) {
                    showFileInfo(elements.pdfFile.files[0]);
                }
            });
        }

        function showFileInfo(file) {
            if (!elements.pdfFileInfo) return;
            const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
            elements.pdfFileInfo.innerHTML = `📄 <strong>${file.name}</strong> (${sizeMb} MB) <span style="margin-left: 6px; color: #16a34a; font-weight: 700;">● Ready to Audit</span>`;
            elements.pdfFileInfo.style.display = 'inline-block';
        }

        // Analyze PDF Manuscript
        if (elements.analyzePdfBtn && elements.pdfFile) {
            elements.analyzePdfBtn.addEventListener('click', async () => {
                const file = elements.pdfFile.files[0];
                if (!file) {
                    alert('Please select a PDF file first.');
                    return;
                }

                elements.analyzePdfBtn.disabled = true;
                elements.analyzePdfBtn.innerHTML = '<span class="pdf-stage-spinner" style="margin-right: 6px;"></span> Auditing PDF...';
                if (elements.pdfDropzone) elements.pdfDropzone.classList.add('dropzone-scanning');
                if (elements.summaryDiv) elements.summaryDiv.textContent = `Extracting structure and auditing ${file.name}...`;

                const loader = createPdfLoadingAnimation(elements.resultsList, file);

                const form = new FormData();
                form.append('file', file);

                try {
                    const resp = await fetch('/api/proofread/pdf', {
                        method: 'POST',
                        body: form
                    });
                    const data = await resp.json();
                    if (!resp.ok) {
                        loader.error(data.error || 'PDF audit failed.');
                        elements.summaryDiv.textContent = data.error || 'PDF audit failed.';
                        return;
                    }
                    loader.finish();
                    await new Promise(resolve => setTimeout(resolve, 250)); // Satisfying transition
                    await renderPdfAudit(data);
                } catch (err) {
                    loader.error(err.message);
                    if (elements.summaryDiv) elements.summaryDiv.textContent = 'Error during PDF audit: ' + err.message;
                } finally {
                    if (elements.pdfDropzone) elements.pdfDropzone.classList.remove('dropzone-scanning');
                    elements.analyzePdfBtn.disabled = false;
                    elements.analyzePdfBtn.textContent = 'Upload & Audit PDF';
                }
            });
        }

        // Check Model Status on load
        fetch('/api/proofread/status')
            .then(r => r.json())
            .then(st => {
                if (elements.modelStatusText) {
                    if (st.model_loaded) {
                        elements.modelStatusText.textContent = `Federated DistilBERT Ready (${st.device || 'CPU'})`;
                    } else {
                        elements.modelStatusText.textContent = 'Heuristic Mode (Model Offline)';
                    }
                }
            })
            .catch(() => {});
    }

    // Initialize when DOM is ready
    if (document.readyState === 'loading') {
        document.addEventListener('DOMContentLoaded', init);
    } else {
        init();
    }
})();
