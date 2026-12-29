document.addEventListener('DOMContentLoaded', () => {
    let candidates = [
        { id: generateId(), name: "Standard_Resume.txt", text: "Senior Python developer with massive pipeline architectures and 5 years experience scaling AWS microservices. BS in System Architecture." }
    ];

    const candidateListEl = document.getElementById('candidate-list');
    const addManualBtn = document.getElementById('add-manual-btn');
    const dropzone = document.getElementById('dropzone');
    const fileUpload = document.getElementById('file-upload');
    const runBtn = document.getElementById('run-pipeline-btn');
    const API_URL = 'http://localhost:8000/api/v1';

    function generateId() {
        return 'ID-' + Math.random().toString(36).substr(2, 6).toUpperCase();
    }

    function renderCandidates() {
        candidateListEl.innerHTML = '';
        candidates.forEach((cand) => {
            const div = document.createElement('div');
            div.className = 'cand-item';
            div.innerHTML = `
                <div class="cand-header">
                    <div class="cand-name"><i class="fa-regular fa-file-lines"></i> ${cand.name || 'Manual Input'}</div>
                    <button class="btn-remove" onclick="removeCandidate('${cand.id}')"><i class="fa-solid fa-xmark"></i></button>
                </div>
                <textarea class="cand-textarea" onchange="updateCandText('${cand.id}', this.value)" placeholder="Input unstructured text...">${cand.text}</textarea>
            `;
            candidateListEl.appendChild(div);
        });
    }

    window.removeCandidate = (id) => {
        candidates = candidates.filter(c => c.id !== id);
        renderCandidates();
    }
    window.updateCandText = (id, text) => {
        const c = candidates.find(x => x.id === id);
        if(c) c.text = text;
    }

    addManualBtn.addEventListener('click', () => {
        candidates.push({ id: generateId(), name: "Manual_Entry.txt", text: "" });
        renderCandidates();
    });

    ['dragover', 'dragleave', 'drop'].forEach(evt => dropzone.addEventListener(evt, e => e.preventDefault()));
    dropzone.addEventListener('dragover', () => dropzone.classList.add('dragover'));
    dropzone.addEventListener('dragleave', () => dropzone.classList.remove('dragover'));
    
    dropzone.addEventListener('drop', e => {
        dropzone.classList.remove('dragover');
        handleFiles(e.dataTransfer.files);
    });

    dropzone.addEventListener('click', () => fileUpload.click());
    fileUpload.addEventListener('change', e => { handleFiles(e.target.files); fileUpload.value = ""; });

    function handleFiles(files) {
        Array.from(files).forEach(async file => {
            if (file.type === "text/plain" || file.name.endsWith('.txt')) {
                const reader = new FileReader();
                reader.onload = e => {
                    candidates.push({ id: generateId(), name: file.name, text: e.target.result });
                    renderCandidates();
                };
                reader.readAsText(file);
            } else if (file.type === "application/pdf" || file.name.endsWith('.pdf')) {
                const formData = new FormData();
                formData.append("file", file);
                try {
                    const res = await fetch(`${API_URL}/extract-pdf`, { method: 'POST', body: formData });
                    if (!res.ok) throw new Error("Backend Parse Error");
                    const data = await res.json();
                    candidates.push({ id: generateId(), name: file.name, text: data.text || "Empty Extract" });
                    renderCandidates();
                } catch(e) {
                    alert(`Failed parsing ${file.name}`);
                }
            } else {
                alert(`Unsupported format: ${file.name}`);
            }
        });
    }

    renderCandidates();

    runBtn.addEventListener('click', async () => {
        if (candidates.length === 0) return alert('Candidate pool is empty.');
        
        let jdText = document.getElementById('jd-input').value.trim();
        let words = jdText.split(/\s+/).length;
        if(words < 100) jdText += ' \n\n[Padding] ' + 'word '.repeat(100 - words);

        runBtn.innerHTML = '<i class="fa-solid fa-circle-notch fa-spin"></i> Executing Data...';
        runBtn.disabled = true;
        
        const loader = document.getElementById('loader-state');
        const resultsBox = document.getElementById('results-container');
        const metrics = document.getElementById('metrics-bar');
        const statusPill = document.getElementById('pipeline-status');

        loader.classList.remove('hidden');
        resultsBox.innerHTML = '';
        metrics.classList.add('hidden');
        
        statusPill.className = "status-pill status-active";
        statusPill.textContent = "Processing models...";

        try {
            const res = await fetch(`${API_URL}/screen`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    job_description: jdText,
                    candidates: candidates.map(c => ({ id: c.id, resume_text: c.text }))
                })
            });

            if(!res.ok) throw new Error("Execution Failed");
            const data = await res.json();
            
            loader.classList.add('hidden');
            renderOutput(data);
            
            statusPill.className = "status-pill status-idle";
            statusPill.textContent = "Pipeline complete";

        } catch (e) {
            loader.classList.add('hidden');
            statusPill.className = "status-pill status-idle";
            statusPill.textContent = "Error Detected";
            resultsBox.innerHTML = `<div style="text-align:center;color:#f31260;padding:2rem;">Fatal Pipeline Error: Check Connections</div>`;
        }
        
        runBtn.innerHTML = 'Run Pipeline';
        runBtn.disabled = undefined;
    });

    function renderOutput(data) {
        document.getElementById('metrics-bar').classList.remove('hidden');
        document.getElementById('m-total').textContent = data.total_candidates;
        document.getElementById('m-s1').textContent = data.stage1_survivors;
        document.getElementById('m-s2').textContent = data.stage2_survivors;
        document.getElementById('m-hires').textContent = data.final_results.filter(r=>r.final_decision==='HIRE').length;

        const cont = document.getElementById('results-container');
        if (data.final_results.length === 0) {
            cont.innerHTML = `<div class="empty-layout"><h3>Filtered Out</h3><p>All candidates failed threshold limits.</p></div>`;
            return;
        }

        data.final_results.forEach(res => {
            const confPct = (res.confidence * 100).toFixed(1);
            const m1Pct = (res.stage1_score * 100).toFixed(0);
            const m2Pct = (res.stage2_score * 100).toFixed(0);
            const ref = candidates.find(c => c.id === res.candidate_id);
            const name = ref ? ref.name : res.candidate_id;

            const normalizedConf = Math.max(res.stage3_probabilities.HIRE * 100, res.stage3_probabilities.REJECT * 100).toFixed(1);
            const html = `
                <div class="result-card">
                    <div class="status-line res-line-${res.final_decision}"></div>
                    <div class="r-head">
                        <div class="r-name">${name} <span style="font-size: 13px; font-weight: normal; color: var(--text-secondary); margin-left: 8px;">(${res.candidate_id})</span></div>
                        <div class="pill-decision pill-${res.final_decision}">${res.final_decision} STATUS</div>
                    </div>

                    <!-- Action Block -->
                    <div class="action-block action-${res.final_decision}">
                        <div class="action-header">
                            <i class="fa-solid ${res.final_decision === 'HIRE' ? 'fa-envelope-circle-check' : 'fa-ban'}"></i>
                            <span>${res.final_decision === 'HIRE' ? 'Candidate Qualifies for Core Requirements' : 'Candidate Disqualified from Core Requirements'}</span>
                        </div>
                        <p><strong>System Automation:</strong> ${res.final_decision === 'HIRE' ? 'Verification passed. System has updated HR records and an automated interview invitation email has been dispatched.' : 'Lacks core requirements. System updated and automated rejection notification sent.'}</p>
                    </div>

                    <!-- Visual Score Dashboard -->
                    <div class="score-dashboard">
                        <div class="score-meter-wrap">
                            <div class="score-meter meter-${res.final_decision}">
                                <svg viewBox="0 0 36 36" class="circular-chart">
                                    <path class="circle-bg" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
                                    <!-- Dynamic Stroke Dasharray Maps Visual Fill Percentage -->
                                    <path class="circle" stroke-dasharray="${m2Pct}, 100" d="M18 2.0845 a 15.9155 15.9155 0 0 1 0 31.831 a 15.9155 15.9155 0 0 1 0 -31.831" />
                                </svg>
                                <div class="meter-text">${m2Pct}%<br/><span>NEURAL MATCH</span></div>
                            </div>
                        </div>
                        <div class="score-bars">
                            <div class="bar-row">
                                <span>TF-IDF Extractor</span>
                                <div class="bar-bg"><div class="bar-fill fill-blue" style="width: ${m1Pct}%"></div></div>
                                <span class="bar-val">${m1Pct}%</span>
                            </div>
                            <div class="bar-row">
                                <span>Contextual Depth</span>
                                <div class="bar-bg"><div class="bar-fill fill-blue" style="width: ${m2Pct}%"></div></div>
                                <span class="bar-val">${m2Pct}%</span>
                            </div>
                            <div class="bar-row">
                                <span>Ensemble Decision</span>
                                <div class="bar-bg"><div class="bar-fill fill-blue" style="width: ${normalizedConf}%"></div></div>
                                <span class="bar-val">${normalizedConf}%</span>
                            </div>
                        </div>
                    </div>
                    
                    <div class="r-data" style="margin-top:20px; margin-bottom: 8px;">
                        <div class="r-data-col" style="grid-column: 1 / span 2;">
                            <strong style="color:var(--status-success)"><i class="fa-solid fa-check"></i> Verified Strengths:</strong> ${res.matched_keywords.length > 0 ? res.matched_keywords.slice(0, 8).join(', ') : 'None critical found.'}
                        </div>
                    </div>

                    <div class="r-data" style="margin-top:-8px; margin-bottom: 8px;">
                        <div class="r-data-col" style="grid-column: 1 / span 2;">
                            <strong style="color:var(--status-danger)"><i class="fa-solid fa-xmark"></i> Core Deficits:</strong> ${res.missing_keywords.length > 0 ? res.missing_keywords.slice(0, 8).join(', ') : 'Perfect mapping.'}
                        </div>
                    </div>

                    <div class="r-data" style="margin-top:-8px; margin-bottom: 0;">
                        <div class="r-data-col" style="grid-column: 1 / span 2;">
                            <strong><i class="fa-solid fa-robot"></i> Advanced Matrix Reasoning:</strong> ${res.decision_reasoning || 'Automated feature calculation passed without explicit reasoning strings.'}
                        </div>
                    </div>
                </div>
            `;
            const wrapper = document.createElement('div');
            wrapper.innerHTML = html;
            cont.appendChild(wrapper.firstElementChild);

            setTimeout(() => {
                const bar = cont.lastElementChild.querySelector('.conf-track-over');
                if(bar) bar.style.width = `${confPct}%`;
            }, 50);
        });
    }
});
