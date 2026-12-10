async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { 'Accept': 'application/json', ...(options.headers || {}) },
    ...options,
  });
  const contentType = res.headers.get('content-type') || '';
  let data;
  if (contentType.includes('application/json')) {
    data = await res.json();
  } else {
    data = await res.text();
  }
  if (!res.ok) {
    const msg = (data && data.detail) ? data.detail : (typeof data === 'string' ? data : 'Request failed');
    throw new Error(msg);
  }
  return data;
}

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
}

function fmtDateTime(iso) {
  if (!iso) return '-';
  const d = new Date(iso);
  if (isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

function badge(status) {
  const s = (status || '').toLowerCase();
  let cls = 'bg-secondary';
  if (s === 'present' || s === 'recognized') cls = 'bg-success';
  else if (s === 'late') cls = 'bg-warning text-dark';
  else if (s === 'absent' || s === 'unknown' || s === 'low_confidence_or_unknown') cls = 'bg-danger';
  else if (s === 'excused') cls = 'bg-info text-dark';
  return `<span class="badge ${cls}">${esc(status)}</span>`;
}

// ---------------- Dashboard ----------------
async function loadStats() {
  try {
    const s = await api('/attendance/stats');
    document.getElementById('stat-total').textContent = s.total_students ?? 0;
    document.getElementById('stat-present').textContent = s.present_today ?? 0;
    document.getElementById('stat-absent').textContent = s.absent_today ?? 0;
    document.getElementById('stat-rate').textContent = `${s.attendance_rate ?? 0}%`;
  } catch (e) {
    console.error(e);
  }
}

async function loadRecentAttendance() {
  const tbody = document.getElementById('recent-attendance-body');
  if (!tbody) return;
  try {
    const rows = await api('/attendance/');
    const recent = rows.slice(0, 10);
    if (!recent.length) {
      tbody.innerHTML = '<tr><td colspan="5" class="text-muted">No attendance records yet.</td></tr>';
      return;
    }
    tbody.innerHTML = recent.map(r => `
      <tr>
        <td>${esc(fmtDateTime(r.timestamp))}</td>
        <td>${esc(r.student_name)} <span class="text-muted small">(${esc(r.student_code)})</span></td>
        <td>${esc(r.course_code)}</td>
        <td>${badge(r.status)}</td>
        <td>${r.confidence != null ? Number(r.confidence).toFixed(3) : '-'}</td>
      </tr>
    `).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="5" class="text-danger">Error: ${esc(e.message)}</td></tr>`;
  }
}

// ---------------- Students page ----------------
async function loadStudents() {
  const tbody = document.getElementById('students-body');
  if (!tbody) return;
  try {
    const students = await api('/students/');
    if (!students.length) {
      tbody.innerHTML = '<tr><td colspan="6" class="text-muted">No students registered yet.</td></tr>';
      return;
    }
    const rows = await Promise.all(students.map(async (s) => {
      let embCount = '-';
      try {
        const c = await api(`/students/${encodeURIComponent(s.student_id)}/embeddings/count`);
        embCount = c.embeddings;
      } catch (_) {}
      return `
        <tr>
          <td><code>${esc(s.student_id)}</code></td>
          <td>${esc(s.full_name)}</td>
          <td>${esc(s.email || '-')}</td>
          <td>${esc(s.registration_number || '-')}</td>
          <td>${esc(embCount)}</td>
          <td>
            <button class="btn btn-sm btn-outline-danger" onclick="deleteStudent('${esc(s.student_id)}')">Delete</button>
          </td>
        </tr>`;
    }));
    tbody.innerHTML = rows.join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="6" class="text-danger">Error: ${esc(e.message)}</td></tr>`;
  }
}

async function onCreateStudent(e) {
  e.preventDefault();
  const msg = document.getElementById('student-form-msg');
  msg.textContent = '';
  const payload = {
    student_id: document.getElementById('student_id').value.trim(),
    full_name: document.getElementById('full_name').value.trim(),
    email: document.getElementById('email').value.trim() || null,
    registration_number: document.getElementById('registration_number').value.trim() || null,
  };
  try {
    await api('/students/', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
    msg.className = 'small mt-2 text-success';
    msg.textContent = 'Student registered successfully.';
    e.target.reset();
    loadStudents();
  } catch (err) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = err.message;
  }
}

async function onUploadImage(e) {
  e.preventDefault();
  const msg = document.getElementById('upload-msg');
  msg.className = 'small mt-2 text-muted';
  msg.textContent = 'Uploading and extracting embedding...';
  const studentId = document.getElementById('upload_student_id').value.trim();
  const fileInput = document.getElementById('upload_file');
  if (!fileInput.files.length) return;
  const form = new FormData();
  form.append('file', fileInput.files[0]);
  try {
    const res = await api(`/students/${encodeURIComponent(studentId)}/images`, { method: 'POST', body: form });
    msg.className = 'small mt-2 text-success';
    msg.textContent = `${res.message}. Embedding saved: ${res.embedding_saved}. ${res.note || ''}`;
    e.target.reset();
    loadStudents();
  } catch (err) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = err.message;
  }
}

async function deleteStudent(studentId) {
  if (!confirm(`Delete student ${studentId}? This removes embeddings and attendance records.`)) return;
  try {
    await api(`/students/${encodeURIComponent(studentId)}`, { method: 'DELETE' });
    loadStudents();
  } catch (e) {
    alert(e.message);
  }
}

async function loadCoursesIntoSelect() {
  const sel = document.getElementById('session_course_id');
  if (!sel) return;
  try {
    const courses = await api('/courses/');
    sel.innerHTML = '<option value="">Select course...</option>' + courses.map(c =>
      `<option value="${c.id}">${esc(c.course_code)} - ${esc(c.course_name)}</option>`
    ).join('');
  } catch (e) {
    console.error(e);
  }
}

async function onCreateCourse(e) {
  e.preventDefault();
  const msg = document.getElementById('setup-msg');
  try {
    await api('/courses/', {
      method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        course_code: document.getElementById('course_code').value.trim(),
        course_name: document.getElementById('course_name').value.trim(),
      })
    });
    msg.className = 'small mt-2 text-success';
    msg.textContent = 'Course created.';
    e.target.reset();
    loadCoursesIntoSelect();
  } catch (err) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = err.message;
  }
}

async function onCreateSession(e) {
  e.preventDefault();
  const msg = document.getElementById('setup-msg');
  const payload = {
    course_id: Number(document.getElementById('session_course_id').value),
    session_date: document.getElementById('session_date').value || null,
  };
  try {
    await api('/sessions/', { method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(payload) });
    msg.className = 'small mt-2 text-success';
    msg.textContent = 'Session created.';
    loadSessionsTable();
    loadCoursesIntoSelect();
  } catch (err) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = err.message;
  }
}

async function loadSessionsTable() {
  const tbody = document.getElementById('sessions-body');
  if (!tbody) return;
  try {
    const sessions = await api('/sessions/');
    if (!sessions.length) { tbody.innerHTML = '<tr><td colspan="4" class="text-muted">No sessions yet.</td></tr>'; return; }
    tbody.innerHTML = sessions.map(s => `
      <tr>
        <td>${s.id}</td>
        <td>${s.course_id}</td>
        <td>${esc(s.session_date)}</td>
        <td>${badge(s.status)}</td>
      </tr>`).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="4" class="text-danger">${esc(e.message)}</td></tr>`;
  }
}

// ---------------- Attendance reports ----------------
async function loadSessionsIntoReportFilter() {
  const sel = document.getElementById('report-session-filter');
  if (!sel) return;
  try {
    const sessions = await api('/sessions/');
    const current = sel.value;
    sel.innerHTML = '<option value="">All sessions</option>' + sessions.map(s =>
      `<option value="${s.id}">Session ${s.id} - course ${s.course_id} (${esc(s.session_date)})</option>`
    ).join('');
    sel.value = current;
  } catch (e) { console.error(e); }
}

async function loadAttendanceTable() {
  const tbody = document.getElementById('attendance-body');
  if (!tbody) return;
  const sessionId = document.getElementById('report-session-filter')?.value || '';
  const q = sessionId ? `?session_id=${encodeURIComponent(sessionId)}` : '';
  try {
    const rows = await api(`/attendance/${q}`);
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="9" class="text-muted">No attendance records found.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td>${r.id}</td>
        <td>${esc(fmtDateTime(r.timestamp))}</td>
        <td>${esc(r.course_code)}</td>
        <td><code>${esc(r.student_code)}</code></td>
        <td>${esc(r.student_name)}</td>
        <td>${badge(r.status)}</td>
        <td>${r.confidence != null ? Number(r.confidence).toFixed(3) : '-'}</td>
        <td>${esc(r.source)}</td>
        <td><button class="btn btn-sm btn-outline-primary" onclick="openCorrection(${r.id}, '${esc(r.status)}')">Correct</button></td>
      </tr>`).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="9" class="text-danger">${esc(e.message)}</td></tr>`;
  }
}

function openCorrection(id, status) {
  document.getElementById('corr-attendance-id').value = id;
  document.getElementById('corr-status').value = status || 'Present';
  document.getElementById('corr-note').value = '';
  document.getElementById('corr-msg').textContent = '';
  const modal = new bootstrap.Modal(document.getElementById('correctionModal'));
  modal.show();
}

async function submitCorrection() {
  const id = document.getElementById('corr-attendance-id').value;
  const status = document.getElementById('corr-status').value;
  const note = document.getElementById('corr-note').value;
  const msg = document.getElementById('corr-msg');
  try {
    await api(`/attendance/${encodeURIComponent(id)}`, {
      method: 'PUT',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ status, note })
    });
    msg.className = 'small text-success';
    msg.textContent = 'Updated.';
    loadAttendanceTable();
    setTimeout(() => {
      const el = document.getElementById('correctionModal');
      const m = bootstrap.Modal.getInstance(el);
      if (m) m.hide();
    }, 500);
  } catch (e) {
    msg.className = 'small text-danger';
    msg.textContent = e.message;
  }
}

// ---------------- Live recognition ----------------
let liveStream = null;
let autoTimer = null;

async function loadSessionsIntoLiveSelect() {
  const sel = document.getElementById('live-session-id');
  if (!sel) return;
  try {
    const sessions = await api('/sessions/');
    sel.innerHTML = '<option value="">Select a session...</option>' + sessions.map(s =>
      `<option value="${s.id}">Session ${s.id} (course ${s.course_id}, ${esc(s.session_date)}, ${esc(s.status)})</option>`
    ).join('');
  } catch (e) {
    console.error(e);
  }
}

async function startCamera() {
  const msg = document.getElementById('live-msg');
  try {
    liveStream = await openCameraStream();
    const video = document.getElementById('video');
    video.srcObject = liveStream;
    document.getElementById('btn-start-camera').disabled = true;
    document.getElementById('btn-stop-camera').disabled = false;
    document.getElementById('btn-capture').disabled = false;
    document.getElementById('btn-auto').disabled = false;
    setLiveStatus('Camera on', 'bg-success');
    msg.className = 'small mt-2 text-success';
    msg.textContent = 'Camera started. Select a session and capture a frame to recognize faces.';
  } catch (e) {
    setLiveStatus('Camera error', 'bg-danger');
    msg.className = 'small mt-2 text-danger';
    msg.textContent = e.message;
  }
}

function stopCamera() {
  if (autoTimer) { clearInterval(autoTimer); autoTimer = null; document.getElementById('btn-auto').textContent = 'Start Auto Mode'; }
  if (liveStream) {
    liveStream.getTracks().forEach(t => t.stop());
    liveStream = null;
  }
  const video = document.getElementById('video');
  video.srcObject = null;
  document.getElementById('btn-start-camera').disabled = false;
  document.getElementById('btn-stop-camera').disabled = true;
  document.getElementById('btn-capture').disabled = true;
  document.getElementById('btn-auto').disabled = true;
  setLiveStatus('Camera off', 'bg-secondary');
  clearOverlay();
}

function setLiveStatus(text, cls) {
  const el = document.getElementById('live-status');
  el.textContent = text;
  el.className = `badge ${cls}`;
}

function clearOverlay() {
  const overlay = document.getElementById('overlay');
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, overlay.width, overlay.height);
}

function drawBoxes(results, video) {
  const overlay = document.getElementById('overlay');
  const w = video.videoWidth;
  const h = video.videoHeight;
  if (!w || !h) return;
  overlay.width = w;
  overlay.height = h;
  const ctx = overlay.getContext('2d');
  ctx.clearRect(0, 0, w, h);
  ctx.lineWidth = Math.max(2, w / 300);
  ctx.font = `${Math.max(14, w / 50)}px sans-serif`;
  results.forEach(r => {
    if (!r.box) return;
    const [x, y, bw, bh] = r.box;
    const recognized = r.status === 'recognized';
    ctx.strokeStyle = recognized ? '#00ff66' : '#ff4444';
    ctx.fillStyle = recognized ? '#00ff66' : '#ff4444';
    ctx.strokeRect(x, y, bw, bh);
    const label = recognized ? `${r.full_name} (${Number(r.confidence).toFixed(2)})` : `Unknown (${Number(r.confidence || 0).toFixed(2)})`;
    const textW = ctx.measureText(label).width;
    ctx.fillRect(x, Math.max(0, y - 22), textW + 10, 22);
    ctx.fillStyle = '#000';
    ctx.fillText(label, x + 5, Math.max(16, y - 6));
  });
}

async function recognizeBlob(blob, sourceVideo) {
  const sessionId = document.getElementById('live-session-id').value;
  const msg = document.getElementById('live-msg');
  if (!sessionId) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = 'Select a session first.';
    return;
  }

  msg.className = 'small mt-2 text-muted';
  msg.textContent = 'Recognizing faces...';

  const form = new FormData();
  form.append('file', blob, blob.name || 'capture.jpg');

  try {
    const res = await api(`/attendance/recognize?session_id=${encodeURIComponent(sessionId)}`, { method: 'POST', body: form });
    renderRecognitionResults(res);
    if (sourceVideo && sourceVideo.videoWidth) {
      drawBoxes(res.results || [], sourceVideo);
    } else {
      clearOverlay();
    }
    msg.className = 'small mt-2 text-success';
    msg.textContent = `Detected ${res.faces_detected || 0} face(s).`;
    loadSessionLog();
    loadStats();
  } catch (e) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = 'Recognition error: ' + e.message;
  }
}

async function captureAndRecognize() {
  const msg = document.getElementById('live-msg');
  const video = document.getElementById('video');
  if (!video.videoWidth) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = 'Camera is not ready yet. Start the camera or use "Use Photo".';
    return;
  }

  const canvas = document.getElementById('capture-canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  const ctx = canvas.getContext('2d');
  ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

  const blob = await new Promise(resolve => canvas.toBlob(resolve, 'image/jpeg', 0.9));
  await recognizeBlob(blob, video);
}

async function recognizeFromPhoto(input) {
  const file = input.files && input.files[0];
  input.value = '';
  if (!file) return;
  const msg = document.getElementById('live-msg');
  if (!file.type || !file.type.startsWith('image/')) {
    msg.className = 'small mt-2 text-danger';
    msg.textContent = 'Please choose an image file.';
    return;
  }
  await recognizeBlob(file, null);
}

function renderRecognitionResults(res) {
  const summary = document.getElementById('recognition-summary');
  const tbody = document.getElementById('recognition-results-body');
  const results = res.results || [];
  summary.textContent = `Faces detected: ${res.faces_detected || 0} · Session: ${res.session_id}`;
  if (!results.length) {
    tbody.innerHTML = '<tr><td colspan="4" class="text-muted">No faces detected.</td></tr>';
    return;
  }
  tbody.innerHTML = results.map(r => `
    <tr>
      <td>${esc(r.full_name || 'Unknown')}</td>
      <td>${esc(r.student_id || '-')}</td>
      <td>${r.confidence != null ? Number(r.confidence).toFixed(3) : '-'}</td>
      <td>${badge(r.status)} ${r.attendance_marked ? '<span class="badge bg-primary ms-1">marked</span>' : ''}${r.timestamp ? `<div class="small text-muted mt-1">${esc(fmtDateTime(r.timestamp))}</div>` : ''}</td>
    </tr>
  `).join('');
}

async function loadSessionLog() {
  const tbody = document.getElementById('session-log-body');
  if (!tbody) return;
  const sessionId = document.getElementById('live-session-id').value;
  if (!sessionId) {
    tbody.innerHTML = '<tr><td colspan="4" class="text-muted">Select a session.</td></tr>';
    return;
  }
  try {
    const rows = await api(`/attendance/?session_id=${encodeURIComponent(sessionId)}`);
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="4" class="text-muted">No attendance marked yet.</td></tr>';
      return;
    }
    tbody.innerHTML = rows.map(r => `
      <tr>
        <td>${esc(fmtDateTime(r.timestamp))}</td>
        <td>${esc(r.student_name)} <span class="text-muted small">(${esc(r.student_code)})</span></td>
        <td>${badge(r.status)}</td>
        <td>${r.confidence != null ? Number(r.confidence).toFixed(3) : '-'}</td>
      </tr>
    `).join('');
  } catch (e) {
    tbody.innerHTML = `<tr><td colspan="4" class="text-danger">${esc(e.message)}</td></tr>`;
  }
}

function toggleAutoRecognize() {
  const btn = document.getElementById('btn-auto');
  const intervalSec = Math.max(2, Number(document.getElementById('live-interval').value || 5));
  if (autoTimer) {
    clearInterval(autoTimer);
    autoTimer = null;
    btn.textContent = 'Start Auto Mode';
    btn.classList.remove('btn-danger');
    btn.classList.add('btn-outline-success');
    setLiveStatus('Camera on', 'bg-success');
    return;
  }
  btn.textContent = 'Stop Auto Mode';
  btn.classList.remove('btn-outline-success');
  btn.classList.add('btn-danger');
  setLiveStatus('Auto recognition running', 'bg-success');
  captureAndRecognize();
  autoTimer = setInterval(captureAndRecognize, intervalSec * 1000);
}
