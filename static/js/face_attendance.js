/* Face attendance page: pick a course, use the camera (or a photo) and let
 * the server record the attendance with its automatic timestamp.
 */
(function () {
  'use strict';

  var stream = null;

  function api(path, options) {
    options = options || {};
    return fetch(path, {
      headers: { Accept: 'application/json', ...(options.headers || {}) },
      ...options,
    }).then(function (res) {
      var ct = res.headers.get('content-type') || '';
      return (ct.indexOf('application/json') !== -1 ? res.json() : res.text()).then(function (data) {
        if (!res.ok) {
          throw new Error((data && data.detail) || (typeof data === 'string' ? data : 'Request failed'));
        }
        return data;
      });
    });
  }

  function esc(s) {
    return String(s == null ? '' : s).replace(/[&<>"']/g, function (c) {
      return { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c];
    });
  }

  function fmtDateTime(iso) {
    if (!iso) return '-';
    var d = new Date(iso);
    if (isNaN(d.getTime())) return iso;
    return d.toLocaleString(undefined, {
      year: 'numeric', month: 'short', day: '2-digit',
      hour: '2-digit', minute: '2-digit', second: '2-digit',
    });
  }

  function setCamStatus(text, cls) {
    var el = document.getElementById('camStatus');
    if (!el) return;
    el.textContent = text;
    el.className = 'badge ' + cls;
  }

  function setMsg(text, type) {
    var el = document.getElementById('liveMsg');
    if (!el) return;
    el.textContent = text || '';
    el.className = 'face-flash' + (text ? ' show' : '') + (type === 'danger' ? ' face-flash-danger' : '');
  }

  function clearOverlay() {
    var overlay = document.getElementById('overlay');
    if (!overlay) return;
    var ctx = overlay.getContext('2d');
    ctx.clearRect(0, 0, overlay.width, overlay.height);
  }

  /* ---------- Courses ---------- */

  function loadSessions() {
    var sel = document.getElementById('sessionSelect');
    if (!sel) return;
    api('/portal/sessions').then(function (sessions) {
      if (!sessions || !sessions.length) {
        sel.innerHTML = '<option value="">No courses available</option>';
        return;
      }
      var options = ['<option value="">Choose your course...</option>'];
      sessions.forEach(function (s) {
        var closed = s.status === 'closed';
        var label = s.course_code + ' — ' + s.course_name + ' · ' + s.session_date + (closed ? ' (closed)' : '');
        options.push('<option value="' + s.id + '"' + (closed ? ' disabled' : '') + '>' + esc(label) + '</option>');
      });
      sel.innerHTML = options.join('');
    }).catch(function (err) {
      sel.innerHTML = '<option value="">' + esc(err.message) + '</option>';
    });
  }

  /* ---------- Result ---------- */

  function hideResult() {
    var area = document.getElementById('resultArea');
    if (area) area.classList.add('d-none');
  }

  function showResult(type, title, detail) {
    var area = document.getElementById('resultArea');
    var card = document.getElementById('resultCard');
    if (!area || !card) return;
    var icons = {
      success: 'bi-check-circle-fill',
      warning: 'bi-exclamation-triangle-fill',
      danger: 'bi-x-circle-fill',
      info: 'bi-info-circle-fill',
    };
    card.className = 'result-card result-' + type;
    card.innerHTML =
      '<div class="result-icon"><i class="bi ' + (icons[type] || icons.info) + '"></i></div>' +
      '<div><div class="result-title">' + esc(title) + '</div>' +
      '<div class="result-detail">' + detail + '</div></div>';
    area.classList.remove('d-none');
  }

  function handleResult(res) {
    setMsg('');
    if (res.status === 'recognized') {
      showResult('success', 'Attendance recorded',
        '<strong>' + esc(res.full_name) + '</strong> · ' +
        esc(fmtDateTime(res.timestamp)) +
        ' <span class="text-muted">(confidence ' + Number(res.confidence || 0).toFixed(3) + ')</span>');
    } else if (res.status === 'already_marked') {
      showResult('info', 'Already checked in',
        'Recorded on <strong>' + esc(fmtDateTime(res.timestamp)) + '</strong> · ' +
        esc(res.attendance_status));
    } else if (res.status === 'no_face') {
      showResult('warning', 'No face detected',
        'Face the camera directly in good lighting, then try again.');
    } else if (res.status === 'not_recognized') {
      showResult('danger', 'Face not recognized',
        'Try better lighting, or ask the administrator to enroll your face photos.');
    } else if (res.status === 'identity_mismatch') {
      showResult('danger', 'Wrong person detected',
        'The recognized face does not match your account.');
    } else if (res.status === 'no_embedding_model') {
      showResult('warning', 'Face model not ready', esc(res.message));
    } else {
      showResult('info', 'Result', esc(res.message || 'Unknown response'));
    }
  }

  /* ---------- Camera ---------- */

  function startCamera() {
    openCameraStream().then(function (s) {
      stream = s;
      var video = document.getElementById('video');
      video.srcObject = stream;
      document.getElementById('cameraPlaceholder').classList.add('d-none');
      document.getElementById('btnStart').disabled = true;
      document.getElementById('btnStop').disabled = false;
      document.getElementById('btnCapture').disabled = false;
      setCamStatus('Camera on', 'bg-success');
      setMsg('');
    }).catch(function (err) {
      setCamStatus('Camera error', 'bg-danger');
      setMsg(err.message, 'danger');
    });
  }

  function stopCamera() {
    if (stream) {
      stream.getTracks().forEach(function (t) { t.stop(); });
      stream = null;
    }
    var video = document.getElementById('video');
    if (video) video.srcObject = null;
    var placeholder = document.getElementById('cameraPlaceholder');
    if (placeholder) placeholder.classList.remove('d-none');
    document.getElementById('btnStart').disabled = false;
    document.getElementById('btnStop').disabled = true;
    document.getElementById('btnCapture').disabled = true;
    setCamStatus('Camera off', 'bg-secondary');
    clearOverlay();
  }

  function recognizeBlob(blob) {
    var sel = document.getElementById('sessionSelect');
    if (!sel || !sel.value) {
      setMsg('Choose your course first.', 'danger');
      return Promise.resolve();
    }
    hideResult();
    setMsg('Checking your face...');
    var form = new FormData();
    form.append('file', blob, blob.name || 'capture.jpg');
    return api('/portal/attendance/recognize?session_id=' + encodeURIComponent(sel.value), {
      method: 'POST',
      body: form,
    }).then(function (res) {
      handleResult(res);
    }).catch(function (err) {
      showResult('danger', 'Could not check in', esc(err.message));
      setMsg('');
    });
  }

  function captureAndRecognize() {
    var video = document.getElementById('video');
    if (!video || !video.videoWidth) {
      setMsg('Start the camera first, or use "Use Photo".', 'danger');
      return;
    }
    var canvas = document.getElementById('capture-canvas');
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext('2d').drawImage(video, 0, 0);
    canvas.toBlob(function (blob) { recognizeBlob(blob); }, 'image/jpeg', 0.92);
  }

  function recognizeFromPhoto(input) {
    var file = input.files && input.files[0];
    input.value = '';
    if (!file) return;
    if (!file.type || file.type.indexOf('image/') !== 0) {
      setMsg('Please choose an image file.', 'danger');
      return;
    }
    recognizeBlob(file);
  }

  function logout() {
    fetch('/auth/logout', { method: 'POST' }).finally(function () {
      window.location.href = '/login';
    });
  }

  window.startCamera = startCamera;
  window.stopCamera = stopCamera;
  window.captureAndRecognize = captureAndRecognize;
  window.recognizeFromPhoto = recognizeFromPhoto;
  window.logout = logout;

  loadSessions();

  window.addEventListener('beforeunload', function () {
    if (stream) stream.getTracks().forEach(function (t) { t.stop(); });
  });
})();
