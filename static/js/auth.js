/* Login and registration form handling.
   Both forms talk to the JSON API and redirect based on the returned role. */
(function () {
  'use strict';

  function setMessage(el, message, type) {
    if (!el) return;
    el.textContent = message;
    el.classList.remove('d-none', 'alert-danger', 'alert-success');
    el.classList.add(type === 'success' ? 'alert-success' : 'alert-danger');
  }

  function clearMessage(el) {
    if (!el) return;
    el.textContent = '';
    el.classList.add('d-none');
    el.classList.remove('alert-success', 'alert-danger');
  }

  async function postJSON(url, payload) {
    const res = await fetch(url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'Accept': 'application/json' },
      body: JSON.stringify(payload),
    });
    let data = {};
    try { data = await res.json(); } catch (err) { /* non-JSON response */ }
    if (!res.ok) {
      throw new Error(data.detail || data.message || 'Something went wrong. Please try again.');
    }
    return data;
  }

  function setLoading(btn, loading, loadingText) {
    if (!btn) return;
    const text = btn.querySelector('.btn-text');
    if (loading) {
      if (text) {
        btn.dataset.originalText = text.textContent;
        text.textContent = loadingText;
      }
      btn.disabled = true;
    } else {
      if (text && btn.dataset.originalText) text.textContent = btn.dataset.originalText;
      btn.disabled = false;
    }
  }

  window.togglePassword = function (inputId, button) {
    const input = document.getElementById(inputId);
    if (!input) return;
    const show = input.type === 'password';
    input.type = show ? 'text' : 'password';
    if (button) {
      const icon = button.querySelector('i');
      if (icon) {
        icon.classList.toggle('bi-eye', !show);
        icon.classList.toggle('bi-eye-slash', show);
      }
      button.setAttribute('aria-label', show ? 'Hide password' : 'Show password');
    }
  };

  function initLogin() {
    const form = document.getElementById('loginForm');
    if (!form) return;
    const msg = document.getElementById('loginMsg');
    const btn = document.getElementById('loginBtn');

    form.addEventListener('submit', async function (event) {
      event.preventDefault();
      clearMessage(msg);

      const studentId = document.getElementById('studentId').value.trim();
      const password = document.getElementById('studentPassword').value;

      if (!studentId || !password) {
        setMessage(msg, 'Please enter your student ID and password.');
        return;
      }

      setLoading(btn, true, 'Signing in...');
      try {
        const data = await postJSON('/auth/login', {
          student_id: studentId,
          password: password,
        });
        window.location.href = data.role === 'admin' ? '/admin-page' : '/student-page';
      } catch (err) {
        setMessage(msg, err.message);
        setLoading(btn, false);
      }
    });
  }

  function initRegister() {
    const form = document.getElementById('registerForm');
    if (!form) return;
    const msg = document.getElementById('registerMsg');
    const btn = document.getElementById('registerBtn');

    form.addEventListener('submit', async function (event) {
      event.preventDefault();
      clearMessage(msg);

      const studentId = document.getElementById('studentId').value.trim();
      const firstName = document.getElementById('firstName').value.trim();
      const lastName = document.getElementById('lastName').value.trim();
      const password = document.getElementById('password').value;
      const confirm = document.getElementById('confirmPassword').value;

      if (!studentId || !firstName || !lastName) {
        setMessage(msg, 'Please fill in your student ID, first name and last name.');
        return;
      }
      if (password.length < 4) {
        setMessage(msg, 'Password must be at least 4 characters.');
        return;
      }
      if (password !== confirm) {
        setMessage(msg, 'Passwords do not match.');
        return;
      }

      setLoading(btn, true, 'Creating account...');
      try {
        await postJSON('/auth/register', {
          student_id: studentId,
          first_name: firstName,
          last_name: lastName,
          password: password,
        });
        setMessage(msg, 'Account created. Redirecting to sign in...', 'success');
        window.setTimeout(function () { window.location.href = '/login'; }, 900);
      } catch (err) {
        setMessage(msg, err.message);
        setLoading(btn, false);
      }
    });
  }

  document.addEventListener('DOMContentLoaded', function () {
    initLogin();
    initRegister();
  });
})();
