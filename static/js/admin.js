/* ==========================================================================
   Admin console controller
   Student roster -> student profile (photos, recognition attempts, metrics)
   plus the classic student / course / session management actions.
   ========================================================================== */
(function () {
  "use strict";

  const state = {
    overview: null,
    roster: null,
    detail: null,
    students: [],
    courses: [],
    sessions: [],
    selectedKey: null,
    activeStudent: null,
    section: "overview",
    loading: false,
    gallery: { query: "", embeddedOnly: false },
  };

  const SECTION_META = {
    overview: { title: "Dashboard overview", crumb: "Overview" },
    students: { title: "Registered students", crumb: "Students" },
    courses: { title: "Courses", crumb: "Courses" },
    sessions: { title: "Class sessions", crumb: "Class sessions" },
  };

  const READINESS = {
    ready: { label: "Ready", tone: "is-success", icon: "bi-check2-circle" },
    limited: { label: "Limited sample", tone: "is-amber", icon: "bi-exclamation-diamond" },
    no_reference_photos: { label: "No reference photo", tone: "is-danger", icon: "bi-person-x" },
    needs_genuine_data: { label: "Needs genuine trials", tone: "is-amber", icon: "bi-activity" },
    needs_impostor_data: { label: "Needs impostor trials", tone: "is-amber", icon: "bi-people" },
    needs_identification_data: { label: "Needs identification probes", tone: "is-amber", icon: "bi-crosshair" },
  };

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => Array.from(root.querySelectorAll(selector));

  function esc(value) {
    return String(value ?? "").replace(
      /[&<>"']/g,
      (chr) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[chr]
    );
  }

  function clamp(value, low = 0, high = 100) {
    return Math.max(low, Math.min(high, Number(value) || 0));
  }

  function isNumber(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function fmtNumber(value, digits = 0) {
    if (!isNumber(value)) return "—";
    return value.toLocaleString(undefined, {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtPercent(value, digits = 2) {
    if (!isNumber(value)) return null;
    return `${value.toFixed(digits)}%`;
  }

  function fmtScore(value, digits = 4) {
    if (!isNumber(value)) return null;
    return value.toFixed(digits);
  }

  function fmtDecimal(value, digits = 2) {
    if (!isNumber(value)) return "N/A";
    return value.toFixed(digits);
  }

  function plural(count, singular, pluralForm) {
    return Number(count) === 1 ? singular : pluralForm;
  }

  function fmtBytes(bytes) {
    if (!isNumber(bytes) || bytes <= 0) return "—";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function fmtDateTime(iso) {
    if (!iso) return "—";
    const date = new Date(iso);
    if (Number.isNaN(date.getTime())) return String(iso);
    return date.toLocaleString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function fmtDateOnly(value) {
    if (!value) return "—";
    const date = new Date(`${value}T00:00:00`);
    if (Number.isNaN(date.getTime())) return String(value);
    return date.toLocaleDateString(undefined, {
      year: "numeric",
      month: "short",
      day: "2-digit",
    });
  }

  function initials(name, studentId) {
    const source = (name || studentId || "?").trim();
    const parts = source.split(/\s+/).filter(Boolean);
    if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase();
    return source.slice(0, 2).toUpperCase();
  }

  function percentileWidth(value, max = 100) {
    if (!isNumber(value) || !max) return 0;
    return clamp((value / max) * 100);
  }

  function titleCase(value) {
    return String(value || "")
      .replace(/_/g, " ")
      .replace(/\b\w/g, (chr) => chr.toUpperCase());
  }

  function readinessMeta(readinessState) {
    return (
      READINESS[readinessState] || {
        label: titleCase(readinessState || "Unknown"),
        tone: "is-muted",
        icon: "bi-database",
      }
    );
  }

  class HttpError extends Error {
    constructor(message, status) {
      super(message);
      this.name = "HttpError";
      this.status = status;
    }
  }

  async function api(path, options = {}) {
    const { headers, ...rest } = options;
    const response = await fetch(path, {
      credentials: "same-origin",
      ...rest,
      headers: { Accept: "application/json", ...(headers || {}) },
    });

    const contentType = response.headers.get("content-type") || "";
    let data = null;
    if (contentType.includes("application/json")) {
      data = await response.json().catch(() => null);
    } else {
      data = await response.text().catch(() => "");
    }

    if (!response.ok) {
      const message =
        (data && data.detail) ||
        (typeof data === "string" && data) ||
        `Request failed (${response.status})`;
      throw new HttpError(message, response.status);
    }
    return data;
  }

  /* --------------------------------------------------------------- Utilities */
  function toast(message, kind = "info") {
    const wrap = $("#admToastWrap");
    if (!wrap) return;
    const icons = {
      success: "bi-check-circle-fill",
      danger: "bi-exclamation-triangle-fill",
      info: "bi-info-circle-fill",
    };
    const node = document.createElement("div");
    node.className = `adm-toast is-${kind}`;
    node.innerHTML = `<i class="bi ${icons[kind] || icons.info}"></i><span>${esc(message)}</span>`;
    wrap.appendChild(node);
    window.setTimeout(() => {
      node.style.opacity = "0";
      node.style.transform = "translateY(6px)";
      node.style.transition = "opacity .2s ease, transform .2s ease";
      window.setTimeout(() => node.remove(), 220);
    }, 4200);
  }

  function setFormMessage(element, message, kind = "success") {
    if (!element) return;
    element.textContent = message || "";
    element.className = message
      ? `alert alert-${kind} py-2 mt-3 mb-0`
      : "alert py-2 d-none";
  }

  function setRefreshing(refreshing) {
    $$(".js-refresh").forEach((button) => {
      button.disabled = refreshing;
      button.classList.toggle("is-spinning", refreshing);
    });
  }

  function statusChip(status) {
    const value = String(status || "Unknown");
    const key = value.toLowerCase();
    let modifier = "is-muted";
    if (["present", "recognized", "open", "already_marked"].includes(key)) {
      modifier = "is-success";
    } else if (
      ["late", "pending", "no_face", "no_embedding_model"].includes(key)
    ) {
      modifier = "is-amber";
    } else if (
      ["absent", "unknown", "closed", "not_recognized", "identity_mismatch"].includes(key)
    ) {
      modifier = "is-danger";
    }
    return `<span class="adm-chip ${modifier}">${esc(titleCase(value))}</span>`;
  }

  function emptyState(icon, message) {
    return `<div class="adm-empty-state"><i class="bi ${esc(icon)}"></i><span>${esc(message)}</span></div>`;
  }

  function detailRow(label, value) {
    return `<div class="adm-detail-row"><span>${esc(label)}</span><strong>${value == null || value === "" ? "—" : esc(value)}</strong></div>`;
  }

  function barRow(label, value, max, sub = "", tone = "") {
    const width = percentileWidth(value, max);
    return `
      <div class="adm-bar-row ${tone ? `is-${tone}` : ""}">
        <div class="adm-bar-top"><span>${esc(label)}</span><strong>${esc(value ?? 0)}</strong></div>
        <div class="adm-bar-track"><span style="width:${width.toFixed(1)}%"></span></div>
        ${sub ? `<div class="adm-bar-sub">${esc(sub)}</div>` : ""}
      </div>`;
  }

  function statTile(label, value, note, icon, tone = "") {
    return `
      <div class="adm-stat-tile ${tone ? `is-${tone}` : ""}">
        <span class="adm-tile-icon"><i class="bi ${esc(icon)}"></i></span>
        <div class="adm-tile-body">
          <span class="adm-tile-label">${esc(label)}</span>
          <strong class="adm-tile-value">${value == null || value === "" ? "N/A" : esc(value)}</strong>
          ${note ? `<span class="adm-tile-note">${esc(note)}</span>` : ""}
        </div>
      </div>`;
  }

  function readinessBadge(readinessState, extraClass = "") {
    const meta = readinessMeta(readinessState);
    return `<span class="adm-readiness-badge ${meta.tone} ${extraClass}"><i class="bi ${meta.icon}"></i>${esc(meta.label)}</span>`;
  }

  /* --------------------------------------------------------------- Navigation */
  function updateHeading(title, crumb) {
    const titleNode = $("#admTitle");
    const crumbNode = $("#admCrumb");
    if (titleNode) titleNode.textContent = title;
    if (crumbNode) crumbNode.textContent = crumb;
  }

  function switchSection(name, options = {}) {
    const meta = SECTION_META[name];
    if (!meta) return;
    state.section = name;
    $$(".adm-nav-item[data-section-target]").forEach((item) => {
      item.classList.toggle("is-active", item.dataset.sectionTarget === name);
    });
    $$(".adm-section").forEach((section) => {
      section.classList.toggle("is-active", section.dataset.section === name);
    });
    updateHeading(meta.title, meta.crumb);
    if (name === "students" && !state.activeStudent) {
      $("#studentListView")?.classList.remove("is-hidden");
      $("#studentProfileView")?.classList.add("is-hidden");
    }
    if (options.updateHash !== false) {
      try {
        window.history.replaceState(null, "", `#${name}`);
      } catch (_) {
        /* ignore */
      }
    }
    if (window.innerWidth < 992) closeSidebar();
    if (options.scroll !== false) window.scrollTo({ top: 0, behavior: "smooth" });
  }

  function openSidebar() {
    $("#admSidebar")?.classList.add("is-open");
    $("#admOverlay")?.classList.add("is-open");
  }

  function closeSidebar() {
    $("#admSidebar")?.classList.remove("is-open");
    $("#admOverlay")?.classList.remove("is-open");
  }

  async function adminLogout() {
    try {
      await api("/auth/logout", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
    } catch (_) {
      /* Clear the cookie/session anyway by navigating to login. */
    }
    window.location.href = "/login";
  }

  function initSidebar() {
    $("#admMenuBtn")?.addEventListener("click", openSidebar);
    $("#admOverlay")?.addEventListener("click", closeSidebar);
    $$(".adm-nav-item[data-section-target]").forEach((item) => {
      item.addEventListener("click", () => {
        if (item.dataset.sectionTarget === "students") {
          showStudentList();
        } else {
          switchSection(item.dataset.sectionTarget);
        }
      });
    });
    window.addEventListener("keydown", (event) => {
      if (event.key === "Escape") closeSidebar();
    });
  }

  function initDates() {
    const now = new Date();
    const hour = now.getHours();
    const greeting = hour < 12 ? "Good morning" : hour < 18 ? "Good afternoon" : "Good evening";
    const dateChip = $("#admDate");
    const heroDate = $("#heroDate");
    const greetingText = $("#greetingText");
    if (dateChip) {
      dateChip.textContent = now.toLocaleDateString(undefined, {
        weekday: "short",
        month: "short",
        day: "numeric",
        year: "numeric",
      });
    }
    if (heroDate) {
      heroDate.textContent = now.toLocaleDateString(undefined, {
        month: "short",
        day: "numeric",
        year: "numeric",
      });
    }
    if (greetingText) greetingText.textContent = greeting;
  }

  function showStudentList(options = {}) {
    state.activeStudent = null;
    state.detail = null;
    state.selectedKey = null;
    state.gallery.query = "";
    state.gallery.embeddedOnly = false;
    const search = $("#gallerySearch");
    if (search) search.value = "";
    const embedded = $("#galleryEmbeddedOnly");
    if (embedded) embedded.checked = false;
    $("#studentListView")?.classList.remove("is-hidden");
    $("#studentProfileView")?.classList.add("is-hidden");
    switchSection("students", { scroll: false, ...options });
    renderStudentsRoster();
    if (options.scroll !== false) {
      window.scrollTo({ top: 0, behavior: "smooth" });
    }
  }

  function openStudentProfile(studentCode) {
    if (!studentCode) return;
    const isNew = state.activeStudent !== studentCode;
    state.activeStudent = studentCode;
    if (isNew) {
      state.detail = null;
      state.selectedKey = null;
      state.gallery.query = "";
      state.gallery.embeddedOnly = false;
      const search = $("#gallerySearch");
      if (search) search.value = "";
      const embedded = $("#galleryEmbeddedOnly");
      if (embedded) embedded.checked = false;
    }
    switchSection("students", { scroll: false });
    $("#studentListView")?.classList.add("is-hidden");
    $("#studentProfileView")?.classList.remove("is-hidden");
    const student = findRosterStudent(studentCode) || findStudent(studentCode);
    updateHeading(
      "Student profile",
      `Students / ${student?.full_name || studentCode}`
    );
    renderProfileSkeleton();
    loadStudentDetail(studentCode, { preserve: !isNew });
    window.scrollTo({ top: 0, behavior: "smooth" });
  }

  /* ------------------------------------------------------------ Dashboard API */
  async function loadOverview() {
    const metrics = await api("/admin/metrics");
    state.overview = metrics;
    renderOverview();
  }

  function renderOverview() {
    const metrics = state.overview;
    if (!metrics) return;

    const setText = (id, value) => {
      const node = document.getElementById(id);
      if (node) node.textContent = value ?? "0";
    };

    setText("mStudents", fmtNumber(metrics.total_students));
    setText("mCourses", fmtNumber(metrics.total_courses));
    setText("mEmbeddings", fmtNumber(metrics.total_embeddings));
    setText("mAttendance", fmtNumber(metrics.total_attendance_records));

    renderRecent(metrics.recent_recognitions || []);
    renderCourseStats(metrics.course_attendance || []);
    renderModelConfig(metrics.model_config || {});
    renderGlobalModel(metrics.model_config || {});
    renderRosterHero();
    renderOverviewStudents();
  }

  function renderRecent(rows) {
    const body = $("#recentBody");
    if (!body) return;
    if (!rows.length) {
      body.innerHTML = '<tr><td colspan="6" class="adm-empty-cell">No recognition activity recorded yet.</td></tr>';
      return;
    }
    body.innerHTML = rows
      .map(
        (row) => `
        <tr>
          <td>${esc(fmtDateTime(row.timestamp))}</td>
          <td>
            <div class="adm-student-name">${esc(row.student_name)}</div>
            <div class="adm-student-id">${esc(row.student_id)}</div>
          </td>
          <td>${esc(row.course_code)}</td>
          <td>${statusChip(row.status)}</td>
          <td>${isNumber(row.confidence) ? row.confidence.toFixed(4) : "—"}</td>
          <td><span class="adm-chip is-muted">${esc(row.source || "unknown")}</span></td>
        </tr>`
      )
      .join("");
  }

  function renderCourseStats(rows) {
    const container = $("#courseStats");
    if (!container) return;
    if (!rows.length) {
      container.innerHTML = `<div class="adm-empty-note"><i class="bi bi-bar-chart"></i> No attendance has been recorded by course yet.</div>`;
      return;
    }
    const max = Math.max(...rows.map((row) => Number(row.attendance_count) || 0), 1);
    container.innerHTML = rows
      .map((row) =>
        barRow(
          `${row.course_code} · ${row.course_name}`,
          row.attendance_count,
          max,
          `${row.attendance_count} attendance record${row.attendance_count === 1 ? "" : "s"}`,
          "cyan"
        )
      )
      .join("");
  }

  function renderModelConfig(config) {
    const container = $("#modelConfig");
    if (!container) return;
    container.innerHTML = [
      detailRow("Recognition model", config.recognition_model),
      detailRow("Detector", config.detection_model),
      detailRow("Similarity threshold", config.similarity_threshold),
      detailRow("Minimum face size", config.min_face_size != null ? `${config.min_face_size}px` : null),
      detailRow("Duplicate window", config.duplicate_window_minutes != null ? `${config.duplicate_window_minutes} min` : null),
    ].join("");
  }

  function renderGlobalModel(config) {
    const model = $("#sidebarModel");
    const threshold = $("#sidebarThreshold");
    const heroThreshold = $("#heroThreshold");
    const thresholdPill = $("#thresholdPill");
    if (model) model.textContent = config.recognition_model || "Not configured";
    if (threshold) {
      threshold.textContent =
        config.similarity_threshold != null
          ? `Threshold ${config.similarity_threshold}`
          : "Threshold not set";
    }
    if (heroThreshold) heroThreshold.textContent = config.similarity_threshold ?? "—";
    if (thresholdPill) {
      thresholdPill.innerHTML = `<i class="bi bi-sliders2"></i> Threshold ${esc(config.similarity_threshold ?? "—")}`;
    }
  }

  function renderRosterHero() {
    const roster = state.roster;
    if (!roster) return;
    const students = roster.students || [];
    const withFace = roster.counts?.with_face ?? students.filter((s) => s.has_face).length;
    const attempts = students.reduce((sum, item) => sum + (item.portal_attempts || 0), 0);
    const setText = (id, value) => {
      const node = document.getElementById(id);
      if (node) node.textContent = value;
    };
    setText("heroWithFace", withFace);
    setText("heroWithFaceLabel", plural(withFace, "student with face", "students with face"));
    setText("heroAttempts", attempts);
    setText("heroAttemptsLabel", plural(attempts, "recognition attempt", "recognition attempts"));
    renderHeroLatest();
    renderOverviewStudents();
  }

  function renderHeroLatest() {
    const widget = $("#heroLatestWidget");
    if (!widget) return;
    const roster = state.roster;
    if (!roster) return;
    const item = roster.latest_upload;
    if (!item) {
      widget.innerHTML = `
        <div class="adm-hero-widget-head">
          <span><i class="bi bi-person-bounding-box"></i> Latest enrolled face</span>
          <span class="adm-chip adm-chip-dark">Empty</span>
        </div>
        <div class="adm-hero-upload-empty">
          <i class="bi bi-camera"></i>
          <span>No student photos yet.<br>Upload a face photo to start the evaluation.</span>
        </div>`;
      return;
    }

    const quality = isNumber(item.quality?.score)
      ? `${item.quality.score.toFixed(1)}/100`
      : "N/A";
    const registered = Boolean(findRosterStudent(item.student_id));
    widget.innerHTML = `
      <div class="adm-hero-widget-head">
        <span><i class="bi bi-person-bounding-box"></i> Latest enrolled face</span>
        <span class="adm-chip adm-chip-dark">${item.embedded ? "Embedded" : "Uploaded"}</span>
      </div>
      <button class="adm-hero-upload" type="button" data-hero-student="${esc(item.student_id)}">
        <div class="adm-hero-upload-main">
          <div class="adm-hero-upload-thumb">
            <img src="${esc(item.image_url)}" alt="${esc(item.student_name)} face upload">
          </div>
          <div class="adm-hero-upload-info">
            <div class="adm-hero-upload-name">${esc(item.student_name)}</div>
            <div class="adm-hero-upload-id">${esc(item.student_id)} · ${esc(item.file_name)}</div>
            <div class="adm-hero-upload-stats">
              <span class="adm-hero-upload-stat"><i class="bi bi-stars"></i> ${esc(quality)} quality</span>
              <span class="adm-hero-upload-stat"><i class="bi bi-shield-check"></i> ${item.embedded ? "Reference template" : "No embedding"}</span>
            </div>
          </div>
        </div>
        <div class="adm-hero-upload-footer">
          <span>${registered ? "Open student profile" : "Student is not registered"}</span>
          <i class="bi bi-arrow-right"></i>
        </div>
      </button>`;
  }

  function renderOverviewStudents() {
    const container = $("#overviewStudentList");
    if (!container) return;
    const roster = state.roster;
    if (!roster) {
      container.innerHTML = '<div class="adm-empty-note"><i class="bi bi-hourglass-split"></i> Loading student profiles…</div>';
      return;
    }
    const students = (roster.students || []).slice(0, 6);
    if (!students.length) {
      container.innerHTML = '<div class="adm-empty-note"><i class="bi bi-people"></i> No registered students yet.</div>';
      return;
    }
    container.innerHTML = students
      .map((student) => {
        const avatar = student.latest_image_url
          ? `<img src="${esc(student.latest_image_url)}" alt="${esc(student.full_name)} face thumbnail">`
          : esc(initials(student.full_name, student.student_id));
        return `
          <button class="adm-overview-student" type="button" data-overview-student="${esc(student.student_id)}">
            <span class="adm-overview-avatar" data-initials="${esc(initials(student.full_name, student.student_id))}">${avatar}</span>
            <span class="adm-overview-copy">
              <strong>${esc(student.full_name)}</strong>
              <small>${esc(student.student_id)} · ${student.reference_embeddings || 0} ${plural(student.reference_embeddings, "embedding", "embeddings")} · ${student.portal_attempts || 0} ${plural(student.portal_attempts, "attempt", "attempts")}</small>
            </span>
            ${readinessBadge(student.readiness?.state)}
            <i class="bi bi-chevron-right adm-overview-arrow"></i>
          </button>`;
      })
      .join("");
  }

  /* --------------------------------------------------------------- Roster API */
  async function loadRoster() {
    const roster = await api("/admin/face-metrics");
    state.roster = roster;
    const nav = $("#navStudentCount");
    if (nav) nav.textContent = roster.counts?.students ?? (roster.students || []).length;
    renderStudentsRoster();
    renderRosterHero();
    renderGlobalModel({
      ...(state.overview?.model_config || {}),
      ...(roster.model_config || {}),
    });
  }

  function renderRosterError(message) {
    const body = $("#studentsBody");
    if (body) {
      body.innerHTML = `<tr><td colspan="7" class="adm-empty-cell">Unable to load student profiles: ${esc(message)}</td></tr>`;
    }
    const overview = $("#overviewStudentList");
    if (overview) {
      overview.innerHTML = `<div class="adm-empty-note"><i class="bi bi-exclamation-triangle"></i> ${esc(message)}</div>`;
    }
  }

  function findRosterStudent(studentCode) {
    return (state.roster?.students || []).find(
      (student) => student.student_id === studentCode
    );
  }

  function findStudent(studentCode) {
    return state.students.find((student) => student.student_id === studentCode);
  }

  function courseBadges(courses, studentCode, removable) {
    if (!courses || !courses.length) {
      return '<span class="adm-chip is-muted">No courses</span>';
    }
    return courses
      .map(
        (course) => `
        <span class="adm-course-badge">
          ${esc(course.course_code)}
          ${
            removable
              ? `<button type="button" data-action="remove-course" data-student="${esc(studentCode)}" data-course="${course.id}" title="Remove course" aria-label="Remove ${esc(course.course_code)}">&times;</button>`
              : ""
          }
        </span>`
      )
      .join("");
  }

  function renderStudentsRoster() {
    const body = $("#studentsBody");
    if (!body) return;
    const students = state.roster?.students || [];
    const countPill = $("#studentCountPill");
    if (countPill) {
      countPill.textContent = `${students.length} student${students.length === 1 ? "" : "s"}`;
    }
    const nav = $("#navStudentCount");
    if (nav && state.roster) nav.textContent = students.length;

    if (!state.roster) {
      body.innerHTML = '<tr><td colspan="7" class="adm-empty-cell">Loading students…</td></tr>';
      return;
    }
    if (!students.length) {
      body.innerHTML = '<tr><td colspan="7" class="adm-empty-cell">No students registered yet.</td></tr>';
      return;
    }

    const courses = state.courses || [];
    body.innerHTML = students
      .map((student) => {
        const assignedIds = new Set((student.courses || []).map((course) => String(course.id)));
        const available = courses.filter((course) => !assignedIds.has(String(course.id)));
        const avatarText = initials(student.full_name, student.student_id);
        const avatar = student.latest_image_url
          ? `<img src="${esc(student.latest_image_url)}" alt="${esc(student.full_name)} face thumbnail">`
          : esc(avatarText);
        const assignOptions = [
          `<option value="">${courses.length ? (available.length ? "Assign course…" : "All courses assigned") : "No courses available"}</option>`,
          ...available.map(
            (course) => `<option value="${course.id}">${esc(course.course_code)} · ${esc(course.course_name)}</option>`
          ),
        ].join("");
        const readiness = student.readiness || {};
        const latestAttempt = student.latest_attempt_status
          ? statusChip(student.latest_attempt_status)
          : '<span class="adm-chip is-muted">No attempts</span>';

        return `
          <tr class="adm-student-row" data-student-row="${esc(student.student_id)}" tabindex="0">
            <td>
              <div class="adm-student-cell">
                <div class="adm-student-avatar" data-initials="${esc(avatarText)}">${avatar}</div>
                <div>
                  <div class="adm-student-name">${esc(student.full_name)}${student.is_active === false ? ' <span class="adm-chip is-muted" style="margin-left:6px;">Inactive</span>' : ''}</div>
                  <div class="adm-student-id">${esc(student.student_id)}</div>
                </div>
              </div>
            </td>
            <td data-label="Face uploads">
              <div class="adm-face-cell">
                <span class="adm-face-badge ${student.reference_embeddings ? "is-ready" : "is-missing"}">
                  <i class="bi ${student.reference_embeddings ? "bi-check2-circle" : "bi-exclamation-circle"}"></i>
                  ${student.reference_embeddings || 0} ${plural(student.reference_embeddings, "embedding", "embeddings")}
                </span>
                <div class="adm-mini-note">${student.uploaded_images || 0} ${plural(student.uploaded_images, "upload", "uploads")} · ${student.embedded_uploads || 0} embedded</div>
              </div>
            </td>
            <td data-label="Recognition attempts">
              <strong class="adm-row-number">${student.portal_attempts || 0}</strong>
              <div class="adm-mini-note">${student.scored_attempts || 0} scored</div>
              <div class="mt-1">${latestAttempt}</div>
            </td>
            <td data-label="Metrics readiness">
              <span class="adm-readiness-badge ${readiness.metrics_computable ? "is-success" : "is-amber"}" title="${esc(readiness.message || "Open the profile to review the evidence.")}">
                <i class="bi ${readiness.metrics_computable ? "bi-check2-circle" : "bi-x-circle"}"></i>${readiness.metrics_computable ? "Yes" : "No"}
              </span>
            </td>
            <td data-label="Assigned courses"><div class="adm-course-badges">${courseBadges(student.courses, student.student_id, true)}</div></td>
            <td data-label="Assign course">
              <div class="adm-assign">
                <select class="form-select" data-action="assign-course" data-student="${esc(student.student_id)}" ${available.length ? "" : "disabled"}>
                  ${assignOptions}
                </select>
              </div>
            </td>
            <td class="adm-actions-cell">
              <div class="adm-row-actions">
                <button class="adm-icon-action" type="button" data-action="view-metrics" data-student="${esc(student.student_id)}" title="Open student metrics" aria-label="Open student metrics">
                  <i class="bi bi-bar-chart-line"></i>
                </button>
                <button class="adm-icon-action" type="button" data-action="upload-face" data-student="${esc(student.student_id)}" title="Upload reference photo" aria-label="Upload reference photo">
                  <i class="bi bi-cloud-arrow-up"></i>
                </button>
                <button class="adm-icon-action" type="button" data-action="edit-student" data-student="${esc(student.student_id)}" title="Edit student" aria-label="Edit student">
                  <i class="bi bi-pencil"></i>
                </button>
                ${student.is_active === false
                  ? `<button class="adm-icon-action" type="button" data-action="restore-student" data-student="${esc(student.student_id)}" title="Restore student" aria-label="Restore student">
                  <i class="bi bi-arrow-counterclockwise"></i>
                </button>`
                  : `<button class="adm-icon-action is-danger" type="button" data-action="delete-student" data-student="${esc(student.student_id)}" title="Delete student" aria-label="Delete student">
                  <i class="bi bi-trash3"></i>
                </button>`}
              </div>
            </td>
          </tr>`;
      })
      .join("");
  }

  async function handleStudentRowClick(event) {
    const row = event.target.closest("[data-student-row]");
    if (!row) return;
    const actionButton = event.target.closest("button[data-action]");
    if (!actionButton) {
      if (event.target.closest("select, option, a, input, label")) return;
      openStudentProfile(row.dataset.studentRow);
      return;
    }
    const action = actionButton.dataset.action;
    const studentId = actionButton.dataset.student;
    if (!studentId) return;

    if (action === "upload-face") {
      openUploadModal(studentId);
      return;
    }
    if (action === "view-metrics") {
      openStudentProfile(studentId);
      return;
    }
    if (action === "delete-student") {
      handleStudentDeleteClick(event);
      return;
    }
    if (action === "remove-course") {
      const courseId = actionButton.dataset.course;
      if (!courseId) return;
      actionButton.disabled = true;
      try {
        await api(
          `/admin/enrollments?student_code=${encodeURIComponent(studentId)}&course_id=${encodeURIComponent(courseId)}`,
          { method: "DELETE" }
        );
        toast("Course assignment removed.", "success");
        await Promise.all([loadRoster(), loadCourses(), loadOverview(), loadStudents()]);
        if (state.activeStudent === studentId) loadStudentDetail(studentId, { preserve: true });
      } catch (error) {
        toast(error.message, "danger");
        actionButton.disabled = false;
      }
    }
  }

  async function handleStudentAssign(event) {
    const select = event.target.closest('select[data-action="assign-course"]');
    if (!select || !select.value) return;
    const studentId = select.dataset.student;
    const courseId = Number(select.value);
    select.disabled = true;
    try {
      await api("/admin/enrollments", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_code: studentId, course_id: courseId }),
      });
      toast("Course assigned.", "success");
      await Promise.all([loadRoster(), loadCourses(), loadOverview(), loadStudents()]);
      if (state.activeStudent === studentId) loadStudentDetail(studentId, { preserve: true });
    } catch (error) {
      toast(error.message, "danger");
      select.value = "";
      select.disabled = false;
    }
  }

  /* ------------------------------------------------------------ Student detail */
  async function loadStudentDetail(studentCode, options = {}) {
    try {
      const detail = await api(
        `/admin/face-metrics/${encodeURIComponent(studentCode)}?limit=120`
      );
      if (state.activeStudent !== studentCode) return;
      state.detail = detail;
      if (!options.preserve) state.selectedKey = null;
      ensureSelection();
      renderProfile();
    } catch (error) {
      if (state.activeStudent !== studentCode) return;
      renderProfileError(error.message);
    }
  }

  function renderProfileSkeleton() {
    const head = $("#studentProfileHead");
    if (head) {
      head.innerHTML = `
        <div class="adm-profile-card">
          <div class="adm-skeleton adm-skeleton-avatar"></div>
          <div class="adm-profile-copy">
            <div class="adm-skeleton adm-skeleton-line"></div>
            <div class="adm-skeleton adm-skeleton-line short"></div>
          </div>
        </div>`;
    }
    const notice = $("#faceDataNotice");
    if (notice) {
      notice.className = "adm-notice is-loading";
      notice.innerHTML = `
        <span class="adm-notice-icon"><i class="bi bi-activity"></i></span>
        <div><strong>Loading this student's metrics…</strong><p>Reading reference photos, recognition attempts, and pairwise comparisons.</p></div>`;
    }
    const readiness = $("#studentReadiness");
    if (readiness) {
      readiness.innerHTML = '<div class="adm-empty-note"><i class="bi bi-list-check"></i> Loading metric readiness…</div>';
    }
    const gallery = $("#faceGallery");
    if (gallery) {
      gallery.innerHTML = `
        <div class="adm-gallery-skeleton"></div>
        <div class="adm-gallery-skeleton"></div>
        <div class="adm-gallery-skeleton"></div>
        <div class="adm-gallery-skeleton"></div>`;
    }
    const grid = $("#verificationMetricGrid");
    if (grid) {
      grid.innerHTML = Array.from({ length: 8 }, () => '<div class="adm-metric-card is-skeleton"></div>').join("");
    }
    const attempts = $("#attemptsBody");
    if (attempts) {
      attempts.innerHTML = '<tr><td colspan="8" class="adm-empty-cell">Loading recognition attempts…</td></tr>';
    }
    const detection = $("#detectionMetrics");
    if (detection) detection.innerHTML = '<div class="adm-empty-note">Loading detection metrics…</div>';
    const system = $("#systemMetrics");
    if (system) system.innerHTML = '<div class="adm-empty-note">Loading identification metrics…</div>';
    const catalogue = $("#metricCatalogue");
    if (catalogue) catalogue.innerHTML = '<div class="adm-empty-note"><i class="bi bi-table"></i> Loading metric catalogue…</div>';
  }

  function renderProfileError(message) {
    const notice = $("#faceDataNotice");
    if (notice) {
      notice.className = "adm-notice is-warning";
      notice.innerHTML = `
        <span class="adm-notice-icon"><i class="bi bi-exclamation-triangle"></i></span>
        <div><strong>Student metrics could not be loaded</strong><p>${esc(message)}</p></div>`;
    }
    const head = $("#studentProfileHead");
    if (head) {
      head.innerHTML = `<div class="adm-empty-note"><i class="bi bi-exclamation-triangle"></i> ${esc(message)}</div>`;
    }
  }

  function ensureSelection() {
    const detail = state.detail;
    if (!detail) return;
    const gallery = detail.gallery || [];
    if (!gallery.length) {
      state.selectedKey = null;
      return;
    }
    const exists = gallery.some((item) => item.key === state.selectedKey);
    if (!exists) {
      const latestKey = detail.latest_upload?.key;
      const latest = gallery.find((item) => item.key === latestKey);
      const embedded = gallery.find((item) => item.embedded);
      state.selectedKey = (latest || embedded || gallery[0]).key || null;
    }
  }

  function selectGalleryItem(key) {
    if (!key) return;
    state.selectedKey = key;
    renderGallery();
    renderSelectedImage();
  }

  function renderProfile() {
    const detail = state.detail;
    if (!detail) return;
    const student = detail.student || {};
    updateHeading("Student profile", `Students / ${student.full_name || student.student_id}`);
    renderProfileHead();
    renderFaceNotice();
    renderReadiness();
    renderGalleryFilters();
    renderGallery();
    renderSelectedImage();
    renderVerificationMetrics();
    renderCharts();
    renderAttempts();
    renderDetectionMetrics();
    renderSystemMetrics();
    renderComparisonIdentities();
    renderMetricCatalogue();

    const nav = $("#navStudentCount");
    if (nav && state.roster) nav.textContent = state.roster.students?.length ?? nav.textContent;
    renderGlobalModel({
      ...(state.overview?.model_config || {}),
      ...(detail.model_config || {}),
    });
  }

  function renderProfileHead() {
    const detail = state.detail;
    const container = $("#studentProfileHead");
    if (!detail || !container) return;
    const student = detail.student || {};
    const summary = detail.summary || {};
    const readiness = detail.readiness || {};
    const gallery = detail.gallery || [];
    const avatarItem =
      gallery.find((item) => item.embedded) || detail.latest_upload || gallery[0];
    const avatarText = initials(student.full_name, student.student_id);
    const avatar = avatarItem?.image_url
      ? `<img src="${esc(avatarItem.image_url)}" alt="${esc(student.full_name)} face thumbnail">`
      : esc(avatarText);

    container.innerHTML = `
      <div class="adm-profile-card">
        <div class="adm-profile-avatar" data-initials="${esc(avatarText)}">${avatar}</div>
        <div class="adm-profile-copy">
          <span class="adm-kicker">Student biometric profile</span>
          <h2>${esc(student.full_name)} <span class="adm-profile-code">${esc(student.student_id)}</span></h2>
          <div class="adm-profile-meta">
            <span><i class="bi bi-envelope"></i>${esc(student.email || "No email on file")}</span>
            <span><i class="bi bi-calendar3"></i>Joined ${esc(fmtDateTime(student.created_at))}</span>
          </div>
          <div class="adm-profile-courses">${courseBadges(student.courses, student.student_id, false)}</div>
        </div>
        <div class="adm-profile-side">
          ${readinessBadge(readiness.state)}
          <div class="adm-profile-stats">
            <span><strong>${summary.reference_embeddings ?? 0}</strong><small>reference ${plural(summary.reference_embeddings, "template", "templates")}</small></span>
            <span><strong>${summary.portal_attempts ?? 0}</strong><small>recognition ${plural(summary.portal_attempts, "attempt", "attempts")}</small></span>
            <span><strong>${summary.uploaded_images ?? 0}</strong><small>uploaded ${plural(summary.uploaded_images, "photo", "photos")}</small></span>
          </div>
          <button class="adm-btn adm-btn-outline" type="button" data-profile-action="upload" data-student="${esc(student.student_id)}">
            <i class="bi bi-cloud-arrow-up"></i> Add reference photo
          </button>
        </div>
      </div>`;
  }

  function renderFaceNotice() {
    const detail = state.detail;
    const notice = $("#faceDataNotice");
    if (!detail || !notice) return;
    const readiness = detail.readiness || {};
    const summary = detail.summary || {};
    const verification = detail.verification || {};
    const ready = readiness.state === "ready";
    const limited = readiness.state === "limited";
    notice.className = `adm-notice ${ready ? "is-ready" : limited ? "is-warning" : "is-warning"}`;
    notice.innerHTML = `
      <span class="adm-notice-icon"><i class="bi ${ready ? "bi-check2-circle" : "bi-activity"}"></i></span>
      <div class="w-100">
        <strong>${esc(ready ? "Recognition metrics are ready" : limited ? "Metrics available — limited sample" : "Metric readiness notice")}</strong>
        <p>${esc(readiness.message || "No readiness information is available.")}</p>
        <div class="d-flex flex-wrap gap-2 mt-2">
          <span class="adm-chip"><i class="bi bi-images"></i> ${esc(summary.uploaded_images ?? 0)} ${plural(summary.uploaded_images, "upload", "uploads")}</span>
          <span class="adm-chip"><i class="bi bi-person-check"></i> ${esc(summary.embedded_uploads ?? 0)} embedded</span>
          <span class="adm-chip"><i class="bi bi-scan"></i> ${esc(summary.portal_attempts ?? 0)} recognition ${plural(summary.portal_attempts, "attempt", "attempts")}</span>
          <span class="adm-chip is-muted">${esc(verification.genuine_trials ?? 0)} genuine ${plural(verification.genuine_trials, "trial", "trials")}</span>
          <span class="adm-chip is-muted">${esc(verification.impostor_trials ?? 0)} impostor ${plural(verification.impostor_trials, "trial", "trials")}</span>
          <span class="adm-chip is-muted">${esc(detail.evaluation_cohort?.identities ?? 0)} external ${plural(detail.evaluation_cohort?.identities ?? 0, "identity", "identities")}</span>
        </div>
      </div>`;
  }

  function renderReadiness() {
    const detail = state.detail;
    const container = $("#studentReadiness");
    if (!detail || !container) return;
    const readiness = detail.readiness || {};
    const checks = readiness.checks || [];
    const passed = checks.filter((check) => check.passed).length;
    const progress = checks.length ? (passed / checks.length) * 100 : 0;
    const meta = readinessMeta(readiness.state);
    container.innerHTML = `
      <div class="adm-readiness-card">
        <div class="adm-readiness-card-head">
          <div>
            <span class="adm-kicker">Evaluation data</span>
            <h3>${esc(meta.label)}</h3>
            <p>${esc(readiness.message || "No readiness information is available.")}</p>
          </div>
          <div class="adm-readiness-score">
            <strong>${passed}/${checks.length}</strong>
            <span>checks passed</span>
          </div>
        </div>
        <div class="adm-progress ${progress >= 100 ? "is-emerald" : ""}"><span style="width:${progress.toFixed(1)}%"></span></div>
        <div class="adm-readiness-checks">
          ${checks
            .map(
              (check) => `
              <div class="adm-readiness-check ${check.passed ? "is-pass" : "is-pending"}">
                <i class="bi ${check.passed ? "bi-check2-circle" : "bi-circle"}"></i>
                <div><strong>${esc(check.label)}</strong><small>${esc(check.detail || "")}</small></div>
              </div>`
            )
            .join("")}
        </div>
        <div class="adm-readiness-foot">
          <span class="adm-chip ${readiness.metrics_computable ? "is-success" : "is-amber"}">
            <i class="bi ${readiness.metrics_computable ? "bi-check2-circle" : "bi-hourglass-split"}"></i>
            ${readiness.metrics_computable ? "Verification metrics computable" : "More evidence required"}
          </span>
          <span class="adm-chip is-muted">${esc(detail.identification?.identity_count ?? 0)} gallery ${plural(detail.identification?.identity_count, "identity", "identities")} · ${esc(detail.evaluation_cohort?.identities ?? 0)} external</span>
        </div>
      </div>`;
  }

  /* ------------------------------------------------------------------ Gallery */
  function renderGalleryFilters() {
    const search = $("#gallerySearch");
    const embedded = $("#galleryEmbeddedOnly");
    if (search) search.value = state.gallery.query;
    if (embedded) embedded.checked = state.gallery.embeddedOnly;
  }

  function filteredGallery() {
    const detail = state.detail;
    if (!detail) return [];
    const query = state.gallery.query.toLowerCase();
    return (detail.gallery || []).filter((item) => {
      if (state.gallery.embeddedOnly && !item.embedded) return false;
      if (!query) return true;
      return [item.file_name, item.key, item.quality?.label, item.student_id]
        .join(" ")
        .toLowerCase()
        .includes(query);
    });
  }

  function renderGallery() {
    const gallery = $("#faceGallery");
    if (!gallery) return;
    const detail = state.detail;
    const items = filteredGallery();
    const countBadge = $("#galleryCount");
    if (countBadge) countBadge.textContent = items.length;

    if (!items.length) {
      gallery.innerHTML = emptyState(
        "bi-images",
        detail && (detail.gallery || []).length
          ? "No uploaded photos match the current filters."
          : "This student has not uploaded any face photos yet."
      );
    } else {
      gallery.innerHTML = items
        .map((item) => {
          const active = item.key === state.selectedKey ? " is-active" : "";
          const statusClass = item.embedded ? "is-ok" : "is-warn";
          const quality =
            isNumber(item.quality?.score) ? `${item.quality.score.toFixed(0)} / 100` : "N/A";
          return `
            <button class="adm-gallery-card${active}" type="button" data-gallery-key="${esc(item.key)}" title="${esc(item.file_name)}">
              <div class="adm-gallery-thumb">
                <img src="${esc(item.image_url)}" alt="${esc(item.student_name)} face upload" loading="lazy">
                <span class="adm-gallery-status ${statusClass}">${item.embedded ? "Embedded" : "No embedding"}</span>
                <span class="adm-gallery-quality">${esc(quality)}</span>
              </div>
              <div class="adm-gallery-info">
                <div class="adm-gallery-name">${esc(item.file_name)}</div>
                <div class="adm-gallery-sub">
                  <span>${esc(item.student_id)}</span>
                  <span>${esc(item.quality?.label || "Unknown")}</span>
                </div>
                <div class="adm-gallery-file">${esc(fmtDateTime(item.uploaded_at))}</div>
              </div>
            </button>`;
        })
        .join("");
    }

    const meta = $("#galleryMeta");
    if (meta) {
      const metaInfo = detail?.gallery_meta || {};
      const total = metaInfo.total ?? (detail?.gallery || []).length;
      const embedded = metaInfo.embedded_total ?? (detail?.gallery || []).filter((item) => item.embedded).length;
      const truncated = metaInfo.truncated
        ? ` Showing the newest ${metaInfo.shown || items.length} photos.`
        : "";
      const embeddedNote =
        embedded === 1 ? "1 with an embedding" : `${embedded} with embeddings`;
      meta.textContent = `${items.length} shown of ${total} upload${total === 1 ? "" : "s"} · ${embeddedNote}.${truncated}`;
    }
  }

  function renderSelectedImage() {
    const detail = state.detail;
    const item = detail?.gallery?.find((entry) => entry.key === state.selectedKey);
    const stage = $("#selectedImageStage");
    const subtitle = $("#selectedImageSubtitle");
    const meta = $("#selectedImageMeta");
    const openButton = $("#openImageBtn");
    const statusPill = $("#selectedStatusPill");
    const qualityRing = $("#qualityRing");
    const qualityLabel = $("#qualityLabel");
    const qualityMetrics = $("#qualityMetrics");
    const nearest = $("#nearestMatches");

    if (!item) {
      if (subtitle) subtitle.textContent = "Choose a photo from the gallery below.";
      if (stage) stage.innerHTML = `<div class="adm-photo-empty"><i class="bi bi-person-bounding-box"></i><span>Select an uploaded photo</span></div>`;
      if (meta) meta.innerHTML = '<span class="adm-empty-note">No photo selected yet.</span>';
      if (openButton) openButton.disabled = true;
      if (statusPill) {
        statusPill.className = "adm-chip";
        statusPill.textContent = "Waiting";
      }
      if (qualityRing) {
        qualityRing.style.setProperty("--score", "0");
        qualityRing.innerHTML = "<strong>—</strong><small>/100</small>";
      }
      if (qualityLabel) qualityLabel.textContent = "No photo selected";
      if (qualityMetrics) qualityMetrics.innerHTML = "";
      if (nearest) nearest.innerHTML = '<div class="adm-empty-note">Select an embedded photo to inspect matches.</div>';
      return;
    }

    if (subtitle) {
      subtitle.textContent = `${item.student_name} · ${item.student_id} · ${item.file_name}`;
    }
    if (openButton) openButton.disabled = false;

    if (stage) {
      const box = Array.isArray(item.face_box) && item.face_box.length === 4 ? item.face_box : null;
      let boxMarkup = "";
      if (box && isNumber(item.width) && isNumber(item.height) && item.width > 0 && item.height > 0) {
        const left = clamp((box[0] / item.width) * 100);
        const top = clamp((box[1] / item.height) * 100);
        const width = clamp((box[2] / item.width) * 100);
        const height = clamp((box[3] / item.height) * 100);
        boxMarkup = `<div class="adm-face-box" style="left:${left.toFixed(2)}%;top:${top.toFixed(2)}%;width:${width.toFixed(2)}%;height:${height.toFixed(2)}%"></div>`;
      }
      stage.innerHTML = `
        <div class="adm-photo-canvas">
          <img id="selectedPhotoImage" src="${esc(item.image_url)}" alt="${esc(item.student_name)} face upload" style="display:block;max-width:100%;max-height:500px;width:auto;height:auto;object-fit:contain;margin:0 auto;">
          ${boxMarkup}
          <span class="adm-photo-badge ${item.embedded ? "" : "is-muted"}">
            <i class="bi ${item.embedded ? "bi-check2-circle" : "bi-slash-circle"}"></i>
            ${item.embedded ? "Embedding stored" : "No embedding"}
          </span>
        </div>`;
    }

    const quality = item.quality || {};
    const qualityScore = isNumber(quality.score) ? quality.score : null;
    if (qualityRing) {
      qualityRing.style.setProperty("--score", String(qualityScore ?? 0));
      qualityRing.innerHTML = `<strong>${qualityScore == null ? "—" : qualityScore.toFixed(0)}</strong><small>/100</small>`;
    }
    if (qualityLabel) {
      qualityLabel.textContent =
        qualityScore == null ? "Quality unavailable" : `${quality.label || "Measured"} image quality`;
    }
    if (statusPill) {
      statusPill.className = `adm-chip ${item.embedded ? "is-success" : "is-danger"}`;
      statusPill.textContent = item.embedded ? "Embedded" : "Not embedded";
    }

    const embeddingDimensions = detail?.model_config?.embedding_dimensions;
    const faceRatio = isNumber(quality.face_ratio) ? `${(quality.face_ratio * 100).toFixed(1)}%` : "—";
    if (qualityMetrics) {
      qualityMetrics.innerHTML = [
        ["Sharpness", quality.sharpness != null ? `${quality.sharpness}` : "—", "/100"],
        ["Brightness", quality.brightness != null ? `${Number(quality.brightness).toFixed(1)}` : "—", "/255"],
        ["Contrast", quality.contrast != null ? `${Number(quality.contrast).toFixed(1)}` : "—", "std"],
        ["Blur variance", quality.blur_variance != null ? `${Number(quality.blur_variance).toFixed(1)}` : "—", "Laplacian"],
        ["Face area", faceRatio, "of image"],
        ["Detection", item.detection_score != null ? `${Number(item.detection_score).toFixed(4)}` : "—", "score"],
        ["Embedding", embeddingDimensions ? `${embeddingDimensions}-d` : "—", "vector"],
        ["Inference", item.inference_ms != null ? `${item.inference_ms}` : "—", "ms"],
      ]
        .map(
          ([label, value, note]) => `
          <div class="adm-mini-card">
            <span>${esc(label)}</span>
            <strong>${esc(value)}</strong>
            <small>${esc(note)}</small>
          </div>`
        )
        .join("");
    }

    if (meta) {
      meta.innerHTML = [
        ["bi-calendar3", fmtDateTime(item.uploaded_at)],
        ["bi-aspect-ratio", item.width && item.height ? `${item.width} × ${item.height}px` : "—"],
        ["bi-file-earmark-image", fmtBytes(item.file_size)],
        ["bi-cpu", item.model_version || "No model"],
        ["bi-sliders2", `threshold ${item.threshold ?? detail?.threshold ?? "—"}`],
      ]
        .map(
          ([icon, text]) =>
            `<span class="adm-selected-chip"><i class="bi ${icon}"></i>${esc(text)}</span>`
        )
        .join("");
    }

    renderMatches(item);
    if (nearest) {
      // renderMatches writes directly; this branch keeps the element referenced
      // so future additions can reuse the same container.
    }
  }

  function renderMatches(item) {
    const container = $("#nearestMatches");
    if (!container) return;
    if (!item.embedded) {
      container.innerHTML = `
        <div class="adm-match-empty">
          <i class="bi bi-info-circle"></i>
          <span>No embedding is stored for this upload, so similarity cannot be computed. Add a clearer, front-facing photo to enrol this face.</span>
        </div>`;
      return;
    }
    const matches = item.matches;
    if (!matches) {
      container.innerHTML = '<div class="adm-empty-note">No pairwise comparison available for this photo.</div>';
      return;
    }

    const cards = [];
    const same = matches.nearest_same;
    if (same) {
      const accepted = same.accepted;
      cards.push(`
        <div class="adm-match-card ${accepted ? "is-success" : "is-danger"}">
          <div class="adm-match-head">
            <span class="adm-match-label"><i class="bi bi-person-check"></i> Nearest genuine (same student)</span>
            <span class="adm-match-score">${Number(same.similarity).toFixed(4)}</span>
          </div>
          <div class="adm-match-name">${esc(same.student_name)} · ${esc(same.student_id)}</div>
          <div class="adm-match-bar"><span style="width:${percentileWidth(Number(same.similarity) * 100)}%"></span></div>
          <div class="adm-match-sub d-flex justify-content-between gap-2">
            <span>cos ${Number(1 - same.similarity).toFixed(4)} · L2 ${Number(same.distance).toFixed(4)}</span>
            <span>${accepted ? "accepted" : "below threshold"}</span>
          </div>
        </div>`);
    } else {
      cards.push(`
        <div class="adm-match-card is-muted">
          <div class="adm-match-head">
            <span class="adm-match-label"><i class="bi bi-person-plus"></i> Nearest genuine (same student)</span>
            <span class="adm-match-score">—</span>
          </div>
          <div class="adm-match-sub">Only one reference photo exists for this student. Add another photo to calculate a genuine match.</div>
        </div>`);
    }

    const other = matches.nearest_other;
    if (other) {
      const accepted = other.accepted;
      cards.push(`
        <div class="adm-match-card ${accepted ? "is-danger" : "is-muted"}">
          <div class="adm-match-head">
            <span class="adm-match-label"><i class="bi bi-person-x"></i> Nearest impostor (different identity)</span>
            <span class="adm-match-score">${Number(other.similarity).toFixed(4)}</span>
          </div>
          <div class="adm-match-name">${esc(other.student_name)} · ${esc(other.student_id)}${other.external ? ' <span class="adm-chip is-muted">External</span>' : ""}</div>
          <div class="adm-match-bar"><span style="width:${percentileWidth(Number(other.similarity) * 100)}%"></span></div>
          <div class="adm-match-sub d-flex justify-content-between gap-2">
            <span>cos ${Number(1 - other.similarity).toFixed(4)} · L2 ${Number(other.distance).toFixed(4)}</span>
            <span>${accepted ? "false-match risk" : "below threshold"}</span>
          </div>
        </div>`);
    } else {
      cards.push(`
        <div class="adm-match-card is-muted">
          <div class="adm-match-head">
            <span class="adm-match-label"><i class="bi bi-people"></i> Nearest impostor (different identity)</span>
            <span class="adm-match-score">—</span>
          </div>
          <div class="adm-match-sub">No other identity is available yet, so an impostor comparison cannot be calculated.</div>
        </div>`);
    }

    const margin = isNumber(matches.margin) ? matches.margin.toFixed(4) : "—";
    container.innerHTML = `
      ${cards.join("")}
      <div class="adm-threshold-note">
        A pair is accepted when cosine similarity is at least ${esc(item.threshold ?? state.detail?.threshold ?? "—")}.
        Current score margin: <strong>${esc(margin)}</strong>.
      </div>`;
  }

  /* ------------------------------------------------------------- Verification */
  const VERIFICATION_CARDS = [
    { key: "accuracy", abbr: "ACC", name: "Accuracy", hint: "Correct genuine + impostor decisions", format: "percent", requires: "genuine and impostor trials" },
    { key: "precision", abbr: "PRE", name: "Precision", hint: "Accepted trials that are genuine", format: "percent", requires: "genuine and impostor trials" },
    { key: "recall", abbr: "REC", name: "Recall / TAR", hint: "Genuine trials accepted", format: "percent", requires: "genuine trials" },
    { key: "f1", abbr: "F1", name: "F1 score", hint: "Harmonic mean of precision and recall", format: "percent", requires: "genuine and impostor trials" },
    { key: "far", abbr: "FAR", name: "False acceptance rate", hint: "Also shown as FMR", format: "percent", requires: "impostor trials" },
    { key: "frr", abbr: "FRR", name: "False rejection rate", hint: "Also shown as FNMR", format: "percent", requires: "genuine trials" },
    { key: "tar", abbr: "TAR", name: "True acceptance rate", hint: "Genuine trials accepted", format: "percent", requires: "genuine trials" },
    { key: "trr", abbr: "TRR", name: "True rejection rate", hint: "Specificity for impostor trials", format: "percent", requires: "impostor trials" },
    { key: "specificity", abbr: "SPEC", name: "Specificity", hint: "Impostor trials correctly rejected", format: "percent", requires: "impostor trials" },
    { key: "fmr", abbr: "FMR", name: "False match rate", hint: "Alias of FAR", format: "percent", requires: "impostor trials" },
    { key: "fnmr", abbr: "FNMR", name: "False non-match rate", hint: "Alias of FRR", format: "percent", requires: "genuine trials" },
    { key: "eer", abbr: "EER", name: "Equal error rate", hint: "Point where FAR and FRR meet", format: "percent", requires: "genuine and impostor trials" },
    { key: "roc_auc", abbr: "AUC", name: "ROC-AUC", hint: "Discrimination across all thresholds", format: "percent", requires: "genuine and impostor trials" },
    { key: "avg_genuine_similarity", abbr: "GEN", name: "Avg genuine similarity", hint: "Mean cosine similarity of same-identity trials", format: "score", requires: "genuine trials" },
    { key: "avg_impostor_similarity", abbr: "IMP", name: "Avg impostor similarity", hint: "Mean cosine similarity of cross-identity trials", format: "score", requires: "impostor trials" },
    { key: "similarity_margin", abbr: "SEP", name: "Mean similarity margin", hint: "Genuine mean minus impostor mean", format: "score", requires: "genuine and impostor trials" },
  ];

  function metricValue(value, format) {
    if (format === "percent") return fmtPercent(value);
    return fmtScore(value);
  }

  function renderVerificationMetrics() {
    const detail = state.detail;
    if (!detail) return;
    const verification = detail.verification || {};
    const grid = $("#verificationMetricGrid");
    if (grid) {
      grid.innerHTML = VERIFICATION_CARDS.map((metric) => {
        const raw = verification[metric.key];
        const value = metricValue(raw, metric.format);
        const empty = value == null;
        return `
          <article class="adm-metric-card ${empty ? "is-empty" : ""}">
            <div class="adm-metric-card-top">
              <span class="adm-metric-abbr">${esc(metric.abbr)}</span>
              <span class="adm-metric-state">${empty ? "N/A" : "computed"}</span>
            </div>
            <div class="adm-metric-value">${empty ? "N/A" : esc(value)}</div>
            <div class="adm-metric-name">${esc(metric.name)}</div>
            <div class="adm-metric-hint">${empty ? `Needs ${esc(metric.requires)}.` : esc(metric.hint)}</div>
          </article>`;
      }).join("");
    }

    const sample = $("#samplePairsPill");
    if (sample) {
      sample.textContent = `${verification.genuine_trials ?? 0} genuine · ${verification.impostor_trials ?? 0} impostor trials`;
    }
    const eerChip = $("#eerChip");
    if (eerChip) {
      eerChip.textContent =
        isNumber(verification.eer) ? `EER ${verification.eer.toFixed(2)}%` : "EER N/A";
    }
    const aucChip = $("#aucChip");
    if (aucChip) {
      aucChip.textContent =
        isNumber(verification.roc_auc) ? `AUC ${verification.roc_auc.toFixed(2)}%` : "AUC N/A";
    }
  }

  /* ------------------------------------------------------------------- Charts */
  const chartEmpty = (icon, message) =>
    `<div class="adm-chart-empty"><i class="bi ${icon}"></i><span>${esc(message)}</span></div>`;

  function linePath(points) {
    return points
      .map((point, index) => `${index === 0 ? "M" : "L"}${point[0].toFixed(2)} ${point[1].toFixed(2)}`)
      .join(" ");
  }

  function axisGrid(xTicks, yTicks, xScale, yScale, width, height, padding) {
    const lines = [];
    yTicks.forEach((tick) => {
      const y = yScale(tick);
      lines.push(`<line class="adm-chart-grid-line" x1="${padding.left}" y1="${y.toFixed(2)}" x2="${width - padding.right}" y2="${y.toFixed(2)}"></line>`);
      lines.push(`<text class="adm-chart-axis-label" x="${padding.left - 8}" y="${(y + 3).toFixed(2)}" text-anchor="end">${tick}</text>`);
    });
    xTicks.forEach((tick, index) => {
      const x = xScale(tick);
      const anchor = index === 0 ? "start" : index === xTicks.length - 1 ? "end" : "middle";
      lines.push(`<text class="adm-chart-axis-label" x="${x.toFixed(2)}" y="${height - padding.bottom + 16}" text-anchor="${anchor}">${esc(tick)}</text>`);
    });
    return lines.join("");
  }

  function renderCharts() {
    const detail = state.detail;
    if (!detail) return;
    const verification = detail.verification || {};
    renderFarFrrChart(verification);
    renderRocChart(verification);
  }

  function renderFarFrrChart(verification) {
    const container = $("#farFrrChart");
    if (!container) return;
    const curve = Array.isArray(verification.curve) ? verification.curve : [];
    if (!curve.length) {
      container.innerHTML = chartEmpty(
        "bi-graph-down",
        "FAR/FRR needs both genuine and impostor trials. Enrol another student or seed the external evaluation cohort."
      );
      return;
    }

    const width = 720;
    const height = 300;
    const padding = { top: 16, right: 18, bottom: 34, left: 46 };
    const thresholds = curve.map((point) => Number(point.threshold)).filter(Number.isFinite);
    const xMin = Math.min(...thresholds);
    const xMax = Math.max(...thresholds);
    const xScale = (value) =>
      padding.left +
      ((xMax === xMin ? 0.5 : (value - xMin) / (xMax - xMin)) *
        (width - padding.left - padding.right));
    const yScale = (value) =>
      padding.top + (1 - clamp(value) / 100) * (height - padding.top - padding.bottom);
    const yTicks = [0, 25, 50, 75, 100];
    const xTicks = Array.from({ length: 5 }, (_, index) =>
      xMin + (index / 4) * (xMax - xMin)
    ).map((value) => value.toFixed(2));
    const xValues = xTicks.map(Number);

    const farPoints = curve.map((point) => [xScale(Number(point.threshold)), yScale(Number(point.far))]);
    const frrPoints = curve.map((point) => [xScale(Number(point.threshold)), yScale(Number(point.frr))]);

    const threshold = Number(verification.threshold);
    const thresholdLine =
      Number.isFinite(threshold) && threshold >= xMin && threshold <= xMax
        ? `<line class="adm-chart-threshold-line" x1="${xScale(threshold).toFixed(2)}" y1="${padding.top}" x2="${xScale(threshold).toFixed(2)}" y2="${height - padding.bottom}"></line>
           <text class="adm-chart-axis-label" x="${(xScale(threshold) + 5).toFixed(2)}" y="${padding.top + 11}" fill="#b45309">t=${esc(verification.threshold)}</text>`
        : "";

    const operating = verification.operating_point;
    const dots = operating
      ? `<circle class="adm-chart-dot is-far" cx="${xScale(threshold).toFixed(2)}" cy="${yScale(Number(operating.far)).toFixed(2)}" r="3.5"></circle>
         <circle class="adm-chart-dot is-frr" cx="${xScale(threshold).toFixed(2)}" cy="${yScale(Number(operating.frr)).toFixed(2)}" r="3.5"></circle>`
      : "";

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="FAR and FRR against similarity threshold">
        <text class="adm-chart-axis-title" x="${padding.left}" y="10">ERROR RATE (%)</text>
        ${axisGrid(xValues, yTicks, xScale, yScale, width, height, padding)}
        ${thresholdLine}
        <path class="adm-chart-line is-far" d="${linePath(farPoints)}"></path>
        <path class="adm-chart-line is-frr" d="${linePath(frrPoints)}"></path>
        ${dots}
        <text class="adm-chart-axis-title" x="${width - padding.right}" y="${height - 2}" text-anchor="end">SIMILARITY THRESHOLD</text>
      </svg>`;
  }

  function renderRocChart(verification) {
    const container = $("#rocChart");
    if (!container) return;
    const roc = Array.isArray(verification.roc) ? verification.roc : [];
    if (!roc.length) {
      container.innerHTML = chartEmpty(
        "bi-graph-up",
        "ROC needs both genuine and impostor trials for this student."
      );
      return;
    }

    const width = 640;
    const height = 300;
    const padding = { top: 16, right: 20, bottom: 34, left: 46 };
    const xScale = (value) =>
      padding.left + (clamp(value) / 100) * (width - padding.left - padding.right);
    const yScale = (value) =>
      padding.top + (1 - clamp(value) / 100) * (height - padding.top - padding.bottom);
    const points = [{ fpr: 0, tpr: 0 }, ...roc, { fpr: 100, tpr: 100 }]
      .map((point) => ({ fpr: Number(point.fpr), tpr: Number(point.tpr) }))
      .filter((point) => Number.isFinite(point.fpr) && Number.isFinite(point.tpr))
      .sort((a, b) => a.fpr - b.fpr || a.tpr - b.tpr);
    const path = linePath(points.map((point) => [xScale(point.fpr), yScale(point.tpr)]));
    const area = `${path} L${xScale(points[points.length - 1].fpr).toFixed(2)} ${yScale(0).toFixed(2)} L${xScale(points[0].fpr).toFixed(2)} ${yScale(0).toFixed(2)} Z`;
    const xTicks = [0, 25, 50, 75, 100];

    container.innerHTML = `
      <svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Receiver operating characteristic curve">
        <text class="adm-chart-axis-title" x="${padding.left}" y="10">TRUE ACCEPTANCE (%)</text>
        ${axisGrid(xTicks, xTicks, xScale, yScale, width, height, padding)}
        <line class="adm-chart-chance-line" x1="${xScale(0).toFixed(2)}" y1="${yScale(0).toFixed(2)}" x2="${xScale(100).toFixed(2)}" y2="${yScale(100).toFixed(2)}"></line>
        <path class="adm-chart-area" d="${area}"></path>
        <path class="adm-chart-line is-roc" d="${path}"></path>
        <circle class="adm-chart-dot is-frr" cx="${xScale(0).toFixed(2)}" cy="${yScale(0).toFixed(2)}" r="3"></circle>
        <text class="adm-chart-axis-title" x="${width - padding.right}" y="${height - 2}" text-anchor="end">FALSE ACCEPTANCE (%)</text>
      </svg>`;
  }

  /* ---------------------------------------------------------------- Attempts */
  function renderAttempts() {
    const detail = state.detail;
    const body = $("#attemptsBody");
    if (!detail || !body) return;
    const attempts = detail.attempts || [];
    const summary = detail.attempt_summary || {};
    const count = $("#attemptsCount");
    if (count) count.textContent = attempts.length;
    const summaryChip = $("#attemptsSummary");
    if (summaryChip) {
      summaryChip.textContent = attempts.length
        ? `${summary.total ?? attempts.length} total · ${summary.accepted ?? 0} accepted · ${summary.rejected ?? 0} rejected`
        : "No attempts";
    }
    if (!attempts.length) {
      body.innerHTML = '<tr><td colspan="8" class="adm-empty-cell">This student has not made a recognition attempt from the portal yet.</td></tr>';
      return;
    }

    body.innerHTML = attempts
      .map((attempt) => {
        const roleChip = attempt.evaluation_role
          ? `<span class="adm-chip ${attempt.evaluation_role === "impostor" ? "is-amber" : "is-success"}">${esc(titleCase(attempt.evaluation_role))} trial</span>`
          : '<span class="adm-chip is-muted">Unscored</span>';
        const thresholdMargin = attempt.threshold_margin;
        const marginMarkup =
          thresholdMargin != null
            ? `<span class="adm-margin-value${thresholdMargin < 0 ? " is-negative" : ""}">${thresholdMargin >= 0 ? "+" : ""}${Number(thresholdMargin).toFixed(4)}</span>
               <div class="adm-mini-note">vs ${Number(attempt.threshold ?? 0.45).toFixed(2)} threshold</div>`
            : "N/A";
        const otherMarkup =
          attempt.impostor_similarity != null
            ? Number(attempt.impostor_similarity).toFixed(4)
            : '<span class="adm-chip is-muted adm-legacy-chip"><i class="bi bi-clock-history"></i>Not stored</span>';
        const captureMarkup = attempt.quality_score != null
          ? `<div>${Number(attempt.quality_score).toFixed(1)}/100</div>
             <div class="adm-mini-note">${attempt.face_area != null ? `${Number(attempt.face_area).toFixed(1)}% face area` : "capture frame"}</div>`
          : '<span class="adm-chip is-muted adm-legacy-chip"><i class="bi bi-clock-history"></i>Legacy</span>';
        const note = [
          attempt.note,
          attempt.best_student_id ? `Best match: ${attempt.best_student_name || attempt.best_student_id} (${attempt.best_student_id})` : null,
          attempt.detection_score != null ? `Detection score ${Number(attempt.detection_score).toFixed(4)}` : null,
          attempt.inference_ms != null ? `Inference ${Number(attempt.inference_ms).toFixed(2)} ms` : null,
          attempt.quality_score == null ? "No captured frame was stored for this historical check." : null,
          attempt.model_version ? `Model ${attempt.model_version}` : null,
        ]
          .filter(Boolean)
          .join(" · ");
        return `
          <tr title="${esc(note)}">
            <td data-label="Time">
              <div>${esc(fmtDateTime(attempt.timestamp))}</div>
              <div class="adm-mini-note">${esc(attempt.source === "backfill" ? "Imported attendance" : titleCase(attempt.source || "portal"))}</div>
            </td>
            <td data-label="Session">
              <div>${esc(attempt.course_code || "—")}</div>
              <div class="adm-mini-note">${esc(attempt.course_name || (attempt.session_id ? `Session #${attempt.session_id}` : "No session"))}</div>
            </td>
            <td data-label="Status">
              ${statusChip(attempt.status)}
              <div class="mt-1">${roleChip}</div>
            </td>
            <td data-label="Own similarity">${attempt.own_similarity != null ? Number(attempt.own_similarity).toFixed(4) : "N/A"}</td>
            <td data-label="Closest other">${otherMarkup}</td>
            <td data-label="Margin">${marginMarkup}</td>
            <td data-label="Capture">${captureMarkup}</td>
            <td data-label="Attendance">${attempt.attendance_marked ? '<span class="adm-chip is-success">Marked</span>' : '<span class="adm-chip is-muted">Not marked</span>'}</td>
          </tr>`;
      })
      .join("");
  }

  /* ----------------------------------------------------------- Detection/system */
  function renderDetectionMetrics() {
    const container = $("#detectionMetrics");
    if (!container) return;
    const detail = state.detail;
    if (!detail) return;
    const detection = detail.detection || {};
    const buckets = detection.quality_buckets || {};
    const capture = detection.attempt_capture || {};
    const coverage = isNumber(detection.coverage) ? `${detection.coverage.toFixed(2)}%` : null;
    const detectionScore = isNumber(detection.avg_detection_confidence)
      ? detection.avg_detection_confidence.toFixed(4)
      : null;
    const qualityScore = isNumber(detection.avg_quality_score)
      ? `${detection.avg_quality_score.toFixed(1)}/100`
      : null;
    const qualitySample = isNumber(detection.quality_sample_size)
      ? `${detection.quality_sample_size} ${plural(detection.quality_sample_size, "image", "images")} · ${detection.quality_sample_basis || "uploads"}`
      : "Heuristic 0–100 capture quality";
    const captureQuality = isNumber(capture.avg_quality_score)
      ? `${capture.avg_quality_score.toFixed(1)}/100`
      : null;
    const captureBasis = capture.capture_basis || "reference photos";
    const captureNote = capture.scored_attempts
      ? `${capture.scored_attempts} portal ${plural(capture.scored_attempts, "capture", "captures")} with stored frames`
      : `${capture.legacy_attempts ?? 0} legacy ${plural(capture.legacy_attempts, "check", "checks")} · ${captureBasis}`;
    const faceArea = isNumber(detection.avg_face_area)
      ? `${detection.avg_face_area.toFixed(1)}%`
      : null;
    const iouValue = isNumber(detection.iou)
      ? `${(detection.iou * 100).toFixed(2)}%`
      : null;
    const mapValue = isNumber(detection.map)
      ? `${detection.map.toFixed(2)}%`
      : null;
    const agreementNote = detection.detection_note ||
      "InsightFace boxes vs independent Haar detector";

    container.innerHTML = [
      statTile("Uploaded photos", fmtNumber(detection.uploaded_images), "JPEG / PNG / JFIF files in this student's folder", "bi-images", "cyan"),
      statTile("Embedded photos", fmtNumber(detection.embedded_uploads), "Photos with a stored recognition vector", "bi-person-check", "emerald"),
      statTile("Enrolment coverage", coverage, "Embedded uploads / all uploads", "bi-pie-chart"),
      statTile("Avg detection score", detectionScore, "Mean face detector confidence", "bi-bounding-box", "amber"),
      statTile("Avg face area", faceArea, `${detection.face_area_sample_size ?? 0} embedded reference images`, "bi-aspect-ratio", "cyan"),
      statTile("Avg image quality", qualityScore, qualitySample, "bi-stars", "emerald"),
      statTile(
        "Quality mix",
        `E${buckets.excellent ?? 0} · G${buckets.good ?? 0} · F${buckets.fair ?? 0} · P${buckets.poor ?? 0}`,
        "Excellent / Good / Fair / Poor",
        "bi-sliders"
      ),
      statTile("Capture quality", captureQuality, captureNote, "bi-camera", "cyan"),
      statTile(
        "Capture geometry",
        capture.avg_blur_variance != null
          ? `blur ${Number(capture.avg_blur_variance).toFixed(1)}`
          : null,
        capture.avg_brightness != null
          ? `brightness ${Number(capture.avg_brightness).toFixed(1)} · contrast ${Number(capture.avg_contrast ?? 0).toFixed(1)} · ${Number(capture.avg_face_area ?? 0).toFixed(1)}% area`
          : "No capture geometry available yet",
        "bi-brightness-high"
      ),
      statTile("IoU vs Haar", iouValue, `${detection.iou_sample_size ?? 0} cross-detector samples`, "bi-bounding-box-circles", "amber"),
      statTile("mAP @ IoU 0.5", mapValue, agreementNote, "bi-graph-up-arrow", "amber"),
    ].join("");
  }

  function renderSystemMetrics() {
    const container = $("#systemMetrics");
    if (!container) return;
    const detail = state.detail;
    if (!detail) return;
    const identification = detail.identification || {};
    const system = detail.system || {};
    const config = detail.model_config || {};
    const cohort = detail.evaluation_cohort || {};
    const cohortIdentities = cohort.identities ?? 0;
    const cohortImages = cohort.images ?? 0;
    const rankNote = `Ranked against ${identification.identity_count ?? 0} gallery identities (${cohortIdentities} external)`;
    const rank1 = isNumber(identification.rank1) ? `${identification.rank1.toFixed(2)}%` : null;
    const rank5 = isNumber(identification.rank5) ? `${identification.rank5.toFixed(2)}%` : null;
    const inference = isNumber(system.avg_inference_ms) ? `${system.avg_inference_ms.toFixed(2)} ms` : null;
    const fps = isNumber(system.fps_estimate) ? `${system.fps_estimate.toFixed(2)} fps` : null;

    container.innerHTML = [
      statTile("Rank-1 identification", rank1, rankNote, "bi-1-circle", "emerald"),
      statTile("Rank-5 identification", rank5, rankNote, "bi-5-circle", "emerald"),
      statTile(
        "Probes",
        fmtNumber(identification.probes),
        `${identification.portal_probes ?? 0} portal · ${identification.reference_probes ?? 0} reference`,
        "bi-crosshair",
        "cyan"
      ),
      statTile(
        "Eligible identities",
        fmtNumber(identification.identity_count),
        `${cohortIdentities} external · ${(identification.identity_count ?? 0) - cohortIdentities} enrolled`,
        "bi-people"
      ),
      statTile(
        "Evaluation cohort",
        fmtNumber(cohortIdentities),
        `${cohortImages} public benchmark ${plural(cohortImages, "face", "faces")} · not enrolled`,
        "bi-globe2",
        "cyan"
      ),
      statTile(
        "Avg inference",
        inference,
        system.inference_sample_size
          ? `${system.inference_sample_size} measured ${plural(system.inference_sample_size, "run", "runs")}`
          : "Measured during uploads and recognition attempts",
        "bi-lightning-charge",
        "amber"
      ),
      statTile("FPS estimate", fps, "Single image per inference interval", "bi-speedometer2", "amber"),
      statTile(
        "Embedding dimensions",
        config.embedding_dimensions != null ? `${config.embedding_dimensions}-d` : null,
        config.recognition_model || "Recognition model",
        "bi-braces"
      ),
      statTile("Active threshold", config.similarity_threshold, "Cosine-similarity decision boundary", "bi-sliders2"),
    ].join("");

    const cohortList = $("#evaluationCohortList");
    if (cohortList) {
      const names = Array.isArray(cohort.names) ? cohort.names : [];
      cohortList.innerHTML = names.length
        ? names
            .map(
              (name) => `
              <span class="adm-cohort-chip">
                <i class="bi bi-person-bounding-box"></i>
                <span>${esc(name)}</span>
                <span class="adm-chip is-muted">External</span>
              </span>`
            )
            .join("")
        : '<div class="adm-empty-note">No external evaluation identities are seeded. Add another student or run the evaluation cohort seed command.</div>';
    }
    const cohortCount = $("#evaluationCohortCount");
    if (cohortCount) {
      cohortCount.textContent = `${cohortIdentities} ${plural(cohortIdentities, "identity", "identities")} · ${cohortImages} ${plural(cohortImages, "image", "images")}`;
    }
  }

  function renderComparisonIdentities() {
    const container = $("#studentComparisonList");
    if (!container) return;
    const detail = state.detail;
    if (!detail) return;
    const items = Array.isArray(detail.comparison_identities)
      ? detail.comparison_identities
      : [];
    if (!items.length) {
      container.innerHTML =
        '<div class="adm-mini-note">No second identity uploaded for this student yet.</div>';
      return;
    }
    container.innerHTML = items
      .map(
        (item) => `
        <div class="adm-comparison-item">
          <img src="${esc(item.image_url)}" alt="${esc(item.display_name)}" loading="lazy">
          <div class="adm-comparison-copy">
            <strong>${esc(item.display_name)}</strong>
            <span>${esc(fmtDateTime(item.created_at))}${item.quality_score != null ? ` · quality ${Number(item.quality_score).toFixed(1)}/100` : ""}</span>
          </div>
          <span class="adm-chip is-muted">Calculations only</span>
          <button class="adm-icon-action is-danger" type="button" data-delete-comparison-id="${item.id}" title="Remove second identity" aria-label="Remove second identity">
            <i class="bi bi-trash3"></i>
          </button>
        </div>`
      )
      .join("");
  }

  async function handleComparisonIdentitySubmit(event) {
    event.preventDefault();
    const detail = state.detail;
    if (!detail) return;
    const studentCode = detail.student?.student_id;
    const fileInput = $("#comparisonIdentityFile");
    const labelInput = $("#comparisonIdentityLabel");
    const message = $("#comparisonIdentityMsg");
    if (!studentCode || !fileInput?.files.length) {
      if (message) message.textContent = "Choose a photo of a different person first.";
      return;
    }

    const form = new FormData();
    form.append("file", fileInput.files[0]);
    if (labelInput?.value.trim()) form.append("label", labelInput.value.trim());
    if (message) {
      message.className = "adm-mini-note mt-2";
      message.textContent = "Checking the face and saving…";
    }
    try {
      await api(
        `/admin/students/${encodeURIComponent(studentCode)}/comparison-identities`,
        { method: "POST", body: form }
      );
      if (fileInput) fileInput.value = "";
      if (labelInput) labelInput.value = "";
      if (message) {
        message.className = "adm-mini-note mt-2";
        message.textContent =
          "Second identity saved for calculations only; no reference photo was added.";
      }
      toast("Second identity saved for metric calculations.", "success");
      await Promise.all([
        loadRoster(),
        loadStudentDetail(studentCode, { preserve: true }),
      ]);
    } catch (error) {
      if (message) {
        message.className = "adm-mini-note mt-2 text-danger";
        message.textContent = error.message;
      }
      toast(error.message, "danger");
    }
  }

  async function handleComparisonIdentityDelete(event) {
    const button = event.target.closest("[data-delete-comparison-id]");
    if (!button || !state.detail) return;
    if (!confirm("Remove this second identity from the calculations?")) return;
    const studentCode = state.detail.student?.student_id;
    try {
      await api(`/admin/comparison-identities/${button.dataset.deleteComparisonId}`, {
        method: "DELETE",
      });
      toast("Second identity removed.", "success");
      await Promise.all([
        loadRoster(),
        loadStudentDetail(studentCode, { preserve: true }),
      ]);
    } catch (error) {
      toast(error.message, "danger");
    }
  }

  /* --------------------------------------------------------------- Catalogue */
  function catalogueValue(value, formatter) {
    if (value == null || value === "") return null;
    return formatter ? formatter(value) : String(value);
  }

  function catalogueGroup(title, icon, rows, open) {
    const computed = rows.filter((row) => row.value != null).length;
    return `
      <details class="adm-metric-group" ${open ? "open" : ""}>
        <summary>
          <span class="adm-metric-group-icon"><i class="bi ${icon}"></i></span>
          <span class="adm-metric-group-title">${esc(title)}</span>
          <span class="adm-metric-group-count">${computed}/${rows.length}</span>
        </summary>
        <div class="adm-table-wrap">
          <table class="adm-table adm-metric-table">
            <thead><tr><th>Metric</th><th>Description</th><th>Value</th><th>Status</th></tr></thead>
            <tbody>
              ${rows
                .map(
                  (row) => `
                <tr>
                  <td class="adm-metric-name-cell">${esc(row.name)}</td>
                  <td class="adm-metric-desc-cell">${esc(row.description)}</td>
                  <td class="adm-metric-value-cell">${row.value == null ? '<span class="adm-value-na">N/A</span>' : esc(row.value)}</td>
                  <td><span class="adm-row-status ${row.value == null ? "is-na" : "is-computed"}">${row.value == null ? "N/A" : "Computed"}</span></td>
                </tr>`
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </details>`;
  }

  function renderMetricCatalogue() {
    const container = $("#metricCatalogue");
    if (!container) return;
    const detail = state.detail;
    if (!detail) return;
    const verification = detail.verification || {};
    const identification = detail.identification || {};
    const detection = detail.detection || {};
    const system = detail.system || {};
    const summary = detail.summary || {};
    const config = detail.model_config || {};
    const readiness = detail.readiness || {};
    const capture = detection.attempt_capture || {};

    const pct = (value) => catalogueValue(value, (v) => `${Number(v).toFixed(2)}%`);
    const score = (value) => catalogueValue(value, (v) => Number(v).toFixed(4));
    const ms = (value) => catalogueValue(value, (v) => `${Number(v).toFixed(2)} ms`);
    const count = (value) => catalogueValue(value, (v) => String(v));
    const decimal = (value) => catalogueValue(value, (v) => Number(v).toFixed(2));

    const groups = [
      {
        title: "Verification accuracy",
        icon: "bi-bullseye",
        open: true,
        rows: [
          { name: "Accuracy", description: "Correct genuine and impostor decisions over all scored trials.", value: pct(verification.accuracy) },
          { name: "Precision", description: "Share of accepted trials that really are genuine.", value: pct(verification.precision) },
          { name: "Recall / TAR", description: "Share of genuine trials accepted (true acceptance rate).", value: pct(verification.tar) },
          { name: "F1 score", description: "Harmonic mean of precision and recall.", value: pct(verification.f1) },
          { name: "Specificity / TRR", description: "Share of impostor trials correctly rejected.", value: pct(verification.specificity) },
          { name: "True rejection rate", description: "Alias of specificity / TRR.", value: pct(verification.trr) },
        ],
      },
      {
        title: "Error rates and discrimination",
        icon: "bi-activity",
        open: true,
        rows: [
          { name: "FAR / FMR", description: "False acceptance rate (false match rate).", value: pct(verification.far) },
          { name: "FRR / FNMR", description: "False rejection rate (false non-match rate).", value: pct(verification.frr) },
          { name: "EER", description: "Threshold where FAR and FRR are equal.", value: pct(verification.eer) },
          { name: "ROC-AUC", description: "Area under the ROC curve across all thresholds.", value: pct(verification.roc_auc) },
          { name: "Avg genuine similarity", description: "Mean cosine similarity of same-identity trials.", value: score(verification.avg_genuine_similarity) },
          { name: "Avg impostor similarity", description: "Mean cosine similarity of cross-identity trials.", value: score(verification.avg_impostor_similarity) },
          { name: "Mean similarity margin", description: "Average genuine similarity minus average impostor similarity.", value: score(verification.similarity_margin) },
          { name: "Avg genuine cosine distance", description: "1 − mean genuine cosine similarity.", value: score(verification.avg_genuine_cosine_distance) },
          { name: "Avg impostor cosine distance", description: "1 − mean impostor cosine similarity.", value: score(verification.avg_impostor_cosine_distance) },
          { name: "Avg genuine L2 distance", description: "Euclidean distance derived from cosine similarity.", value: score(verification.avg_genuine_distance) },
          { name: "Avg impostor L2 distance", description: "Euclidean distance derived from cosine similarity.", value: score(verification.avg_impostor_distance) },
        ],
      },
      {
        title: "Identification",
        icon: "bi-person-badge",
        rows: [
          { name: "Rank-1", description: "Correct identity is the top match for this student's probes.", value: pct(identification.rank1) },
          { name: "Rank-5", description: "Correct identity is in the top five for this student's probes.", value: pct(identification.rank5) },
          { name: "Rank-1 hits", description: "Probes where rank 1 was correct.", value: count(identification.rank1_hits) },
          { name: "Rank-5 hits", description: "Probes with the correct identity in the top five.", value: count(identification.rank5_hits) },
          { name: "Identification probes", description: "Portal and leave-one-out reference probes used for ranking.", value: count(identification.probes) },
          { name: "Portal probes", description: "Scored portal attempts treated as this student's probes.", value: count(identification.portal_probes) },
          { name: "Reference probes", description: "Leave-one-out reference photos used as probes.", value: count(identification.reference_probes) },
          { name: "Gallery identities", description: "Distinct enrolled and external identities used for ranking.", value: count(identification.identity_count) },
          { name: "External evaluation identities", description: "Public benchmark identities excluded from the roster and attendance.", value: count(detail.evaluation_cohort?.identities) },
          { name: "External evaluation images", description: "Face images contributing impostor trials and rank candidates.", value: count(detail.evaluation_cohort?.images) },
          { name: "Wrong-identity exclusions", description: "Portal attempts that matched another identity and were not ranked as this student.", value: count(identification.excluded_single_identity) },
          { name: "Single-image exclusions", description: "Reference probes skipped because no second photo existed for this identity.", value: count(identification.excluded_single_image) },
        ],
      },
      {
        title: "Detection and image quality",
        icon: "bi-bounding-box",
        rows: [
          { name: "Avg detection score", description: "Mean face-detector confidence from this student's uploads.", value: score(detection.avg_detection_confidence) },
          { name: "Avg image quality", description: `Heuristic 0–100 score (${detection.quality_sample_basis || "uploads"}).`, value: catalogueValue(detection.avg_quality_score, (v) => `${Number(v).toFixed(1)}/100`) },
          { name: "Embedding coverage", description: "Share of uploaded photos that produced an embedding.", value: pct(detection.coverage) },
          { name: "Quality distribution", description: "Excellent / Good / Fair / Poor counts.", value: detection.quality_buckets ? `E${detection.quality_buckets.excellent ?? 0} G${detection.quality_buckets.good ?? 0} F${detection.quality_buckets.fair ?? 0} P${detection.quality_buckets.poor ?? 0}` : null },
          { name: "Avg face area", description: `Mean face box area as a share of the image (${detection.face_area_sample_size ?? 0} references).`, value: catalogueValue(detection.avg_face_area, (v) => `${Number(v).toFixed(2)}%`) },
          { name: "Capture quality", description: `Average image quality on ${capture.capture_basis || "stored captures"}.`, value: catalogueValue(capture.avg_quality_score, (v) => `${Number(v).toFixed(1)}/100`) },
          { name: "Capture face area", description: "Average face box area on stored portal capture frames.", value: catalogueValue(capture.avg_face_area, (v) => `${Number(v).toFixed(2)}%`) },
          { name: "Capture blur variance", description: "Laplacian variance measured on stored portal capture frames.", value: decimal(capture.avg_blur_variance) },
          { name: "Capture brightness", description: "Average brightness (0–255) on stored portal capture frames.", value: decimal(capture.avg_brightness) },
          { name: "Capture contrast", description: "Average contrast standard deviation on stored portal capture frames.", value: decimal(capture.avg_contrast) },
          { name: "IoU", description: "Mean cross-detector IoU: InsightFace boxes against an independent Haar detector (largest face).", value: detection.iou != null ? `${(Number(detection.iou) * 100).toFixed(2)}% · ${detection.iou_sample_size ?? 0} samples` : null },
          { name: "mAP @ IoU 0.5", description: "Average precision treating a Haar box as the reference; IoU ≥ 0.5 counts as a match.", value: detection.map != null ? `${Number(detection.map).toFixed(2)}% · ${detection.map_sample_size ?? 0} samples` : null },
        ],
      },
      {
        title: "Runtime and system",
        icon: "bi-cpu",
        rows: [
          { name: "Inference time", description: "Average face detection + embedding time measured for this student.", value: ms(system.avg_inference_ms) },
          { name: "FPS estimate", description: "Single-image throughput estimate (1000 / average inference ms).", value: catalogueValue(system.fps_estimate, (v) => `${Number(v).toFixed(2)} fps`) },
          { name: "Embedding dimensions", description: "Length of the active recognition vector.", value: count(config.embedding_dimensions) },
          { name: "Recognition model", description: "Active embedding model.", value: catalogueValue(config.recognition_model) },
          { name: "Detection model", description: "Active face detector.", value: catalogueValue(config.detection_model) },
          { name: "Similarity threshold", description: "Cosine-similarity acceptance threshold.", value: count(config.similarity_threshold) },
          { name: "Model size", description: "Not recorded by this application at runtime.", value: null },
          { name: "CPU utilization", description: "No runtime resource sampler is connected.", value: null },
          { name: "GPU utilization", description: "No GPU sampler is connected; the current engine uses CPUExecutionProvider.", value: null },
          { name: "Memory usage", description: "No process memory sampler is connected.", value: null },
        ],
      },
      {
        title: "Evaluation data readiness",
        icon: "bi-database-check",
        rows: [
          { name: "Data state", description: readiness.message || "Readiness summary.", value: readiness.state ? titleCase(readiness.state) : null },
          { name: "Genuine trials", description: "Same-identity comparisons from references and recognition attempts.", value: count(verification.genuine_trials) },
          { name: "Impostor trials", description: "Different-identity comparisons from references, recognition attempts and the external cohort.", value: count(verification.impostor_trials) },
          { name: "External identities", description: "Public benchmark identities supplying impostor comparisons (not enrolled).", value: count(detail.evaluation_cohort?.identities) },
          { name: "External images", description: "Public benchmark face images supplying impostor comparisons.", value: count(detail.evaluation_cohort?.images) },
          { name: "Reference genuine pairs", description: "Genuine comparisons produced inside this student's reference photos.", value: count(verification.reference_genuine_pairs) },
          { name: "Reference impostor pairs", description: "Comparisons between this student's references and other students' references.", value: count(verification.reference_impostor_pairs) },
          { name: "Portal genuine trials", description: "Portal attempts scored as genuine claims for this student.", value: count(verification.portal_genuine_trials) },
          { name: "Portal impostor trials", description: "Portal attempts scored as cross-identity comparisons.", value: count(verification.portal_impostor_trials) },
          { name: "Uploaded photos", description: "Image files discovered in this student's folder.", value: count(summary.uploaded_images) },
          { name: "Embedded photos", description: "Uploaded photos linked to a stored embedding.", value: count(summary.embedded_uploads) },
          { name: "Reference embeddings", description: "Usable recognition templates enrolled for this student.", value: count(summary.reference_embeddings) },
          { name: "Skipped embeddings", description: "Malformed or incompatible vectors excluded from evaluation.", value: count(summary.skipped_embeddings) },
        ],
      },
      {
        title: "Fairness and demographics",
        icon: "bi-people",
        rows: [
          { name: "Per-group accuracy", description: "Demographic attributes are not stored in the enrolment data, so subgroup accuracy is not estimated.", value: null },
          { name: "Demographic parity gap", description: "Requires labelled demographic groups and a representative evaluation set.", value: null },
          { name: "Per-group FAR / FRR", description: "Would require demographic labels and genuine/impostor trials for each group.", value: null },
        ],
      },
    ];

    container.innerHTML = groups
      .map((group) => catalogueGroup(group.title, group.icon, group.rows, group.open))
      .join("");
  }

  /* --------------------------------------------------------------- Students */
  async function loadStudents() {
    const students = await api("/admin/students");
    state.students = Array.isArray(students) ? students : [];
    const nav = $("#navStudentCount");
    if (nav && !state.roster) nav.textContent = state.students.length;
  }

  /* ---------------------------------------------------------------- Courses */
  async function loadCourses() {
    const courses = await api("/admin/courses");
    state.courses = Array.isArray(courses) ? courses : [];
    renderCourses();
    renderCourseSelects();
    renderSessions();
    renderStudentsRoster();
  }

  function renderCourses() {
    const container = $("#coursesList");
    if (!container) return;
    const count = $("#courseCount");
    if (count) count.textContent = `${state.courses.length} course${state.courses.length === 1 ? "" : "s"}`;
    if (!state.courses.length) {
      container.innerHTML = '<div class="adm-empty-note"><i class="bi bi-journal-x"></i> No courses have been created yet.</div>';
      return;
    }
    container.innerHTML = state.courses
      .map(
        (course) => `
        <div class="adm-course-item">
          <span class="adm-course-icon"><i class="bi bi-journal-bookmark"></i></span>
          <div class="adm-course-body">
            <div class="adm-course-head">
              <strong>${esc(course.course_name)}</strong>
              <span class="adm-course-code">${esc(course.course_code)}</span>
            </div>
            <div class="adm-course-meta">${course.enrolled_students ?? 0} enrolled student${Number(course.enrolled_students) === 1 ? "" : "s"}</div>
          </div>
          <div class="adm-course-actions">
            <button class="adm-icon-action is-danger" type="button" data-delete-course="${course.id}" title="Delete course" aria-label="Delete course">
              <i class="bi bi-trash3"></i>
            </button>
          </div>
        </div>`
      )
      .join("");
  }

  function renderCourseSelects() {
    const select = $("#sessionCourse");
    if (!select) return;
    const current = select.value;
    select.innerHTML = [
      '<option value="">Select course…</option>',
      ...state.courses.map(
        (course) => `<option value="${course.id}">${esc(course.course_code)} · ${esc(course.course_name)}</option>`
      ),
    ].join("");
    if (state.courses.some((course) => String(course.id) === current)) {
      select.value = current;
    }
  }

  async function handleCourseSubmit(event) {
    event.preventDefault();
    const code = $("#courseCode");
    const name = $("#courseName");
    const message = $("#courseMsg");
    if (!code || !name) return;
    const payload = {
      course_code: code.value.trim(),
      course_name: name.value.trim(),
    };
    if (!payload.course_code || !payload.course_name) {
      setFormMessage(message, "Course code and name are required.", "danger");
      return;
    }
    const submit = event.target.querySelector('button[type="submit"]');
    if (submit) submit.disabled = true;
    try {
      await api("/admin/courses", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setFormMessage(message, "Course created.", "success");
      event.target.reset();
      await Promise.all([loadCourses(), loadOverview(), loadRoster()]);
    } catch (error) {
      setFormMessage(message, error.message, "danger");
    } finally {
      if (submit) submit.disabled = false;
    }
  }

  async function handleCourseListClick(event) {
    const button = event.target.closest("[data-delete-course]");
    if (!button) return;
    const courseId = button.dataset.deleteCourse;
    const course = state.courses.find((entry) => String(entry.id) === String(courseId));
    if (!confirm(`Delete ${course?.course_code || "this course"}? Enrolments and class sessions for this course will also be removed.`)) return;
    button.disabled = true;
    try {
      await api(`/admin/courses/${courseId}`, { method: "DELETE" });
      toast("Course deleted.", "success");
      await Promise.all([loadCourses(), loadSessions(), loadOverview(), loadRoster()]);
      if (state.activeStudent) loadStudentDetail(state.activeStudent, { preserve: true });
    } catch (error) {
      toast(error.message, "danger");
      button.disabled = false;
    }
  }

  /* ---------------------------------------------------------------- Sessions */
  async function loadSessions() {
    const sessions = await api("/sessions/");
    state.sessions = Array.isArray(sessions) ? sessions : [];
    renderSessions();
  }

  function renderSessions() {
    const container = $("#sessionsList");
    if (!container) return;
    const count = $("#sessionCountPill");
    if (count) count.textContent = `${state.sessions.length} session${state.sessions.length === 1 ? "" : "s"}`;
    if (!state.sessions.length) {
      container.innerHTML = '<div class="adm-empty-note"><i class="bi bi-calendar-x"></i> No class sessions have been created yet.</div>';
      return;
    }
    const courseMap = new Map(state.courses.map((course) => [Number(course.id), course]));
    container.innerHTML = state.sessions
      .map((session) => {
        const date = new Date(`${session.session_date}T00:00:00`);
        const day = Number.isNaN(date.getTime()) ? "—" : String(date.getDate()).padStart(2, "0");
        const month = Number.isNaN(date.getTime())
          ? "—"
          : date.toLocaleDateString(undefined, { month: "short" }).toUpperCase();
        const course = courseMap.get(Number(session.course_id));
        const time =
          session.start_time && session.end_time
            ? `${String(session.start_time).slice(0, 5)} – ${String(session.end_time).slice(0, 5)}`
            : session.start_time
              ? String(session.start_time).slice(0, 5)
              : "No time set";
        const isOpen = String(session.status).toLowerCase() === "open";
        return `
          <div class="adm-session-item">
            <div class="adm-session-date"><strong>${esc(day)}</strong><span>${esc(month)}</span></div>
            <div class="adm-session-body">
              <div class="adm-session-title">${esc(course ? `${course.course_code} · ${course.course_name}` : `Course #${session.course_id}`)}</div>
              <div class="adm-session-sub">${esc(fmtDateOnly(session.session_date))} · ${esc(time)}</div>
            </div>
            <div class="adm-session-actions">
              <span class="adm-status-pill ${isOpen ? "is-open" : "is-closed"}">${esc(session.status || "unknown")}</span>
              ${
                isOpen
                  ? `<button class="adm-btn adm-btn-outline" type="button" data-close-session="${session.id}"><i class="bi bi-lock"></i> Close</button>`
                  : ""
              }
            </div>
          </div>`;
      })
      .join("");
  }

  async function handleSessionSubmit(event) {
    event.preventDefault();
    const course = $("#sessionCourse");
    const dateInput = $("#sessionDate");
    const message = $("#sessionMsg");
    if (!course) return;
    if (!course.value) {
      setFormMessage(message, "Select a course first.", "danger");
      return;
    }
    const payload = {
      course_id: Number(course.value),
      session_date: dateInput?.value || null,
    };
    const submit = event.target.querySelector('button[type="submit"]');
    if (submit) submit.disabled = true;
    try {
      await api("/sessions/", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      setFormMessage(message, "Session created.", "success");
      if (dateInput) dateInput.value = "";
      await Promise.all([loadSessions(), loadOverview()]);
    } catch (error) {
      setFormMessage(message, error.message, "danger");
    } finally {
      if (submit) submit.disabled = false;
    }
  }

  async function handleSessionListClick(event) {
    const button = event.target.closest("[data-close-session]");
    if (!button) return;
    const sessionId = button.dataset.closeSession;
    button.disabled = true;
    try {
      await api(`/sessions/${sessionId}/close`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      toast("Session closed.", "success");
      await Promise.all([loadSessions(), loadOverview()]);
    } catch (error) {
      toast(error.message, "danger");
      button.disabled = false;
    }
  }

  /* ------------------------------------------------------------------ Upload */
  let uploadModalInstance = null;
  let lightboxInstance = null;

  function getUploadModal() {
    if (!window.bootstrap?.Modal) return null;
    if (!uploadModalInstance) {
      uploadModalInstance = new window.bootstrap.Modal(document.getElementById("uploadFaceModal"));
    }
    return uploadModalInstance;
  }

  function openUploadModal(studentId) {
    const student = findStudent(studentId) || findRosterStudent(studentId);
    const form = $("#adminFaceUploadForm");
    const code = $("#uploadFaceStudentCode");
    const target = $("#uploadFaceTarget");
    const message = $("#uploadFaceMsg");
    const file = $("#uploadFaceFile");
    if (form) form.reset();
    if (code) code.value = studentId;
    if (target) target.textContent = student ? `${student.full_name} · ${student.student_id}` : studentId;
    if (message) message.className = "alert py-2 d-none mt-3 mb-0";
    if (file) file.value = "";
    const modal = getUploadModal();
    if (modal) {
      modal.show();
    } else {
      const element = document.getElementById("uploadFaceModal");
      if (element) element.classList.add("show");
    }
  }

  async function handleUploadSubmit(event) {
    event.preventDefault();
    const code = $("#uploadFaceStudentCode");
    const fileInput = $("#uploadFaceFile");
    const message = $("#uploadFaceMsg");
    if (!code?.value || !fileInput?.files?.length) {
      setFormMessage(message, "Choose a JPEG or PNG photo first.", "danger");
      return;
    }
    const studentId = code.value;
    const form = new FormData();
    form.append("file", fileInput.files[0]);
    const submit = event.target.querySelector('button[type="submit"]');
    if (submit) submit.disabled = true;
    setFormMessage(message, "Uploading and extracting the face embedding…", "info");
    try {
      const result = await api(`/students/${encodeURIComponent(studentId)}/images`, {
        method: "POST",
        body: form,
      });
      if (result.embedding_saved) {
        setFormMessage(message, "Photo uploaded and embedding saved.", "success");
        toast("Reference photo added.", "success");
      } else {
        setFormMessage(
          message,
          result.note || "Photo saved, but no face embedding was extracted.",
          "warning"
        );
        toast("Photo saved without an embedding. Try a clearer, front-facing photo.", "info");
      }
      state.selectedKey = null;
      await Promise.all([loadStudents(), loadRoster(), loadOverview()]);
      if (state.activeStudent === studentId) {
        await loadStudentDetail(studentId, { preserve: false });
      } else if (state.activeStudent) {
        await loadStudentDetail(state.activeStudent, { preserve: true });
      }
      window.setTimeout(() => {
        getUploadModal()?.hide();
      }, 700);
    } catch (error) {
      setFormMessage(message, error.message, "danger");
    } finally {
      if (submit) submit.disabled = false;
    }
  }

  function setupLightbox() {
    const button = $("#openImageBtn");
    const modalElement = document.getElementById("imageLightbox");
    if (!button || !modalElement) return;
    button.addEventListener("click", () => {
      const item = state.detail?.gallery?.find((entry) => entry.key === state.selectedKey);
      if (!item) return;
      const image = $("#lightboxImage");
      if (image) {
        image.src = item.image_url;
        image.alt = `${item.student_name} face upload`;
      }
      const label = $("#imageLightboxLabel");
      if (label) label.textContent = `${item.student_name} · ${item.file_name}`;
      if (window.bootstrap?.Modal) {
        if (!lightboxInstance) lightboxInstance = new window.bootstrap.Modal(modalElement);
        lightboxInstance.show();
      } else {
        window.open(item.image_url, "_blank", "noopener");
      }
    });
  }

  /* -------------------------------------------------------------- Refresh/init */
  async function refreshAll(options = {}) {
    if (state.loading) return;
    state.loading = true;
    setRefreshing(true);
    const tasks = [
      { key: "overview", run: loadOverview },
      { key: "roster", run: loadRoster },
      { key: "students", run: loadStudents },
      { key: "courses", run: loadCourses },
      { key: "sessions", run: loadSessions },
    ];
    if (state.activeStudent) {
      tasks.push({
        key: "detail",
        run: () =>
          loadStudentDetail(state.activeStudent, { preserve: true }),
      });
    }
    const results = await Promise.allSettled(
      tasks.map((task) => task.run())
    );
    state.loading = false;
    setRefreshing(false);

    let authExpired = false;
    const errors = [];
    tasks.forEach((task, index) => {
      const result = results[index];
      if (result.status === "rejected") {
        const error = result.reason || new Error("Request failed");
        if (error.status === 401) authExpired = true;
        errors.push({ key: task.key, error });
        if (task.key === "roster") renderRosterError(error.message);
        if (task.key === "overview") renderOverviewError(error.message);
        if (task.key === "detail") renderProfileError(error.message);
      }
    });

    if (authExpired) {
      window.location.href = "/login";
      return;
    }
    // Ensure the student table gets course options even when loads resolve out of order.
    if (state.roster) {
      renderStudentsRoster();
    }

    if (errors.length && !options.silent) {
      const first = errors[0];
      toast(`Some panels failed to load (${first.key}): ${first.error.message}`, "danger");
    } else if (!errors.length && !options.silent) {
      toast("Dashboard refreshed.", "success");
    }
  }

  function renderOverviewError(message) {
    const body = $("#recentBody");
    if (body) body.innerHTML = `<tr><td colspan="6" class="adm-empty-cell">Unable to load activity: ${esc(message)}</td></tr>`;
    const courseStats = $("#courseStats");
    if (courseStats) courseStats.innerHTML = `<div class="adm-empty-note"><i class="bi bi-exclamation-triangle"></i> ${esc(message)}</div>`;
  }

  function setupRefreshButtons() {
    $$(".js-refresh").forEach((button) => {
      button.addEventListener("click", () => refreshAll());
    });
    $("#openImageBtn")?.addEventListener("keydown", (event) => {
      if (event.key === "Enter") event.preventDefault();
    });
  }

  function setupGalleryFilters() {
    const search = $("#gallerySearch");
    const embedded = $("#galleryEmbeddedOnly");
    search?.addEventListener("input", () => {
      state.gallery.query = search.value.trim();
      renderGallery();
    });
    embedded?.addEventListener("change", () => {
      state.gallery.embeddedOnly = embedded.checked;
      renderGallery();
    });
    $("#faceGallery")?.addEventListener("click", (event) => {
      const card = event.target.closest("[data-gallery-key]");
      if (card) selectGalleryItem(card.dataset.galleryKey);
    });
    $("#faceGallery")?.addEventListener(
      "error",
      (event) => {
        if (event.target.tagName !== "IMG") return;
        const thumb = event.target.closest(".adm-gallery-thumb");
        if (!thumb) return;
        event.target.remove();
        const placeholder = document.createElement("div");
        placeholder.className = "adm-gallery-placeholder";
        placeholder.innerHTML = '<i class="bi bi-image"></i>';
        thumb.prepend(placeholder);
      },
      true
    );
  }

  function setupFormsAndActions() {
    $("#courseForm")?.addEventListener("submit", handleCourseSubmit);
    $("#sessionForm")?.addEventListener("submit", handleSessionSubmit);
    $("#adminFaceUploadForm")?.addEventListener("submit", handleUploadSubmit);
    $("#comparisonIdentityForm")?.addEventListener("submit", handleComparisonIdentitySubmit);
    $("#studentComparisonList")?.addEventListener("click", handleComparisonIdentityDelete);
    $("#studentsBody")?.addEventListener("click", handleStudentRowClick);
    $("#studentsBody")?.addEventListener("change", handleStudentAssign);
    $("#addStudentBtn")?.addEventListener("click", openStudentCreateModal);
    $("#studentsBody")?.addEventListener("keydown", (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      const row = event.target.closest("[data-student-row]");
      if (!row || event.target !== row) return;
      event.preventDefault();
      openStudentProfile(row.dataset.studentRow);
    });
    $("#sessionsList")?.addEventListener("click", handleSessionListClick);
    $("#studentProfileBack")?.addEventListener("click", () => showStudentList());
    $("#studentProfileHead")?.addEventListener("click", (event) => {
      const button = event.target.closest('[data-profile-action="upload"]');
      if (!button) return;
      openUploadModal(button.dataset.student);
    });
    $("#overviewStudentList")?.addEventListener("click", (event) => {
      const button = event.target.closest("[data-overview-student]");
      if (button) openStudentProfile(button.dataset.overviewStudent);
    });

  }

  function setupExport() {
    $(".js-export-metrics")?.addEventListener("click", () => {
      if (!state.detail) {
        toast("Open a student profile before exporting metrics.", "info");
        return;
      }
      const payload = {
        exported_at: new Date().toISOString(),
        student: state.detail.student,
        summary: state.detail.summary,
        readiness: state.detail.readiness,
        verification: state.detail.verification,
        identification: state.detail.identification,
        detection: state.detail.detection,
        system: state.detail.system,
        attempts: state.detail.attempts,
        model_config: state.detail.model_config,
        methodology: state.detail.methodology,
      };
      const blob = new Blob([JSON.stringify(payload, null, 2)], {
        type: "application/json",
      });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      const code = state.detail.student?.student_id || "student";
      link.download = `cqupt-student-metrics-${code}-${new Date().toISOString().slice(0, 10)}.json`;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
      toast("Student metrics exported as JSON.", "success");
    });
  }

  function setupImageFallbacks() {
    document.addEventListener(
      "error",
      (event) => {
        const target = event.target;
        if (target.tagName !== "IMG") return;
        if (target.closest(".adm-student-avatar")) {
          const parent = target.closest(".adm-student-avatar");
          parent.textContent = parent.dataset.initials || "?";
        } else if (target.closest(".adm-profile-avatar")) {
          const parent = target.closest(".adm-profile-avatar");
          parent.textContent = parent.dataset.initials || "?";
        } else if (target.closest(".adm-overview-avatar")) {
          const parent = target.closest(".adm-overview-avatar");
          parent.textContent = parent.dataset.initials || "?";
        } else if (target.id === "selectedPhotoImage") {
          const stage = document.getElementById("selectedImageStage");
          if (stage) {
            stage.innerHTML = '<div class="adm-photo-empty"><i class="bi bi-image-alt"></i><span>The image file could not be displayed.</span></div>';
          }
        }
      },
      true
    );
  }

  function init() {
    initDates();
    initSidebar();
    setupRefreshButtons();
    setupGalleryFilters();
    setupFormsAndActions();
    setupExport();
    setupLightbox();
    setupImageFallbacks();

    const hash = window.location.hash.replace("#", "");
    if (SECTION_META[hash]) switchSection(hash, { updateHash: false, scroll: false });

    window.switchSection = switchSection;
    window.openStudentList = showStudentList;
    window.openStudentProfile = openStudentProfile;
    window.adminLogout = adminLogout;

    refreshAll({ silent: true });
  }

  async function handleStudentDeleteClick(event) {
    const button = event.target.closest('[data-action="delete-student"]');
    if (!button) return;
    const studentId = button.dataset.student;
    const student = findStudent(studentId) || findRosterStudent(studentId);
    if (!studentId) return;
    if (!confirm(`Permanently delete ${student?.full_name || studentId} (${studentId})? This removes the student from the entire app and cannot be undone.`)) return;
    button.disabled = true;
    try {
      await api(`/admin/students/${encodeURIComponent(studentId)}`, { method: "DELETE" });
      toast("Student deleted permanently.", "success");
      if (state.activeStudent === studentId) showStudentList({ scroll: false });
      await Promise.all([loadRoster(), loadOverview(), loadStudents()]);
    } catch (error) {
      toast(error.message, "danger");
      button.disabled = false;
    }
  }

  async function openStudentCreateModal() {
    const studentId = prompt("Student ID (e.g. 202610001):");
    if (!studentId) return;
    const fullName = prompt("Full Name:");
    if (!fullName) return;
    try {
      await api("/admin/students/create", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ student_id: studentId.trim(), full_name: fullName.trim() }),
      });
      toast("Student created.", "success");
      await Promise.all([loadRoster(), loadOverview(), loadStudents()]);
    } catch (error) {
      toast(error.message, "danger");
    }
  }

  async function handleStudentEditClick(event) {
    const button = event.target.closest('[data-action="edit-student"]');
    if (!button) return;
    const studentId = button.dataset.student;
    const student = findStudent(studentId) || findRosterStudent(studentId);
    if (!studentId) return;
    const fullName = prompt("Full name:", student?.full_name || "");
    if (fullName === null) return;
    const newId = prompt("Student ID:", studentId);
    if (newId === null) return;
    try {
      await api(`/admin/students/${encodeURIComponent(studentId)}`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ full_name: fullName.trim(), student_id: newId.trim() }),
      });
      toast("Student updated.", "success");
      await Promise.all([loadRoster(), loadOverview(), loadStudents()]);
      if (state.activeStudent === studentId) {
        const nextId = newId.trim() || studentId;
        if (nextId !== studentId) {
          state.activeStudent = nextId;
        }
        loadStudentDetail(state.activeStudent, { preserve: true });
      }
    } catch (error) {
      toast(error.message, "danger");
    }
  }

  function handleStudentRowClick(event) {
    const row = event.target.closest("[data-student-row]");
    if (!row) return;
    const actionButton = event.target.closest("button[data-action]");
    if (actionButton) {
      const action = actionButton.dataset.action;
      if (action === "view-metrics") {
        openStudentProfile(row.dataset.studentRow);
      } else if (action === "upload-face") {
        openUploadModal(row.dataset.studentRow);
      } else if (action === "edit-student") {
        handleStudentEditClick(event);
      } else if (action === "delete-student") {
        handleStudentDeleteClick(event);
      } else if (action === "remove-course") {
        const studentId = actionButton.dataset.student;
        const courseId = actionButton.dataset.course;
        if (!studentId || !courseId) return;
        actionButton.disabled = true;
        api(`/admin/enrollments?student_code=${encodeURIComponent(studentId)}&course_id=${encodeURIComponent(courseId)}`, { method: "DELETE" })
          .then(() => {
            toast("Course assignment removed.", "success");
            return Promise.all([loadRoster(), loadCourses(), loadOverview(), loadStudents()]);
          })
          .then(() => {
            if (state.activeStudent === studentId) loadStudentDetail(studentId, { preserve: true });
          })
          .catch((error) => {
            toast(error.message, "danger");
            actionButton.disabled = false;
          });
      }
      return;
    }
    // Don't hijack form controls / links inside the row (e.g. the assign-course select).
    if (event.target.closest("select, option, a, input, label, textarea, button")) return;
    openStudentProfile(row.dataset.studentRow);
  }

  /* --------------------------------------------------------------- Catalogue */
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
