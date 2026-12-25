const healthBadge = document.getElementById("health-badge");
const form = document.getElementById("upload-form");
const videoInput = document.getElementById("video-input");
const submitBtn = document.getElementById("submit-btn");
const errorBox = document.getElementById("error-box");
const errorText = document.getElementById("error-text");
const progressBox = document.getElementById("progress-box");
const statusText = document.getElementById("status-text");
const progressPct = document.getElementById("progress-pct");
const progressBar = document.getElementById("progress-bar");
const resultBox = document.getElementById("result-box");
const summaryStats = document.getElementById("summary-stats");
const resultVideo = document.getElementById("result-video");
const downloadLink = document.getElementById("download-link");
const tracksBody = document.getElementById("tracks-body");

let pollTimer = null;

function showError(message) {
  errorText.textContent = message;
  errorBox.classList.remove("hidden");
}

function clearError() {
  errorBox.classList.add("hidden");
  errorText.textContent = "";
}

function setProgress(fraction, message) {
  const pct = Math.round(Math.max(0, Math.min(1, fraction)) * 100);
  progressBar.style.width = `${pct}%`;
  progressPct.textContent = `${pct}%`;
  statusText.textContent = message;
}

async function checkHealth() {
  try {
    const res = await fetch("/health");
    const data = await res.json();
    if (res.ok && data.status === "ready") {
      healthBadge.textContent = `Ready · ${data.tracker_version}`;
      healthBadge.className = "badge badge-ok";
    } else {
      healthBadge.textContent = "Not ready";
      healthBadge.className = "badge badge-err";
    }
  } catch {
    healthBadge.textContent = "Offline";
    healthBadge.className = "badge badge-err";
  }
}

function renderResult(data) {
  resultVideo.src = `${data.video_url}?t=${Date.now()}`;
  downloadLink.href = data.video_url;
  const t = data.timings_ms || {};
  summaryStats.textContent =
    `${data.frames} frames · ${data.duration_sec}s @ ${data.fps} fps · ` +
    `${data.width}×${data.height} · ${t.total_seconds ?? "?"}s total ` +
    `(${t.total_per_frame ?? "?"} ms/frame)`;

  tracksBody.innerHTML = "";
  const tracks = data.tracks || [];
  if (tracks.length === 0) {
    const tr = document.createElement("tr");
    tr.innerHTML = '<td colspan="5">No confirmed person tracks detected.</td>';
    tracksBody.appendChild(tr);
  } else {
    for (const trk of tracks) {
      const tr = document.createElement("tr");
      tr.innerHTML =
        `<td><strong>#${trk.id}</strong></td>` +
        `<td>${trk.first_seen_sec.toFixed(2)}</td>` +
        `<td>${trk.last_seen_sec.toFixed(2)}</td>` +
        `<td>${trk.first_frame}–${trk.last_frame}</td>` +
        `<td>${trk.num_hits}</td>`;
      tracksBody.appendChild(tr);
    }
  }
  resultBox.classList.remove("hidden");
}

async function pollJob(jobId) {
  try {
    const res = await fetch(`/track/${encodeURIComponent(jobId)}`);
    const data = await res.json();
    if (!res.ok) {
      clearInterval(pollTimer);
      pollTimer = null;
      submitBtn.disabled = false;
      progressBox.classList.add("hidden");
      showError(data.detail || data.error || `HTTP ${res.status}`);
      return;
    }

    setProgress(data.progress || 0, data.message || data.status);
    if (data.status === "completed") {
      clearInterval(pollTimer);
      pollTimer = null;
      submitBtn.disabled = false;
      renderResult(data);
    } else if (data.status === "failed") {
      clearInterval(pollTimer);
      pollTimer = null;
      submitBtn.disabled = false;
      progressBox.classList.add("hidden");
      showError(data.message || data.error || "Tracking job failed.");
    }
  } catch (err) {
    clearInterval(pollTimer);
    pollTimer = null;
    submitBtn.disabled = false;
    progressBox.classList.add("hidden");
    showError(`Network error while polling status: ${err.message}`);
  }
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  clearError();
  resultBox.classList.add("hidden");
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }

  const file = videoInput.files[0];
  if (!file) {
    showError("Please choose a video clip first.");
    return;
  }

  const formData = new FormData();
  formData.append("file", file);

  submitBtn.disabled = true;
  progressBox.classList.remove("hidden");
  setProgress(0.01, "Uploading clip...");

  try {
    const res = await fetch("/track", { method: "POST", body: formData });
    let data = {};
    try {
      data = await res.json();
    } catch {
      data = { detail: `Server returned HTTP ${res.status}` };
    }
    if (!res.ok) {
      submitBtn.disabled = false;
      progressBox.classList.add("hidden");
      showError(data.detail || data.error || `Upload failed (HTTP ${res.status}).`);
      return;
    }

    setProgress(0.02, "Queued for processing...");
    pollTimer = setInterval(() => pollJob(data.job_id), 1000);
    pollJob(data.job_id);
  } catch (err) {
    submitBtn.disabled = false;
    progressBox.classList.add("hidden");
    showError(`Upload failed: ${err.message}`);
  }
});

checkHealth();
