/*
 * popup.js — UI logic for the extension popup.
 *
 * Flow:
 *   - Read the open Gmail thread (via the content script) OR let the user paste.
 *   - Pick a tone + model, call the backend /generate.
 *   - Edit the reply, insert it into the Gmail compose box (via content script).
 *   - Submit thumbs / star feedback to the backend /feedback.
 *
 * The backend URL, sender name and user name are persisted in chrome.storage.
 */

const DEFAULT_BACKEND = "http://localhost:8000";

// chrome.storage may be unavailable when popup.html is opened as a plain file
// (e.g. during quick manual testing); fall back to localStorage in that case.
const storage = {
  async get(keys) {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
      return new Promise((res) => chrome.storage.local.get(keys, res));
    }
    const out = {};
    keys.forEach((k) => (out[k] = localStorage.getItem(k) || undefined));
    return out;
  },
  async set(obj) {
    if (typeof chrome !== "undefined" && chrome.storage && chrome.storage.local) {
      return new Promise((res) => chrome.storage.local.set(obj, res));
    }
    Object.entries(obj).forEach(([k, v]) => localStorage.setItem(k, v));
  },
};

const $ = (id) => document.getElementById(id);

let lastRequestId = null;
let selectedRating = 0;

function setStatus(el, msg, kind) {
  el.textContent = msg || "";
  el.className = "status" + (kind ? " " + kind : "");
}

async function loadSettings() {
  const s = await storage.get(["backendUrl", "senderName", "myName"]);
  $("backendUrl").value = s.backendUrl || DEFAULT_BACKEND;
  $("senderName").value = s.senderName || "";
  $("myName").value = s.myName || "";
}

async function saveSettings() {
  await storage.set({
    backendUrl: $("backendUrl").value.trim() || DEFAULT_BACKEND,
    senderName: $("senderName").value.trim(),
    myName: $("myName").value.trim(),
  });
  setStatus($("status"), "Settings saved.", "ok");
}

function backendUrl() {
  return ($("backendUrl").value || DEFAULT_BACKEND).replace(/\/+$/, "");
}

// --- Gmail bridge ----------------------------------------------------------

async function activeTabId() {
  if (typeof chrome === "undefined" || !chrome.tabs) return null;
  const [tab] = await chrome.tabs.query({ active: true, currentWindow: true });
  return tab ? tab.id : null;
}

function sendToTab(tabId, message) {
  return new Promise((resolve) => {
    try {
      chrome.tabs.sendMessage(tabId, message, (resp) => {
        if (chrome.runtime.lastError) {
          resolve(null);
        } else {
          resolve(resp);
        }
      });
    } catch (e) {
      resolve(null);
    }
  });
}

async function readGmail() {
  const tabId = await activeTabId();
  if (!tabId) {
    setStatus($("status"), "Not running as an extension tab.", "err");
    return;
  }
  const resp = await sendToTab(tabId, { type: "EXTRACT_EMAIL" });
  if (resp && resp.text) {
    $("emailText").value = resp.text;
    setStatus($("status"), `Loaded email (${resp.source}).`, "ok");
  } else {
    setStatus(
      $("status"),
      "Could not read the thread. Open an email in Gmail, or paste the text manually.",
      "err"
    );
  }
}

// --- Generate --------------------------------------------------------------

async function generate() {
  const emailText = $("emailText").value.trim();
  if (!emailText) {
    setStatus($("status"), "Please provide the email text first.", "err");
    return;
  }
  setStatus($("status"), "Generating...", "");
  $("generate").disabled = true;
  try {
    const resp = await fetch(backendUrl() + "/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        email_text: emailText,
        tone: $("tone").value,
        model: $("model").value,
        sender_name: $("senderName").value.trim() || null,
        my_name: $("myName").value.trim() || null,
      }),
    });
    if (!resp.ok) {
      const err = await resp.json().catch(() => ({}));
      throw new Error(err.detail || `HTTP ${resp.status}`);
    }
    const data = await resp.json();
    $("reply").value = data.reply;
    lastRequestId = data.request_id;
    selectedRating = 0;
    updateStars(0);
    $("feedback").classList.remove("hidden");
    setStatus(
      $("status"),
      `Done in ${Math.round(data.latency_ms)} ms via ${data.model}${data.mock ? " (mock)" : ""}.`,
      "ok"
    );
  } catch (e) {
    setStatus($("status"), "Error: " + e.message, "err");
  } finally {
    $("generate").disabled = false;
  }
}

// --- Insert / copy ---------------------------------------------------------

async function insertReply() {
  const reply = $("reply").value;
  if (!reply.trim()) return;
  const tabId = await activeTabId();
  if (!tabId) {
    setStatus($("status"), "No active tab to insert into.", "err");
    return;
  }
  const resp = await sendToTab(tabId, { type: "INSERT_REPLY", reply });
  if (resp && resp.ok) {
    setStatus($("status"), `Inserted via ${resp.method}.`, "ok");
  } else {
    setStatus($("status"), "Could not insert. Try Copy and paste manually.", "err");
  }
}

async function copyReply() {
  const reply = $("reply").value;
  if (!reply.trim()) return;
  try {
    await navigator.clipboard.writeText(reply);
    setStatus($("status"), "Copied to clipboard.", "ok");
  } catch (e) {
    setStatus($("status"), "Copy failed: " + e.message, "err");
  }
}

// --- Feedback --------------------------------------------------------------

function updateStars(rating) {
  document.querySelectorAll("#stars .star").forEach((el) => {
    const v = Number(el.getAttribute("data-v"));
    el.classList.toggle("active", v <= rating);
  });
}

async function submitFeedback(thumbs, rating) {
  if (!lastRequestId) return;
  try {
    const resp = await fetch(backendUrl() + "/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        request_id: lastRequestId,
        thumbs: thumbs || null,
        rating: rating || null,
      }),
    });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
    setStatus($("feedbackStatus"), "Thanks for the feedback!", "ok");
  } catch (e) {
    setStatus($("feedbackStatus"), "Feedback failed: " + e.message, "err");
  }
}

// --- Wiring ----------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  loadSettings();

  $("settingsToggle").addEventListener("click", () =>
    $("settings").classList.toggle("hidden")
  );
  $("saveSettings").addEventListener("click", saveSettings);
  $("readGmail").addEventListener("click", readGmail);
  $("generate").addEventListener("click", generate);
  $("insert").addEventListener("click", insertReply);
  $("copy").addEventListener("click", copyReply);

  $("thumbUp").addEventListener("click", () => submitFeedback("up", null));
  $("thumbDown").addEventListener("click", () => submitFeedback("down", null));

  document.querySelectorAll("#stars .star").forEach((el) => {
    el.addEventListener("click", () => {
      selectedRating = Number(el.getAttribute("data-v"));
      updateStars(selectedRating);
      submitFeedback(null, selectedRating);
    });
  });
});
