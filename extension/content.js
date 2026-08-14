/*
 * content.js — injected into Gmail (https://mail.google.com/*) and Outlook
 * (https://outlook.office.com/*, https://outlook.office365.com/*,
 *  https://outlook.live.com/*).
 *
 * Responsibilities:
 *   1. Extract the text of the latest message in the currently open thread.
 *   2. Insert a generated reply into the Gmail / Outlook compose box.
 *
 * IMPORTANT (proposal risk note): Gmail's and Outlook's DOM are obfuscated and
 * change frequently. The selectors below are best-effort and MAY NEED TUNING
 * over time. We therefore fall back gracefully: if the thread DOM cannot be
 * found we use the current text selection, and if the compose box cannot be
 * found we copy the reply to the clipboard so the user can paste it manually.
 */

(function () {
  "use strict";

  const HOST = location.hostname;
  const IS_OUTLOOK = /outlook\.(office|office365|live)\.com$/.test(HOST) ||
    HOST.indexOf("outlook.") === 0;

  // --- Extraction -----------------------------------------------------------

  function extractGmail() {
    // Gmail renders each message body inside a div with class "a3s" (aria).
    // The last one on the page is normally the most recent message.
    const bodies = document.querySelectorAll("div.a3s");
    if (bodies && bodies.length > 0) {
      const last = bodies[bodies.length - 1];
      const text = (last.innerText || "").trim();
      if (text) return { text, source: "gmail-thread" };
    }
    return null;
  }

  function extractOutlook() {
    // Outlook (OWA) renders each read message body in an element with
    // aria-label "Message body" and/or a container div[role="document"].
    // Selectors are ordered most-specific first; the last match is the most
    // recent message in an expanded conversation.
    const selectors = [
      'div[aria-label="Message body"]',
      'div[role="document"]',
      "div.rps_e3a3",
      'div[class*="allowTextSelection"]',
    ];
    for (const sel of selectors) {
      const nodes = document.querySelectorAll(sel);
      if (nodes && nodes.length > 0) {
        const last = nodes[nodes.length - 1];
        const text = (last.innerText || "").trim();
        if (text) return { text, source: "outlook-thread" };
      }
    }
    return null;
  }

  function extractLatestMessage() {
    // Try the provider-appropriate reader first, then the other, then fallbacks.
    const primary = IS_OUTLOOK ? extractOutlook() : extractGmail();
    if (primary) return primary;
    const secondary = IS_OUTLOOK ? extractGmail() : extractOutlook();
    if (secondary) return secondary;

    // Fallback 1: whatever the user has selected on the page.
    const selection = (window.getSelection && window.getSelection().toString()) || "";
    if (selection.trim()) {
      return { text: selection.trim(), source: "selection" };
    }

    // Fallback 2: a focused/first textarea (e.g. plain webmail or demo page).
    const ta = document.querySelector("textarea");
    if (ta && ta.value.trim()) {
      return { text: ta.value.trim(), source: "textarea" };
    }

    return { text: "", source: "none" };
  }

  // --- Insertion ------------------------------------------------------------

  function insertIntoEditable(editable, reply, method) {
    editable.focus();
    // Preserve line breaks by converting to <br> in the contentEditable node.
    editable.innerHTML = reply
      .split("\n")
      .map((line) => escapeHtml(line))
      .join("<br>");
    editable.dispatchEvent(new Event("input", { bubbles: true }));
    return { ok: true, method };
  }

  function insertReply(reply) {
    // Outlook's editable compose area is a contentEditable div, typically
    // aria-label "Message body" and role "textbox".
    if (IS_OUTLOOK) {
      const outlookEditable = document.querySelector(
        'div[aria-label="Message body"][contenteditable="true"], ' +
          'div[role="textbox"][contenteditable="true"], ' +
          'div[aria-label*="essage body"][contenteditable="true"]'
      );
      if (outlookEditable) {
        return insertIntoEditable(outlookEditable, reply, "outlook-compose-box");
      }
    }

    // Gmail's editable compose area uses role="textbox" and contentEditable.
    const editable = document.querySelector(
      'div[role="textbox"][contenteditable="true"], div[aria-label*="Message Body"]'
    );
    if (editable) {
      return insertIntoEditable(editable, reply, "compose-box");
    }

    // Fallback: plain textarea (demo page / non-Gmail).
    const ta = document.querySelector("textarea#reply, textarea");
    if (ta) {
      ta.value = reply;
      ta.dispatchEvent(new Event("input", { bubbles: true }));
      return { ok: true, method: "textarea" };
    }

    // Last resort: clipboard.
    try {
      navigator.clipboard.writeText(reply);
      return { ok: true, method: "clipboard" };
    } catch (e) {
      return { ok: false, method: "none", error: String(e) };
    }
  }

  function escapeHtml(s) {
    return s
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;");
  }

  // --- Messaging bridge to the popup ---------------------------------------

  chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
    if (!msg || !msg.type) return;
    if (msg.type === "EXTRACT_EMAIL") {
      sendResponse(extractLatestMessage());
    } else if (msg.type === "INSERT_REPLY") {
      sendResponse(insertReply(msg.reply || ""));
    }
    // Return true to keep the message channel open for async responses.
    return true;
  });
})();
