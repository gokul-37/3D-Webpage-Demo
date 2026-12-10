(() => {
  const params = new URLSearchParams(window.location.search);
  if (params.get("embed") === "1") {
    document.body.classList.add("embed-mode");
  }

  const state = {
    sessionId: localStorage.getItem("medibot_active_session") || null,
    streaming: false,
    voiceEnabled: localStorage.getItem("medibot_voice_enabled") !== "false",
    activeSpeakBtn: null,
    speakingSessionId: 0,
  };

  const el = {
    sidebar: document.getElementById("sidebar"),
    mobileMenuBtn: document.getElementById("mobile-menu-btn"),
    newChatBtn: document.getElementById("new-chat-btn"),
    sessionList: document.getElementById("session-list"),
    chatScroll: document.getElementById("chat-scroll"),
    chatContainer: document.getElementById("chat-container"),
    welcomeCard: document.getElementById("welcome-card"),
    chatForm: document.getElementById("chat-form"),
    chatInput: document.getElementById("chat-input"),
    micBtn: document.getElementById("mic-btn"),
    sendBtn: document.getElementById("send-btn"),
    openCalendarBtn: document.getElementById("open-calendar-btn"),
    welcomeCalendarBtn: document.getElementById("welcome-calendar-btn"),
    calendarModal: document.getElementById("calendar-modal"),
    closeCalendarModalBtn: document.getElementById("close-calendar-modal-btn"),
    modalPickerHost: document.getElementById("modal-picker-host"),
    voiceToggleBtn: document.getElementById("voice-toggle-btn"),
    themeToggleBtn: document.getElementById("theme-toggle-btn"),
    authStatusText: document.getElementById("auth-status-text"),
    authHintText: document.getElementById("auth-hint-text"),
    authActions: document.getElementById("auth-actions"),
    modeBadge: document.getElementById("mode-badge"),
    topbarSigninBtn: document.getElementById("topbar-signin-btn"),
    authModal: document.getElementById("auth-modal"),
    authForm: document.getElementById("auth-form"),
    registerFields: document.getElementById("register-fields"),
    modalTitle: document.getElementById("modal-title"),
    modalError: document.getElementById("modal-error"),
    toggleAuthModeBtn: document.getElementById("toggle-auth-mode"),
    closeModalBtn: document.getElementById("close-modal-btn"),
    authSubmitBtn: document.getElementById("auth-submit-btn"),
  };

  // Theme initialization (defaults to Haplo Navy Void dark theme; opt-in clinical light mode)
  const savedTheme = localStorage.getItem("medibot_theme") || "dark";
  if (savedTheme === "light") {
    document.documentElement.classList.remove("dark");
    document.documentElement.classList.add("light");
    el.themeToggleBtn.textContent = "Navy Void";
  } else {
    document.documentElement.classList.add("dark");
    document.documentElement.classList.remove("light");
    el.themeToggleBtn.textContent = "Light Mode";
  }

  el.themeToggleBtn.addEventListener("click", () => {
    const isLight = document.documentElement.classList.toggle("light");
    document.documentElement.classList.toggle("dark", !isLight);
    localStorage.setItem("medibot_theme", isLight ? "light" : "dark");
    el.themeToggleBtn.textContent = isLight ? "Navy Void" : "Light Mode";
  });

  el.mobileMenuBtn.addEventListener("click", () => {
    const isOpen = el.sidebar.classList.toggle("open");
    el.mobileMenuBtn.setAttribute("aria-expanded", String(isOpen));
  });

  // English Audio Output (Web Speech API Text-to-Speech)
  const ttsSupported = "speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined";
  let cachedVoices = [];

  function refreshVoices() {
    if (!ttsSupported) return;
    cachedVoices = window.speechSynthesis.getVoices() || [];
  }
  if (ttsSupported) {
    refreshVoices();
    window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
  }

  function pickEnglishVoice() {
    if (!cachedVoices.length) refreshVoices();
    const enVoices = cachedVoices.filter((v) => (v.lang || "").toLowerCase().startsWith("en"));
    if (!enVoices.length) return null;
    const preferred =
      enVoices.find((v) => /natural|neural|google|aria|jenny|zira|heera|ravi/i.test(v.name)) ||
      enVoices.find((v) => /^en[-_](in|us|gb)$/i.test(v.lang)) ||
      enVoices[0];
    return preferred;
  }

  function cleanTextForSpeech(rawMarkdown) {
    return String(rawMarkdown || "")
      .replace(/`([^`]+)`/g, "$1")
      .replace(/\*\*([^*]+)\*\*/g, "$1")
      .replace(/_([^_]+)_/g, "$1")
      .replace(/\*([^*]+)\*/g, "$1")
      .replace(/^\s*[-*]\s+/gm, "")
      .replace(/\bDr\.\s*/gi, "Doctor ")
      .replace(/\bRs\.\s*/gi, "Rupees ")
      .replace(/\bOPD\b/g, "O P D")
      .replace(/\bICU\b/g, "I C U")
      .replace(/\bAPT-(\d+)/gi, "appointment $1")
      .replace(/\r?\n+/g, ". ")
      .replace(/\s+/g, " ")
      .replace(/\.\s*\./g, ".")
      .trim();
  }

  function stopSpeaking() {
    state.speakingSessionId += 1;
    if (state.activeSpeakBtn) {
      state.activeSpeakBtn.textContent = "🔊 Listen";
      state.activeSpeakBtn.classList.remove("speaking");
      state.activeSpeakBtn = null;
    }
    if (ttsSupported) {
      window.speechSynthesis.cancel();
    }
  }

  function splitIntoSpeechChunks(text) {
    const sentences = text.match(/[^.!?]+[.!?]*/g) || [text];
    const chunks = [];
    for (const s of sentences) {
      const clean = s.trim();
      if (!clean) continue;
      if (clean.length <= 180) {
        chunks.push(clean);
      } else {
        for (let i = 0; i < clean.length; i += 170) {
          chunks.push(clean.slice(i, i + 170));
        }
      }
    }
    return chunks;
  }

  function speakEnglish(rawMarkdown, triggerBtn = null) {
    if (!ttsSupported) return;
    if (triggerBtn && state.activeSpeakBtn === triggerBtn) {
      stopSpeaking();
      return;
    }
    stopSpeaking();
    const spokenText = cleanTextForSpeech(rawMarkdown);
    if (!spokenText) return;

    const mySpeechId = state.speakingSessionId;
    const voice = pickEnglishVoice();
    const chunks = splitIntoSpeechChunks(spokenText);
    if (!chunks.length) return;

    if (triggerBtn) {
      state.activeSpeakBtn = triggerBtn;
      triggerBtn.textContent = "⏹ Stop";
      triggerBtn.classList.add("speaking");
    }

    chunks.forEach((chunk, idx) => {
      const utter = new SpeechSynthesisUtterance(chunk);
      utter.lang = voice ? voice.lang : "en-US";
      if (voice) utter.voice = voice;
      utter.rate = 1.0;
      utter.pitch = 1.0;

      if (idx === chunks.length - 1) {
        const doneHandler = () => {
          if (state.speakingSessionId === mySpeechId && state.activeSpeakBtn) {
            state.activeSpeakBtn.textContent = "🔊 Listen";
            state.activeSpeakBtn.classList.remove("speaking");
            state.activeSpeakBtn = null;
          }
        };
        utter.onend = doneHandler;
        utter.onerror = doneHandler;
      }
      window.speechSynthesis.speak(utter);
    });
  }

  function updateVoiceToggleUI() {
    if (!el.voiceToggleBtn) return;
    if (!ttsSupported) {
      el.voiceToggleBtn.textContent = "🔇 Audio Unsupported";
      el.voiceToggleBtn.disabled = true;
      el.voiceToggleBtn.classList.remove("voice-active");
      return;
    }
    el.voiceToggleBtn.classList.toggle("voice-active", state.voiceEnabled);
    el.voiceToggleBtn.textContent = state.voiceEnabled ? "🔊 Audio On" : "🔇 Audio Off";
  }

  if (el.voiceToggleBtn) {
    updateVoiceToggleUI();
    el.voiceToggleBtn.addEventListener("click", () => {
      state.voiceEnabled = !state.voiceEnabled;
      localStorage.setItem("medibot_voice_enabled", String(state.voiceEnabled));
      if (!state.voiceEnabled) {
        stopSpeaking();
      }
      updateVoiceToggleUI();
    });
  }

  // Safe lightweight Markdown renderer (works offline)
  function escapeHtml(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function formatInline(text) {
    return text
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/_([^_]+)_/g, "<em>$1</em>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>");
  }

  function renderMarkdown(raw) {
    const safe = escapeHtml(raw || "");
    const lines = safe.split(/\r?\n/);
    let html = "";
    let inList = false;

    for (const line of lines) {
      const trimmed = line.trim();
      if (trimmed.startsWith("- ")) {
        if (!inList) {
          html += "<ul>";
          inList = true;
        }
        html += `<li>${formatInline(trimmed.slice(2))}</li>`;
      } else {
        if (inList) {
          html += "</ul>";
          inList = false;
        }
        if (trimmed === "") {
          continue;
        }
        html += `<p>${formatInline(trimmed)}</p>`;
      }
    }
    if (inList) html += "</ul>";
    return html || "<p></p>";
  }

  function scrollToBottom() {
    el.chatScroll.scrollTop = el.chatScroll.scrollHeight;
  }

  function updatePolicyModeUI() {
    if (el.authStatusText) {
      el.authStatusText.innerHTML = `<span class="dot-online"></span> Open Access · No Login`;
    }
    if (el.authHintText) {
      el.authHintText.textContent =
        "No personal details or sign-in required. Session answers stay temporary (15m TTL).";
    }
    if (el.modeBadge) {
      el.modeBadge.textContent = "Guidance Mode (No Login)";
    }
  }

  if (el.topbarSigninBtn) {
    el.topbarSigninBtn.addEventListener("click", () => {
      sendMessage("how do I contact Chelsea's Hope?");
    });
  }

  const demoContactBtn = document.getElementById("demo-login-btn");
  if (demoContactBtn) {
    demoContactBtn.addEventListener("click", () => {
      sendMessage("how do I contact Chelsea's Hope?");
    });
  }

  const openPolicyBtn = document.getElementById("open-login-btn");

  const authModalCtrl = window.HaploMotion
    ? window.HaploMotion.createOverlayController({
        container: el.authModal,
        activeClass: "open",
        closeBtn: el.closeModalBtn,
      })
    : null;

  const calModalCtrl = window.HaploMotion
    ? window.HaploMotion.createOverlayController({
        container: el.calendarModal,
        activeClass: "open",
        closeBtn: el.closeCalendarModalBtn,
      })
    : null;

  function openPolicyModal(triggerEl = null) {
    if (el.modalError) el.modalError.textContent = "";
    if (authModalCtrl) authModalCtrl.open(triggerEl || document.activeElement);
    else if (el.authModal) el.authModal.classList.add("open");
  }

  if (openPolicyBtn) {
    openPolicyBtn.addEventListener("click", () => openPolicyModal(openPolicyBtn));
  }
  if (el.toggleAuthModeBtn) {
    el.toggleAuthModeBtn.addEventListener("click", () => {
      if (authModalCtrl) authModalCtrl.close();
      else if (el.authModal) el.authModal.classList.remove("open");
      sendMessage("what personal information does this assistant collect or save?");
    });
  }
  if (!authModalCtrl && el.closeModalBtn) {
    el.closeModalBtn.addEventListener("click", () => el.authModal.classList.remove("open"));
  }
  if (el.authForm) {
    el.authForm.addEventListener("submit", (e) => {
      e.preventDefault();
      if (authModalCtrl) authModalCtrl.close();
      else if (el.authModal) el.authModal.classList.remove("open");
      sendMessage("Start the eligibility questionnaire");
    });
  }

  // Session sidebar management
  async function loadSessions() {
    try {
      const res = await fetch("/chat/sessions");
      if (!res.ok) return;
      const sessions = await res.json();
      el.sessionList.innerHTML = "";
      for (const sess of sessions) {
        const item = document.createElement("div");
        item.className = `session-item ${sess.session_id === state.sessionId ? "active" : ""}`;
        const titleSpan = document.createElement("span");
        titleSpan.className = "session-title";
        titleSpan.textContent = sess.title || "Conversation";
        titleSpan.addEventListener("click", () => loadSessionHistory(sess.session_id));

        const delBtn = document.createElement("button");
        delBtn.className = "session-delete";
        delBtn.type = "button";
        delBtn.textContent = "×";
        delBtn.title = "Delete conversation";
        delBtn.addEventListener("click", async (ev) => {
          ev.stopPropagation();
          await fetch(`/chat/sessions/${encodeURIComponent(sess.session_id)}`, { method: "DELETE" });
          if (state.sessionId === sess.session_id) startNewChat();
          loadSessions();
        });

        item.appendChild(titleSpan);
        item.appendChild(delBtn);
        el.sessionList.appendChild(item);
      }
    } catch {
      // Ignore sidebar sync failures
    }
  }

  function clearMessagesToWelcome() {
    el.chatContainer.innerHTML = "";
    el.chatContainer.appendChild(el.welcomeCard);
    el.welcomeCard.style.display = "block";
  }

  function startNewChat() {
    stopSpeaking();
    state.sessionId = null;
    localStorage.removeItem("medibot_active_session");
    clearMessagesToWelcome();
    loadSessions();
    el.sidebar.classList.remove("open");
  }

  el.newChatBtn.addEventListener("click", startNewChat);

  async function loadSessionHistory(sessionId) {
    try {
      const res = await fetch(`/chat/history/${encodeURIComponent(sessionId)}`);
      if (!res.ok) return;
      const data = await res.json();
      state.sessionId = sessionId;
      localStorage.setItem("medibot_active_session", sessionId);
      el.chatContainer.innerHTML = "";
      el.welcomeCard.style.display = "none";
      for (const msg of data.messages) {
        if (msg.role === "user") {
          appendUserMessage(msg.content);
        } else {
          const botView = createBotMessageContainer();
          botView.bubble.innerHTML = renderMarkdown(msg.content);
          if (msg.card) attachCard(botView.wrap, msg.card, false);
          if (ttsSupported) {
            const bar = document.createElement("div");
            bar.className = "msg-meta-bar";
            const listenBtn = document.createElement("button");
            listenBtn.type = "button";
            listenBtn.className = "fb-btn";
            listenBtn.textContent = "🔊 Listen";
            listenBtn.addEventListener("click", () => speakEnglish(msg.content, listenBtn));
            bar.appendChild(listenBtn);
            botView.wrap.appendChild(bar);
          }
        }
      }
      scrollToBottom();
      loadSessions();
      el.sidebar.classList.remove("open");
    } catch {
      // Keep UI safe
    }
  }

  function appendUserMessage(text) {
    el.welcomeCard.style.display = "none";
    const row = document.createElement("div");
    row.className = "msg-row user";
    row.innerHTML = `
      <div class="bubble-wrap">
        <div class="bubble">${escapeHtml(text)}</div>
      </div>
      <div class="avatar user">U</div>
    `;
    el.chatContainer.appendChild(row);
    scrollToBottom();
  }

  function createBotMessageContainer() {
    el.welcomeCard.style.display = "none";
    const row = document.createElement("div");
    row.className = "msg-row bot";
    const avatar = document.createElement("div");
    avatar.className = "avatar bot";
    avatar.textContent = "M";

    const wrap = document.createElement("div");
    wrap.className = "bubble-wrap";

    const bubble = document.createElement("div");
    bubble.className = "bubble";
    bubble.innerHTML = `<div class="typing-dots"><span></span><span></span><span></span></div>`;

    wrap.appendChild(bubble);
    row.appendChild(avatar);
    row.appendChild(wrap);
    el.chatContainer.appendChild(row);
    scrollToBottom();
    return { row, wrap, bubble };
  }

  function format12h(time24) {
    if (!time24 || !time24.includes(":")) return time24 || "";
    const [hStr, mStr] = time24.split(":");
    let h = parseInt(hStr, 10);
    const suffix = h >= 12 ? "PM" : "AM";
    h = h % 12 || 12;
    return `${h}:${mStr} ${suffix}`;
  }

  function toIsoDate(d) {
    const y = d.getFullYear();
    const m = String(d.getMonth() + 1).padStart(2, "0");
    const day = String(d.getDate()).padStart(2, "0");
    return `${y}-${m}-${day}`;
  }

  function renderPolicyPreviewPicker(hostEl, policy, opts) {
    const questions = policy.questions || [];
    const facts = policy.verified_facts || {};
    const contact = policy.contact || {};

    const card = document.createElement("div");
    card.className = "picker-card";

    const introLabel = document.createElement("div");
    introLabel.className = "picker-label";
    introLabel.textContent = "Configurable Questionnaire Overview (Chelsea's Hope Ref)";
    card.appendChild(introLabel);

    const listBox = document.createElement("div");
    listBox.className = "doctor-mini-grid";
    for (let i = 0; i < questions.length; i++) {
      const q = questions[i];
      const item = document.createElement("div");
      item.className = "doctor-option-btn";
      item.style.cursor = "default";
      item.innerHTML = `
        <div>
          <div class="doctor-option-name">${i + 1}. ${escapeHtml(q.field_label)}</div>
          <div class="doctor-option-sub">${escapeHtml(q.prompt)}</div>
        </div>
      `;
      listBox.appendChild(item);
    }
    card.appendChild(listBox);

    const noteEl = document.createElement("div");
    noteEl.style.fontSize = "12px";
    noteEl.style.lineHeight = "1.5";
    noteEl.style.color = "var(--text-secondary)";
    noteEl.style.margin = "10px 0";
    noteEl.innerHTML =
      `<strong>Scope &amp; Availability:</strong> ${escapeHtml(facts.availability_note || "United States availability described on reference page.")} ` +
      `Official staff review determines eligibility (${escapeHtml(contact.email || "info@chelseashope.org")}). ` +
      `No names, phone numbers, or DOBs are requested; any question can be skipped or edited.`;
    card.appendChild(noteEl);

    const actionRow = document.createElement("div");
    actionRow.className = "card-actions";
    const startBtn = document.createElement("button");
    startBtn.type = "button";
    startBtn.className = "btn-confirm";
    startBtn.textContent = "Start Guided 5-Step Questionnaire in Chat";
    startBtn.addEventListener("click", () => {
      startBtn.disabled = true;
      opts.onStart();
    });
    actionRow.appendChild(startBtn);
    card.appendChild(actionRow);

    hostEl.appendChild(card);
  }

  function attachCard(wrap, card, interactive = true) {
    if (!card) return;
    const cType = card.card_type || card.type;

    if (cType === "question_picker") {
      if (!interactive) return;
      const box = document.createElement("div");
      box.className = "picker-card";

      const lbl = document.createElement("div");
      lbl.className = "picker-label";
      lbl.textContent = card.title || `Question ${card.step || ""} of ${card.total_steps || 5}`;
      box.appendChild(lbl);

      const pillsRow = document.createElement("div");
      pillsRow.className = "slot-pills";
      const allBtns = [];

      const disableCard = () => {
        allBtns.forEach((b) => {
          b.disabled = true;
        });
      };

      for (const opt of card.options || []) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "slot-pill";
        btn.textContent = opt;
        btn.addEventListener("click", () => {
          disableCard();
          btn.classList.add("selected");
          sendMessage(opt);
        });
        allBtns.push(btn);
        pillsRow.appendChild(btn);
      }
      box.appendChild(pillsRow);

      const ctrlRow = document.createElement("div");
      ctrlRow.className = "card-actions";
      ctrlRow.style.marginTop = "10px";

      const restartBtn = document.createElement("button");
      restartBtn.type = "button";
      restartBtn.className = "btn-cancel-card";
      restartBtn.textContent = "Restart";
      restartBtn.addEventListener("click", () => {
        disableCard();
        sendMessage("restart questionnaire");
      });

      const exitBtn = document.createElement("button");
      exitBtn.type = "button";
      exitBtn.className = "btn-cancel-card";
      exitBtn.textContent = "Exit";
      exitBtn.addEventListener("click", () => {
        disableCard();
        sendMessage("exit questionnaire");
      });

      allBtns.push(restartBtn, exitBtn);
      ctrlRow.appendChild(restartBtn);
      ctrlRow.appendChild(exitBtn);
      box.appendChild(ctrlRow);

      wrap.appendChild(box);
      return;
    }

    if (cType === "questionnaire_summary" || cType === "guidance_outcome") {
      const box = document.createElement("div");
      box.className = `appt-card ${cType === "guidance_outcome" ? "confirmed" : ""}`;

      const rows = (card.rows || []).map((r) => [
        `${r.step}. ${r.label}`,
        r.value,
      ]);
      if (card.outcome_text) {
        rows.push(["Guidance Outcome", card.outcome_text]);
      }
      if (card.contact && card.contact.program_url) {
        rows.push(["Reference Page", card.contact.program_url]);
      }
      if (card.contact && (card.contact.email || card.contact.phone)) {
        rows.push([
          "Program Contact",
          `${card.contact.email || ""} · ${card.contact.phone || ""}`.trim(),
        ]);
      }
      if (card.non_diagnostic_notice) {
        rows.push(["Important Scope", card.non_diagnostic_notice]);
      }

      const gridHtml = rows
        .map(
          ([k, v]) =>
            `<div class="appt-label">${escapeHtml(k)}</div><div>${escapeHtml(v || "-")}</div>`
        )
        .join("");

      box.innerHTML = `
        <div class="appt-card-header">
          <span>${escapeHtml(card.title || "Guidance Summary")}</span>
          <span class="appt-status-tag">${escapeHtml(cType === "guidance_outcome" ? "informational" : "review answers")}</span>
        </div>
        <div class="appt-grid">${gridHtml}</div>
      `;

      if (interactive && cType === "questionnaire_summary") {
        const actions = document.createElement("div");
        actions.className = "card-actions";
        const confirmBtn = document.createElement("button");
        confirmBtn.type = "button";
        confirmBtn.className = "btn-confirm";
        confirmBtn.textContent = "Confirm & View Result";

        const restartBtn = document.createElement("button");
        restartBtn.type = "button";
        restartBtn.className = "btn-cancel-card";
        restartBtn.textContent = "Restart";

        const exitBtn = document.createElement("button");
        exitBtn.type = "button";
        exitBtn.className = "btn-cancel-card";
        exitBtn.textContent = "Exit";

        const lockBtns = () => {
          confirmBtn.disabled = true;
          restartBtn.disabled = true;
          exitBtn.disabled = true;
        };

        confirmBtn.addEventListener("click", () => {
          lockBtns();
          sendMessage("Confirm & View Result");
        });
        restartBtn.addEventListener("click", () => {
          lockBtns();
          sendMessage("restart questionnaire");
        });
        exitBtn.addEventListener("click", () => {
          lockBtns();
          sendMessage("exit questionnaire");
        });

        actions.appendChild(confirmBtn);
        actions.appendChild(restartBtn);
        actions.appendChild(exitBtn);
        box.appendChild(actions);
      }

      wrap.appendChild(box);
      return;
    }

    if (cType === "urgent_care") {
      const box = document.createElement("div");
      box.className = "appt-card";
      box.innerHTML = `
        <div class="appt-card-header">
          <span>${escapeHtml(card.title || "Urgent Medical Care Guidance")}</span>
          <span class="appt-status-tag">urgent safety</span>
        </div>
        <div style="font-size:13px;line-height:1.55;">${escapeHtml(card.body || "")}</div>
      `;
      wrap.appendChild(box);
    }
  }

  function attachQuickReplies(wrap, chips) {
    if (!chips || !chips.length) return;
    const row = document.createElement("div");
    row.className = "chips-row";
    for (const label of chips) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip-btn";
      btn.textContent = label;
      btn.addEventListener("click", () => {
        row.remove();
        sendMessage(label);
      });
      row.appendChild(btn);
    }
    wrap.appendChild(row);
  }

  function attachFeedbackAndExplainability(wrap, meta, rawUserMsg, fullReply) {
    const bar = document.createElement("div");
    bar.className = "msg-meta-bar";

    let listenBtn = null;
    if (ttsSupported) {
      listenBtn = document.createElement("button");
      listenBtn.type = "button";
      listenBtn.className = "fb-btn";
      listenBtn.textContent = "🔊 Listen";
      listenBtn.addEventListener("click", () => speakEnglish(fullReply, listenBtn));
      bar.appendChild(listenBtn);
    }

    const upBtn = document.createElement("button");
    upBtn.type = "button";
    upBtn.className = "fb-btn";
    upBtn.textContent = "👍 Helpful";

    const downBtn = document.createElement("button");
    downBtn.type = "button";
    downBtn.className = "fb-btn";
    downBtn.textContent = "👎 Needs work";

    const fbStatus = document.createElement("span");
    fbStatus.style.fontSize = "11px";
    fbStatus.style.color = "var(--text-secondary)";

    async function sendFeedback(rating) {
      upBtn.classList.toggle("active", rating === "up");
      downBtn.classList.toggle("active", rating === "down");
      try {
        await fetch("/chat/feedback", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: meta.session_id,
            message_id: meta.message_id,
            rating,
            user_message: rawUserMsg,
            bot_reply: fullReply,
            intent: meta.intent,
            confidence: meta.confidence,
          }),
        });
        fbStatus.textContent = "Anonymized rating saved";
      } catch {
        fbStatus.textContent = "Feedback failed";
      }
    }

    upBtn.addEventListener("click", () => sendFeedback("up"));
    downBtn.addEventListener("click", () => sendFeedback("down"));
    bar.appendChild(upBtn);
    bar.appendChild(downBtn);
    bar.appendChild(fbStatus);
    wrap.appendChild(bar);

    if (meta.explainability) {
      const ex = meta.explainability;
      const details = document.createElement("details");
      details.className = "viva-details";
      const intentLabel = ex.final_intent || ex.intent || meta.intent || "unknown";
      const stateLabel = ex.state_transition || ex.dialogue_state || meta.state || "IDLE";
      const activeEntities = Object.entries(ex.extracted_entities || {})
        .filter(([, v]) => v !== null && v !== false && !(Array.isArray(v) && v.length === 0))
        .map(([k, v]) => `${k}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
        .join(" | ");
      const spellText = (ex.spelling_corrections || ex.spell_corrections || [])
        .map((c) => `${c.original} → ${c.corrected} (${c.score}%)`)
        .join(", ");
      const faqText =
        ex.faq_retrieval && ex.faq_retrieval.best_match
          ? `${ex.faq_retrieval.best_match.faq_id} (conf ${Math.round(
              ex.faq_retrieval.confidence * 100
            )}%, BM25=${ex.faq_retrieval.best_match.bm25_score}, cos=${ex.faq_retrieval.best_match.cosine_similarity}, RRF=${ex.faq_retrieval.best_match.rrf_score})`
          : null;

      details.innerHTML = `
        <summary>How I understood this (Intent: ${escapeHtml(intentLabel)} · ${Math.round(
          (ex.confidence || 0) * 100
        )}%)</summary>
        <div class="viva-grid">
          <div class="viva-kv"><div class="viva-k">Intent &amp; Model</div><div class="viva-v">${escapeHtml(intentLabel)} (${escapeHtml(ex.model_used || "")})</div></div>
          <div class="viva-kv"><div class="viva-k">Confidence / Cosine</div><div class="viva-v">${Math.round((ex.confidence || 0) * 100)}% / ${(ex.cosine_similarity ?? 0).toFixed(3)}</div></div>
          <div class="viva-kv"><div class="viva-k">Dialogue State</div><div class="viva-v">${escapeHtml(stateLabel)}</div></div>
          <div class="viva-kv"><div class="viva-k">Extracted Entities</div><div class="viva-v">${escapeHtml(activeEntities || "None")}</div></div>
          ${spellText ? `<div class="viva-kv"><div class="viva-k">Spell Corrections</div><div class="viva-v">${escapeHtml(spellText)}</div></div>` : ""}
          ${faqText ? `<div class="viva-kv"><div class="viva-k">Hybrid FAQ RRF</div><div class="viva-v">${escapeHtml(faqText)}</div></div>` : ""}
        </div>
      `;
      wrap.appendChild(details);
    }
    return listenBtn;
  }

  async function sendMessage(rawText) {
    const text = (rawText || "").trim();
    if (!text || state.streaming) return;

    stopSpeaking();
    if (ttsSupported) {
      window.speechSynthesis.resume();
    }
    state.streaming = true;
    el.sendBtn.disabled = true;
    appendUserMessage(text);
    const botView = createBotMessageContainer();

    const q = new URLSearchParams({ message: text });
    if (state.sessionId) q.set("session_id", state.sessionId);

    let meta = null;
    let accumulated = "";

    const finishRender = () => {
      state.streaming = false;
      el.sendBtn.disabled = false;
      if (meta) {
        state.sessionId = meta.session_id;
        localStorage.setItem("medibot_active_session", meta.session_id);
        if (meta.intent === "urgent_care" || meta.intent === "emergency") {
          botView.row.classList.add("emergency");
        }
        attachCard(botView.wrap, meta.card, true);
        attachQuickReplies(botView.wrap, meta.quick_replies);
        const listenBtn = attachFeedbackAndExplainability(botView.wrap, meta, text, accumulated);
        if (state.voiceEnabled && accumulated) {
          speakEnglish(accumulated, listenBtn);
        }
        loadSessions();
      }
      scrollToBottom();
    };

    try {
      const es = new EventSource(`/chat/stream?${q.toString()}`);

      es.addEventListener("metadata", (ev) => {
        meta = JSON.parse(ev.data);
        botView.bubble.innerHTML = "";
      });

      es.addEventListener("token", (ev) => {
        const chunk = JSON.parse(ev.data);
        accumulated += chunk.token;
        botView.bubble.innerHTML = renderMarkdown(accumulated);
        scrollToBottom();
      });

      es.addEventListener("done", () => {
        es.close();
        finishRender();
      });

      es.onerror = async () => {
        es.close();
        if (!accumulated) {
          // Graceful POST /chat fallback if SSE stream failed
          try {
            const res = await fetch("/chat", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ session_id: state.sessionId, message: text }),
            });
            const data = await res.json();
            meta = data;
            accumulated = data.reply || "Sorry, something went wrong.";
            botView.bubble.innerHTML = renderMarkdown(accumulated);
          } catch {
            botView.bubble.innerHTML = renderMarkdown("Unable to reach MediBot right now.");
          }
        }
        finishRender();
      };
    } catch {
      botView.bubble.innerHTML = renderMarkdown("Connection error.");
      state.streaming = false;
      el.sendBtn.disabled = false;
    }
  }

  // Input form & auto-grow
  el.chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    const val = el.chatInput.value;
    el.chatInput.value = "";
    el.chatInput.style.height = "auto";
    sendMessage(val);
  });

  el.chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      el.chatForm.dispatchEvent(new Event("submit"));
    }
  });

  el.chatInput.addEventListener("input", () => {
    el.chatInput.style.height = "auto";
    el.chatInput.style.height = `${Math.min(el.chatInput.scrollHeight, 120)}px`;
  });

  document.querySelectorAll(".sample-btn").forEach((btn) => {
    if (btn.id === "welcome-calendar-btn") return;
    btn.addEventListener("click", () => sendMessage(btn.dataset.prompt));
  });

  async function openQuestionnaireModal(triggerEl = null) {
    el.modalPickerHost.innerHTML = `<span style="font-size:13px;color:var(--text-secondary);">Loading configurable guidance questionnaire...</span>`;
    if (calModalCtrl) calModalCtrl.open(triggerEl || document.activeElement);
    else el.calendarModal.classList.add("open");
    try {
      const res = await fetch("/program/policy");
      const policy = await res.json();
      el.modalPickerHost.innerHTML = "";
      renderPolicyPreviewPicker(el.modalPickerHost, policy, {
        onStart: () => {
          if (calModalCtrl) calModalCtrl.close();
          else el.calendarModal.classList.remove("open");
          sendMessage("Start the eligibility questionnaire");
        },
      });
    } catch {
      el.modalPickerHost.textContent = "Could not load guidance questionnaire right now.";
    }
  }

  if (el.openCalendarBtn) {
    el.openCalendarBtn.addEventListener("click", () => openQuestionnaireModal(el.openCalendarBtn));
  }
  if (el.welcomeCalendarBtn) {
    el.welcomeCalendarBtn.addEventListener("click", () => openQuestionnaireModal(el.welcomeCalendarBtn));
  }
  if (el.closeCalendarModalBtn && !calModalCtrl) {
    el.closeCalendarModalBtn.addEventListener("click", () => {
      el.calendarModal.classList.remove("open");
    });
  }

  // Receive pre-targeted booking prompts from the Hospital Portal widget
  window.addEventListener("message", (event) => {
    if (event.origin !== window.location.origin) return;
    if (event.data && event.data.type === "medibot_prompt" && event.data.prompt) {
      sendMessage(event.data.prompt);
    }
  });

  // Optional English Voice Input (Web Speech Recognition)
  const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
  if (SpeechRec && el.micBtn) {
    el.micBtn.style.display = "inline-flex";
    const recognition = new SpeechRec();
    recognition.lang = "en-US";
    recognition.interimResults = false;
    recognition.maxAlternatives = 1;
    let isListening = false;

    el.micBtn.addEventListener("click", () => {
      stopSpeaking();
      if (isListening) {
        recognition.stop();
        return;
      }
      isListening = true;
      el.micBtn.classList.add("listening");
      el.micBtn.title = "Listening... click to stop";
      recognition.start();
    });

    recognition.onresult = (event) => {
      const transcript = event.results[0]?.[0]?.transcript || "";
      if (transcript.trim()) {
        sendMessage(transcript.trim());
      }
    };

    const resetMic = () => {
      isListening = false;
      el.micBtn.classList.remove("listening");
      el.micBtn.title = "Speak in English";
    };
    recognition.onend = resetMic;
    recognition.onerror = resetMic;
  }

  // Ambient 3D helix + Haplo cursor + masked welcome reveal (skipped inside embed iframe)
  if (params.get("embed") !== "1") {
    if (window.HaploMotion) {
      window.HaploMotion.initCursor();
      const welcomeLines = document.querySelectorAll("#welcome-card .ln > span");
      if (welcomeLines.length && !window.HaploMotion.isReduced && typeof window.gsap !== "undefined") {
        window.gsap.fromTo(
          welcomeLines,
          { clipPath: "inset(0 0 100% 0)", y: "-0.35em" },
          {
            clipPath: "inset(0 0 0% 0)",
            y: 0,
            duration: 0.9,
            ease: "haplo",
            stagger: 0.06,
            delay: 0.05,
            overwrite: "auto",
          }
        );
      }
    }
    if (window.HaploGL) {
      window.HaploGL.createHelixEngine({
        canvasId: "gl",
        mode: "ambient",
        reduced: window.matchMedia("(prefers-reduced-motion: reduce)").matches,
        useGsapTicker: false,
      });
    }
  }

  // Boot
  updatePolicyModeUI();
  loadSessions();
  if (state.sessionId) {
    loadSessionHistory(state.sessionId);
  }
})();
