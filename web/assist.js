(() => {
  const CONSENT_STORAGE_KEY = "echosight_assist_consent_v1";

  const askBtn = document.getElementById("askEchoBtn");
  const stopBtn = document.getElementById("stopAssistBtn");
  const statusEl = document.getElementById("assistStatus");
  const answerEl = document.getElementById("assistAnswerText");
  const questionForm = document.getElementById("assistTextFallbackForm");
  const questionInput = document.getElementById("assistTextInput");

  const consentModal = document.getElementById("consentModal");
  const consentAcceptBtn = document.getElementById("consentAcceptBtn");
  const consentDeclineBtn = document.getElementById("consentDeclineBtn");

  const video = document.getElementById("cameraVideo");
  const langSelect = document.getElementById("languageSelect");

  let state = "idle"; // idle | listening | capturing | thinking | speaking
  let questionCounter = 0;
  let currentQuestionId = null;
  let activeAbortController = null;
  let activeRecHandle = null;
  let activeStopWordHandle = null;
  let activeAudioEl = null;
  let memoryConsent = false;
  let pendingStartAfterConsent = false;

  const MESSAGES = {
    "en-IN": {
      startCameraFirst: "Please start the camera before asking Echo.",
      listening: "Listening... Ask your question now.",
      capturing: "Capturing photo...",
      thinking: "Checking with Echo...",
      stopped: "Stopped.",
      noSpeech: "I did not hear a question. Tap Ask Echo to try again.",
      micDenied: "Microphone permission is blocked. Please allow microphone access or type your question below.",
      unsupportedSpeech: "Voice input is unavailable in this browser. Type your question below.",
      networkBusy: "Assistant is busy right now. Please try again in a moment.",
      retakePrefix: "Needs clearer photo: ",
      missingHindiVoice: "No Hindi voice is installed on this browser; continuing anyway.",
    },
    "hi-IN": {
      startCameraFirst: "कृपया सवाल पूछने से पहले कैमरा चालू करें।",
      listening: "सुन रहा हूँ... अब अपना सवाल पूछें।",
      capturing: "फोटो ली जा रही है...",
      thinking: "इको से जानकारी ली जा रही है...",
      stopped: "रोक दिया गया।",
      noSpeech: "कोई सवाल सुनाई नहीं दिया। कृपया फिर से पूछें।",
      micDenied: "माइक्रोफ़ोन की अनुमति नहीं है। कृपया अनुमति दें या नीचे सवाल लिखें।",
      unsupportedSpeech: "इस ब्राउज़र में वॉइस इनपुट उपलब्ध नहीं है। नीचे सवाल लिखें।",
      networkBusy: "सहायक अभी व्यस्त है। कृपया थोड़ी देर बाद फिर से कोशिश करें।",
      retakePrefix: "बेहतर फोटो चाहिए: ",
      missingHindiVoice: "No Hindi voice is installed on this browser; continuing anyway.",
    },
  };

  function getAssistLanguage() {
    const selected = langSelect ? langSelect.value : "en-IN";
    return selected === "hi-IN" ? "hi-IN" : "en-IN";
  }

  function msg(key) {
    const lang = getAssistLanguage();
    return (MESSAGES[lang] && MESSAGES[lang][key]) || MESSAGES["en-IN"][key];
  }

  function hasConsent() {
    if (memoryConsent) return true;
    try {
      return window.localStorage.getItem(CONSENT_STORAGE_KEY) === "accepted";
    } catch (_) {
      return false;
    }
  }

  function saveConsent() {
    memoryConsent = true;
    try {
      window.localStorage.setItem(CONSENT_STORAGE_KEY, "accepted");
    } catch (_) {}
  }

  function openConsentModal() {
    if (!consentModal) {
      saveConsent();
      return true;
    }
    consentModal.hidden = false;
    if (consentAcceptBtn) consentAcceptBtn.focus();
    return false;
  }

  function closeConsentModal() {
    if (consentModal) {
      consentModal.hidden = true;
    }
  }

  function setState(nextState, statusText) {
    state = nextState;
    if (statusEl && statusText !== undefined) {
      statusEl.textContent = statusText;
    }
    if (stopBtn) {
      const active = nextState !== "idle";
      stopBtn.disabled = !active;
      stopBtn.hidden = !active;
    }
    if (askBtn) {
      askBtn.setAttribute("aria-busy", nextState === "thinking" || nextState === "capturing" ? "true" : "false");
    }
  }

  function clearAudioQueue() {
    if (window.EchoSpeech) {
      window.EchoSpeech.cancelSpeech();
    }
    if (activeAudioEl) {
      try {
        activeAudioEl.pause();
        activeAudioEl.currentTime = 0;
      } catch (_) {}
      activeAudioEl = null;
    }
  }

  function stopStopWordWatcher() {
    if (activeStopWordHandle) {
      activeStopWordHandle.cancel();
      activeStopWordHandle = null;
    }
  }

  function interrupt(reason = "user") {
    currentQuestionId = `cancelled-${++questionCounter}`;
    if (activeRecHandle) {
      activeRecHandle.cancel();
      activeRecHandle = null;
    }
    stopStopWordWatcher();
    if (activeAbortController) {
      try {
        activeAbortController.abort();
      } catch (_) {}
      activeAbortController = null;
    }
    clearAudioQueue();
    if (state !== "idle") {
      setState("idle", reason === "hazard" ? "Interrupted by hazard alert." : msg("stopped"));
      if (reason !== "hazard" && reason !== "new_question" && window.EchoSpeech) {
        window.EchoSpeech.playStoppedCue();
      }
    }
  }

  function maybeStartStopWordWatcher(qid, lang) {
    // Some mobile browsers block simultaneous SpeechRecognition + SpeechSynthesis.
    // Attempt gracefully only when supported and ignore errors so speech never fails.
    if (!window.EchoSpeech || !window.EchoSpeech.isSpeechRecognitionSupported()) return;
    stopStopWordWatcher();
    try {
      activeStopWordHandle = window.EchoSpeech.startQuestionRecognition({
        lang,
        silenceMs: 900,
        initialWaitMs: 12000,
        onInterim: (txt) => {
          if (state === "speaking" && qid === currentQuestionId && window.EchoSpeech.isStopPhrase(txt)) {
            interrupt("voice_stop");
          }
        },
        onComplete: (txt) => {
          activeStopWordHandle = null;
          if (state === "speaking" && qid === currentQuestionId && window.EchoSpeech.isStopPhrase(txt)) {
            interrupt("voice_stop");
          }
        },
        onError: () => {
          activeStopWordHandle = null;
        },
      });
    } catch (_) {
      activeStopWordHandle = null;
    }
  }

  function speakAssistantReply(qid, data) {
    if (qid !== currentQuestionId) return;

    const text = data.answer_text || data.message || msg("networkBusy");
    const lang = data.language || getAssistLanguage();
    const displayText = data.needs_retake ? `${msg("retakePrefix")}${text}` : text;

    if (answerEl) {
      answerEl.textContent = displayText;
    }
    setState("speaking", data.needs_retake ? "Hold steadier / closer and Ask again." : "Speaking answer... Tap anywhere or press Stop to interrupt.");

    const finishSpeaking = () => {
      stopStopWordWatcher();
      if (qid === currentQuestionId && state === "speaking") {
        setState("idle", data.needs_retake ? "Tap Ask Echo to retake photo." : "Ready.");
      }
    };

    if (data.audio_base64 && data.audio_mime) {
      clearAudioQueue();
      const src = `data:${data.audio_mime};base64,${data.audio_base64}`;
      activeAudioEl = new Audio(src);
      activeAudioEl.onended = finishSpeaking;
      activeAudioEl.onerror = () => {
        activeAudioEl = null;
        if (qid !== currentQuestionId) return;
        window.EchoSpeech.speakText(text, lang, {
          onEnd: finishSpeaking,
          onMissingHindiVoice: () => {
            if (statusEl) statusEl.textContent = msg("missingHindiVoice");
          },
        });
      };
      maybeStartStopWordWatcher(qid, lang);
      activeAudioEl.play().catch(() => {
        if (qid !== currentQuestionId) return;
        window.EchoSpeech.speakText(text, lang, {
          onEnd: finishSpeaking,
          onMissingHindiVoice: () => {
            if (statusEl) statusEl.textContent = msg("missingHindiVoice");
          },
        });
      });
      return;
    }

    if (window.EchoSpeech) {
      maybeStartStopWordWatcher(qid, lang);
      window.EchoSpeech.speakText(text, lang, {
        onEnd: finishSpeaking,
        onMissingHindiVoice: () => {
          if (statusEl) statusEl.textContent = msg("missingHindiVoice");
        },
      });
    } else {
      finishSpeaking();
    }
  }

  async function submitQuestion(questionText) {
    const cleanQ = (questionText || "").trim();
    if (!cleanQ) {
      setState("idle", msg("noSpeech"));
      if (window.EchoSpeech) window.EchoSpeech.speakText(msg("noSpeech"), getAssistLanguage());
      return;
    }

    if (window.EchoSpeech && window.EchoSpeech.isStopPhrase(cleanQ)) {
      interrupt("voice_stop");
      return;
    }

    const qid = `q-${++questionCounter}`;
    currentQuestionId = qid;
    const lang = getAssistLanguage();

    if (window.EchoApp && typeof window.EchoApp.stopCurrentAudio === "function") {
      window.EchoApp.stopCurrentAudio();
    }
    clearAudioQueue();
    setState("capturing", msg("capturing"));
    if (window.EchoSpeech) window.EchoSpeech.playCheckingCue();

    let still;
    try {
      still = await window.EchoCapture.captureHighResStill(video, { maxSide: 1280, quality: 0.8 });
    } catch (err) {
      if (qid !== currentQuestionId) return;
      const errMsg = msg("startCameraFirst");
      setState("idle", errMsg);
      if (window.EchoSpeech) window.EchoSpeech.speakText(errMsg, lang);
      return;
    }

    if (qid !== currentQuestionId) return;
    setState("thinking", msg("thinking"));

    const detections =
      window.EchoApp && typeof window.EchoApp.getLatestDetections === "function"
        ? window.EchoApp.getLatestDetections()
        : [];

    const form = new FormData();
    form.append("image", still.blob, "still.jpg");
    form.append("question", cleanQ);
    form.append("language", lang);
    form.append("question_id", qid);
    if (detections && detections.length) {
      form.append(
        "detections",
        JSON.stringify(
          detections.map((d) => ({
            label: d.label,
            direction: d.position || d.direction,
            distance: d.distance,
          }))
        )
      );
    }

    activeAbortController = new AbortController();
    try {
      const response = await fetch("/api/assist", {
        method: "POST",
        body: form,
        signal: activeAbortController.signal,
      });

      if (qid !== currentQuestionId) return;

      let data = {};
      try {
        data = await response.json();
      } catch (_) {}

      if (data.question_id && data.question_id !== currentQuestionId) {
        return;
      }

      if (!response.ok) {
        const errText = data.message || data.detail || msg("networkBusy");
        speakAssistantReply(qid, {
          question_id: qid,
          answer_text: errText,
          language: lang,
          needs_retake: false,
        });
        return;
      }

      speakAssistantReply(qid, data);
    } catch (err) {
      if (err && err.name === "AbortError") {
        return;
      }
      if (qid !== currentQuestionId) return;
      speakAssistantReply(qid, {
        question_id: qid,
        answer_text: msg("networkBusy"),
        language: lang,
        needs_retake: false,
      });
    } finally {
      if (qid === currentQuestionId) {
        activeAbortController = null;
      }
    }
  }

  function startAskFlow() {
    if (!window.EchoApp || !window.EchoApp.isCameraRunning()) {
      const text = msg("startCameraFirst");
      setState("idle", text);
      if (window.EchoSpeech) window.EchoSpeech.speakText(text, getAssistLanguage());
      return;
    }

    if (!hasConsent()) {
      pendingStartAfterConsent = true;
      openConsentModal();
      return;
    }

    // Asking a new question cancels any active request/speech.
    if (state !== "idle") {
      interrupt("new_question");
    }

    const lang = getAssistLanguage();
    if (!window.EchoSpeech || !window.EchoSpeech.isSpeechRecognitionSupported()) {
      if (questionForm) questionForm.hidden = false;
      setState("idle", msg("unsupportedSpeech"));
      if (window.EchoSpeech) window.EchoSpeech.speakText(msg("unsupportedSpeech"), lang);
      if (questionInput) questionInput.focus();
      return;
    }

    const listenQid = `listen-${++questionCounter}`;
    currentQuestionId = listenQid;
    setState("listening", msg("listening"));
    window.EchoSpeech.playListeningCue();

    activeRecHandle = window.EchoSpeech.startQuestionRecognition({
      lang,
      silenceMs: 1500,
      initialWaitMs: 7000,
      onInterim: (transcript) => {
        if (listenQid !== currentQuestionId) return;
        if (statusEl) statusEl.textContent = `Heard: "${transcript}"`;
      },
      onComplete: (transcript) => {
        activeRecHandle = null;
        if (listenQid !== currentQuestionId) return;
        submitQuestion(transcript);
      },
      onError: (code) => {
        activeRecHandle = null;
        if (listenQid !== currentQuestionId) return;
        if (code === "not-allowed" || code === "service-not-allowed") {
          if (questionForm) questionForm.hidden = false;
          setState("idle", msg("micDenied"));
          window.EchoSpeech.speakText(msg("micDenied"), lang);
        } else if (code === "unsupported") {
          if (questionForm) questionForm.hidden = false;
          setState("idle", msg("unsupportedSpeech"));
          window.EchoSpeech.speakText(msg("unsupportedSpeech"), lang);
        } else {
          setState("idle", msg("noSpeech"));
          window.EchoSpeech.speakText(msg("noSpeech"), lang);
        }
      },
    });
  }

  if (askBtn) {
    askBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      startAskFlow();
    });
  }

  if (stopBtn) {
    stopBtn.addEventListener("click", (evt) => {
      evt.stopPropagation();
      interrupt("stop_button");
    });
  }

  if (questionForm) {
    questionForm.addEventListener("submit", (evt) => {
      evt.preventDefault();
      if (!questionInput) return;
      const val = questionInput.value.trim();
      if (!val) return;
      questionInput.value = "";
      if (!hasConsent()) {
        pendingStartAfterConsent = false;
        openConsentModal();
        return;
      }
      submitQuestion(val);
    });
  }

  if (consentAcceptBtn) {
    consentAcceptBtn.addEventListener("click", () => {
      saveConsent();
      closeConsentModal();
      if (pendingStartAfterConsent) {
        pendingStartAfterConsent = false;
        startAskFlow();
      }
    });
  }

  if (consentDeclineBtn) {
    consentDeclineBtn.addEventListener("click", () => {
      pendingStartAfterConsent = false;
      closeConsentModal();
      setState("idle", "Consent is required before asking Echo.");
    });
  }

  // Tap anywhere on screen while speaking to interrupt immediately.
  document.addEventListener("pointerdown", (evt) => {
    if (state !== "speaking") return;
    if (askBtn && askBtn.contains(evt.target)) return;
    if (consentModal && !consentModal.hidden && consentModal.contains(evt.target)) return;
    interrupt("tap_anywhere");
  });

  if (window.EchoApp && typeof window.EchoApp.onUrgentHazard === "function") {
    window.EchoApp.onUrgentHazard(() => {
      if (state !== "idle") {
        interrupt("hazard");
      }
    });
  }

  window.EchoAssist = {
    getState: () => state,
    isSpeaking: () => state === "speaking",
    isActive: () => state !== "idle",
    ask: startAskFlow,
    interrupt,
  };
})();
