(() => {
  let audioCtx = null;
  let cachedVoices = [];
  let warnedMissingHindiVoice = false;

  function refreshVoices() {
    if (!("speechSynthesis" in window)) return [];
    try {
      cachedVoices = window.speechSynthesis.getVoices() || [];
    } catch (_) {
      cachedVoices = [];
    }
    return cachedVoices;
  }

  if ("speechSynthesis" in window) {
    refreshVoices();
    if (typeof window.speechSynthesis.addEventListener === "function") {
      window.speechSynthesis.addEventListener("voiceschanged", refreshVoices);
    } else {
      window.speechSynthesis.onvoiceschanged = refreshVoices;
    }
  }

  function playTone(freq, durationMs, delayMs = 0, volume = 0.08) {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return;
    try {
      if (!audioCtx) {
        audioCtx = new AudioCtx();
      }
      if (audioCtx.state === "suspended") {
        audioCtx.resume().catch(() => {});
      }
      const startAt = audioCtx.currentTime + delayMs / 1000;
      const osc = audioCtx.createOscillator();
      const gain = audioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, startAt);
      gain.gain.setValueAtTime(0.001, startAt);
      gain.gain.exponentialRampToValueAtTime(volume, startAt + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.001, startAt + durationMs / 1000);
      osc.connect(gain);
      gain.connect(audioCtx.destination);
      osc.start(startAt);
      osc.stop(startAt + durationMs / 1000 + 0.02);
    } catch (_) {}
  }

  function playListeningCue() {
    playTone(540, 80, 0, 0.08);
    playTone(720, 95, 85, 0.08);
  }

  function playCheckingCue() {
    playTone(460, 75, 0, 0.06);
  }

  function playStoppedCue() {
    playTone(340, 90, 0, 0.07);
  }

  function selectVoice(lang) {
    const voices = cachedVoices.length ? cachedVoices : refreshVoices();
    if (!voices.length) return { voice: null, voicesLoaded: false };

    const target = (lang || "en-IN").toLowerCase();
    const prefix = target.split("-")[0];
    const exact = voices.find((v) => (v.lang || "").toLowerCase() === target);
    if (exact) return { voice: exact, voicesLoaded: true };
    const partial = voices.find((v) => (v.lang || "").toLowerCase().startsWith(prefix));
    if (partial) return { voice: partial, voicesLoaded: true };
    return { voice: null, voicesLoaded: true };
  }

  function cancelSpeech() {
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
  }

  function speakText(text, lang, callbacks = {}) {
    if (!("speechSynthesis" in window) || !text) {
      if (callbacks.onEnd) callbacks.onEnd();
      return false;
    }

    try {
      cancelSpeech();
      const utter = new SpeechSynthesisUtterance(text);
      const targetLang = lang || "en-IN";
      utter.lang = targetLang;
      utter.rate = 1.02;

      const { voice, voicesLoaded } = selectVoice(targetLang);
      if (voice) {
        utter.voice = voice;
      } else if (voicesLoaded && targetLang.toLowerCase().startsWith("hi") && !warnedMissingHindiVoice) {
        warnedMissingHindiVoice = true;
        if (callbacks.onMissingHindiVoice) {
          callbacks.onMissingHindiVoice();
        }
      }

      utter.onstart = () => {
        if (callbacks.onStart) callbacks.onStart();
      };
      utter.onend = () => {
        if (callbacks.onEnd) callbacks.onEnd();
      };
      utter.onerror = (evt) => {
        if (callbacks.onError) callbacks.onError(evt);
        else if (callbacks.onEnd) callbacks.onEnd();
      };

      window.speechSynthesis.speak(utter);
      return true;
    } catch (err) {
      if (callbacks.onError) callbacks.onError(err);
      return false;
    }
  }

  function isSpeechRecognitionSupported() {
    return Boolean(window.SpeechRecognition || window.webkitSpeechRecognition);
  }

  function isStopPhrase(text) {
    const t = (text || "").toLowerCase().trim();
    if (!t) return false;
    return (
      /\bstop\b/.test(t) ||
      /\bruko\b/.test(t) ||
      /\bband\s*karo\b/.test(t) ||
      t.includes("रुको") ||
      t.includes("बंद करो")
    );
  }

  function startQuestionRecognition({
    lang = "en-IN",
    silenceMs = 1500,
    initialWaitMs = 7000,
    onInterim,
    onComplete,
    onError,
  }) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      if (onError) onError("unsupported", "Speech recognition is not supported in this browser.");
      return null;
    }

    const rec = new SpeechRec();
    rec.lang = lang;
    rec.interimResults = true;
    rec.maxAlternatives = 1;
    try {
      rec.continuous = true;
    } catch (_) {}

    let finalizedParts = [];
    let latestInterim = "";
    let finished = false;
    let silenceTimer = null;
    let initialTimer = null;

    function clearTimers() {
      if (silenceTimer) {
        clearTimeout(silenceTimer);
        silenceTimer = null;
      }
      if (initialTimer) {
        clearTimeout(initialTimer);
        initialTimer = null;
      }
    }

    function currentTranscript() {
      const combined = `${finalizedParts.join(" ")} ${latestInterim}`.replace(/\s+/g, " ").trim();
      return combined;
    }

    function stopSoon() {
      try {
        rec.stop();
      } catch (_) {}
    }

    initialTimer = setTimeout(() => {
      if (!currentTranscript() && !finished) {
        stopSoon();
      }
    }, initialWaitMs);

    rec.onresult = (evt) => {
      if (initialTimer) {
        clearTimeout(initialTimer);
        initialTimer = null;
      }
      let finals = [];
      let interim = "";
      for (let i = 0; i < evt.results.length; i += 1) {
        const res = evt.results[i];
        const txt = (res[0] && res[0].transcript) || "";
        if (res.isFinal) {
          finals.push(txt.trim());
        } else {
          interim += ` ${txt}`;
        }
      }
      finalizedParts = finals.filter(Boolean);
      latestInterim = interim.trim();

      const liveText = currentTranscript();
      if (onInterim && liveText) {
        onInterim(liveText);
      }

      if (silenceTimer) clearTimeout(silenceTimer);
      silenceTimer = setTimeout(() => {
        stopSoon();
      }, silenceMs);
    };

    rec.onerror = (evt) => {
      if (finished) return;
      finished = true;
      clearTimers();
      const code = evt.error || "speech-error";
      const transcript = currentTranscript();
      if (transcript && code === "no-speech") {
        if (onComplete) onComplete(transcript);
        return;
      }
      if (onError) onError(code, `Speech error: ${code}`);
    };

    rec.onend = () => {
      if (finished) return;
      finished = true;
      clearTimers();
      const transcript = currentTranscript();
      if (onComplete) onComplete(transcript);
    };

    try {
      rec.start();
    } catch (err) {
      finished = true;
      clearTimers();
      if (onError) onError("start-failed", err.message || "Could not start microphone.");
      return null;
    }

    return {
      cancel() {
        if (finished) return;
        finished = true;
        clearTimers();
        try {
          rec.abort();
        } catch (_) {
          try {
            rec.stop();
          } catch (_) {}
        }
      },
      stop() {
        clearTimers();
        stopSoon();
      },
    };
  }

  window.EchoSpeech = {
    playListeningCue,
    playCheckingCue,
    playStoppedCue,
    speakText,
    cancelSpeech,
    isSpeechRecognitionSupported,
    isStopPhrase,
    startQuestionRecognition,
  };
})();
