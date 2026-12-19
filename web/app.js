(() => {
  const video = document.getElementById("cameraVideo");
  const overlayCanvas = document.getElementById("overlayCanvas");
  const captureCanvas = document.getElementById("captureCanvas");
  const overlayCtx = overlayCanvas.getContext("2d");
  const captureCtx = captureCanvas.getContext("2d");

  const toggleBtn = document.getElementById("toggleCameraBtn");
  const ocrBtn = document.getElementById("ocrBtn");
  const describeBtn = document.getElementById("describeBtn");
  const voiceCmdBtn = document.getElementById("voiceCmdBtn");
  const langSelect = document.getElementById("languageSelect");
  const modeSelect = document.getElementById("modeSelect");
  const findInput = document.getElementById("findInput");
  const findBtn = document.getElementById("findBtn");
  const clearFindBtn = document.getElementById("clearFindBtn");

  const statusDot = document.getElementById("statusDot");
  const fpsBadge = document.getElementById("fpsBadge");
  const latencyBadge = document.getElementById("latencyBadge");
  const alertText = document.getElementById("alertText");

  let mediaStream = null;
  let ws = null;
  let transportMode = "ws"; // "ws" or "http" fallback when proxies block WebSockets
  let sendTimer = null;
  let running = false;
  let inflight = false;
  let activeAudio = null;
  let isSpeakingAlert = false;
  let speakingResetTimer = null;
  let lastSpokenAlert = { text: "", at: 0 };
  let latestDetections = [];
  const urgentHazardHandlers = [];

  const LANG_PREF_KEY = "echosight_language_v1";
  const MODE_PREF_KEY = "echosight_mode_v1";

  try {
    const savedLang = window.localStorage.getItem(LANG_PREF_KEY);
    if (savedLang && langSelect && [...langSelect.options].some((o) => o.value === savedLang)) {
      langSelect.value = savedLang;
    }
    const savedMode = window.localStorage.getItem(MODE_PREF_KEY);
    if (savedMode && modeSelect && [...modeSelect.options].some((o) => o.value === savedMode)) {
      modeSelect.value = savedMode;
    }
  } catch (_) {}

  const SEND_INTERVAL_MS = 160; // ~6 fps target
  const CAPTURE_WIDTH = 480;
  const CAPTURE_HEIGHT = 360;

  function markSpeakingState(speaking) {
    isSpeakingAlert = speaking;
    if (speakingResetTimer) {
      clearTimeout(speakingResetTimer);
      speakingResetTimer = null;
    }
    if (speaking) {
      speakingResetTimer = setTimeout(() => {
        isSpeakingAlert = false;
      }, 6500);
    }
  }

  function unlockAudio() {
    if ("speechSynthesis" in window) {
      try {
        const u = new SpeechSynthesisUtterance("");
        window.speechSynthesis.speak(u);
      } catch (_) {}
    }
  }

  function speakTextFallback(text, lang) {
    if (!("speechSynthesis" in window) || !text) {
      markSpeakingState(false);
      return;
    }
    try {
      window.speechSynthesis.cancel();
      const utter = new SpeechSynthesisUtterance(text);
      utter.lang = lang || "en-IN";
      utter.rate = 1.05;
      utter.onstart = () => markSpeakingState(true);
      utter.onend = () => markSpeakingState(false);
      utter.onerror = () => markSpeakingState(false);
      markSpeakingState(true);
      window.speechSynthesis.speak(utter);
    } catch (err) {
      markSpeakingState(false);
      console.warn("SpeechSynthesis error:", err);
    }
  }

  function triggerHaptics(emergency) {
    if (!("vibrate" in navigator)) return;
    try {
      navigator.vibrate(emergency ? [180, 70, 180] : [80]);
    } catch (_) {}
  }

  function stopCurrentAudio() {
    markSpeakingState(false);
    if (activeAudio) {
      try {
        activeAudio.pause();
        activeAudio.currentTime = 0;
      } catch (_) {}
      activeAudio = null;
    }
    if ("speechSynthesis" in window) {
      try {
        window.speechSynthesis.cancel();
      } catch (_) {}
    }
  }

  function playAlertAudio(alertObj, options = {}) {
    if (!alertObj || !alertObj.text) return;
    const force = Boolean(options.force);
    const isEmergency = Boolean(alertObj.emergency);
    const isPriority = isEmergency || force;
    const nowMs = Date.now();

    if (!force) {
      const dupWindowMs = isEmergency ? 3500 : 7000;
      if (alertObj.text === lastSpokenAlert.text && nowMs - lastSpokenAlert.at < dupWindowMs) {
        return;
      }
      const synthBusy = "speechSynthesis" in window && window.speechSynthesis.speaking;
      if (!isPriority && (isSpeakingAlert || synthBusy)) {
        return;
      }
    }

    lastSpokenAlert = { text: alertObj.text, at: nowMs };
    alertText.textContent = alertObj.text;
    triggerHaptics(isEmergency);

    if (alertObj.audio_base64 && alertObj.audio_mime) {
      if (activeAudio) {
        activeAudio.pause();
      }
      const src = `data:${alertObj.audio_mime};base64,${alertObj.audio_base64}`;
      activeAudio = new Audio(src);
      markSpeakingState(true);
      activeAudio.onended = () => markSpeakingState(false);
      activeAudio.onerror = () => markSpeakingState(false);
      activeAudio.play().catch(() => {
        speakTextFallback(alertObj.text, alertObj.language);
      });
    } else {
      speakTextFallback(alertObj.text, alertObj.language);
    }
  }

  function drawOverlay(detections, frameSize) {
    if (!frameSize) return;
    overlayCanvas.width = video.clientWidth || CAPTURE_WIDTH;
    overlayCanvas.height = video.clientHeight || CAPTURE_HEIGHT;
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

    const sx = overlayCanvas.width / frameSize.width;
    const sy = overlayCanvas.height / frameSize.height;

    overlayCtx.strokeStyle = "rgba(255, 255, 255, 0.18)";
    overlayCtx.lineWidth = 1;
    overlayCtx.beginPath();
    overlayCtx.moveTo(overlayCanvas.width * 0.35, 0);
    overlayCtx.lineTo(overlayCanvas.width * 0.35, overlayCanvas.height);
    overlayCtx.moveTo(overlayCanvas.width * 0.65, 0);
    overlayCtx.lineTo(overlayCanvas.width * 0.65, overlayCanvas.height);
    overlayCtx.stroke();

    for (const det of detections || []) {
      const [x1, y1, x2, y2] = det.bbox;
      const rx = x1 * sx;
      const ry = y1 * sy;
      const rw = (x2 - x1) * sx;
      const rh = (y2 - y1) * sy;

      const isUrgent = det.distance === "very close";
      overlayCtx.strokeStyle = isUrgent ? "#ff4d4f" : "#22c55e";
      overlayCtx.lineWidth = 3;
      overlayCtx.strokeRect(rx, ry, rw, rh);

      const label = `#${det.track_id || ""} ${det.label} ${det.distance_m ? det.distance_m.toFixed(1) + "m" : ""}`;
      overlayCtx.fillStyle = "rgba(11, 15, 23, 0.85)";
      overlayCtx.fillRect(rx, Math.max(0, ry - 22), Math.max(110, label.length * 7.5), 20);
      overlayCtx.fillStyle = "#ffffff";
      overlayCtx.font = "bold 12px system-ui, sans-serif";
      overlayCtx.fillText(label, rx + 4, Math.max(14, ry - 7));
    }
  }

  function handleServerMessage(msg) {
    if (msg.type === "frame_result") {
      latestDetections = Array.isArray(msg.detections) ? msg.detections : [];
      drawOverlay(msg.detections, msg.frame_size);
      if (msg.timings) {
        latencyBadge.textContent = `Latency: ${Math.round(msg.timings.total_ms)} ms`;
      }
      fpsBadge.textContent = `FPS: ${msg.fps ? msg.fps.toFixed(1) : "--"}`;
      if (msg.alert) {
        const isEmergency = Boolean(msg.alert.emergency || msg.alert.type === "emergency");
        if (isEmergency) {
          for (const cb of urgentHazardHandlers) {
            try {
              cb(msg.alert);
            } catch (_) {}
          }
          playAlertAudio(msg.alert);
        } else if (window.EchoAssist && window.EchoAssist.isActive()) {
          // Do not interrupt Ask Echo listening/thinking/speaking with routine non-emergency alerts.
          return;
        } else {
          playAlertAudio(msg.alert);
        }
      }
    } else if (msg.type === "ocr_result" || msg.type === "scene_result") {
      playAlertAudio(msg, { force: true });
    } else if (msg.type === "error") {
      alertText.textContent = msg.message;
    }
  }

  function startHttpFallback() {
    if (!running) return;
    transportMode = "http";
    statusDot.classList.add("live");
    inflight = false;
    if (sendTimer) clearInterval(sendTimer);
    sendTimer = setInterval(captureAndSendHttp, SEND_INTERVAL_MS);
    alertText.textContent = "Scanning surroundings (HTTPS mode)...";
  }

  function connectTransport() {
    transportMode = "ws";
    let opened = false;
    const proto = window.location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${window.location.host}/ws/stream`);

    ws.onopen = () => {
      opened = true;
      statusDot.classList.add("live");
      ws.send(JSON.stringify({ action: "set_language", language: langSelect.value }));
      if (modeSelect) {
        ws.send(JSON.stringify({ action: "set_mode", mode: modeSelect.value }));
      }
      if (sendTimer) clearInterval(sendTimer);
      sendTimer = setInterval(captureAndSendWs, SEND_INTERVAL_MS);
    };

    ws.onmessage = (event) => {
      inflight = false;
      handleServerMessage(JSON.parse(event.data));
    };

    ws.onerror = () => {
      if (!opened && running) {
        startHttpFallback();
      }
    };

    ws.onclose = () => {
      if (sendTimer && transportMode === "ws") {
        clearInterval(sendTimer);
        sendTimer = null;
      }
      inflight = false;
      if (!opened && running) {
        startHttpFallback();
      } else if (transportMode === "ws") {
        statusDot.classList.remove("live");
      }
    };
  }

  function captureAndSendWs() {
    if (!running || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (inflight || video.readyState < 2) return;

    captureCanvas.width = CAPTURE_WIDTH;
    captureCanvas.height = CAPTURE_HEIGHT;
    captureCtx.drawImage(video, 0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);
    const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.72);

    inflight = true;
    ws.send(
      JSON.stringify({
        action: "frame",
        image: dataUrl,
        language: langSelect.value,
        find_target: findInput.value.trim() || null,
        mode: modeSelect ? modeSelect.value : "indoor",
      })
    );
  }

  function captureAndSendHttp() {
    if (!running || transportMode !== "http") return;
    if (inflight || video.readyState < 2) return;

    captureCanvas.width = CAPTURE_WIDTH;
    captureCanvas.height = CAPTURE_HEIGHT;
    captureCtx.drawImage(video, 0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);

    inflight = true;
    captureCanvas.toBlob(
      async (blob) => {
        if (!blob || !running) {
          inflight = false;
          return;
        }
        try {
          const form = new FormData();
          form.append("file", blob, "frame.jpg");
          form.append("language", langSelect.value);
          if (modeSelect) form.append("mode", modeSelect.value);
          const target = findInput.value.trim();
          if (target) form.append("find_target", target);

          const res = await fetch("/api/frame", { method: "POST", body: form });
          if (res.ok) {
            const data = await res.json();
            handleServerMessage(data);
          }
        } catch (err) {
          console.warn("Frame upload error:", err);
        } finally {
          inflight = false;
        }
      },
      "image/jpeg",
      0.72
    );
  }

  async function postImageAction(endpoint, width, height, quality) {
    captureCanvas.width = width;
    captureCanvas.height = height;
    captureCtx.drawImage(video, 0, 0, width, height);
    captureCanvas.toBlob(
      async (blob) => {
        if (!blob) return;
        const form = new FormData();
        form.append("file", blob, "capture.jpg");
        form.append("language", langSelect.value);
        try {
          const res = await fetch(endpoint, { method: "POST", body: form });
          if (res.ok) {
            const data = await res.json();
            handleServerMessage(data);
          }
        } catch (err) {
          alertText.textContent = `Request failed: ${err.message}`;
        }
      },
      "image/jpeg",
      quality
    );
  }

  async function startCamera() {
    unlockAudio();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alertText.textContent =
        "Camera API unavailable: open via HTTPS (e.g. cloudflared/ngrok tunnel) or http://localhost:8000.";
      return;
    }
    try {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: "environment" }, width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      video.srcObject = mediaStream;
      await video.play();
      running = true;
      toggleBtn.textContent = "Stop Camera";
      toggleBtn.setAttribute("aria-pressed", "true");
      toggleBtn.classList.add("active");
      ocrBtn.disabled = false;
      describeBtn.disabled = false;
      alertText.textContent = "Scanning surroundings...";
      connectTransport();
    } catch (err) {
      alertText.textContent = `Camera error: ${err.message}`;
    }
  }

  function stopCamera() {
    running = false;
    latestDetections = [];
    if (window.EchoAssist && window.EchoAssist.isActive()) {
      window.EchoAssist.interrupt("camera_stopped");
    }
    if (sendTimer) {
      clearInterval(sendTimer);
      sendTimer = null;
    }
    if (ws) {
      ws.close();
      ws = null;
    }
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) track.stop();
      mediaStream = null;
    }
    video.srcObject = null;
    overlayCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    toggleBtn.textContent = "Start Camera";
    toggleBtn.setAttribute("aria-pressed", "false");
    toggleBtn.classList.remove("active");
    ocrBtn.disabled = true;
    describeBtn.disabled = true;
    statusDot.classList.remove("live");
    alertText.textContent = "Camera stopped.";
  }

  toggleBtn.addEventListener("click", () => {
    if (running) stopCamera();
    else startCamera();
  });

  ocrBtn.addEventListener("click", () => {
    if (!running) return;
    if (transportMode === "ws" && ws && ws.readyState === WebSocket.OPEN) {
      captureCanvas.width = video.videoWidth || 640;
      captureCanvas.height = video.videoHeight || 480;
      captureCtx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
      const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.9);
      ws.send(JSON.stringify({ action: "ocr", image: dataUrl, language: langSelect.value }));
    } else {
      postImageAction("/api/ocr", video.videoWidth || 640, video.videoHeight || 480, 0.9);
    }
  });

  describeBtn.addEventListener("click", () => {
    if (!running) return;
    if (transportMode === "ws" && ws && ws.readyState === WebSocket.OPEN) {
      captureCanvas.width = CAPTURE_WIDTH;
      captureCanvas.height = CAPTURE_HEIGHT;
      captureCtx.drawImage(video, 0, 0, CAPTURE_WIDTH, CAPTURE_HEIGHT);
      const dataUrl = captureCanvas.toDataURL("image/jpeg", 0.8);
      ws.send(JSON.stringify({ action: "describe", image: dataUrl, language: langSelect.value }));
    } else {
      postImageAction("/api/describe", CAPTURE_WIDTH, CAPTURE_HEIGHT, 0.8);
    }
  });

  langSelect.addEventListener("change", () => {
    try {
      window.localStorage.setItem(LANG_PREF_KEY, langSelect.value);
    } catch (_) {}
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "set_language", language: langSelect.value }));
    }
  });

  if (modeSelect) {
    modeSelect.addEventListener("change", () => {
      try {
        window.localStorage.setItem(MODE_PREF_KEY, modeSelect.value);
      } catch (_) {}
      if (modeSelect.value === "quiet") {
        stopCurrentAudio();
        alertText.textContent = "Walking alerts muted (Quiet mode). Ask Echo is still ready.";
      } else {
        alertText.textContent = `Alert mode: ${modeSelect.value}.`;
      }
      if (ws && ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify({ action: "set_mode", mode: modeSelect.value }));
      }
    });
  }

  findBtn.addEventListener("click", () => {
    const target = findInput.value.trim();
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "find", target }));
    }
  });

  clearFindBtn.addEventListener("click", () => {
    findInput.value = "";
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ action: "find", target: null }));
    }
  });

  if (voiceCmdBtn) {
    const SpeechRec = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SpeechRec) {
      voiceCmdBtn.disabled = true;
      voiceCmdBtn.textContent = "Voice Command (Unavailable in Browser)";
    } else {
      voiceCmdBtn.addEventListener("click", () => {
        const rec = new SpeechRec();
        rec.lang = langSelect.value || "en-IN";
        rec.interimResults = false;
        rec.maxAlternatives = 1;
        voiceCmdBtn.textContent = "Listening...";
        rec.onresult = (evt) => {
          const spoken = (evt.results[0][0].transcript || "").toLowerCase().trim();
          alertText.textContent = `Heard command: "${spoken}"`;
          if (spoken.includes("read") || spoken.includes("text") || spoken.includes("ocr")) {
            ocrBtn.click();
          } else if (spoken.includes("describe") || spoken.includes("scene") || spoken.includes("front")) {
            describeBtn.click();
          } else if (spoken.startsWith("find ")) {
            findInput.value = spoken.replace(/^find\s+/, "");
            findBtn.click();
          } else if (spoken.includes("clear")) {
            clearFindBtn.click();
          } else if (spoken.includes("hindi")) {
            langSelect.value = "hi-IN";
            langSelect.dispatchEvent(new Event("change"));
          } else if (spoken.includes("bengali") || spoken.includes("bangla")) {
            langSelect.value = "bn-IN";
            langSelect.dispatchEvent(new Event("change"));
          } else if (spoken.includes("tamil")) {
            langSelect.value = "ta-IN";
            langSelect.dispatchEvent(new Event("change"));
          } else if (spoken.includes("english")) {
            langSelect.value = "en-IN";
            langSelect.dispatchEvent(new Event("change"));
          } else if (spoken.includes("quiet") || spoken.includes("mute")) {
            if (modeSelect) {
              modeSelect.value = "quiet";
              modeSelect.dispatchEvent(new Event("change"));
            }
          } else if (spoken.includes("outdoor")) {
            if (modeSelect) {
              modeSelect.value = "outdoor";
              modeSelect.dispatchEvent(new Event("change"));
            }
          } else if (spoken.includes("indoor") || spoken.includes("resume")) {
            if (modeSelect) {
              modeSelect.value = "indoor";
              modeSelect.dispatchEvent(new Event("change"));
            }
          } else if (
            spoken.includes("ruko") ||
            spoken.includes("band karo") ||
            spoken.includes("रुको") ||
            spoken.includes("बंद करो")
          ) {
            if (window.EchoAssist && window.EchoAssist.isActive()) {
              window.EchoAssist.interrupt("voice_stop");
            }
          } else if (spoken.includes("ask echo") || spoken === "echo") {
            const askBtn = document.getElementById("askEchoBtn");
            if (askBtn) askBtn.click();
          } else if (spoken.includes("stop")) {
            if (window.EchoAssist && window.EchoAssist.isActive()) {
              window.EchoAssist.interrupt("voice_stop");
            } else if (running) {
              stopCamera();
            }
          } else if (spoken.includes("start") && !running) {
            startCamera();
          }
        };
        rec.onerror = () => {
          voiceCmdBtn.textContent = "Voice Command";
        };
        rec.onend = () => {
          voiceCmdBtn.textContent = "Voice Command";
        };
        rec.start();
      });
    }
  }

  window.EchoApp = {
    getLatestDetections: () => latestDetections.slice(),
    isCameraRunning: () => running,
    stopCurrentAudio,
    onUrgentHazard: (cb) => {
      if (typeof cb === "function") urgentHazardHandlers.push(cb);
    },
  };

  window.addEventListener("beforeunload", () => {
    if (running) stopCamera();
  });
})();
