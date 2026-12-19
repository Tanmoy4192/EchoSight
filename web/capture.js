(() => {
  const DEFAULT_MAX_SIDE = 1280;
  const DEFAULT_QUALITY = 0.8;
  const TARGET_SOFT_BYTES = 320 * 1024;
  const HARD_MAX_BYTES = 2 * 1024 * 1024;

  const offscreenCanvas = document.createElement("canvas");
  const offscreenCtx = offscreenCanvas.getContext("2d");

  function canvasToJpegBlob(canvas, quality) {
    return new Promise((resolve, reject) => {
      canvas.toBlob(
        (blob) => {
          if (!blob) {
            reject(new Error("Failed to encode JPEG still."));
            return;
          }
          resolve(blob);
        },
        "image/jpeg",
        quality
      );
    });
  }

  async function captureHighResStill(videoEl, options = {}) {
    if (!videoEl || videoEl.readyState < 2 || !videoEl.videoWidth || !videoEl.videoHeight) {
      throw new Error("Camera frame is not ready yet.");
    }
    if (!offscreenCtx) {
      throw new Error("Canvas 2D context is unavailable.");
    }

    const maxSide = options.maxSide || DEFAULT_MAX_SIDE;
    const quality = options.quality || DEFAULT_QUALITY;
    const srcW = videoEl.videoWidth;
    const srcH = videoEl.videoHeight;
    const scale = Math.min(1, maxSide / Math.max(srcW, srcH));
    const dstW = Math.max(1, Math.round(srcW * scale));
    const dstH = Math.max(1, Math.round(srcH * scale));

    offscreenCanvas.width = dstW;
    offscreenCanvas.height = dstH;
    offscreenCtx.drawImage(videoEl, 0, 0, dstW, dstH);

    let blob = await canvasToJpegBlob(offscreenCanvas, quality);
    if (blob.size > TARGET_SOFT_BYTES) {
      blob = await canvasToJpegBlob(offscreenCanvas, 0.65);
    }
    if (blob.size > HARD_MAX_BYTES) {
      const smallScale = Math.min(1, 960 / Math.max(dstW, dstH));
      offscreenCanvas.width = Math.max(1, Math.round(dstW * smallScale));
      offscreenCanvas.height = Math.max(1, Math.round(dstH * smallScale));
      offscreenCtx.drawImage(videoEl, 0, 0, offscreenCanvas.width, offscreenCanvas.height);
      blob = await canvasToJpegBlob(offscreenCanvas, 0.6);
    }

    return {
      blob,
      width: offscreenCanvas.width,
      height: offscreenCanvas.height,
      bytes: blob.size,
    };
  }

  window.EchoCapture = {
    captureHighResStill,
  };
})();
