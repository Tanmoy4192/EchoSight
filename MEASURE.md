# Measuring EchoSight Baseline & Assistant Performance

Use this guide to record real `/metrics` numbers from your Render free-tier deployment (512 MB RAM, 0.1 CPU) before and during assistant calls.

## 1. Pre-warming Alert Audio Cache (Zero Cold-Restart API Calls)

Because Render's free tier uses an ephemeral filesystem, audio files generated at runtime vanish on restart. The simplest free-tier fix is to pre-warm common phrases locally once and force-commit them into git (no secrets are committed—only `.wav` files and `manifest.json`):

```powershell
# Generate cached phrases for English and Hindi (about 100 phrases total)
python -m audio.sarvam_tts --prewarm en-IN hi-IN

# Force-add cached audio past .gitignore and commit
git add -f audio/cache/en-IN audio/cache/hi-IN
git commit -m "Add prewarmed en-IN and hi-IN alert audio cache"
```

After deploying or restarting on Render:
1. Check startup logs for: `SarvamTTS startup cache: <N> cached phrase files found in audio/cache.`
2. Open `https://<your-app>.onrender.com/api/metrics` and confirm `tts.cached_phrases > 0`.
3. Stream camera frames for 30 seconds and confirm `tts.cache_hits` increases while `tts.api_calls` stays `0` for common alerts.

## 2. Recording Baseline vs. Assistant Metrics

### Baseline (Hazard Pipeline Only)
1. Open the app on your phone over HTTPS (`https://<your-app>.onrender.com`), select **English (en-IN)**, and tap **Start Camera**.
2. Point the camera at 2–3 objects for 30–60 seconds.
3. Open `https://<your-app>.onrender.com/api/metrics` (or `/metrics`) and record:
   - `fps`
   - `avg_latency_ms.decode_ms`
   - `avg_latency_ms.inference_ms`
   - `avg_latency_ms.tracking_ms`
   - `avg_latency_ms.logic_ms`
   - `avg_latency_ms.tts_ms`
   - `avg_latency_ms.total_ms`
   - `frames_processed` and `frames_dropped`

### During Assistant Calls
1. While the hazard camera stream is running, tap **Ask Echo** and ask a question.
2. Check `/api/metrics` under `assist`:
   - `calls_today`, `quota_remaining_global`
   - `provider_used` and `provider_failures`
   - `avg_latency_ms` (`upload_ms`, `provider_ms`, `tts_ms`, `total_ms`)
   - `fps_during_assist` (rolling FPS captured while assistant calls are active)
3. Record client-side **question-to-first-spoken-word** time using a stopwatch or browser DevTools on both Wi-Fi and mobile data.

## 3. Template Table for README

| Metric | Baseline (Hazard Only) | During Assistant Call | Notes |
| --- | --- | --- | --- |
| Rolling FPS | _measure_ | _measure_ | Render 0.1 CPU |
| Hazard `total_ms` | _measure_ | _measure_ | From `/api/metrics` |
| Assistant `total_ms` | — | _measure_ | Server `upload + provider + tts` |
| Question to first spoken word | — | _measure_ | End-to-end on phone (Wi-Fi / 4G) |
| Startup cached phrases | _measure_ | _measure_ | Verify `api_calls == 0` after restart |
