import { useCallback, useEffect, useRef, useState } from "react";
import { FlushablePlaybackQueue } from "./audio/playbackQueue";

type SessionState = "IDLE" | "LISTENING" | "THINKING" | "SPEAKING" | "PAUSED" | "ENDED";

interface CaptionEntry {
  id: string;
  speaker: "agent" | "interviewee" | "system";
  text: string;
  language?: string;
  confidence?: number | null;
}

interface TimingReadout {
  generation_id: number;
  end_of_speech_ms: number;
  asr_ms: number;
  llm_first_token_ms: number;
  tts_first_chunk_ms: number;
  total_ms: number;
}

export function App() {
  const [backendStatus, setBackendStatus] = useState<string>("checking");
  const [tenantId, setTenantId] = useState<string>("");
  const [pseudonym, setPseudonym] = useState<string>("ap_clerk_01");
  const [roleLabel, setRoleLabel] = useState<string>("Accounts Payable Specialist");
  const [processName, setProcessName] = useState<string>("accounts_payable");
  const [language, setLanguage] = useState<string>("en");

  const [interviewId, setInterviewId] = useState<string>("");
  const [consentNotice, setConsentNotice] = useState<string>("");
  const [consentVersion, setConsentVersion] = useState<string>("");
  const [consentAccepted, setConsentAccepted] = useState<boolean>(false);

  const [sessionState, setSessionState] = useState<SessionState>("IDLE");
  const [generationId, setGenerationId] = useState<number>(0);
  const [captions, setCaptions] = useState<CaptionEntry[]>([]);
  const [typedInput, setTypedInput] = useState<string>("");
  const [timing, setTiming] = useState<TimingReadout | null>(null);
  const [micActive, setMicActive] = useState<boolean>(false);
  const [providerInfo, setProviderInfo] = useState<string>("");
  const [ttsChunksReceived, setTtsChunksReceived] = useState<number>(0);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const playbackRef = useRef<FlushablePlaybackQueue | null>(null);
  const ttsMetaRef = useRef<{ generationId: number; sampleRate: number }>({
    generationId: 0,
    sampleRate: 24000,
  });
  const captureCtxRef = useRef<AudioContext | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);

  const baseHttpUrl = import.meta.env.VITE_API_BASE_URL || "";

  useEffect(() => {
    playbackRef.current = new FlushablePlaybackQueue();
    void fetch(`${baseHttpUrl}/health`)
      .then((res) => (res.ok ? res.json() : Promise.reject(new Error(`HTTP ${res.status}`))))
      .then((data: { status: string }) => setBackendStatus(data.status))
      .catch(() => setBackendStatus("unreachable"));

    return () => {
      wsRef.current?.close();
      void playbackRef.current?.dispose();
    };
  }, [baseHttpUrl]);

  const stopMic = useCallback(async () => {
    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        track.stop();
      }
      mediaStreamRef.current = null;
    }
    if (captureCtxRef.current) {
      await captureCtxRef.current.close();
      captureCtxRef.current = null;
    }
    setMicActive(false);
  }, []);

  const handleCreateInterview = async () => {
    setErrorMsg(null);
    try {
      let activeTenantId = tenantId;
      if (!activeTenantId) {
        const tenantRes = await fetch(`${baseHttpUrl}/api/v1/tenants`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ slug: "demo-ap", name: "Demo Accounts Payable Co" }),
        });
        if (!tenantRes.ok) {
          throw new Error(`Failed creating tenant (${tenantRes.status})`);
        }
        const tenantData = (await tenantRes.json()) as { id: string };
        activeTenantId = tenantData.id;
        setTenantId(activeTenantId);
      }

      const res = await fetch(`${baseHttpUrl}/api/v1/interviews`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-Id": activeTenantId,
        },
        body: JSON.stringify({
          pseudonym,
          role_label: roleLabel,
          process_name: processName,
          language,
        }),
      });
      if (!res.ok) {
        throw new Error(`Failed creating interview (${res.status})`);
      }
      const data = (await res.json()) as {
        interview_id: string;
        consent_notice: string;
        consent_version: string;
      };
      setInterviewId(data.interview_id);
      setConsentNotice(data.consent_notice);
      setConsentVersion(data.consent_version);
      setConsentAccepted(false);
      setCaptions([]);
      setTiming(null);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed to initialize interview");
    }
  };

  const connectWebSocket = useCallback(
    (activeTenantId: string, activeInterviewId: string) => {
      const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
      const wsBase = baseHttpUrl
        ? baseHttpUrl.replace(/^http/, "ws")
        : `${wsProtocol}//${window.location.host}`;
      const ws = new WebSocket(
        `${wsBase}/ws/interview?tenant_id=${encodeURIComponent(activeTenantId)}&interview_id=${encodeURIComponent(activeInterviewId)}`,
      );
      ws.binaryType = "arraybuffer";

      ws.onmessage = (event) => {
        if (event.data instanceof ArrayBuffer) {
          const meta = ttsMetaRef.current;
          setTtsChunksReceived((n) => n + 1);
          playbackRef.current?.enqueuePcm16(event.data, meta.sampleRate, meta.generationId);
          return;
        }
        const msg = JSON.parse(String(event.data)) as Record<string, unknown>;
        const msgType = String(msg.type || "");
        if (msgType === "session_ready" || msgType === "state_change") {
          setSessionState(msg.state as SessionState);
          setGenerationId(Number(msg.generation_id || 0));
          if (msgType === "session_ready") {
            const llm = String(msg.llm_provider || "");
            const asr = String(msg.asr_provider || "");
            const tts = String(msg.tts_provider || "");
            setProviderInfo(`LLM: ${llm} | ASR: ${asr} | TTS: ${tts}`);
          }
        } else if (msgType === "user_caption") {
          setCaptions((prev) => [
            ...prev,
            {
              id: `u-${Date.now()}-${prev.length}`,
              speaker: "interviewee",
              text: String(msg.text || ""),
              language: String(msg.language || ""),
              confidence: typeof msg.asr_confidence === "number" ? msg.asr_confidence : null,
            },
          ]);
        } else if (msgType === "agent_caption") {
          setCaptions((prev) => [
            ...prev,
            {
              id: `a-${Date.now()}-${prev.length}`,
              speaker: "agent",
              text: String(msg.text || ""),
              language: String(msg.language || ""),
            },
          ]);
        } else if (msgType === "backchannel") {
          setCaptions((prev) => [
            ...prev,
            {
              id: `b-${Date.now()}-${prev.length}`,
              speaker: "agent",
              text: String(msg.text || "Still listening..."),
              language: String(msg.language || ""),
            },
          ]);
        } else if (msgType === "tts_start") {
          const gen = Number(msg.generation_id || 0);
          const sr = Number(msg.sample_rate || 24000);
          if (gen >= ttsMetaRef.current.generationId) {
            ttsMetaRef.current = { generationId: gen, sampleRate: sr };
          }
          playbackRef.current?.startGeneration(gen);
        } else if (msgType === "flush_audio") {
          const minNextGen = Number(msg.generation_id || 0) + 1;
          if (minNextGen > ttsMetaRef.current.generationId) {
            ttsMetaRef.current = { ...ttsMetaRef.current, generationId: minNextGen };
          }
          playbackRef.current?.flush(minNextGen);
        } else if (msgType === "timing") {
          setTiming({
            generation_id: Number(msg.generation_id || 0),
            end_of_speech_ms: Number(msg.end_of_speech_ms || 0),
            asr_ms: Number(msg.asr_ms || 0),
            llm_first_token_ms: Number(msg.llm_first_token_ms || 0),
            tts_first_chunk_ms: Number(msg.tts_first_chunk_ms || 0),
            total_ms: Number(msg.total_ms || 0),
          });
        } else if (msgType === "error") {
          setErrorMsg(`${String(msg.code)}: ${String(msg.message)}`);
        }
      };

      ws.onclose = () => {
        void stopMic();
      };

      wsRef.current = ws;
    },
    [baseHttpUrl, stopMic],
  );

  const handleAcceptConsent = async () => {
    setErrorMsg(null);
    playbackRef.current?.unlock();
    try {
      const res = await fetch(`${baseHttpUrl}/api/v1/interviews/${interviewId}/consent`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "X-Tenant-Id": tenantId,
        },
        body: JSON.stringify({
          accepted: true,
          retention_days: 90,
          allow_audio_storage: false,
        }),
      });
      if (!res.ok) {
        throw new Error(`Failed recording consent (${res.status})`);
      }
      setConsentAccepted(true);
      connectWebSocket(tenantId, interviewId);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Failed recording consent");
    }
  };

  const sendControl = (type: string, extra?: Record<string, unknown>) => {
    playbackRef.current?.unlock();
    if (!wsRef.current || wsRef.current.readyState !== WebSocket.OPEN) {
      return;
    }
    wsRef.current.send(JSON.stringify({ type, ...extra }));
  };

  const startMic = async () => {
    setErrorMsg(null);
    playbackRef.current?.unlock();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          channelCount: 1,
        },
      });
      const ctx = new AudioContext();
      await ctx.audioWorklet.addModule("/pcm-capture-processor.js");
      const source = ctx.createMediaStreamSource(stream);
      const worklet = new AudioWorkletNode(ctx, "pcm-capture-processor", {
        processorOptions: { targetSampleRate: 16000 },
      });
      worklet.port.onmessage = (event: MessageEvent<ArrayBuffer>) => {
        if (wsRef.current && wsRef.current.readyState === WebSocket.OPEN) {
          wsRef.current.send(event.data);
        }
      };
      source.connect(worklet);
      mediaStreamRef.current = stream;
      captureCtxRef.current = ctx;
      setMicActive(true);
    } catch (err) {
      setErrorMsg(err instanceof Error ? err.message : "Microphone capture failed");
    }
  };

  const handleSendTyped = () => {
    const trimmed = typedInput.trim();
    if (!trimmed) {
      return;
    }
    sendControl("text_input", { text: trimmed, language });
    setTypedInput("");
  };

  return (
    <main
      style={{
        fontFamily: "system-ui, -apple-system, sans-serif",
        maxWidth: "780px",
        margin: "2.5rem auto",
        padding: "0 1.25rem",
        lineHeight: 1.5,
      }}
    >
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
        <div>
          <h1 style={{ margin: 0 }}>Gnosis Interview</h1>
          <p style={{ margin: "0.25rem 0", color: "#52525b" }}>
            Backend: <strong>{backendStatus}</strong> | State: <strong>{sessionState}</strong> (gen{" "}
            {generationId})
            {providerInfo ? ` | ${providerInfo}` : ""}
            {ttsChunksReceived > 0 ? ` | Audio chunks: ${ttsChunksReceived}` : ""}
          </p>
        </div>
      </header>

      {errorMsg && (
        <div
          role="alert"
          style={{
            marginTop: "1rem",
            padding: "0.75rem 1rem",
            background: "#fef2f2",
            border: "1px solid #fecaca",
            borderRadius: "8px",
            color: "#991b1b",
          }}
        >
          {errorMsg}
        </div>
      )}

      {!interviewId && (
        <section
          style={{
            marginTop: "1.5rem",
            border: "1px solid #e4e4e7",
            borderRadius: "10px",
            padding: "1.25rem",
          }}
        >
          <h2 style={{ marginTop: 0 }}>1. Setup Session</h2>
          <div style={{ display: "grid", gap: "0.75rem" }}>
            <label>
              Pseudonym:{" "}
              <input value={pseudonym} onChange={(e) => setPseudonym(e.target.value)} />
            </label>
            <label>
              Role:{" "}
              <input value={roleLabel} onChange={(e) => setRoleLabel(e.target.value)} />
            </label>
            <label>
              Process:{" "}
              <input value={processName} onChange={(e) => setProcessName(e.target.value)} />
            </label>
            <label>
              Preferred Language:{" "}
              <select value={language} onChange={(e) => setLanguage(e.target.value)}>
                <option value="en">English</option>
                <option value="hi">Hindi</option>
                <option value="hinglish">Hinglish</option>
              </select>
            </label>
            <div>
              <button type="button" onClick={() => void handleCreateInterview()}>
                Create Interview &amp; View Consent Notice
              </button>
            </div>
          </div>
        </section>
      )}

      {interviewId && !consentAccepted && (
        <section
          style={{
            marginTop: "1.5rem",
            border: "1px solid #e4e4e7",
            borderRadius: "10px",
            padding: "1.25rem",
          }}
        >
          <h2 style={{ marginTop: 0 }}>2. Consent Notice ({consentVersion})</h2>
          <p>{consentNotice}</p>
          <button type="button" onClick={() => void handleAcceptConsent()}>
            I Understand &amp; Consent — Enter Interview
          </button>
        </section>
      )}

      {consentAccepted && (
        <section
          style={{
            marginTop: "1.5rem",
            border: "1px solid #e4e4e7",
            borderRadius: "10px",
            padding: "1.25rem",
          }}
        >
          <div style={{ display: "flex", gap: "0.5rem", flexWrap: "wrap", marginBottom: "1rem" }}>
            <button type="button" onClick={() => sendControl("start")}>
              Start First Question
            </button>
            {!micActive ? (
              <button type="button" onClick={() => void startMic()}>
                Enable Microphone
              </button>
            ) : (
              <>
                <button type="button" onClick={() => sendControl("end_of_speech")}>
                  Send Voice Utterance
                </button>
                <button type="button" onClick={() => void stopMic()}>
                  Mute Mic
                </button>
              </>
            )}
            {sessionState === "PAUSED" ? (
              <button type="button" onClick={() => sendControl("resume")}>
                Resume
              </button>
            ) : (
              <button type="button" onClick={() => sendControl("pause")}>
                Pause
              </button>
            )}
            <button type="button" onClick={() => sendControl("skip")}>
              Skip Question
            </button>
            <button type="button" onClick={() => sendControl("stop")}>
              Stop Interview
            </button>
          </div>

          <div
            style={{
              minHeight: "220px",
              maxHeight: "360px",
              overflowY: "auto",
              border: "1px solid #f4f4f5",
              borderRadius: "8px",
              padding: "0.75rem",
              background: "#fafafa",
            }}
          >
            {captions.length === 0 && (
              <p style={{ color: "#71717a" }}>Click &quot;Start First Question&quot; to begin.</p>
            )}
            {captions.map((c) => (
              <div key={c.id} style={{ marginBottom: "0.65rem" }}>
                <strong>{c.speaker === "agent" ? "Gnosis" : "You"}:</strong> {c.text}
                {typeof c.confidence === "number" && (
                  <span style={{ color: "#71717a", fontSize: "0.85rem" }}>
                    {" "}
                    (ASR conf: {c.confidence.toFixed(2)})
                  </span>
                )}
              </div>
            ))}
          </div>

          <div style={{ display: "flex", gap: "0.5rem", marginTop: "0.85rem" }}>
            <input
              type="text"
              placeholder="Typed-input fallback (English / Hindi / Hinglish)..."
              value={typedInput}
              onChange={(e) => setTypedInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  handleSendTyped();
                }
              }}
              style={{ flex: 1, padding: "0.45rem 0.6rem" }}
            />
            <button type="button" onClick={handleSendTyped}>
              Send Text
            </button>
          </div>

          {timing && (
            <div style={{ marginTop: "1rem", fontSize: "0.85rem", color: "#52525b" }}>
              <strong>Last Turn Timings (gen {timing.generation_id}):</strong> end-of-speech{" "}
              {timing.end_of_speech_ms} ms | ASR {timing.asr_ms} ms | LLM first token{" "}
              {timing.llm_first_token_ms} ms | TTS first chunk {timing.tts_first_chunk_ms} ms |{" "}
              total {timing.total_ms} ms
            </div>
          )}
        </section>
      )}
    </main>
  );
}
