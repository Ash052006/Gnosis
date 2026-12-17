import { useCallback, useEffect, useState } from "react";

interface HealthPayload {
  status: string;
  service: string;
}

export function App() {
  const [health, setHealth] = useState<HealthPayload | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(true);

  const fetchHealth = useCallback(async () => {
    setLoading(true);
    setError(null);
    const baseUrl = import.meta.env.VITE_API_BASE_URL || "";
    try {
      const response = await fetch(`${baseUrl}/health`);
      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }
      const data = (await response.json()) as HealthPayload;
      setHealth(data);
    } catch (err) {
      setHealth(null);
      setError(err instanceof Error ? err.message : "Failed to reach backend");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchHealth();
  }, [fetchHealth]);

  return (
    <main
      style={{
        fontFamily: "system-ui, -apple-system, sans-serif",
        maxWidth: "640px",
        margin: "4rem auto",
        padding: "0 1.5rem",
        lineHeight: 1.5,
      }}
    >
      <h1>Gnosis</h1>
      <p>Voice-led process discovery and evidence-backed context graph platform.</p>

      <section
        style={{
          border: "1px solid #d4d4d8",
          borderRadius: "8px",
          padding: "1rem 1.25rem",
          marginTop: "1.5rem",
        }}
      >
        <h2 style={{ marginTop: 0, fontSize: "1.05rem" }}>Backend Health Check</h2>
        {loading && <p>Checking /health…</p>}
        {!loading && health && (
          <p>
            Status: <strong>{health.status}</strong> (service: <code>{health.service}</code>)
          </p>
        )}
        {!loading && error && (
          <p style={{ color: "#b91c1c" }}>
            Error reaching <code>/health</code>: {error}
          </p>
        )}
        <button
          type="button"
          onClick={() => void fetchHealth()}
          style={{
            padding: "0.45rem 0.9rem",
            borderRadius: "6px",
            border: "1px solid #a1a1aa",
            cursor: "pointer",
          }}
        >
          Refresh
        </button>
      </section>
    </main>
  );
}
