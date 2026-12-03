import { useEffect, useState } from "react";
import { getLlmUsage, type LlmUsage } from "../lib/api";

/**
 * Remaining Groq allowance, as reported in the rate-limit headers of the
 * backend's latest Groq call (no extra API calls). Requests are per day
 * (rolling); tokens are per minute.
 *
 * Refetches on mount and whenever `busy` goes back to false (a question
 * finished).
 */
export function LlmUsageBadge({ busy }: { busy: boolean }) {
  const [usage, setUsage] = useState<LlmUsage | null>(null);
  const [skew, setSkew] = useState(0); // server clock - browser clock, seconds
  const [now, setNow] = useState(() => Date.now() / 1000);

  useEffect(() => {
    if (busy) return;
    let cancelled = false;
    getLlmUsage()
      .then((data) => {
        if (cancelled) return;
        const browserNow = Date.now() / 1000;
        setUsage(data);
        setSkew(data.server_time - browserNow);
        setNow(browserNow);
      })
      .catch(() => {
        if (!cancelled) setUsage(null);
      });
    return () => {
      cancelled = true;
    };
  }, [busy]);

  // Keep the "resets in" countdown current.
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now() / 1000), 60_000);
    return () => window.clearInterval(id);
  }, []);

  if (!usage || usage.provider !== "groq") return null;

  const limits = usage.limits;
  const base =
    "font-[family-name:var(--font-mono)] text-[8px] uppercase tracking-[0.1em]";

  if (!limits || limits.requests_remaining == null || limits.requests_per_day == null) {
    return (
      <p className={`${base} text-[var(--muted)]`} title="Groq reports its limits with each answer.">
        AI allowance: shown after the next answer
      </p>
    );
  }

  const serverNow = now + skew;
  const resetIn = limits.requests_reset_at
    ? Math.max(0, limits.requests_reset_at - serverNow)
    : null;
  // Past the reset time the stored number is stale: the allowance has refilled.
  const remaining =
    resetIn === 0 ? limits.requests_per_day : limits.requests_remaining;
  const share = remaining / limits.requests_per_day;
  const tone =
    share < 0.1
      ? "text-red-500"
      : share < 0.25
        ? "text-amber-500"
        : "text-[var(--muted)]";

  const title = [
    `Model: ${limits.model}`,
    `Requests: ${remaining.toLocaleString()} of ${limits.requests_per_day.toLocaleString()} left (rolling 24 h)`,
    limits.tokens_per_minute != null
      ? `Tokens: ${limits.tokens_per_minute.toLocaleString()} per minute`
      : null,
    `As of ${new Date((limits.observed_at - skew) * 1000).toLocaleTimeString()}`,
    "A GitHub question uses 2 requests, other questions 1.",
  ]
    .filter(Boolean)
    .join("\n");

  return (
    <p className={`${base} ${tone}`} title={title}>
      AI allowance: {remaining.toLocaleString()} / {limits.requests_per_day.toLocaleString()} requests
      {resetIn != null && resetIn > 0 && ` · resets in ${formatDuration(resetIn)}`}
    </p>
  );
}

function formatDuration(seconds: number): string {
  if (seconds < 60) return "<1 min";
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  return hours > 0 ? `${hours} h ${minutes} min` : `${minutes} min`;
}
