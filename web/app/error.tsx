"use client";

export default function ErrorPage({ error, reset }: { error: Error & { digest?: string }; reset: () => void }) {
  return (
    <main style={{ minHeight: "100dvh", display: "grid", placeContent: "center start", gap: 16, paddingInline: "max(24px, 8vw)" }}>
      <h1 style={{ margin: 0, fontWeight: 500, letterSpacing: "-0.03em" }}>This page could not be shown</h1>
      <p style={{ margin: 0 }}>Nothing of yours was lost.{error.digest ? ` If it happens again, mention ${error.digest}.` : ""}</p>
      <p style={{ margin: 0 }}><button className="btn btn--primary" type="button" onClick={reset}>Try again</button></p>
    </main>
  );
}
