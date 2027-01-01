import Link from "next/link";

export const metadata = { title: "Page not found" };

export default function NotFound() {
  return (
    <main style={{ minHeight: "100dvh", display: "grid", placeContent: "center start", gap: 16, paddingInline: "max(24px, 8vw)" }}>
      <h1 style={{ margin: 0, fontWeight: 500, letterSpacing: "-0.03em" }}>This page does not exist</h1>
      <p style={{ margin: 0 }}>The link may be old, or the document may have been deleted.</p>
      <p style={{ margin: 0 }}><Link className="btn btn--primary" href="/documents">Go to your documents</Link></p>
    </main>
  );
}
