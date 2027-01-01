import { getEngines } from "@/lib/server";

/* eslint-disable @next/next/no-html-link-for-pages -- public pages load in full, see (public)/layout.tsx */
export async function SiteHeader() {
  const engines = await getEngines();
  return (
    <header className="nav">
      <div className="wrap nav__bar">
        <a className="skip-link" href="#top">Skip to content</a>
        <a className="nav__logo" href="/">
          <span className="mark" data-mark="dots" aria-hidden="true" />
          Foliotext
        </a>
        <nav className="nav__links" aria-label="Main">
          <div className="nav__item">
            <a className="nav__link" href="/engines">
              Engines{" "}
              <svg className="chev" viewBox="0 0 12 12" aria-hidden="true">
                <path d="M3 4.5l3 3 3-3" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
            </a>
            <div className="nav__menu">
              <div className="wrap grid">
                <div className="menu-col span-4">
                  <p className="t-label">Ready to use</p>
                  {engines.slice(0, 4).map((engine) => (
                    <a key={engine.id} href={`/engines/${engine.id}`}>
                      {engine.name}
                      <span>{engine.group === "free" ? "Free, runs on this server" : engine.group === "own" ? "On your own computer" : "Uses your own account"}</span>
                    </a>
                  ))}
                </div>
                <div className="menu-col span-4">
                  <p className="t-label">How pages are read</p>
                  <a href="/#pages">Page types<span>Digital, scanned, photographed</span></a>
                  <a href="/#compare">Two engines, one page<span>Real results side by side</span></a>
                </div>
              </div>
            </div>
          </div>
          <div className="nav__item"><a className="nav__link" href="/security">Security</a></div>
          <div className="nav__item"><a className="nav__link" href="/developers">API</a></div>
          <div className="nav__item"><a className="nav__link" href="/#questions">Questions</a></div>
        </nav>
        <div className="nav__actions">
          <a className="nav__link" href="/sign-in">Sign in</a>
          <a className="btn btn--primary" href="/sign-up">Create a free account</a>
        </div>
        <button className="nav__toggle" type="button" aria-expanded="false" aria-label="Menu">
          <svg width="18" height="18" viewBox="0 0 18 18" aria-hidden="true">
            <path d="M2 5h14M2 13h14" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" />
          </svg>
        </button>
      </div>
    </header>
  );
}
