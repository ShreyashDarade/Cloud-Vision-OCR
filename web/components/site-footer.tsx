import type { ReactNode } from "react";

const SOURCE = "https://github.com/ShreyashDarade/Cloud-Vision-OCR";

/* eslint-disable @next/next/no-html-link-for-pages -- public pages load in full, see (public)/layout.tsx */
export function SiteFooter({ close = true, ground }: { close?: boolean; ground?: ReactNode }) {
  return (
    <footer className={`footer ${close ? "closing" : ""} footer--dark`} id="contact" aria-label="Foliotext">
      {ground}
      <div className="wrap">
        {close && (
          <div className="closing__cta close--type">
            <h2>Read your first document</h2>
            <p className="t-small muted">RapidOCR and Tesseract are free to use.</p>
            <a className="btn btn--primary btn--xl" href="/sign-up">Create a free account</a>
          </div>
        )}
        <div className="closing__links">
          <div className="grid">
            <div className="span-4 footer__brand">
              <a className="nav__logo" href="/"><span className="mark" data-mark="dots" aria-hidden="true" />Foliotext</a>
            </div>
            <div className="footer__col span-2">
              <h3>Product</h3>
              <ul>
                <li><a href="/engines">All engines</a></li>
                <li><a href="/#pages">Page types</a></li>
              </ul>
            </div>
            <div className="footer__col span-2">
              <h3>Developers</h3>
              <ul>
                <li><a href="/developers">API reference</a></li>
                <li><a href={SOURCE}>Source code</a></li>
              </ul>
            </div>
            <div className="footer__col span-2">
              <h3>Account</h3>
              <ul>
                <li><a href="/sign-in">Sign in</a></li>
                <li><a href="/forgot-password">Reset password</a></li>
              </ul>
            </div>
            <div className="footer__col span-2">
              <h3>Trust</h3>
              <ul>
                <li><a href="/security">Security</a></li>
              </ul>
            </div>
          </div>
          <div className="footer__legal">
            <span>Foliotext {new Date().getFullYear()}</span>
            <a href="/privacy">Privacy</a>
            <a href="/terms">Terms</a>
            <a href="/credits">Page images via Internet Archive, Wikimedia Commons and the IRS</a>
          </div>
        </div>
      </div>
    </footer>
  );
}
