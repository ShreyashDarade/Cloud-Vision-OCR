"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { createContext, useContext, useState, type ReactNode } from "react";
import { Notice } from "@/components/form";
import { api, messageOf, type Account } from "@/lib/api";
import { useResource } from "@/lib/use-resource";

const PAGES = [["/documents", "Documents"], ["/my-engines", "Engines"], ["/usage", "Usage"], ["/api-keys", "API keys"], ["/settings", "Settings"]] as const;
const AccountContext = createContext<{ account: Account; refresh: () => void } | null>(null);

export function useAccount() {
  const found = useContext(AccountContext);
  if (!found) throw new Error("useAccount is used outside the workspace");
  return found;
}

export function WorkspaceShell({ children }: { children: ReactNode }) {
  const path = usePathname();
  const { data: account, problem, refresh } = useResource<Account>("/account");
  const [notice, setNotice] = useState<{ text: string; good: boolean } | null>(null);

  async function signOut() {
    try {
      await api("/auth/sign-out", { method: "POST" });
    } finally {
      window.location.assign("/sign-in");
    }
  }
  async function resend() {
    try {
      await api("/auth/resend-confirmation", { method: "POST" });
      setNotice({ text: "A new link is on its way.", good: true });
    } catch (error) {
      setNotice({ text: messageOf(error), good: false });
    }
  }
  return (
    <div className="ws">
      <div className="ws-side">
        {/* eslint-disable-next-line @next/next/no-html-link-for-pages -- the landing page loads in full */}
        <a className="logo" href="/" aria-label="Foliotext home"><span className="mark" data-mark="dots" aria-hidden="true" />Foliotext</a>
        <nav aria-label="Workspace">
          {[...PAGES, ...(account?.payments ? [["/plan", "Plan"] as const] : [])].map(([href, name]) => <Link key={href} href={href} aria-current={path.startsWith(href) ? "page" : undefined}>{name}</Link>)}
        </nav>
        <p className="who">{account?.email}</p>
        <button type="button" onClick={signOut}>Sign out</button>
      </div>
      <main className="ws-main">
        {problem && <Notice>{problem}</Notice>}
        {account && !account.email_confirmed && (
          <div className="empty" style={{ marginBottom: 24 }}>
            <h2>Confirm your email address</h2>
            <p>Open the link we sent to {account.email}. Until then you cannot upload documents or create keys.</p>
            {notice ? <Notice tone={notice.good ? "good" : "problem"}>{notice.text}</Notice> : <button className="b" type="button" onClick={resend}>Send the link again</button>}
          </div>
        )}
        {account && <AccountContext value={{ account, refresh }}>{children}</AccountContext>}
      </main>
    </div>
  );
}
