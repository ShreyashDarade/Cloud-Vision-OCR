import type { ReactNode } from "react";
import { SiteFooter } from "@/components/site-footer";
import styles from "./prose-page.module.css";

export function ProsePage({ title, lead, children }: { title: string; lead: string; children: ReactNode }) {
  return (
    <>
      <main id="top" className={styles.main}>
        <div className="wrap">
          <header className={styles.head}><h1>{title}</h1><p>{lead}</p></header>
          <div className={styles.body}>{children}</div>
        </div>
      </main>
      <SiteFooter close={false} />
    </>
  );
}
