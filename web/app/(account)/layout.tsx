import Image from "next/image";
import page from "@/public/samples/typed-page-1915.webp";
import styles from "./account.module.css";

export default function AccountLayout({ children }: { children: React.ReactNode }) {
  return (
    <div className={styles.shell}>
      <main className={styles.main}>
        {/* eslint-disable-next-line @next/next/no-html-link-for-pages -- the landing page loads in full */}
        <a className={styles.logo} href="/"><span className="mark" data-mark="dots" aria-hidden="true" />Foliotext</a>
        <div className={styles.card}>{children}</div>
      </main>
      <div className={styles.picture} aria-hidden="true"><Image src={page} alt="" sizes="50vw" priority /></div>
    </div>
  );
}
