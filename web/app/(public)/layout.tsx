import { headers } from "next/headers";
import Script from "next/script";
import { SiteHeader } from "@/components/site-header";

/** Pages anyone can open. Links between them are full page loads: the kit's script runs once a page. */
export default async function PublicLayout({ children }: { children: React.ReactNode }) {
  const nonce = (await headers()).get("x-nonce") ?? undefined;
  return (
    <>
      <script
        nonce={nonce}
        suppressHydrationWarning
        dangerouslySetInnerHTML={{
          __html:
            "document.documentElement.classList.add('m-enter','mo-js');setTimeout(()=>document.documentElement.classList.add('m-enter-done'),700);setTimeout(()=>document.documentElement.classList.add('mo-safe'),2500)",
        }}
      />
      <SiteHeader />
      {children}
      <Script nonce={nonce} type="module" src="/kit/system.js" strategy="afterInteractive" />
      <Script nonce={nonce} type="module" src="/kit/motion.js" strategy="afterInteractive" />
    </>
  );
}
