import styles from "./coming-soon.module.css";

/** Shown so people know it is planned. Disabled, and said so in words. */
export function ComingSoon() {
  return (
    <div className={styles.group}>
      <div className={styles.or}><span>or</span></div>
      <button type="button" disabled>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#4285F4" d="M23.5 12.3c0-.8-.1-1.6-.2-2.3H12v4.5h6.5a5.5 5.5 0 0 1-2.4 3.6v3h3.9c2.2-2.1 3.5-5.1 3.5-8.8z" /><path fill="#34A853" d="M12 24c3.2 0 6-1.1 7.9-2.9l-3.9-3c-1 .7-2.4 1.2-4 1.2-3.1 0-5.8-2.1-6.700-5H1.300v3.100A12 12 0 0 0 12 24z" /><path fill="#FBBC05" d="M5.300 14.300a7.200 7.200 0 0 1 0-4.600V6.600h-4a12 12 0 0 0 0 10.800l4-3.100z" /><path fill="#EA4335" d="M12 4.800c1.800 0 3.300.6 4.600 1.800l3.400-3.400A12 12 0 0 0 1.300 6.600l4 3.100c.9-2.900 3.600-4.900 6.700-4.900z" /></svg>
        Continue with Google <span>Coming soon</span>
      </button>
      <button type="button" disabled>
        <svg viewBox="0 0 24 24" aria-hidden="true"><path fill="#F25022" d="M1 1h10.500v10.500H1z" /><path fill="#7FBA00" d="M12.500 1H23v10.500H12.500z" /><path fill="#00A4EF" d="M1 12.500h10.500V23H1z" /><path fill="#FFB900" d="M12.500 12.500H23V23H12.500z" /></svg>
        Continue with Microsoft <span>Coming soon</span>
      </button>
    </div>
  );
}
