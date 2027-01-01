"use client";

import { useEffect, useRef, type ReactNode } from "react";

/** The browser's own dialog: it holds the focus and closes with Escape. */
export function Dialog({ title, onClose, children }: { title: string; onClose: () => void; children: ReactNode }) {
  const root = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const dialog = root.current;
    dialog?.showModal();
    return () => dialog?.close();
  }, []);
  return (
    <dialog ref={root} aria-label={title} onCancel={(event) => { event.preventDefault(); onClose(); }} onClick={(event) => event.target === root.current && onClose()}>
      <h2>{title}</h2>
      {children}
    </dialog>
  );
}
