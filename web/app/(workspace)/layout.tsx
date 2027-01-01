import type { Metadata } from "next";
import "@/styles/workspace.css";
import { WorkspaceShell } from "@/components/workspace-shell";

export const metadata: Metadata = { robots: { index: false } };

export default function WorkspaceLayout({ children }: { children: React.ReactNode }) {
  return <WorkspaceShell>{children}</WorkspaceShell>;
}
