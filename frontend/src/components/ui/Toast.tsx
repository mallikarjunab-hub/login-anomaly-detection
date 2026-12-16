"use client";

import { createContext, useCallback, useContext, useState, type ReactNode } from "react";
import { CircleCheck, CircleX, Info, X } from "lucide-react";

type Tone = "success" | "error" | "info";
interface ToastItem { id: number; tone: Tone; text: string }
const Ctx = createContext<(tone: Tone, text: string) => void>(() => {});

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const dismiss = useCallback((id: number) => setItems((xs) => xs.filter((x) => x.id !== id)), []);
  const push = useCallback((tone: Tone, text: string) => {
    const id = Date.now() + Math.random();
    setItems((xs) => [...xs.slice(-3), { id, tone, text }]);
    setTimeout(() => dismiss(id), tone === "error" ? 8000 : 4500);
  }, [dismiss]);
  return (
    <Ctx.Provider value={push}>
      {children}
      <div className="toasts" aria-live="polite">
        {items.map((t) => {
          const Icon = t.tone === "success" ? CircleCheck : t.tone === "error" ? CircleX : Info;
          const color = t.tone === "success" ? "var(--status-normal)" : t.tone === "error" ? "var(--status-suspicious)" : "var(--brand-primary)";
          return (
            <div key={t.id} className="toast" role={t.tone === "error" ? "alert" : "status"}>
              <Icon size={18} color={color} aria-hidden style={{ flexShrink: 0 }} />
              <span>{t.text}</span>
              <button type="button" className="x" onClick={() => dismiss(t.id)} aria-label="Dismiss"><X size={16} /></button>
            </div>
          );
        })}
      </div>
    </Ctx.Provider>
  );
}

export function useToast() {
  const push = useContext(Ctx);
  return {
    success: (t: string) => push("success", t),
    error: (t: string | unknown) => push("error", typeof t === "string" ? t : t instanceof Error ? t.message : "Something went wrong."),
    info: (t: string) => push("info", t),
  };
}
