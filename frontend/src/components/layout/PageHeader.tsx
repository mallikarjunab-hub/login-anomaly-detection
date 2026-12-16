"use client";

import { createContext, useContext, useEffect, useState, type ReactNode } from "react";

interface Header { crumb: string; title: string }
const Ctx = createContext<{ header: Header; set: (h: Header) => void }>({ header: { crumb: "", title: "" }, set: () => {} });

export function PageHeaderProvider({ children }: { children: ReactNode }) {
  const [header, set] = useState<Header>({ crumb: "", title: "" });
  return <Ctx.Provider value={{ header, set }}>{children}</Ctx.Provider>;
}

/** Each page declares its top-bar breadcrumb + title (Figma: Top bar → Breadcrumb / Title). */
export function usePageHeader(crumb: string, title: string) {
  const { set } = useContext(Ctx);
  useEffect(() => {
    set({ crumb, title });
    document.title = `${title} · LAD Console`;
  }, [crumb, title, set]);
}

export function useHeaderValue() {
  return useContext(Ctx).header;
}
