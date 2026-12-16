import type { HTMLAttributes, ReactNode } from "react";

/** Figma: Card (surface, 1px border, radius lg, padding 20, gap 16). */
export function Card({ children, className, ...rest }: HTMLAttributes<HTMLElement> & { children: ReactNode }) {
  return <section className={`card${className ? ` ${className}` : ""}`} {...rest}>{children}</section>;
}

/** Figma: Card header (title + subtitle + optional action button). */
export function CardHeader({ title, subtitle, action, id }: { title: ReactNode; subtitle?: ReactNode; action?: ReactNode; id?: string }) {
  return (
    <div className="card-header">
      <div className="card-titles">
        <h2 className="t-card-title" style={{ margin: 0 }} id={id}>{title}</h2>
        {subtitle ? <div className="card-subtitle">{subtitle}</div> : null}
      </div>
      {action}
    </div>
  );
}
