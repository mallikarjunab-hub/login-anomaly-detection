import type { ButtonHTMLAttributes, ReactNode } from "react";
import { LoaderCircle } from "lucide-react";

type Variant = "primary" | "secondary" | "danger";

interface Props extends ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: Variant;
  icon?: ReactNode;
  loading?: boolean;
  block?: boolean;
}

/** Figma: Button (Variant=Primary | Secondary | Danger), 40px high, 16px icon. */
export function Button({ variant = "secondary", icon, loading, block, children, className, disabled, type = "button", ...rest }: Props) {
  return (
    <button
      type={type}
      className={`btn btn-${variant}${block ? " btn-block" : ""}${className ? ` ${className}` : ""}`}
      disabled={disabled || loading}
      aria-busy={loading || undefined}
      {...rest}
    >
      {loading ? <LoaderCircle size={16} className="spin" aria-hidden /> : icon}
      {children}
    </button>
  );
}
