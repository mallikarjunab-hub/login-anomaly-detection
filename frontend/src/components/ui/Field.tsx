import { useId, type InputHTMLAttributes, type ReactNode, type SelectHTMLAttributes } from "react";

interface FieldProps { label: string; hint?: ReactNode; error?: string | null; children: (id: string, describedBy?: string) => ReactNode }

/** Figma: Form field (Label, Input 40px, optional Hint). */
export function Field({ label, hint, error, children }: FieldProps) {
  const id = useId();
  const hintId = hint || error ? `${id}-hint` : undefined;
  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>{label}</label>
      {children(id, hintId)}
      {error ? <span id={hintId} className="field-error" role="alert">{error}</span>
        : hint ? <span id={hintId} className="field-hint">{hint}</span> : null}
    </div>
  );
}

export function TextField({ label, hint, error, ...input }: { label: string; hint?: ReactNode; error?: string | null } & InputHTMLAttributes<HTMLInputElement>) {
  return (
    <Field label={label} hint={hint} error={error}>
      {(id, d) => <input id={id} aria-describedby={d} aria-invalid={error ? true : undefined} className="input" {...input} />}
    </Field>
  );
}

export interface Option { value: string; label: string }

export function SelectField({ label, hint, options, ...select }: { label: string; hint?: ReactNode; options: Option[] } & SelectHTMLAttributes<HTMLSelectElement>) {
  return (
    <Field label={label} hint={hint}>
      {(id, d) => (
        <select id={id} aria-describedby={d} className="select" {...select}>
          {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
        </select>
      )}
    </Field>
  );
}
