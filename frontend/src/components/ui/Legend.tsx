/** Figma: Legend item (10px swatch, radius 3, caption). */
export function Legend({ items }: { items: Array<{ label: string; color: string }> }) {
  return (
    <div className="legend">
      {items.map((i) => (
        <span key={i.label} className="legend-item"><span className="swatch" style={{ background: i.color }} />{i.label}</span>
      ))}
    </div>
  );
}

export const MODEL_COLORS: Record<string, string> = {
  isolation_forest: "var(--model-if)",
  autoencoder: "var(--model-ae)",
  hybrid: "var(--model-hybrid)",
};
