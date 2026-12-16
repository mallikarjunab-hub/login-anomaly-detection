/** Ring. Figma: "Normal vs suspicious" (normal = chart/normal, suspicious = status/suspicious ending at 12 o'clock,
 *  review = status/review starting at 12 o'clock). */
export function Donut({ normal, suspicious, review = 0, centerValue, centerLabel, size = 180 }: { normal: number; suspicious: number; review?: number; centerValue: string; centerLabel: string; size?: number }) {
  const total = Math.max(1, normal + suspicious + review);
  const stroke = 22, r = (size - stroke) / 2, c = 2 * Math.PI * r;
  const visible = (n: number) => (n > 0 ? Math.max((n / total) * c, 3) : 0);
  const sVisible = visible(suspicious);
  const rVisible = visible(review);
  return (
    <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`} role="img" aria-label={`${centerValue} ${centerLabel}`} style={{ display: "block", margin: "0 auto" }}>
      <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--chart-normal)" strokeWidth={stroke} />
      {sVisible > 0 ? (
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--status-suspicious)" strokeWidth={stroke}
          strokeDasharray={`${sVisible} ${c - sVisible}`} strokeDashoffset={sVisible} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      ) : null}
      {rVisible > 0 ? (
        <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="var(--status-review)" strokeWidth={stroke}
          strokeDasharray={`${rVisible} ${c - rVisible}`} transform={`rotate(-90 ${size / 2} ${size / 2})`} />
      ) : null}
      <text x="50%" y="48%" textAnchor="middle" style={{ fontSize: 26, fontWeight: 600, fill: "var(--text-primary)", letterSpacing: -0.5 }}>{centerValue}</text>
      <text x="50%" y="61%" textAnchor="middle" style={{ fontSize: 12, fill: "var(--text-secondary)" }}>{centerLabel}</text>
    </svg>
  );
}
