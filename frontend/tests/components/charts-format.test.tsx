import { describe, expect, it } from "vitest";
import { render, screen } from "@testing-library/react";
import { Donut } from "@/components/charts/Donut";
import * as f from "@/lib/format";

describe("Donut", () => {
  const arcs = (c: HTMLElement) => Array.from(c.querySelectorAll("circle")).map((el) => el.getAttribute("stroke"));

  it("draws normal, suspicious and review arcs and labels the chart", () => {
    const { container } = render(<Donut normal={90} suspicious={8} review={2} centerValue="8%" centerLabel="suspicious" />);
    expect(screen.getByRole("img", { name: "8% suspicious" })).toBeInTheDocument();
    expect(arcs(container)).toEqual(["var(--chart-normal)", "var(--status-suspicious)", "var(--status-review)"]);
  });

  it("omits empty segments but keeps tiny ones visible", () => {
    const { container } = render(<Donut normal={100000} suspicious={1} centerValue="0%" centerLabel="x" />);
    expect(arcs(container)).toEqual(["var(--chart-normal)", "var(--status-suspicious)"]);
    const dash = container.querySelectorAll("circle")[1].getAttribute("stroke-dasharray")!;
    expect(Number(dash.split(" ")[0])).toBeGreaterThanOrEqual(3);
  });

  it("does not divide by zero with no data", () => {
    const { container } = render(<Donut normal={0} suspicious={0} centerValue="—" centerLabel="" />);
    expect(container.querySelectorAll("circle")).toHaveLength(1);
  });

  it("review starts where suspicious ends (12 o'clock), without overlap", () => {
    const { container } = render(<Donut normal={50} suspicious={25} review={25} centerValue="" centerLabel="" />);
    const [, sus, rev] = container.querySelectorAll("circle");
    const len = Number(sus.getAttribute("stroke-dasharray")!.split(" ")[0]);
    expect(Number(sus.getAttribute("stroke-dashoffset"))).toBeCloseTo(len);
    expect(rev.getAttribute("stroke-dashoffset")).toBeNull();
  });
});

describe("format", () => {
  it("treats API timestamps as UTC", () => {
    expect(f.fmtDateTime("2026-04-26T22:37:20")).toBe("26 Apr 22:37");
    expect(f.fmtDateTime("2026-04-26T22:37:20Z", true)).toBe("26 Apr 2026 22:37");
    expect(f.fmtDateTime("2026-04-26T23:37:20+01:00")).toBe("26 Apr 22:37");
    expect(f.fmtDateTimeLong("2026-01-02T03:04:05")).toBe("02 Jan 2026, 03:04:05 UTC");
  });

  it("ranges and dates", () => {
    expect(f.fmtRange("2026-01-05T00:00:00", "2026-02-01T00:00:00")).toBe("5 Jan – 1 Feb 2026");
    expect(f.fmtRange("2025-12-30T00:00:00", "2026-01-02T00:00:00")).toBe("30 Dec 2025 – 2 Jan 2026");
    expect(f.fmtShortDate("2026-03-09")).toBe("9 Mar");
  });

  it("numbers and missing values", () => {
    expect(f.fmtInt(5898)).toBe("5,898");
    expect(f.fmtPct(96.333)).toBe("96.33%");
    expect(f.fmtRate(0.0123)).toBe("1.23%");
    expect(f.fmtScore(0.12345)).toBe("0.123");
    for (const fn of [f.fmtInt, f.fmtPct, f.fmtRate, f.fmtScore]) {
      expect(fn(null)).toBe("—");
      expect(fn(undefined)).toBe("—");
    }
    expect(f.fmtScore(Number.NaN)).toBe("—");
    expect(f.fmtDateTime(null)).toBe("—");
  });

  it("durations, locations, hours", () => {
    expect(f.fmtDuration("2026-01-01T00:00:00", "2026-01-01T00:00:42")).toBe("42 s");
    expect(f.fmtDuration("2026-01-01T00:00:00", "2026-01-01T00:02:05")).toBe("2 min 5 s");
    expect(f.fmtDuration(null, "2026-01-01T00:00:00")).toBe("");
    expect(f.fmtSeconds(7.24)).toBe("7.2 s");
    expect(f.fmtSeconds(482)).toBe("8 min 2 s");
    expect(f.fmtSeconds(undefined)).toBe("—");
    expect(f.fmtSeconds(Number.NaN)).toBe("—");
    expect(f.fmtLocation("United Kingdom/Manchester")).toBe("United Kingdom / Manchester");
    expect(f.fmtLocation("IN/?")).toBe("IN / ?");
    expect(f.fmtLocation(null)).toBe("—");
    expect(f.hourLabel(25)).toBe("01h");
    expect(f.hourLabel(-1)).toBe("23h");
    expect(f.capitalize("review")).toBe("Review");
  });
});
