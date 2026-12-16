import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { Badge, StatusBadge } from "@/components/ui/Badge";
import { StatCard } from "@/components/ui/StatCard";
import { Notice } from "@/components/ui/Notice";
import { Chip } from "@/components/ui/Chip";
import { Meter, ScoreBar } from "@/components/ui/Score";
import { SelectField, TextField } from "@/components/ui/Field";
import { EmptyState, ErrorState } from "@/components/ui/States";
import { Modal } from "@/components/ui/Modal";
import { ApiError } from "@/lib/api";

describe("StatusBadge", () => {
  it.each([
    ["suspicious", undefined, "Suspicious", "badge-suspicious"],
    ["review", undefined, "Review", "badge-review"],
    ["review", "insufficient", "Review", "badge-review"],
    ["normal", "insufficient", "Insufficient history", "badge-neutral"],
    ["normal", "established", "Normal", "badge-normal"],
  ] as const)("%s / %s -> %s", (classification, history, text, cls) => {
    render(<StatusBadge classification={classification} history={history} />);
    expect(screen.getByText(text)).toHaveClass("badge", cls);
  });

  it("Badge renders its tone class", () => {
    render(<Badge tone="info">Hi</Badge>);
    expect(screen.getByText("Hi")).toHaveClass("badge-info");
  });
});

describe("StatCard", () => {
  it("shows label, value, note and tone", () => {
    const { container } = render(<StatCard label="Flagged for review" value="48" note="not an alert" icon={<svg />} tone="review" />);
    expect(screen.getByText("Flagged for review")).toBeInTheDocument();
    expect(screen.getByText("48")).toBeInTheDocument();
    expect(screen.getByText("not an alert")).toBeInTheDocument();
    expect(container.querySelector(".icon-tile")).toHaveClass("tone-review");
  });

  it("omits the note when none is given", () => {
    const { container } = render(<StatCard label="L" value="1" icon={<svg />} tone="brand" />);
    expect(container.querySelector(".t-caption")).toBeNull();
  });
});

describe("Notice", () => {
  it("only danger notices are announced as alerts", () => {
    const { rerender } = render(<Notice tone="danger">bad</Notice>);
    expect(screen.getByRole("alert")).toHaveTextContent("bad");
    rerender(<Notice tone="review">later</Notice>);
    expect(screen.queryByRole("alert")).toBeNull();
    expect(screen.getByText("later").parentElement).toHaveClass("notice-review");
  });
});

describe("Chip", () => {
  it("is a toggle button that reports its state", async () => {
    const onClick = vi.fn();
    render(<Chip selected={false} onClick={onClick}>Review · 48</Chip>);
    const chip = screen.getByRole("button", { name: "Review · 48" });
    expect(chip).toHaveAttribute("aria-pressed", "false");
    await userEvent.click(chip);
    expect(onClick).toHaveBeenCalledOnce();
  });
});

describe("Score", () => {
  it("ScoreBar turns red at or above the threshold and clamps the bar", () => {
    const { container, rerender } = render(<ScoreBar value={0.5} threshold={0.5} />);
    const fill = () => container.querySelector<HTMLElement>(".scorebar-fill")!;
    expect(fill().style.background).toContain("--status-suspicious");
    expect(screen.getByText("0.500")).toBeInTheDocument();
    rerender(<ScoreBar value={0.49} threshold={0.5} />);
    expect(fill().style.background).toContain("--chart-normal");
    rerender(<ScoreBar value={7} />);
    expect(fill().style.width).toBe("100%");
    rerender(<ScoreBar value={0} />);
    expect(fill().style.width).toBe("2%");
  });

  it("Meter exposes its name, value and threshold", () => {
    render(<Meter value={0.4567} color="red" threshold={0.3} label="Final hybrid score" />);
    const meter = screen.getByRole("meter", { name: "Final hybrid score" });
    expect(meter).toHaveAttribute("aria-valuenow", "0.457");
    expect(meter).toHaveAttribute("aria-valuetext", "0.457, threshold 0.300");
    expect(meter.querySelector(".meter-tick")).toHaveAttribute("title", "threshold 0.300");
  });
});

describe("Fields", () => {
  it("TextField links label, hint and error for screen readers", async () => {
    const { rerender } = render(<TextField label="API key" hint="from the server" value="" onChange={() => {}} />);
    const input = screen.getByLabelText("API key");
    expect(input).toHaveAccessibleDescription("from the server");
    expect(input).not.toHaveAttribute("aria-invalid");
    rerender(<TextField label="API key" hint="from the server" error="That key is not valid." value="" onChange={() => {}} />);
    expect(screen.getByLabelText("API key")).toHaveAttribute("aria-invalid", "true");
    expect(screen.getByLabelText("API key")).toHaveAccessibleDescription("That key is not valid.");
    expect(screen.getByRole("alert")).toHaveTextContent("That key is not valid.");
  });

  it("SelectField renders its options", async () => {
    const onChange = vi.fn();
    render(<SelectField label="Model" value="a" onChange={onChange} options={[{ value: "a", label: "A" }, { value: "b", label: "B" }]} />);
    await userEvent.selectOptions(screen.getByLabelText("Model"), "b");
    expect(onChange).toHaveBeenCalled();
    expect(screen.getAllByRole("option")).toHaveLength(2);
  });
});

describe("States", () => {
  it("ErrorState shows the message, the request id and a retry button", async () => {
    const retry = vi.fn();
    render(<ErrorState error={new ApiError(500, "Internal server error", null, "abc123")} onRetry={retry} />);
    expect(screen.getByRole("alert")).toHaveTextContent("Internal server error");
    expect(screen.getByText("request abc123")).toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "Try again" }));
    expect(retry).toHaveBeenCalledOnce();
  });

  it("ErrorState copes with non-Error values", () => {
    render(<ErrorState error="nope" />);
    expect(screen.getByText("Something went wrong.")).toBeInTheDocument();
    expect(screen.queryByRole("button")).toBeNull();
  });

  it("EmptyState", () => {
    render(<EmptyState title="No runs yet" text="Run detection" />);
    expect(screen.getByText("No runs yet")).toBeInTheDocument();
  });
});

describe("Modal", () => {
  it("focuses the first control, closes on Escape, overlay click and the close button", async () => {
    const onClose = vi.fn();
    render(<Modal title="Run detection" onClose={onClose}><input aria-label="Dataset" /></Modal>);
    expect(screen.getByRole("dialog", { name: "Run detection" })).toBeInTheDocument();
    expect(screen.getByLabelText("Dataset")).toHaveFocus();
    await userEvent.keyboard("{Escape}");
    await userEvent.click(screen.getByRole("button", { name: "Close dialog" }));
    await userEvent.click(document.querySelector(".overlay")!);
    expect(onClose).toHaveBeenCalledTimes(3);
  });

  it("keeps Tab and Shift+Tab inside the dialog", async () => {
    render(<><button type="button">behind</button>
      <Modal title="T" onClose={() => {}} actions={<button type="button">Save</button>}><input aria-label="Name" /></Modal></>);
    const name = screen.getByLabelText("Name"), close = screen.getByRole("button", { name: "Close dialog" }), save = screen.getByRole("button", { name: "Save" });
    expect(name).toHaveFocus();
    await userEvent.tab(); expect(save).toHaveFocus();
    await userEvent.tab(); expect(close).toHaveFocus();            // wraps to the first control, never to "behind"
    await userEvent.tab({ shift: true }); expect(save).toHaveFocus();  // and back
  });

  it("clicks inside the dialog do not close it", async () => {
    const onClose = vi.fn();
    render(<Modal title="T" onClose={onClose}><p>body</p></Modal>);
    await userEvent.click(screen.getByText("body"));
    expect(onClose).not.toHaveBeenCalled();
  });
});
