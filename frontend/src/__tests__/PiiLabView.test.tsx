import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { PiiLabView } from "../components/PiiLabView";

vi.mock("../api/client", () => ({
  redactPii: vi.fn(async () => ({
    redacted_text: "Kontakt <PERSON_1>, IBAN <DE_IBAN_1>, Mail <EMAIL_ADDRESS_1>.",
    entities: [
      { entity_type: "PERSON", start: 8, end: 22, score: 0.85, placeholder: "<PERSON_1>" },
      { entity_type: "DE_IBAN", start: 29, end: 56, score: 0.95, placeholder: "<DE_IBAN_1>" },
      {
        entity_type: "EMAIL_ADDRESS",
        start: 63,
        end: 78,
        score: 1.0,
        placeholder: "<EMAIL_ADDRESS_1>",
      },
    ],
    counts_by_type: { PERSON: 1, DE_IBAN: 1, EMAIL_ADDRESS: 1 },
    total_redactions: 3,
    duration_ms: 4.2,
    engine_mode: "presidio_rules_blank_nlp",
  })),
}));

describe("PiiLabView", () => {
  it("loads German sample preset and displays redacted placeholders and counts", async () => {
    const user = userEvent.setup();
    render(<PiiLabView />);

    await user.click(screen.getByRole("button", { name: "German Policy Sample" }));
    await user.click(screen.getByRole("button", { name: "Run Redaction" }));

    await waitFor(() => {
      expect(screen.getByTestId("redacted-output")).toHaveTextContent("<DE_IBAN_1>");
    });
    expect(screen.getByText("DE_IBAN: 1")).toBeInTheDocument();
    expect(screen.getByText("EMAIL_ADDRESS: 1")).toBeInTheDocument();
    expect(screen.getByText(/Detection Summary \(3 redactions\)/)).toBeInTheDocument();
  });
});
