import { describe, expect, it, vi } from "vitest";
import { extractSseFrames, parseSseStream } from "../api/sse";

function streamFromChunks(chunks: string[]): ReadableStream<Uint8Array> {
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) {
        controller.enqueue(encoder.encode(chunk));
      }
      controller.close();
    },
  });
}

describe("extractSseFrames", () => {
  it("normalizes CRLF and keeps incomplete trailing frame as remainder", () => {
    const raw =
      'event: metadata\r\ndata: {"request_id":"r1"}\r\n\r\nevent: token\r\ndata: {"delta":"Hi"}';
    const { frames, remainder } = extractSseFrames(raw);
    expect(frames).toEqual([{ event: "metadata", data: '{"request_id":"r1"}' }]);
    expect(remainder).toBe('event: token\ndata: {"delta":"Hi"}');
  });
});

describe("parseSseStream", () => {
  it("reassembles arbitrarily split metadata, token, and done frames", async () => {
    const onMetadata = vi.fn();
    const onToken = vi.fn();
    const onDone = vi.fn();
    const onError = vi.fn();

    const stream = streamFromChunks([
      'event: metada',
      'ta\ndata: {"request_id":"req-1","privacy_mode":"local","llm_provider":"mock","model_name":"m","citations":[],"pii_redaction":{"applied":true,"total_redactions":0,"counts_by_type":{},"engine_mode":"presidio_rules_blank_nlp","entities":[]}}\n\n',
      'event: token\ndata: {"delta":"Hallo "}\n\n',
      'event: token\ndata: {"delta":"Welt [1]"}\n\n',
      'event: done\ndata: {"request_id":"req-1","usage":{"prompt_tokens":10,"completion_tokens":3,"estimated_cost_usd":0},"timings":{"retrieval_ms":1,"pii_ms":1,"llm_ms":1,"total_ms":3},"citation_count":0}\n\n',
    ]);

    await parseSseStream(stream, { onMetadata, onToken, onDone, onError });

    expect(onMetadata).toHaveBeenCalledTimes(1);
    expect(onMetadata.mock.calls[0][0].request_id).toBe("req-1");
    expect(onToken).toHaveBeenCalledTimes(2);
    expect(onToken.mock.calls.map((c) => c[0].delta)).toEqual(["Hallo ", "Welt [1]"]);
    expect(onDone).toHaveBeenCalledTimes(1);
    expect(onError).not.toHaveBeenCalled();
  });

  it("dispatches error events and malformed JSON safely", async () => {
    const onError = vi.fn();
    const stream = streamFromChunks([
      'event: error\ndata: {"detail":"LLM unavailable"}\n\n',
      "event: token\ndata: {not-json}\n\n",
    ]);

    await parseSseStream(stream, { onError });
    expect(onError).toHaveBeenCalledTimes(2);
    expect(onError.mock.calls[0][0].detail).toBe("LLM unavailable");
    expect(onError.mock.calls[1][0].detail).toContain("Malformed SSE payload");
  });
});
