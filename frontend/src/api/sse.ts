import type {
  StreamDoneEvent,
  StreamErrorEvent,
  StreamMetadataEvent,
  StreamTokenEvent,
} from "./types";

export interface RawSseFrame {
  event: string;
  data: string;
}

export interface SseHandlers {
  onMetadata?: (payload: StreamMetadataEvent) => void;
  onToken?: (payload: StreamTokenEvent) => void;
  onDone?: (payload: StreamDoneEvent) => void;
  onError?: (payload: StreamErrorEvent) => void;
}

export function extractSseFrames(buffer: string): {
  frames: RawSseFrame[];
  remainder: string;
} {
  const normalized = buffer.replace(/\r\n/g, "\n").replace(/\r/g, "\n");
  const blocks = normalized.split("\n\n");
  const remainder = blocks.pop() ?? "";
  const frames: RawSseFrame[] = [];

  for (const block of blocks) {
    if (!block.trim()) {
      continue;
    }

    let event = "message";
    const dataLines: string[] = [];

    for (const line of block.split("\n")) {
      if (line.startsWith(":")) {
        continue;
      }
      if (line.startsWith("event:")) {
        event = line.slice(6).trim();
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).trimStart());
      }
    }

    if (dataLines.length > 0) {
      frames.push({ event, data: dataLines.join("\n") });
    }
  }

  return { frames, remainder };
}

function dispatchFrame(frame: RawSseFrame, handlers: SseHandlers): void {
  let parsed: unknown;
  try {
    parsed = JSON.parse(frame.data);
  } catch {
    handlers.onError?.({ detail: `Malformed SSE payload for event '${frame.event}'.` });
    return;
  }

  switch (frame.event) {
    case "metadata":
      handlers.onMetadata?.(parsed as StreamMetadataEvent);
      break;
    case "token":
      handlers.onToken?.(parsed as StreamTokenEvent);
      break;
    case "done":
      handlers.onDone?.(parsed as StreamDoneEvent);
      break;
    case "error":
      handlers.onError?.(parsed as StreamErrorEvent);
      break;
    default:
      break;
  }
}

export async function parseSseStream(
  stream: ReadableStream<Uint8Array>,
  handlers: SseHandlers,
): Promise<void> {
  const reader = stream.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) {
        break;
      }
      buffer += decoder.decode(value, { stream: true });
      const { frames, remainder } = extractSseFrames(buffer);
      buffer = remainder;
      for (const frame of frames) {
        dispatchFrame(frame, handlers);
      }
    }

    buffer += decoder.decode();
    if (buffer.trim()) {
      const { frames } = extractSseFrames(`${buffer}\n\n`);
      for (const frame of frames) {
        dispatchFrame(frame, handlers);
      }
    }
  } finally {
    reader.releaseLock();
  }
}
