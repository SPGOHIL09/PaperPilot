/* A small server-sent events parser (EventSource only supports GET; /v1/ask/stream is POST).
   Feed it decoded text chunks; it calls onEvent(name, data) for each complete event.
   Comment lines (": ping") are ignored; multi-line data is joined with "\n". */
"use strict";

function createSSEParser(onEvent) {
  let buffer = "";
  let name = "";
  let data = [];

  function dispatch() {
    if (data.length > 0) {
      onEvent(name || "message", data.join("\n"));
    }
    name = "";
    data = [];
  }

  function line(text) {
    if (text === "") {
      dispatch();
      return;
    }
    if (text.startsWith(":")) {
      return;
    }
    const colon = text.indexOf(":");
    const field = colon === -1 ? text : text.slice(0, colon);
    let value = colon === -1 ? "" : text.slice(colon + 1);
    if (value.startsWith(" ")) {
      value = value.slice(1);
    }
    if (field === "event") {
      name = value;
    } else if (field === "data") {
      data.push(value);
    }
  }

  return {
    push(chunk) {
      buffer += chunk;
      // a trailing "\r" may be half of a "\r\n" split across chunks: keep it for the next push
      const held = buffer.endsWith("\r") ? "\r" : "";
      buffer = buffer.slice(0, buffer.length - held.length).replace(/\r\n?/g, "\n");
      let at = buffer.indexOf("\n");
      while (at !== -1) {
        line(buffer.slice(0, at));
        buffer = buffer.slice(at + 1);
        at = buffer.indexOf("\n");
      }
      buffer += held;
    },
    end() {
      buffer = buffer.replace(/\r$/, "");
      if (buffer !== "") {
        line(buffer);
        buffer = "";
      }
      dispatch();
    },
  };
}

if (typeof module !== "undefined" && module.exports) {
  module.exports = { createSSEParser };
}
