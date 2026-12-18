# DeepSeek-V4.1-Flash: TTFT notes (gfx1250)

- **Front-end and graph recording.** The prompt ids stay an int32 array from the tokenizer into the sequence (no list round trip).
- **Token-graph buckets.** For prefill, set the token-graph buckets for a mono run:
  `ATOM_TOKEN_GRAPH_SIZES=256,512,768,1024,1280,1536,1792,2048,2304,2560,2816,3072,3584,4096,4608,5120`
  (the shared default, `256,512,1024,2048,3072`, is unchanged).
