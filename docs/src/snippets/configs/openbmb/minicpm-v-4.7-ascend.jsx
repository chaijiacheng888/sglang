// Single `export const config` literal — no spreads/calls/IIFE (Mintlify re-evals at hydration).
// Cells are denormalized: no `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port` literals — engine injects them.
//
// Ascend NPU (Atlas 800I A3) deployments for MiniCPM-V 4.7. The GPU recipes on
// the same page come from minicpm-v-4.7.jsx; this config only carries the A3
// cells. One A3 node is 8 cards x 2 dies = 16 devices. The 1B recipe runs on one
// die; 35B-A3B runs on two (--tp-size 2) because its ~66 GB BF16 checkpoint does
// not fit one 64 GB die. Every cell sets --mamba-ssm-dtype bfloat16: the CANN
// GDN chunk operator has no fp32 state tiling, and the fp32 fallback is about
// twice as slow with no measured accuracy gain. FP8 / INT4 are not validated on
// A3 and are not offered here. DSPARK on A3 passes
// --speculative-dspark-block-size 7: the GDN verification kernel caps the window
// at 8 tokens, while the draft checkpoints' own config asks for 15.

export const config = {
  modelName: "MiniCPM-V 4.7",

  supportedHardware: ["a3"],

  matchDims: [
    { id: "variant", title: "Model Variant", options: [
      { id: "1b",      label: "1B",      subtitle: "Dense · 1 die" },
      { id: "35b-a3b", label: "35B-A3B", subtitle: "MoE · 2 dies" },
    ] },
    { id: "quant", title: "Quantization", options: [
      { id: "bf16", label: "BF16" },
    ] },
  ],

  overlayDims: [
    {
      id: "spec",
      title: "Speculative Decoding",
      default: "none",
      options: [
        { id: "none", label: "Off" },
        {
          id: "dspark", label: "DSPARK",
          hints: ["A3 caps the verification window at 8 tokens (7 drafts plus the bonus token), so the draft block is 7 rather than the 15 in the draft checkpoint's config."],
          flags: (s) => [
            "--speculative-algorithm DSPARK",
            "--speculative-dspark-block-size 7",
            s.variant === "1b"
              ? "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-1B-DSpark"
              : "--speculative-draft-model-path openbmb/MiniCPM-V-4.7-35B-A3B-DSpark",
          ],
        },
      ],
    },
  ],

  modelNames: {
    "1b|bf16":      "openbmb/MiniCPM-V-4.7-1B",
    "35b-a3b|bf16": "openbmb/MiniCPM-V-4.7-35B-A3B",
  },

  placeholders: {
    HOST_IP:   { target: "command", label: "Bind host",   default: "0.0.0.0"   },
    PORT:      { target: "command", label: "Bind port",   default: "30000"     },
    CURL_HOST: { target: "curl",    label: "Server host", default: "localhost" },
    CURL_PORT: { target: "curl",    label: "Server port", default: "30000"     },
  },

  curl: `curl http://{{CURL_HOST}}:{{CURL_PORT}}/v1/chat/completions \\
-H 'Content-Type: application/json' \\
-d '{ "model": "{{MODEL_NAME}}", "messages": [{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://www.ilankelman.org/stopsigns/australia.jpg"}},{"type":"text","text":"Describe this image in one sentence."}]}] }'`,

  benchmarkCommands: {
    accuracy: {
      gsm8k_pct: `# To install sgl-eval: pip install sgl-eval
sgl-eval run gsm8k \\
  --base-url http://{{CURL_HOST}}:{{CURL_PORT}}/v1 \\
  --temperature 1.0 --top-p 0.95 \\
  --chat-template-kwarg enable_thinking=true`,
    },
  },

  accuracyLabels: [
    ["gsm8k_pct", "GSM8K", "%"],
  ],

  // The A3 build these recipes were measured with.
  dockerImages: {
    a3: "swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-a3-B060",
  },

  // Only the Python path was measured on A3; inside the container the source
  // tree is bind-mounted, so the Docker tab would run an unvalidated build.
  runModes: () => ["python"],

  // This section renders the A3 matrix only; the GPU Playground is not wired up here.
  showPlaygroundLink: false,

  github: {
    cookbookModel: "openbmb/MiniCPM-V-4.7-35B-A3B",
  },

  cells: [
    {
      match: { hw: "a3", variant: "1b", quant: "bf16" },
      nnodes: 1,
      // 1B + DSPARK is not measured on A3; only the 35B-A3B DSPARK recipe is.
      verificationStatus: (s) => (s.spec === "dspark" ? "unverified" : "verified"),
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device npu",
        "--mamba-ssm-dtype bfloat16",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
    {
      match: { hw: "a3", variant: "35b-a3b", quant: "bf16" },
      nnodes: 1,
      verified: true,
      env: [],
      flags: [
        "--trust-remote-code",
        "--model-path {{MODEL_NAME}}",
        "--device npu",
        "--tp-size 2",
        "--mamba-ssm-dtype bfloat16",
        "--mamba-radix-cache-strategy extra_buffer",
        "--reasoning-parser auto",
        "--tool-call-parser auto",
        "--host {{HOST_IP}}",
        "--port {{PORT}}",
      ],
    },
  ],
};
