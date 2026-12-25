import type { LlmProviderId } from "../types";

export interface LlmProviderOption {
  id: LlmProviderId;
  label: string;
  description: string;
  isLocal: boolean;
  keyRequired: boolean;
  keyPlaceholder: string;
  keyConsoleUrl: string | null;
  keyConsoleLabel: string | null;
  setupHint: string;
  defaultBaseUrl: string;
  models: ReadonlyArray<string>;
}

export const LLM_PROVIDER_OPTIONS: ReadonlyArray<LlmProviderOption> = [
  {
    id: "",
    label: "Server default",
    description: "Use the model provider configured on the backend server.",
    isLocal: false,
    keyRequired: false,
    keyPlaceholder: "gsk_... (optional)",
    keyConsoleUrl: "https://console.groq.com/keys",
    keyConsoleLabel: "Get a free Groq key",
    setupHint: "Leave blank to use the server's configured key, or paste your own Groq key.",
    defaultBaseUrl: "",
    models: [],
  },
  {
    id: "groq",
    label: "Groq (Free tier)",
    description: "Fast cloud inference with a generous free API key.",
    isLocal: false,
    keyRequired: true,
    keyPlaceholder: "gsk_...",
    keyConsoleUrl: "https://console.groq.com/keys",
    keyConsoleLabel: "Get a free Groq key",
    setupHint: "Takes about 1 minute: sign in at console.groq.com, create a key, and paste it here.",
    defaultBaseUrl: "",
    models: ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
  },
  {
    id: "gemini",
    label: "Google Gemini (Free tier)",
    description: "Google AI Studio OpenAI-compatible endpoint with a free tier.",
    isLocal: false,
    keyRequired: true,
    keyPlaceholder: "AIza...",
    keyConsoleUrl: "https://aistudio.google.com/apikey",
    keyConsoleLabel: "Get a free Gemini key",
    setupHint: "Takes about 1 minute: open Google AI Studio, click Create API key, and paste it here.",
    defaultBaseUrl: "",
    models: ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"],
  },
  {
    id: "openai",
    label: "OpenAI",
    description: "Your own OpenAI API billing and quota.",
    isLocal: false,
    keyRequired: true,
    keyPlaceholder: "sk-...",
    keyConsoleUrl: "https://platform.openai.com/api-keys",
    keyConsoleLabel: "OpenAI API keys",
    setupHint: "Create a key in your OpenAI dashboard. Keys stay stored locally in this browser.",
    defaultBaseUrl: "",
    models: ["gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"],
  },
  {
    id: "anthropic",
    label: "Anthropic Claude",
    description: "Your own Anthropic API billing and quota.",
    isLocal: false,
    keyRequired: true,
    keyPlaceholder: "sk-ant-...",
    keyConsoleUrl: "https://console.anthropic.com",
    keyConsoleLabel: "Anthropic console",
    setupHint: "Create a key in the Anthropic console. Usage bills directly to your account.",
    defaultBaseUrl: "",
    models: ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-3-5-haiku-latest"],
  },
  {
    id: "openrouter",
    label: "OpenRouter",
    description: "Access multiple cloud models through one API key.",
    isLocal: false,
    keyRequired: true,
    keyPlaceholder: "sk-or-...",
    keyConsoleUrl: "https://openrouter.ai/keys",
    keyConsoleLabel: "OpenRouter keys",
    setupHint: "Paste your OpenRouter key and optionally pick a model slug below.",
    defaultBaseUrl: "",
    models: ["anthropic/claude-sonnet-4.5", "openai/gpt-4.1-mini", "google/gemini-2.5-flash"],
  },
  {
    id: "ollama",
    label: "Ollama (Local)",
    description: "Run models offline on your own machine when using a local backend.",
    isLocal: true,
    keyRequired: false,
    keyPlaceholder: "",
    keyConsoleUrl: "https://ollama.com",
    keyConsoleLabel: "Install Ollama",
    setupHint: "Requires a local Canto backend. Pull a 14B+ model for reliable structured output.",
    defaultBaseUrl: "http://localhost:11434/v1",
    models: ["gpt-oss:20b", "qwen2.5:14b", "llama3.1:8b"],
  },
  {
    id: "lmstudio",
    label: "LM Studio (Local)",
    description: "Connect to a local LM Studio OpenAI-compatible server.",
    isLocal: true,
    keyRequired: false,
    keyPlaceholder: "",
    keyConsoleUrl: "https://lmstudio.ai",
    keyConsoleLabel: "Get LM Studio",
    setupHint: "Start the local server inside LM Studio and match its model identifier below.",
    defaultBaseUrl: "http://localhost:1234/v1",
    models: ["local-model"],
  },
];

export function getProviderOption(id: LlmProviderId | undefined): LlmProviderOption {
  return LLM_PROVIDER_OPTIONS.find((opt) => opt.id === (id ?? "")) ?? LLM_PROVIDER_OPTIONS[0];
}
