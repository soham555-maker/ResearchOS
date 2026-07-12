import { supabase } from "./supabase";

const API_URL = process.env.NEXT_PUBLIC_API_URL!;

export type Conversation = { id: string; title: string; created_at: string };

export type Source = {
  n: number;
  paper_id: string;
  title: string;
  pages: string;
  content_type: string;
  source_type: "corpus" | "upload";
  image_path: string | null; // set for figure/formula citations; resolved to a signed URL for display
  score: number;
};

export type UserDocument = {
  id: string;
  filename: string;
  title: string;
  status: "processing" | "ready" | "failed";
  error: string | null;
  chunk_count: number;
  created_at: string;
};

export type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  prompt_tokens: number;
  completion_tokens: number;
  sources: Source[] | null;
  low_confidence: boolean;
  created_at: string;
};

export type Quota = { used_today: number; limit: number; remaining: number };

export type ChatResponse = {
  conversation_id: string;
  answer: string;
  sources: Source[];
  phantom_citations: number[];
  low_confidence: boolean;
  truncated: boolean;
  usage: { prompt_tokens: number; completion_tokens: number };
  quota: Quota;
};

export class ApiError extends Error {
  status: number;
  body: unknown;
  constructor(status: number, body: unknown) {
    super(
      typeof body === "object" && body !== null && "detail" in body
        ? extractMessage((body as { detail: unknown }).detail)
        : String(body)
    );
    this.status = status;
    this.body = body;
  }
}

function extractMessage(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (typeof detail === "object" && detail !== null && "message" in detail) {
    return String((detail as { message: unknown }).message);
  }
  return "Request failed";
}

async function authHeader(): Promise<Record<string, string>> {
  const { data } = await supabase.auth.getSession();
  const token = data.session?.access_token;
  if (!token) throw new Error("Not authenticated");
  return { Authorization: `Bearer ${token}` };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = {
    "Content-Type": "application/json",
    ...(await authHeader()),
    ...(init?.headers ?? {}),
  };
  const res = await fetch(`${API_URL}${path}`, { ...init, headers });
  if (!res.ok) {
    let body: unknown;
    try {
      body = await res.json();
    } catch {
      body = await res.text();
    }
    throw new ApiError(res.status, body);
  }
  return res.json();
}

async function requestMultipart<T>(path: string, formData: FormData): Promise<T> {
  // Deliberately bypasses request()'s JSON Content-Type — the browser sets
  // the correct multipart boundary itself when given a raw FormData body.
  const headers = await authHeader();
  const res = await fetch(`${API_URL}${path}`, {
    method: "POST",
    headers,
    body: formData,
  });
  if (!res.ok) {
    let body: unknown;
    try {
      body = await res.json();
    } catch {
      body = await res.text();
    }
    throw new ApiError(res.status, body);
  }
  return res.json();
}

export const api = {
  listConversations: () => request<Conversation[]>("/conversations"),
  createConversation: (title?: string) =>
    request<Conversation>("/conversations", {
      method: "POST",
      body: JSON.stringify({ title: title ?? null }),
    }),
  getMessages: (conversationId: string) =>
    request<Message[]>(`/conversations/${conversationId}/messages`),
  chat: (question: string, conversationId?: string) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      body: JSON.stringify({
        question,
        conversation_id: conversationId ?? null,
      }),
    }),
  usage: () => request<Quota>("/usage"),
  listDocuments: () => request<UserDocument[]>("/documents"),
  uploadDocument: (file: File) => {
    const formData = new FormData();
    formData.append("file", file);
    return requestMultipart<UserDocument>("/documents", formData);
  },
  deleteDocument: (id: string) =>
    request<{ deleted: boolean }>(`/documents/${id}`, { method: "DELETE" }),
  assetUrl: (path: string) =>
    request<{ url: string }>(`/documents/asset-url?path=${encodeURIComponent(path)}`),
};
