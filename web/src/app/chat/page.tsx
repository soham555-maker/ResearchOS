"use client";

import { useEffect, useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { toast } from "sonner";
import { useAuth } from "@/lib/auth-context";
import { supabase } from "@/lib/supabase";
import {
  api,
  ApiError,
  type Conversation,
  type Message,
  type Quota,
  type Source,
  type UserDocument,
} from "@/lib/api";
import { Button } from "@/components/ui/button";
import { Textarea } from "@/components/ui/textarea";
import { ScrollArea } from "@/components/ui/scroll-area";
import { Separator } from "@/components/ui/separator";
import { Badge } from "@/components/ui/badge";
import { Skeleton } from "@/components/ui/skeleton";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { MarkdownAnswer } from "@/components/markdown-answer";
import {
  AlertTriangle,
  FileText,
  LogOut,
  Loader2,
  Plus,
  Send,
  Upload,
  X,
} from "lucide-react";

export default function ChatPage() {
  const { session, loading: sessionLoading } = useAuth();
  const router = useRouter();

  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const [loadingConversations, setLoadingConversations] = useState(true);
  const [loadingMessages, setLoadingMessages] = useState(false);
  const [quota, setQuota] = useState<Quota | null>(null);
  const [lastUsage, setLastUsage] = useState<{ prompt: number; completion: number } | null>(null);
  const [documents, setDocuments] = useState<UserDocument[]>([]);
  const [loadingDocuments, setLoadingDocuments] = useState(true);
  const [uploading, setUploading] = useState<string | null>(null); // filename while in flight

  const scrollAnchorRef = useRef<HTMLDivElement>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    if (!sessionLoading && !session) router.replace("/login");
  }, [sessionLoading, session, router]);

  useEffect(() => {
    if (!session) return;
    Promise.all([api.listConversations(), api.usage()])
      .then(([convos, usage]) => {
        setConversations(convos);
        setQuota(usage);
      })
      .catch((err) => toast.error(describeError(err)))
      .finally(() => setLoadingConversations(false));

    api
      .listDocuments()
      .then(setDocuments)
      .catch((err) => toast.error(describeError(err)))
      .finally(() => setLoadingDocuments(false));
  }, [session]);

  useEffect(() => {
    if (!activeId) {
      setMessages([]);
      return;
    }
    setLoadingMessages(true);
    api
      .getMessages(activeId)
      .then(setMessages)
      .catch((err) => toast.error(describeError(err)))
      .finally(() => setLoadingMessages(false));
  }, [activeId]);

  useEffect(() => {
    scrollAnchorRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, sending]);

  async function handleSend() {
    const question = input.trim();
    if (!question || sending) return;

    setInput("");
    setSending(true);

    const optimisticUser: Message = {
      id: `local-${Date.now()}`,
      role: "user",
      content: question,
      prompt_tokens: 0,
      completion_tokens: 0,
      sources: null,
      low_confidence: false,
      created_at: new Date().toISOString(),
    };
    setMessages((prev) => [...prev, optimisticUser]);

    try {
      const res = await api.chat(question, activeId ?? undefined);

      if (!activeId) {
        // first message in a brand-new conversation: it now exists server-side
        const created: Conversation = {
          id: res.conversation_id,
          title: question.length > 60 ? question.slice(0, 59) + "…" : question,
          created_at: new Date().toISOString(),
        };
        setConversations((prev) => [created, ...prev]);
        setActiveId(res.conversation_id);
      }

      const assistantMessage: Message = {
        id: `local-${Date.now()}-a`,
        role: "assistant",
        content: res.answer,
        prompt_tokens: res.usage.prompt_tokens,
        completion_tokens: res.usage.completion_tokens,
        sources: res.sources,
        low_confidence: res.low_confidence,
        created_at: new Date().toISOString(),
      };
      setMessages((prev) => [...prev, assistantMessage]);
      setQuota(res.quota);
      setLastUsage({ prompt: res.usage.prompt_tokens, completion: res.usage.completion_tokens });
    } catch (err) {
      // Nothing was persisted server-side if this failed (quota gate fires
      // before Groq is even called), so drop the optimistic bubble.
      setMessages((prev) => prev.filter((m) => m.id !== optimisticUser.id));
      toast.error(describeError(err));
    } finally {
      setSending(false);
    }
  }

  async function handleSignOut() {
    await supabase.auth.signOut();
    router.replace("/login");
  }

  async function handleFileSelected(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0];
    e.target.value = ""; // allow re-selecting the same file later
    if (!file) return;

    if (!file.name.toLowerCase().endsWith(".pdf")) {
      toast.error("Only PDF files are supported");
      return;
    }

    setUploading(file.name);
    try {
      const doc = await api.uploadDocument(file);
      setDocuments((prev) => [doc, ...prev]);
      toast.success(`${doc.filename} ready — ${doc.chunk_count} chunks indexed`);
    } catch (err) {
      toast.error(describeError(err));
    } finally {
      setUploading(null);
    }
  }

  async function handleDeleteDocument(id: string) {
    const previous = documents;
    setDocuments((prev) => prev.filter((d) => d.id !== id)); // optimistic
    try {
      await api.deleteDocument(id);
    } catch (err) {
      setDocuments(previous); // roll back
      toast.error(describeError(err));
    }
  }

  if (sessionLoading || !session) {
    return (
      <div className="flex flex-1 items-center justify-center">
        <Skeleton className="h-8 w-48" />
      </div>
    );
  }

  const overQuota = quota !== null && quota.remaining <= 0;

  return (
    <div className="flex flex-1 min-h-0">
      {/* Sidebar */}
      <aside className="w-64 shrink-0 border-r flex flex-col bg-muted/20">
        <div className="px-4 pt-4 pb-1">
          <h1 className="text-sm font-semibold tracking-tight">ResearchOS</h1>
        </div>
        <div className="p-3">
          <Button
            variant="outline"
            className="w-full justify-start gap-2"
            onClick={() => setActiveId(null)}
          >
            <Plus className="size-4" />
            New chat
          </Button>
        </div>
        <ScrollArea className="flex-1 px-2">
          <div className="flex flex-col gap-1 pb-2">
            {loadingConversations ? (
              <>
                <Skeleton className="h-9 w-full" />
                <Skeleton className="h-9 w-full" />
                <Skeleton className="h-9 w-full" />
              </>
            ) : conversations.length === 0 ? (
              <p className="px-2 py-4 text-sm text-muted-foreground">
                No conversations yet.
              </p>
            ) : (
              conversations.map((c) => (
                <button
                  key={c.id}
                  onClick={() => setActiveId(c.id)}
                  className={`truncate rounded-md px-3 py-2 text-left text-sm hover:bg-accent hover:text-accent-foreground ${
                    activeId === c.id ? "bg-accent text-accent-foreground" : ""
                  }`}
                  title={c.title}
                >
                  {c.title}
                </button>
              ))
            )}
          </div>
        </ScrollArea>
        <Separator />

        {/* My papers — upload a PDF not in the shared corpus; ingested
            through the same pipeline, stored privately, merged into this
            user's retrieval only (see documents.py / api.py's /documents). */}
        <div className="p-3">
          <div className="mb-2 flex items-center justify-between">
            <p className="text-xs font-medium text-muted-foreground">
              My papers
            </p>
            <Button
              variant="ghost"
              size="icon"
              className="size-6 cursor-pointer"
              disabled={uploading !== null}
              onClick={() => fileInputRef.current?.click()}
              aria-label="Upload a paper"
            >
              {uploading ? (
                <Loader2 className="size-3.5 animate-spin" />
              ) : (
                <Upload className="size-3.5" />
              )}
            </Button>
            <input
              ref={fileInputRef}
              type="file"
              accept="application/pdf,.pdf"
              className="hidden"
              onChange={handleFileSelected}
            />
          </div>
          <div className="flex max-h-36 flex-col gap-1 overflow-y-auto">
            {uploading && (
              <div className="flex items-center gap-1.5 rounded-md px-2 py-1.5 text-xs text-muted-foreground">
                <Loader2 className="size-3 shrink-0 animate-spin" />
                <span className="truncate">Processing {uploading}…</span>
              </div>
            )}
            {loadingDocuments ? (
              <Skeleton className="h-7 w-full" />
            ) : documents.length === 0 && !uploading ? (
              <p className="px-2 py-1 text-xs text-muted-foreground">
                None yet — upload a paper to ask about it.
              </p>
            ) : (
              documents.map((d) => (
                <div
                  key={d.id}
                  className="group flex items-center gap-1.5 rounded-md px-2 py-1.5 text-xs hover:bg-accent"
                >
                  <FileText className="size-3 shrink-0 text-muted-foreground" />
                  <span className="flex-1 truncate" title={d.filename}>
                    {d.title || d.filename}
                  </span>
                  <button
                    onClick={() => handleDeleteDocument(d.id)}
                    className="hidden size-4 shrink-0 cursor-pointer items-center justify-center rounded text-muted-foreground hover:text-destructive group-hover:flex"
                    aria-label={`Delete ${d.filename}`}
                  >
                    <X className="size-3" />
                  </button>
                </div>
              ))
            )}
          </div>
        </div>
        <Separator />

        <div className="p-3">
          <p className="mb-2 truncate text-xs text-muted-foreground">
            {session.user.email}
          </p>
          <Button
            variant="ghost"
            size="sm"
            className="w-full justify-start gap-2 text-muted-foreground"
            onClick={handleSignOut}
          >
            <LogOut className="size-4" />
            Sign out
          </Button>
        </div>
      </aside>

      {/* Main panel */}
      <main className="flex flex-1 min-w-0 flex-col">
        <ScrollArea className="flex-1 min-h-0">
          <div className="mx-auto flex max-w-2xl flex-col gap-4 px-4 py-6">
            {loadingMessages ? (
              <Skeleton className="h-16 w-2/3" />
            ) : messages.length === 0 ? (
              <div className="flex flex-1 flex-col items-center justify-center gap-1 py-24 text-center text-muted-foreground">
                <p className="text-lg font-medium text-foreground">
                  Ask about the corpus
                </p>
                <p className="text-sm">
                  ~28 arXiv papers — Transformers, BERT, ResNet, GANs, and more.
                  Or upload your own paper from the sidebar and ask about that.
                </p>
              </div>
            ) : (
              messages.map((m) => <MessageBubble key={m.id} message={m} />)
            )}
            {sending && (
              <div className="flex flex-col gap-2">
                <Skeleton className="h-4 w-1/3" />
                <Skeleton className="h-4 w-2/3" />
              </div>
            )}
            <div ref={scrollAnchorRef} />
          </div>
        </ScrollArea>

        <Separator />

        <div className="mx-auto w-full max-w-2xl px-4 py-4">
          {overQuota && (
            <Alert variant="destructive" className="mb-3">
              <AlertTriangle className="size-4" />
              <AlertDescription>
                Daily token limit reached. Try again tomorrow.
              </AlertDescription>
            </Alert>
          )}
          <div className="flex items-end gap-2">
            <Textarea
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  handleSend();
                }
              }}
              placeholder="Ask a question about the corpus…"
              disabled={sending || overQuota}
              className="min-h-11 resize-none"
              rows={1}
            />
            <Button
              onClick={handleSend}
              disabled={sending || overQuota || !input.trim()}
              size="icon"
            >
              <Send className="size-4" />
            </Button>
          </div>
          <div className="mt-2 flex justify-between text-xs text-muted-foreground">
            <span>
              {lastUsage
                ? `This query: ${lastUsage.prompt + lastUsage.completion} tokens`
                : "Enter sends · Shift+Enter for a new line"}
            </span>
            {quota && (
              <span>
                Today: {quota.used_today.toLocaleString()} /{" "}
                {quota.limit.toLocaleString()} tokens
              </span>
            )}
          </div>
        </div>
      </main>
    </div>
  );
}

function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";

  if (isUser) {
    return (
      <div className="flex flex-col items-end gap-1.5">
        <div className="max-w-[85%] whitespace-pre-wrap rounded-2xl bg-primary px-4 py-2.5 text-sm text-primary-foreground">
          {message.content}
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col items-start gap-1.5">
      <div className="max-w-[85%] rounded-2xl bg-muted px-4 py-2.5 text-foreground">
        <MarkdownAnswer content={message.content} messageId={message.id} />
      </div>
      {message.low_confidence && (
        <p className="max-w-[85%] text-xs text-muted-foreground italic">
          Weak match — treat this answer with caution.
        </p>
      )}
      {message.sources && message.sources.length > 0 && (
        <div className="flex max-w-[85%] flex-wrap gap-1.5">
          {message.sources.map((s) => (
            <Badge
              key={s.n}
              id={`source-${message.id}-${s.n}`}
              variant={s.source_type === "upload" ? "default" : "secondary"}
              className="scroll-mt-6 font-normal transition-colors"
            >
              <span className="mr-1 font-semibold">[{s.n}]</span>
              {s.title || s.paper_id} · {s.pages}
              {(s.content_type === "figure" || s.content_type === "formula") && (
                <span className="ml-1 opacity-80">· {s.content_type}</span>
              )}
              {s.source_type === "upload" && s.content_type !== "figure" && s.content_type !== "formula" && (
                <span className="ml-1 opacity-80">· your upload</span>
              )}
            </Badge>
          ))}
        </div>
      )}
      {message.sources && message.sources.some((s) => s.image_path) && (
        <div className="flex max-w-[85%] flex-wrap gap-2 pt-0.5">
          {message.sources
            .filter((s) => s.image_path)
            .map((s) => (
              <SourceImage key={`img-${s.n}`} source={s} />
            ))}
        </div>
      )}
    </div>
  );
}

function SourceImage({ source }: { source: Source }) {
  // A figure/formula citation's crop. The persisted source carries the durable
  // image_path; we exchange it for a short-lived signed URL on render (backend
  // enforces that the path is this user's). Click opens the full-size image.
  const [url, setUrl] = useState<string | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    if (!source.image_path) return;
    let active = true;
    api
      .assetUrl(source.image_path)
      .then((r) => active && setUrl(r.url))
      .catch(() => active && setFailed(true));
    return () => {
      active = false;
    };
  }, [source.image_path]);

  if (failed || !source.image_path) return null;
  if (!url) return <Skeleton className="h-24 w-32 rounded-md" />;

  return (
    <a
      href={url}
      target="_blank"
      rel="noopener noreferrer"
      title={`[${source.n}] ${source.title || source.paper_id} — ${source.content_type}`}
      className="block shrink-0 rounded-md border bg-white p-1 transition-shadow hover:shadow-md"
    >
      {/* eslint-disable-next-line @next/next/no-img-element */}
      <img
        src={url}
        alt={`${source.content_type} from ${source.title || source.paper_id}`}
        className="h-24 w-auto max-w-[220px] object-contain"
      />
    </a>
  );
}

function describeError(err: unknown): string {
  if (err instanceof ApiError) return err.message;
  if (err instanceof Error) return err.message;
  return "Something went wrong";
}
