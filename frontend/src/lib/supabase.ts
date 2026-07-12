import { createClient } from "@supabase/supabase-js";

// Browser-only Supabase client, used ONLY for auth (sign up / sign in / holding
// the session + JWT). All data (conversations, messages) flows through the
// FastAPI backend instead — this client never touches those tables directly,
// so there is exactly one place that enforces quota + isolation: the backend.
export const supabase = createClient(
  process.env.NEXT_PUBLIC_SUPABASE_URL!,
  process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY!
);
