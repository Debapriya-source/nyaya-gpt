-- Optional customer feedback. Insert-only for guests and signed-in users;
-- only project owners can read submissions in the Supabase dashboard.

create table public.feedback (
  id uuid primary key default gen_random_uuid(),
  created_at timestamptz not null default now(),
  user_id uuid references auth.users (id) on delete set null,
  rating smallint check (rating is null or rating between 1 and 5),
  message text check (
    message is null or (
      char_length(message) <= 2000
      and message ~ '[^[:space:]]'
    )
  ),
  contact_email text check (
    contact_email is null or (
      char_length(contact_email) <= 254
      and contact_email ~ '^[^[:space:]@]+@[^[:space:]@]+\.[^[:space:]@]+$'
    )
  ),
  page text check (page is null or page in ('ask', 'schemes', 'my-matters')),
  user_agent text check (user_agent is null or char_length(user_agent) <= 300),
  app_version text check (app_version is null or char_length(app_version) <= 64),
  constraint feedback_has_content check (rating is not null or message is not null)
);

comment on table public.feedback is
  'Optional customer feedback. Not readable by anon or authenticated clients.';

create index feedback_created_at_idx on public.feedback (created_at desc);
create index feedback_user_id_idx on public.feedback (user_id);

alter table public.feedback enable row level security;
revoke all on public.feedback from public, anon, authenticated;
grant insert (user_id, rating, message, contact_email, page, user_agent, app_version)
  on public.feedback to anon, authenticated;
grant select, insert, update, delete on public.feedback to service_role;

create policy feedback_insert_guest on public.feedback
  for insert to anon
  with check (user_id is null);

create policy feedback_insert_signed_in on public.feedback
  for insert to authenticated
  with check (user_id is not null and user_id = (select auth.uid()));

-- Pre-existing advisor warning: this event-trigger function need not be callable through the API.
revoke execute on function public.rls_auto_enable() from public, anon, authenticated;

notify pgrst, 'reload schema';
