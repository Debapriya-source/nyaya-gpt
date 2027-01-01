begin;
create table public.nyaya_matters (
  owner_id uuid not null default auth.uid() references auth.users(id) on delete cascade,
  id uuid not null,
  payload jsonb not null check (jsonb_typeof(payload) = 'object'),
  updated_at timestamptz not null default now(),
  primary key (owner_id,id)
);
alter table public.nyaya_matters enable row level security;
revoke all on public.nyaya_matters from public, anon, authenticated;
grant select, insert, update, delete on public.nyaya_matters to authenticated;
create policy own_matters on public.nyaya_matters for all to authenticated
using ((select auth.uid()) = owner_id)
with check ((select auth.uid()) = owner_id);
commit;
