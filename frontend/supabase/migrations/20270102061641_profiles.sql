-- User profiles for sign-up, onboarding and settings.
-- One row per auth user, created by a trigger and readable/writable only by its owner.

create table public.profiles (
  id uuid primary key references auth.users (id) on delete cascade,
  display_name text check (display_name is null or char_length(display_name) <= 80),
  avatar_url text check (avatar_url is null or char_length(avatar_url) <= 1000),
  date_of_birth date check (date_of_birth is null or date_of_birth >= date '1900-01-01'),
  gender text check (gender is null or gender in ('woman', 'man', 'another_gender', 'prefer_not_to_say')),
  state text check (state is null or char_length(state) <= 60),
  onboarding_completed_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now()
);

comment on table public.profiles is
  'Optional profile details. date_of_birth, gender and state are optional and only used to suggest government schemes.';

alter table public.profiles enable row level security;
revoke all on public.profiles from public, anon, authenticated;
grant select, insert, update on public.profiles to authenticated;

create policy profiles_select_own on public.profiles
  for select to authenticated
  using ((select auth.uid()) = id);
create policy profiles_insert_own on public.profiles
  for insert to authenticated
  with check ((select auth.uid()) = id);
create policy profiles_update_own on public.profiles
  for update to authenticated
  using ((select auth.uid()) = id)
  with check ((select auth.uid()) = id);

-- Private schema is not exposed through the Data API.
create schema if not exists private;
revoke all on schema private from public, anon, authenticated;

create or replace function private.set_updated_at()
returns trigger
language plpgsql
security invoker
set search_path = ''
as $$
begin
  new.updated_at := now();
  return new;
end;
$$;

create trigger profiles_set_updated_at
  before update on public.profiles
  for each row execute function private.set_updated_at();

-- Creates the profile when a user signs up (email or Google), prefilled from
-- the provider's name and picture. Metadata is only used for display.
create or replace function private.handle_new_user()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
begin
  insert into public.profiles (id, display_name, avatar_url)
  values (
    new.id,
    left(nullif(trim(coalesce(new.raw_user_meta_data ->> 'full_name', new.raw_user_meta_data ->> 'name', '')), ''), 80),
    left(nullif(trim(coalesce(new.raw_user_meta_data ->> 'avatar_url', new.raw_user_meta_data ->> 'picture', '')), ''), 1000)
  )
  on conflict (id) do nothing;
  return new;
exception
  when others then
    -- Never block sign-up because of a profile problem; the app creates the row on demand.
    raise log 'handle_new_user failed for %: %', new.id, sqlerrm;
    return new;
end;
$$;

revoke all on function private.handle_new_user() from public, anon, authenticated;
revoke all on function private.set_updated_at() from public, anon, authenticated;

create trigger on_auth_user_created
  after insert on auth.users
  for each row execute function private.handle_new_user();

-- Backfill profiles for users who signed up before this migration.
insert into public.profiles (id, display_name, avatar_url)
select
  u.id,
  left(nullif(trim(coalesce(u.raw_user_meta_data ->> 'full_name', u.raw_user_meta_data ->> 'name', '')), ''), 80),
  left(nullif(trim(coalesce(u.raw_user_meta_data ->> 'avatar_url', u.raw_user_meta_data ->> 'picture', '')), ''), 1000)
from auth.users u
on conflict (id) do nothing;
