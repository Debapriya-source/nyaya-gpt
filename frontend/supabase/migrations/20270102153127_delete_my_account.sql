-- Lets a signed-in user permanently delete their own account.
-- profiles and nyaya_matters cascade from auth.users; feedback.user_id is set to null.
create or replace function public.delete_my_account()
returns void
language plpgsql
security definer
set search_path = ''
as $$
declare
  uid uuid := (select auth.uid());
begin
  if uid is null then
    raise exception 'Not signed in' using errcode = '28000';
  end if;
  delete from auth.users where id = uid;
end;
$$;

comment on function public.delete_my_account() is
  'Deletes the calling user''s auth account. Profile and saved matters are removed by cascade; feedback is kept anonymously.';

revoke all on function public.delete_my_account() from public, anon;
grant execute on function public.delete_my_account() to authenticated;

notify pgrst, 'reload schema';
