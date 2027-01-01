lock table public.todos in access exclusive mode;
do $$
begin
  if (select count(*) from public.todos) <> 1
     or not exists (select 1 from public.todos where title = 'Nyaya GPT connection verified') then
    raise exception 'Unexpected connection test data';
  end if;
end $$;
drop table public.todos;
