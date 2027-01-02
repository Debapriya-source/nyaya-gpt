-- Shared rate limit across serverless instances. Stores only hashed client
-- identifiers, and removes them after the ten-minute window.
create table private.feedback_rate_limits (
  bucket text primary key,
  hits timestamptz[] not null,
  updated_at timestamptz not null
);
create index feedback_rate_limits_updated_at_idx on private.feedback_rate_limits (updated_at);
alter table private.feedback_rate_limits enable row level security;
revoke all on private.feedback_rate_limits from public, anon, authenticated;

create function private.limit_feedback_inserts()
returns trigger
language plpgsql
security definer
set search_path = ''
as $$
declare
  h jsonb := coalesce(nullif(current_setting('request.headers', true), ''), '{}')::jsonb;
  client text;
  buckets text[] := '{}';
  b text;
  recent timestamptz[];
  t timestamptz := clock_timestamp();
begin
  -- Only API requests carry these headers; database administration is unaffected.
  if current_setting('request.headers', true) is null
     or current_setting('request.headers', true) = '' then
    return new;
  end if;

  client := h ->> 'x-nyaya-feedback-client';
  if client is null or client !~ '^[0-9a-f]{64}$' then
    client := encode(sha256(convert_to(
      'direct:' || coalesce(
        nullif(h ->> 'cf-connecting-ip', ''),
        nullif(trim(split_part(coalesce(h ->> 'x-forwarded-for', ''), ',', 1)), ''),
        'unknown'
      ), 'UTF8')), 'hex');
  end if;

  buckets := array_append(buckets, 'client:' || client);
  if (select auth.uid()) is not null then
    buckets := array_append(buckets, 'user:' || (select auth.uid())::text);
  end if;

  delete from private.feedback_rate_limits
   where updated_at < t - interval '10 minutes';

  foreach b in array buckets loop
    perform pg_advisory_xact_lock(hashtextextended('nyaya-feedback:' || b, 0));
    select coalesce(array_agg(x order by x), '{}')
      into recent
      from private.feedback_rate_limits l, unnest(l.hits) as x
     where l.bucket = b and x > t - interval '10 minutes';

    if coalesce(cardinality(recent), 0) >= 5 then
      raise exception using errcode = 'PT429', message = 'feedback_rate_limited';
    end if;

    insert into private.feedback_rate_limits as l (bucket, hits, updated_at)
      values (b, array_append(coalesce(recent, '{}'::timestamptz[]), t), t)
    on conflict (bucket) do update
      set hits = excluded.hits, updated_at = excluded.updated_at;
  end loop;
  return new;
end;
$$;

revoke all on function private.limit_feedback_inserts() from public, anon, authenticated;

create trigger feedback_limit_inserts
  before insert on public.feedback
  for each row execute function private.limit_feedback_inserts();

notify pgrst, 'reload schema';
