-- Shared usage limits for government web search. Application roles cannot read or write this table.
create table private.gov_search_usage (
  bucket text primary key,
  searches integer not null default 0 check (searches >= 0),
  search_cap integer not null,
  hits timestamptz[] not null default '{}',
  updated_at timestamptz not null default clock_timestamp()
);
alter table private.gov_search_usage enable row level security;
revoke all on private.gov_search_usage from public, anon, authenticated;

create function public.claim_search_quota(
  p_client text,
  p_monthly_cap integer default 900,
  p_daily_cap integer default 30
)
returns boolean
language plpgsql
security definer
set search_path = ''
as $$
declare
  t timestamptz;
  utc_day date;
  month_bucket text;
  day_bucket text;
  ip_bucket text;
  monthly_cap integer;
  daily_cap integer;
  monthly_used integer;
  daily_used integer;
  recent timestamptz[];
begin
  if p_client is null or p_client !~ '^[0-9a-f]{64}$'
     or p_monthly_cap is null or p_daily_cap is null
     or p_monthly_cap <= 0 or p_daily_cap <= 0 then
    return false;
  end if;

  -- Public callers cannot raise the monthly limit beyond the approximate free allowance.
  monthly_cap := least(p_monthly_cap, 1000);
  daily_cap := least(p_daily_cap, 1000);

  perform pg_catalog.pg_advisory_xact_lock(pg_catalog.hashtextextended('nyaya-gov-search-quota', 0));
  t := pg_catalog.clock_timestamp();
  utc_day := (t at time zone 'UTC')::date;
  month_bucket := 'month:' || pg_catalog.to_char(utc_day, 'YYYY-MM');
  day_bucket := 'day:' || pg_catalog.to_char(utc_day, 'YYYY-MM-DD');
  ip_bucket := 'ip:' || p_client;

  delete from private.gov_search_usage
   where bucket like 'ip:%' and updated_at <= t - interval '1 hour';

  select coalesce((select u.searches from private.gov_search_usage u where u.bucket = month_bucket), 0)
    into monthly_used;
  select coalesce((select u.searches from private.gov_search_usage u where u.bucket = day_bucket), 0)
    into daily_used;
  select coalesce((
    select pg_catalog.array_agg(h order by h)
      from private.gov_search_usage u, pg_catalog.unnest(u.hits) as h
     where u.bucket = ip_bucket and h > t - interval '1 hour'
  ), '{}'::timestamptz[]) into recent;

  if monthly_used >= monthly_cap or daily_used >= daily_cap
     or pg_catalog.cardinality(recent) >= 3 then
    return false;
  end if;

  insert into private.gov_search_usage as u (bucket, searches, search_cap, updated_at)
  values (month_bucket, 1, monthly_cap, t), (day_bucket, 1, daily_cap, t)
  on conflict (bucket) do update
    set searches = u.searches + 1,
        search_cap = excluded.search_cap,
        updated_at = excluded.updated_at;

  insert into private.gov_search_usage as u (bucket, searches, search_cap, hits, updated_at)
  values (ip_bucket, pg_catalog.cardinality(recent) + 1, 3, pg_catalog.array_append(recent, t), t)
  on conflict (bucket) do update
    set searches = excluded.searches,
        hits = excluded.hits,
        updated_at = excluded.updated_at;

  return true;
end;
$$;

revoke all on function public.claim_search_quota(text, integer, integer) from public, anon, authenticated;
grant execute on function public.claim_search_quota(text, integer, integer) to anon, authenticated;

notify pgrst, 'reload schema';
