-- Hybrid legal retrieval: gte-small (384-d) chunk embeddings + keyword/vector RRF.
-- Applied to project jqffogzgwtxyshpdtwib as migrations:
--   add_law_chunks_hybrid_search, law_chunks_hnsw_index,
--   hybrid_search_confident_keyword_weight, hybrid_search_fix_ambiguous_fts_rank

create extension if not exists vector with schema extensions;

create table if not exists public.law_chunks (
  id text primary key,
  section_id text not null,
  source text not null check (source in ('indiacode', 'local')),
  act_name text not null,
  section_number text not null,
  chunk_index smallint not null default 0,
  is_definition boolean not null default false,
  embedding extensions.halfvec(384) not null
);

comment on table public.law_chunks is
  'Chunked 384-d gte-small embeddings for Indian central acts and local BNS/BNSS/BSA/Constitution provisions. Public read-only.';

create index if not exists law_chunks_section_id_idx on public.law_chunks (section_id);
create index if not exists law_chunks_embedding_hnsw on public.law_chunks using hnsw (embedding extensions.halfvec_cosine_ops);

alter table public.law_chunks enable row level security;

drop policy if exists "Public read law_chunks" on public.law_chunks;
create policy "Public read law_chunks"
  on public.law_chunks
  for select
  to anon, authenticated
  using (true);

grant select on public.law_chunks to anon, authenticated;

CREATE OR REPLACE FUNCTION public.hybrid_search(query_text text, query_embedding halfvec, tsq_expr text DEFAULT NULL::text, match_count integer DEFAULT 10, full_text_weight double precision DEFAULT 1.0, semantic_weight double precision DEFAULT 1.0, rrf_k integer DEFAULT 50)
 RETURNS TABLE(id text, source text, act_id text, act_name text, act_full_name text, act_year integer, act_number text, section_number text, title text, text text, url text, act_url text, fts_rank real, sem_similarity real, rrf_score real)
 LANGUAGE plpgsql
 STABLE
 SET search_path TO ''
AS $function$
declare
  v_tsq tsquery;
  v_lim integer := greatest(1, least(coalesce(match_count, 10), 25));
  v_wants_def boolean := coalesce(query_text, '') ~* '\m(defin(e|ed|ition|itions)|meaning of|what does .* mean)\M';
begin
  if tsq_expr is not null and length(trim(tsq_expr)) > 0 then
    begin
      v_tsq := pg_catalog.to_tsquery('english', tsq_expr);
    exception when others then
      v_tsq := null;
    end;
  end if;

  if v_tsq is null and query_text is not null and length(trim(query_text)) > 0 then
    v_tsq := pg_catalog.websearch_to_tsquery('english', query_text);
  end if;

  return query
  with full_text_all as (
    select
      ls.id as section_id,
      pg_catalog.ts_rank_cd(ls.search_vec, v_tsq, 32)::real as fts_rank,
      row_number() over (
        order by pg_catalog.ts_rank_cd(ls.search_vec, v_tsq, 32) desc, ls.act_year desc nulls last, ls.id asc
      ) as rank_ix
    from public.law_sections ls
    where v_tsq is not null and v_tsq <> ''::tsquery and ls.search_vec @@ v_tsq
    order by rank_ix
    limit v_lim * 3
  ),
  full_text as (
    select * from full_text_all
  ),
  fts_stats as (
    select coalesce(max(fa.fts_rank), 0)::real as max_fts from full_text_all fa
  ),
  semantic_raw as (
    select
      lc.section_id,
      lc.source,
      lc.act_name,
      lc.section_number,
      lc.is_definition,
      (lc.embedding OPERATOR(extensions.<=>) query_embedding)::real as dist
    from public.law_chunks lc
    where query_embedding is not null
    order by lc.embedding OPERATOR(extensions.<=>) query_embedding asc
    limit v_lim * 6
  ),
  semantic_dedup as (
    select distinct on (sr.section_id)
      sr.section_id,
      sr.source,
      sr.act_name,
      sr.section_number,
      sr.is_definition,
      (1.0 - sr.dist)::real as sem_similarity,
      sr.dist
    from semantic_raw sr
    order by sr.section_id, sr.dist asc
  ),
  semantic as (
    select
      sd.*,
      row_number() over (order by sd.dist asc, sd.section_id asc) as rank_ix
    from semantic_dedup sd
    order by rank_ix
    limit v_lim * 3
  ),
  combined as (
    select
      coalesce(ft.section_id, sem.section_id) as section_id,
      coalesce(sem.source, 'indiacode') as src,
      sem.act_name as sem_act_name,
      sem.section_number as sem_section_number,
      coalesce(ft.fts_rank, 0.0)::real as fts_rank,
      coalesce(sem.sem_similarity, 0.0)::real as sem_similarity,
      (
        (
          coalesce(1.0 / (rrf_k + ft.rank_ix), 0.0) * (case when coalesce(full_text_weight, 1.0) = 1.0 and coalesce(semantic_weight, 1.0) = 1.0 and (select max_fts from fts_stats) >= 0.25 then 1.6 else coalesce(full_text_weight, 1.0) end) +
          coalesce(1.0 / (rrf_k + sem.rank_ix), 0.0) * semantic_weight
        ) * case
          when (coalesce(sem.is_definition, false) or coalesce(ls.title, '') ~* '^definitions?\M') and not v_wants_def then 0.72
          else 1.0
        end
      )::real as rrf_score
    from full_text ft
    full outer join semantic sem on ft.section_id = sem.section_id
    left join public.law_sections ls on ls.id = coalesce(ft.section_id, sem.section_id)
  )
  select
    c.section_id as id,
    c.src as source,
    ls.act_id,
    coalesce(ls.act_name, c.sem_act_name) as act_name,
    ls.act_full_name,
    ls.act_year,
    ls.act_number,
    coalesce(ls.section_number, c.sem_section_number) as section_number,
    ls.title,
    ls.text,
    ls.url,
    ls.act_url,
    c.fts_rank,
    c.sem_similarity,
    c.rrf_score
  from combined c
  left join public.law_sections ls on ls.id = c.section_id
  order by c.rrf_score desc, c.fts_rank desc, c.sem_similarity desc
  limit v_lim;
end;
$function$
;

grant execute on function public.hybrid_search(text, extensions.halfvec, text, integer, double precision, double precision, integer) to anon, authenticated;
